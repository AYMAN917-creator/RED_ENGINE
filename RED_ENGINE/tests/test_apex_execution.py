import numpy as np
import pytest

from apex.core.portfolio import Asset, SimulationConfig, validate_portfolio
from apex.execution.multiprocessing_engine import run_multiprocessing
from apex.execution.scheduler import build_task_specs, partition_static
from apex.execution.sequential import run_sequential
from apex.execution.dask_engine import run_dask


ASSETS = (
    Asset("Equity ETF", 0.5, 0.08, 0.18),
    Asset("Gold", 0.3, 0.05, 0.15),
    Asset("Bond ETF", 0.2, 0.04, 0.06),
)
CORRELATION = np.array([
    [1.0, 0.20, 0.10],
    [0.20, 1.0, 0.05],
    [0.10, 0.05, 1.0],
])


def test_apex_sequential_and_multiprocessing_are_identical():
    config = SimulationConfig(
        initial_value=100_000.0,
        horizon_years=1.0,
        simulations=101,
        chunk_size=25,
        master_seed=77,
    )
    cholesky = np.linalg.cholesky(validate_portfolio(ASSETS, CORRELATION))
    sequential = run_sequential(config, ASSETS, cholesky)
    multiprocessing = run_multiprocessing(
        config,
        ASSETS,
        cholesky,
        workers=2,
        scheduling="Dynamic",
    )
    assert np.array_equal(sequential[0], multiprocessing[0])
    assert np.array_equal(sequential[1], multiprocessing[1])
    assert len(sequential[2]) == len(multiprocessing[2]) == 5


def test_apex_static_and_dynamic_multiprocessing_are_identical():
    config = SimulationConfig(
        simulations=103,
        chunk_size=20,
        master_seed=99,
    )
    cholesky = np.linalg.cholesky(validate_portfolio(ASSETS, CORRELATION))
    static = run_multiprocessing(config, ASSETS, cholesky, 2, "Static")
    dynamic = run_multiprocessing(config, ASSETS, cholesky, 2, "Dynamic")
    assert np.array_equal(static[0], dynamic[0])
    assert np.array_equal(static[1], dynamic[1])


def test_apex_more_workers_than_chunks():
    config = SimulationConfig(simulations=100, chunk_size=50, master_seed=12)
    cholesky = np.linalg.cholesky(validate_portfolio(ASSETS, CORRELATION))
    result = run_multiprocessing(config, ASSETS, cholesky, 8, "Dynamic")
    assert result[0].size == 100
    assert len(result[2]) == 2


def test_apex_static_partition_has_no_duplicate_tasks():
    tasks = list(range(11))
    partitions = partition_static(tasks, 4)
    flat = [task for partition in partitions for task in partition]
    assert len(flat) == len(set(flat)) == 11


def test_apex_task_spec_uneven_chunk():
    specs = build_task_specs(105_000, 10_000, 42)
    assert len(specs) == 11
    assert specs[-1].count == 5_000


def test_apex_dask_one_worker_matches_reference():
    config = SimulationConfig(
        simulations=101,
        chunk_size=25,
        master_seed=77,
    )
    cholesky = np.linalg.cholesky(validate_portfolio(ASSETS, CORRELATION))
    sequential = run_sequential(config, ASSETS, cholesky)
    dask_result = run_dask(config, ASSETS, cholesky, 1, "Dynamic")
    assert np.array_equal(sequential[0], dask_result[0])
    assert np.array_equal(sequential[1], dask_result[1])
    from apex.monitoring.task_monitor import dask_timeline_rows

    events = dask_result[2][0].get("dask_task_stream", [])
    timeline = dask_timeline_rows(events)
    assert timeline
    assert all(row["stop"] >= row["start"] for row in timeline)


def test_apex_ten_million_chunk_distribution_has_no_loss_or_duplication():
    from apex.core.random_generator import chunk_ranges
    ranges = chunk_ranges(10_000_000, 10_000)
    assert len(ranges) == 1_000
    assert sum(end - start for start, end in ranges) == 10_000_000


def test_apex_duplicate_chunk_aggregation():
    class Chunk:
        def __init__(self, chunk_id, count):
            self.chunk_id = chunk_id
            self.count = count

    duplicate_results = [
        Chunk(0, 100),
        Chunk(0, 100),
        Chunk(1, 100),
    ]
    unique = {}
    for result in duplicate_results:
        unique[result.chunk_id] = result
    assert list(unique) == [0, 1]
    assert sum(result.count for result in unique.values()) == 200


def test_apex_dask_worker_failure_recovery():
    config = SimulationConfig(
        simulations=10_000,
        chunk_size=1_000,
        master_seed=314,
    )
    cholesky = np.linalg.cholesky(validate_portfolio(ASSETS, CORRELATION))
    reference = run_sequential(config, ASSETS, cholesky)
    recovered = run_dask(
        config,
        ASSETS,
        cholesky,
        2,
        "Dynamic",
        True,
    )
    assert np.array_equal(reference[0], recovered[0])
    assert np.array_equal(reference[1], recovered[1])
    events = recovered[2][0]["fault_events"]
    event_names = {event["event"] for event in events}
    assert "worker_failure_detected" in event_names
    assert "task_recovery_verified" in event_names
    assert "recovery_completed" in event_names
    assert sum(chunk["count"] for chunk in recovered[2]) == config.simulations
    assert any(chunk.get("attempts", 1) > 1 for chunk in recovered[2])


def test_apex_multiprocessing_cancellation():
    from threading import Event
    from apex.execution.multiprocessing_engine import run_multiprocessing

    cancellation = Event()
    cancellation.set()
    config = SimulationConfig(
        simulations=1_000,
        chunk_size=100,
        master_seed=55,
    )
    cholesky = np.linalg.cholesky(validate_portfolio(ASSETS, CORRELATION))
    with pytest.raises(RuntimeError, match="cancelled"):
        run_multiprocessing(
            config,
            ASSETS,
            cholesky,
            2,
            "Dynamic",
            None,
            cancellation,
        )


def test_apex_dask_cancellation_before_start():
    from threading import Event

    cancellation = Event()
    cancellation.set()
    config = SimulationConfig(simulations=100, chunk_size=10, master_seed=9)
    cholesky = np.linalg.cholesky(validate_portfolio(ASSETS, CORRELATION))

    with pytest.raises(RuntimeError, match="cancelled"):
        run_dask(
            config,
            ASSETS,
            cholesky,
            workers=1,
            cancellation_event=cancellation,
        )


def test_apex_dask_static_worker_failure_recovery():
    config = SimulationConfig(
        simulations=5_000,
        chunk_size=500,
        master_seed=2718,
    )
    cholesky = np.linalg.cholesky(validate_portfolio(ASSETS, CORRELATION))
    reference = run_sequential(config, ASSETS, cholesky)
    recovered = run_dask(
        config,
        ASSETS,
        cholesky,
        2,
        "Static",
        True,
    )
    assert np.array_equal(reference[0], recovered[0])
    assert np.array_equal(reference[1], recovered[1])
    events = recovered[2][0]["fault_events"]
    event_names = {event["event"] for event in events}
    assert "worker_failure_detected" in event_names
    assert "task_recovery_verified" in event_names
    assert "recovery_completed" in event_names


def test_apex_dask_task_stream_parser_uses_scheduler_startstops():
    from apex.monitoring.task_monitor import dask_timeline_rows

    rows = dask_timeline_rows([{
        "key": "red-engine-4",
        "worker": "tcp://worker-1",
        "type": "compute",
        "startstops": [
            {"action": "compute", "start": 10.0, "stop": 10.25},
        ],
    }])

    assert rows == [{
        "worker": "tcp://worker-1",
        "task": "red-engine-4",
        "start": 10.0,
        "stop": 10.25,
        "duration": 0.25,
        "action": "compute",
        "status": "compute",
    }]

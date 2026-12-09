import numpy as np

from apex.exports.pdf_report import generate_pdf_report
from apex.monitoring.performance_monitor import result_payload_size


def test_apex_pdf_report_builds_from_real_run_record():
    returns = np.array([0.01, -0.02])
    record = {
        "timestamp": "2026-01-01 12:00:00",
        "mode": "Multi-core",
        "scheduling": "Dynamic",
        "workers": 2,
        "simulations": 2,
        "chunk_size": 2,
        "master_seed": 42,
        "market_scenario": "Normal Market",
        "initial_value": 100_000.0,
        "horizon_years": 1.0,
        "elapsed": 0.1,
        "repetitions": 1,
        "peak_rss_mb": 10.0,
        "returns": returns,
        "values": 100_000.0 * (1.0 + returns),
        "chunks": [{
            "chunk_id": 0,
            "count": 2,
            "worker_id": "test-worker",
            "started_wall": 100.0,
            "completed_wall": 100.1,
            "status": "completed",
        }],
        "portfolio": [{
            "name": "Asset A",
            "weight": 1 / 3,
            "annual_return": 0.05,
            "annual_volatility": 0.1,
        }],
    }
    comparison_history = [
        {
            **record,
            "mode": "Sequential",
            "workers": 1,
            "elapsed": 0.3,
            "chunks": [],
        },
        {
            **record,
            "chunk_size": 1,
            "elapsed": 0.2,
            "chunks": [],
        },
    ]

    pdf = generate_pdf_report(record, comparison_history)

    assert pdf.startswith(b"%PDF-")
    assert len(pdf) > 1000


def test_result_payload_size_uses_exact_array_nbytes():
    returns = np.zeros(13, dtype=np.float64)
    values = np.zeros(13, dtype=np.float64)

    payload = result_payload_size(returns, values)

    assert payload["result_payload_bytes"] == returns.nbytes + values.nbytes

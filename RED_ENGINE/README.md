# RED ENGINE

Portfolio risk simulation using correlated Geometric Brownian Motion (GBM), with
sequential, multiprocessing, and local Dask Distributed execution.

## Run on Windows

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8502
```

Run the automated tests from the project directory:

```powershell
python -m pytest -q
```

## Model and reproducibility

Asset terminal returns are simulated with
`exp((mu - 0.5 * sigma**2) * T + sigma * sqrt(T) * Z) - 1`.
Correlated standard normals are generated from the validated Cholesky factor of
the asset correlation matrix. Portfolio weights must be non-negative and sum to
one.

Every chunk's random generator is derived from the master seed and chunk ID.
Consequently, a chunk is reproducible and produces identical outcomes when
executed sequentially, in a process pool, or by Dask. Risk statistics are
computed from the complete ordered outcome arrays, never by averaging
worker-level percentiles. Empirical Expected Shortfall uses the exact fractional
weight of the lower-tail empirical quantile, including when the tail contains
less than one whole observation.

Historical CSV import expects one column per selected asset, with rows already
in chronological order and strictly positive prices. It estimates GBM drift
from annualized log returns plus half the annualized variance. Undefined or
non-positive-definite historical correlation estimates are rejected rather
than silently altered.

## Implemented execution and monitoring

- Sequential reference, Python `ProcessPoolExecutor`, and Dask `LocalCluster`.
- Static worker assignment and dynamic dispatch.
- Deterministic retries and duplicate chunk-ID protection.
- Dask task-stream timeline from scheduler `startstops` events.
- Controlled Dask worker-process termination with failure detection and recovery
  verification; automated tests compare recovered outcomes with the sequential
  reference.
- Background Streamlit execution, chunk progress, stop requests, and sampled
  process-tree RSS.
- CSV exports and a PDF performance report with a system diagram, risk tables,
  measured comparison charts, runtime integrity checks, and a hard 15-page cap.

## Scope and measurement limitations

- Dask is local to one machine; this is not a multi-host deployment.
- The execution-comparison button runs 14 configurations three times for the
  currently selected simulation count, chunk size, and market scenario. It does
  not automatically sweep every required scale, chunk size, or 8-worker case.
- Progress is reported by completed chunks. Per-worker live telemetry is not
  streamed to the dashboard; worker summaries are available after completion.
- Cancellation is cooperative. Queued work is cancelled where supported, while
  an already-running chunk may finish before the engine returns.
- Peak RSS is the maximum periodic sample, not a continuous OS-level peak.
- The reported outcome payload is the exact in-memory size of the two NumPy
  result arrays. It is not measured network/IPC wire traffic, serialization
  overhead, or communication time.
- Ten-million-scenario workloads retain all outcomes to calculate exact global
  tail metrics; peak memory can be substantial. The automated test suite checks
  ten-million chunk coverage, but does not execute a full ten-million run on
  every engine or every machine.
- The PDF includes runtime integrity checks, not the output of the separate
  pytest suite. It is not a substitute for a full academic report with a
  documented experimental methodology and final machine-specific results.
- Live Market-scenario assumptions are fixed illustrative defaults; the stress
  model itself accepts configurable parameters, but those assumptions are not
  yet exposed as editable dashboard controls.

RED ENGINE is a research and teaching simulator, not investment advice. Stress
scenarios are hypothetical configurations, not representations of actual
historical events or forecasts.

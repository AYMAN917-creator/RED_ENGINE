import hashlib
import json
import time
import threading
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import psutil
from concurrent.futures import ThreadPoolExecutor
from apex.core.market_model import MARKET_SCENARIOS, apply_market_scenario
from apex.core.portfolio import Asset, SimulationConfig, validate_portfolio
from apex.core.risk_metrics import calculate_risk_metrics
from apex.data.historical_data import read_historical_csv, estimate_gbm_parameters
from apex.execution.sequential import run_sequential
from apex.execution.multiprocessing_engine import run_multiprocessing
from apex.execution.dask_engine import run_dask
from apex.monitoring.performance_monitor import peak_memory_sample, result_payload_size
from apex.exports.csv_exporter import experiment_csv_bytes
from apex.exports.pdf_report import generate_pdf_report

st.set_page_config(page_title='RED ENGINE', page_icon='🔴', layout='wide')
st.markdown('''<style>
:root {
    color-scheme:dark;
    --re-bg:#090b10;
    --re-panel:#121620;
    --re-panel-raised:#191f2a;
    --re-red:#ff334f;
    --re-red-dark:#bd102c;
    --re-text:#f7f8fa;
    --re-muted:#c1c8d3;
    --re-border:#343b49;
}
.stApp {
    background:
        repeating-linear-gradient(135deg,rgba(255,45,73,.022) 0 1px,transparent 1px 42px),
        radial-gradient(ellipse at 85% 4%, rgba(220,18,53,.19), transparent 36%),
        linear-gradient(145deg,#090b10 0%,#0d1017 55%,#090b10 100%);
    color:var(--re-text);
}
[data-testid="stAppViewContainer"] { background:transparent; }
[data-testid="stHeader"] {
    background:rgba(9,11,16,.94);
    border-bottom:1px solid rgba(255,51,79,.24);
}
[data-testid="stToolbar"] { color:#fff; }
[data-testid="stMain"] { animation:re-enter .42s ease-out both; }
[data-testid="stSidebar"] {
    background:linear-gradient(180deg,#121620 0%,#0d1017 100%);
    border-right:1px solid #3b2029;
    box-shadow:8px 0 34px rgba(0,0,0,.24);
}
h1,h2,h3,h4,p,span,label,caption {
    color:var(--re-text);
}
.stApp [data-testid="stMarkdownContainer"] p { color:var(--re-text); }
.stCaption,[data-testid="stCaptionContainer"] p,small,caption {
    color:var(--re-muted)!important;
}
.red-title {
    color:var(--re-red);
    font-weight:900;
    letter-spacing:3px;
    text-shadow:0 0 18px rgba(255,51,79,.28);
}
div.stButton>button[kind="primary"] {
    background:linear-gradient(110deg,#b90e2d,#f32c49 55%,#b90e2d);
    background-size:200% 100%;
    border:1px solid #ff5269;
    color:#ffffff;
    font-weight:700;
    box-shadow:0 7px 22px rgba(220,28,58,.23);
    transition:transform .18s ease, box-shadow .18s ease, background-position .35s ease;
}
div.stButton>button {
    color:#ffffff;
    background:#171b25;
    border:1px solid #4a5262;
    transition:transform .18s ease,border-color .18s ease,box-shadow .18s ease;
}
div.stButton>button:hover {
    transform:translateY(-2px);
    border-color:var(--re-red);
    box-shadow:0 8px 22px rgba(255,51,79,.18);
}
div.stButton>button[kind="primary"]:hover {
    background-position:100% 0;
    box-shadow:0 10px 28px rgba(255,51,79,.32);
}
[data-testid="stMetric"] {
    position:relative;
    overflow:hidden;
    background:linear-gradient(145deg,#191e29,#11151d);
    border:1px solid #3b4352;
    padding:14px;
    border-radius:12px;
    box-shadow:0 8px 22px rgba(0,0,0,.16);
    transition:transform .2s ease,border-color .2s ease,box-shadow .2s ease;
}
[data-testid="stMetric"]:hover {
    transform:translateY(-3px);
    border-color:rgba(255,51,79,.78);
    box-shadow:0 12px 28px rgba(0,0,0,.32),0 0 18px rgba(255,51,79,.10);
}
[data-testid="stMetric"]::before {
    content:"";
    position:absolute;
    top:0;left:0;bottom:0;
    width:3px;
    background:linear-gradient(180deg,#ff5268,#bd102c);
}
[data-testid="stMetricLabel"],[data-testid="stMetricValue"] { color:#fff; }
[data-testid="stMetricLabel"] { color:#cbd1db; }
input,textarea,[data-baseweb="select"] > div {
    color:#fff!important;
    background:#151a24!important;
    border-color:#4a5262!important;
}
input::placeholder,textarea::placeholder { color:#aab2bf!important; }
input:focus,textarea:focus,[data-baseweb="select"] > div:focus-within {
    border-color:#ff5268!important;
    box-shadow:0 0 0 1px #ff334f!important;
}
[data-testid="stNumberInput"] button,
[data-testid="stTextInput"] button {
    color:#fff!important;
    background:#202633!important;
    border-color:#4a5262!important;
}
[data-testid="stNumberInput"] button:hover {
    color:#fff!important;
    background:#a81731!important;
    border-color:#ff5268!important;
}
[data-testid="stFileUploader"] section {
    color:#f7f8fa!important;
    background:linear-gradient(145deg,#171c26,#11151d)!important;
    border:1px dashed #7b3543!important;
    border-radius:12px!important;
}
[data-testid="stFileUploader"] section span,
[data-testid="stFileUploader"] section small {
    color:#d5dae2!important;
}
[data-testid="stFileUploader"] button {
    color:#fff!important;
    background:#242a36!important;
    border:1px solid #6a3540!important;
}
[data-testid="stFileUploader"] button:hover {
    background:#9e1830!important;
    border-color:#ff5268!important;
}
[data-testid="stFileUploaderDropzone"] {
    background:transparent!important;
}
[data-baseweb="radio"] label,[data-baseweb="checkbox"] label { color:#fff!important; }
[role="radiogroup"] label[data-checked="true"] {
    border-color:var(--re-red)!important;
}
[data-testid="stDataFrame"],[data-testid="stTable"] {
    border:1px solid #343b49;
    border-radius:10px;
    overflow:hidden;
}
thead tr th,tbody tr td { color:#f7f8fa!important; }
.re-brand {
    display:flex;
    align-items:center;
    gap:10px;
    margin:2px 0 10px;
    color:#ff6679;
    font:800 12px/1.2 Arial,sans-serif;
    letter-spacing:2.4px;
}
.re-brand::before {
    content:"";
    width:8px;height:8px;
    border-radius:1px;
    background:#ff334f;
    box-shadow:0 0 8px #ff334f,0 0 20px rgba(255,51,79,.9);
    transform:rotate(45deg);
    animation:re-pulse .72s ease-in-out infinite;
}
.re-hero {
    position:relative;
    overflow:hidden;
    padding:12px 18px 22px;
    margin-bottom:18px;
    border-left:4px solid #ff334f;
    background:
        linear-gradient(105deg,rgba(255,51,79,.14),rgba(255,51,79,.025) 46%,transparent 82%),
        repeating-linear-gradient(135deg,rgba(255,255,255,.018) 0 1px,transparent 1px 18px);
    box-shadow:inset 0 -1px 0 rgba(255,51,79,.22),0 12px 30px rgba(0,0,0,.14);
    clip-path:polygon(0 0,100% 0,100% 82%,97% 100%,0 100%);
}
.re-hero h1 {
    margin:5px 0 4px;
    color:#fff;
    font-size:clamp(2.15rem,4.4vw,3.3rem);
    font-weight:900;
    letter-spacing:-1.5px;
    text-shadow:2px 2px 0 rgba(255,51,79,.24),0 5px 24px rgba(0,0,0,.72);
}
.re-hero p { color:#c1c8d3!important; margin:0; }
.re-hero .re-brand { text-shadow:0 0 12px rgba(255,51,79,.26); }
.re-hero::before {
    content:"";
    position:absolute;
    top:0;bottom:0;
    left:-28%;
    width:18%;
    background:linear-gradient(90deg,transparent,rgba(255,73,98,.19),transparent);
    transform:skewX(-22deg);
    animation:re-scan 3.8s ease-in-out infinite;
    pointer-events:none;
}
.re-hero::after {
    content:"";
    position:absolute;
    left:0;bottom:0;
    width:min(480px,76%);
    height:3px;
    background:linear-gradient(90deg,#ff334f 0%,#ff7b55 36%,rgba(255,51,79,.04) 100%);
    transform-origin:left;
    animation:re-line-in .75s cubic-bezier(.16,1,.3,1) both;
}
@keyframes re-pulse {
    0%,100% { opacity:.68; transform:rotate(45deg) scale(.8); }
    50% { opacity:1; transform:rotate(45deg) scale(1.25); }
}
@keyframes re-scan {
    0%,12% { left:-28%; opacity:0; }
    24% { opacity:1; }
    62%,100% { left:120%; opacity:0; }
}
@keyframes re-line-in {
    from { transform:scaleX(.08); opacity:.25; }
    to { transform:scaleX(1); opacity:1; }
}
@keyframes re-enter {
    from { opacity:.82; transform:translateY(4px); }
    to { opacity:1; transform:translateY(0); }
}
@media (prefers-reduced-motion:reduce) {
    *,*::before,*::after {
        animation-duration:.01ms!important;
        animation-iteration-count:1!important;
        scroll-behavior:auto!important;
        transition-duration:.01ms!important;
    }
}
</style>''', unsafe_allow_html=True)
st.sidebar.image('assets/red_engine_logo.svg', use_container_width=True)
st.sidebar.markdown('<div class="re-brand">SYSTEM ONLINE • RISK INTELLIGENCE</div>', unsafe_allow_html=True)
page = st.sidebar.radio('NAVIGATION', ['Configure & Run', 'Live Monitor', 'Results'])
st.sidebar.divider(); st.sidebar.caption('Research simulation • Not investment advice')
for key, default in [
    ('history', []),
    ('latest', None),
    ('benchmarks', []),
    ('latest_benchmark_group_id', None),
    ('experiment_future', None),
    ('experiment_running', False),
    ('experiment_completed', False),
    ('experiment_error', None),
    ('asset_count', 3),
    ('experiment_progress', {'completed': 0, 'total': 0}),
    ('experiment_memory_samples', []),
    ('experiment_cancel_event', None),
]:
    if key not in st.session_state: st.session_state[key] = default

pending_estimates = st.session_state.pop('apex_pending_estimates', None)
if pending_estimates is not None:
    for index, expected_return in enumerate(pending_estimates['returns']):
        st.session_state[f'apex_asset_return_{index}'] = float(expected_return)
        st.session_state[f'apex_asset_volatility_{index}'] = float(
            pending_estimates['volatilities'][index]
        )
    st.session_state.apex_historical_corr = pending_estimates['correlation']
    for row_index, row in enumerate(pending_estimates['correlation']):
        for column_index, correlation in enumerate(row):
            st.session_state[
                f'apex_corr_{row_index}_{column_index}'
            ] = float(correlation)
    st.session_state.apex_historical_notice = (
        'Historical GBM parameters were estimated and loaded.'
    )

if st.session_state.pop('apex_reset_pending', False):
    st.session_state.asset_count = 3
    reset_values = {
        'apex_initial_value': 100000.0,
        'apex_horizon': 1.0,
        'apex_simulations': 100_000,
        'apex_chunk_size': 10_000,
        'apex_workers': 2,
        'apex_seed': 42,
        'apex_mode': 'Sequential',
        'apex_scheduling': 'Dynamic',
        'apex_market_scenario': 'Normal Market',
        'apex_repetitions': 3,
        'apex_inject_failure': False,
        'apex_periods_per_year': 252,
    }
    st.session_state.update(reset_values)
    for index, (name, weight, expected_return, volatility) in enumerate((
        ('Equity ETF', 0.50, 0.08, 0.18),
        ('Gold', 0.30, 0.05, 0.15),
        ('Bond ETF', 0.20, 0.04, 0.06),
    )):
        st.session_state[f'apex_asset_name_{index}'] = name
        st.session_state[f'apex_asset_weight_{index}'] = weight
        st.session_state[f'apex_asset_return_{index}'] = expected_return
        st.session_state[f'apex_asset_volatility_{index}'] = volatility
    default_correlation = np.array([
        [1.0, 0.20, 0.10],
        [0.20, 1.0, 0.05],
        [0.10, 0.05, 1.0],
    ])
    for row_index in range(3):
        for column_index in range(3):
            st.session_state[
                f'apex_corr_{row_index}_{column_index}'
            ] = float(default_correlation[row_index, column_index])
    for index in range(3, 12):
        for field in ('name', 'weight', 'return', 'volatility'):
            st.session_state.pop(f'apex_asset_{field}_{index}', None)
    for row_index in range(12):
        for column_index in range(12):
            st.session_state.pop(f'apex_corr_{row_index}_{column_index}', None)
    for key in (
        'apex_historical_corr',
        'apex_historical_csv',
        'apex_price_columns',
        'apex_historical_notice',
    ):
        st.session_state.pop(key, None)


def header(title, subtitle):
    st.markdown(
        f'<div class="re-hero"><div class="re-brand">RED ENGINE / ANALYTICS CORE</div>'
        f'<h1>{title}</h1><p>{subtitle}</p></div>',
        unsafe_allow_html=True,
    )


def plot_theme(fig, title):
    fig.update_layout(title=title, template='plotly_dark', paper_bgcolor='#090b10',
                      plot_bgcolor='#11141c', font_color='#e8eaf0', margin=dict(l=20,r=20,t=55,b=20))
    return fig


def execute_experiment(config, stressed_assets, stressed_corr, mode, scheduling, workers,
                       repetitions, market_scenario, inject_failure,
                       progress_state=None, cancel_event=None):
    if repetitions < 1:
        raise ValueError("At least one experiment repetition is required.")
    run_records = []
    last = None
    memory_samples = []
    sampler_stop = threading.Event()

    def sample_memory():
        while not sampler_stop.is_set():
            memory_samples.append(peak_memory_sample())
            sampler_stop.wait(.1)

    sampler_thread = threading.Thread(target=sample_memory, daemon=True)
    sampler_thread.start()

    def progress_callback(completed, total):
        if progress_state is not None:
            progress_state.update({'completed': completed, 'total': total})

    try:
        for repetition in range(repetitions):
            if cancel_event is not None and cancel_event.is_set():
                raise RuntimeError("Experiment cancelled.")
            if mode == 'Sequential':
                result = run_sequential(
                    config, stressed_assets, np.linalg.cholesky(stressed_corr),
                    progress_callback, cancel_event
                )
            elif mode == 'Multi-core':
                result = run_multiprocessing(
                    config, stressed_assets, np.linalg.cholesky(stressed_corr),
                    workers, scheduling, progress_callback, cancel_event
                )
            else:
                result = run_dask(
                    config, stressed_assets, np.linalg.cholesky(stressed_corr),
                    workers, scheduling, inject_failure,
                    progress_callback, cancel_event
                )
            returns, values, chunks, elapsed = result
            run_records.append(elapsed)
            last = (returns, values, chunks, elapsed)
    finally:
        sampler_stop.set()
        sampler_thread.join(timeout=1)

    returns, values, chunks, elapsed = last
    metrics = calculate_risk_metrics(returns, values, config.initial_value)
    mean_elapsed = float(np.mean(run_records))
    std_elapsed = (
        float(np.std(run_records, ddof=1)) if len(run_records) > 1 else 0.0
    )
    process = psutil.Process()
    sampler_stop.set()
    sampler_thread.join(timeout=1)
    peak_rss_mb = max(
        (sample["process_tree_rss_mb"] for sample in memory_samples),
        default=process.memory_info().rss / 1024**2,
    )
    communication = result_payload_size(returns, values)
    comparison_configuration = {
        'initial_value': config.initial_value,
        'horizon_years': config.horizon_years,
        'simulations': config.simulations,
        'master_seed': config.master_seed,
        'market_scenario': market_scenario,
        'assets': [
            (
                asset.name,
                asset.weight,
                asset.annual_return,
                asset.annual_volatility,
            )
            for asset in stressed_assets
        ],
        'correlation': np.asarray(stressed_corr).tolist(),
    }
    comparison_group_id = hashlib.sha256(
        json.dumps(comparison_configuration, sort_keys=True).encode('utf-8')
    ).hexdigest()[:16]
    record = {
        'mode': mode,
        'scheduling': scheduling,
        'workers': 1 if mode == 'Sequential' else workers,
        'chunk_size': config.chunk_size,
        'simulations': config.simulations,
        'elapsed': mean_elapsed,
        'std_seconds': std_elapsed,
        'market_scenario': market_scenario,
        'master_seed': config.master_seed,
        'initial_value': config.initial_value,
        'horizon_years': config.horizon_years,
        'portfolio': [
            {
                'name': asset.name,
                'weight': asset.weight,
                'annual_return': asset.annual_return,
                'annual_volatility': asset.annual_volatility,
            }
            for asset in stressed_assets
        ],
        'correlation_matrix': np.asarray(stressed_corr).tolist(),
        'comparison_group_id': comparison_group_id,
        'fault_tolerance_requested': bool(inject_failure and mode == 'Distributed'),
        'repetitions': repetitions,
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
        'cpu_percent': psutil.cpu_percent(interval=.1),
        'ram_mb': process.memory_info().rss / 1024**2,
        'peak_rss_mb': peak_rss_mb,
        'memory_samples': memory_samples,
        'result_payload': communication,
        **metrics,
        'returns': returns,
        'values': values,
        'chunks': chunks,
    }
    return record


def execute_benchmark_matrix(config, stressed_assets, stressed_corr,
                             market_scenario, progress_state=None,
                             cancel_event=None):
    records = []
    benchmark_group_id = str(time.time_ns())
    configurations = []
    configurations.append(("Sequential", "Dynamic", 1))
    configurations.append(("Sequential", "Static", 1))
    for scheduling in ("Dynamic", "Static"):
        for workers in (1, 2, 4):
            configurations.append(("Multi-core", scheduling, workers))
            configurations.append(("Distributed", scheduling, workers))

    for mode, scheduling, workers in configurations:
        record = execute_experiment(
            config,
            stressed_assets,
            stressed_corr,
            mode,
            scheduling,
            workers,
            3,
            market_scenario,
            False,
            progress_state,
            cancel_event,
        )
        from apex.monitoring.task_monitor import summarize_tasks

        record['task_summary'] = summarize_tasks(record['chunks'])
        record['benchmark_group_id'] = benchmark_group_id
        record.pop('returns', None)
        record.pop('values', None)
        record.pop('chunks', None)
        record.pop('memory_samples', None)
        records.append(record)
    return records


if page == 'Configure & Run':
    header('Simulation Control Center', 'Configure the portfolio and execution strategy.')
    a,b,c = st.columns(3)
    with a:
        initial = st.number_input('Initial portfolio value ($)', min_value=100.0, value=100000.0, step=1000.0, key='apex_initial_value')
        horizon = st.number_input('Investment horizon (years)', min_value=.01, value=1.0, step=.25, key='apex_horizon')
    with b:
        simulations = st.selectbox('Number of simulations', [100_000,1_000_000,10_000_000], format_func=lambda x:f'{x:,}', key='apex_simulations')
        chunk_size = st.selectbox('Chunk size', [100,1000,10000,50000], index=2, key='apex_chunk_size')
    with c:
        workers = st.selectbox('Workers', [1,2,4,8], index=1, key='apex_workers')
        seed = st.number_input('Master random seed', min_value=0, value=42, step=1, key='apex_seed')
    st.subheader('Portfolio composition')
    add_asset, remove_asset = st.columns([1, 1])
    if add_asset.button('ADD ASSET', use_container_width=True):
        st.session_state.asset_count = min(12, st.session_state.asset_count + 1)
        st.rerun()
    if remove_asset.button('REMOVE ASSET', use_container_width=True):
        st.session_state.asset_count = max(3, st.session_state.asset_count - 1)
        st.rerun()

    defaults=[
        ('Equity ETF',.50,.08,.18),
        ('Gold',.30,.05,.15),
        ('Bond ETF',.20,.04,.06),
    ]
    if st.session_state.asset_count > len(defaults):
        for i in range(len(defaults), st.session_state.asset_count):
            defaults.append((f'Asset {i+1}', 0.0, 0.06, 0.12))

    cols=st.columns(min(4, st.session_state.asset_count))
    assets=[]
    for i in range(st.session_state.asset_count):
        name,w,mu,vol=defaults[i]
        with cols[i % len(cols)]:
            st.markdown(f'**Asset {i+1}**')
            n=st.text_input(f'Name {i+1}',name,key=f'apex_asset_name_{i}')
            weight=st.number_input(f'Weight {i+1}',0.0,1.0,w,.01,key=f'apex_asset_weight_{i}')
            ret=st.number_input(f'Expected return {i+1}',-5.0,5.0,mu,.01,format='%.2f',key=f'apex_asset_return_{i}')
            volatility=st.number_input(f'Volatility {i+1}',0.0,5.0,vol,.01,format='%.2f',key=f'apex_asset_volatility_{i}')
            assets.append(Asset(n,weight,ret,volatility))

    st.subheader('Historical Market Data (Optional)')
    historical_file=st.file_uploader(
        'Upload CSV with one price column per asset',
        type=['csv'],
        key='apex_historical_csv',
    )
    if historical_file is not None:
        try:
            historical_frame=read_historical_csv(historical_file)
            price_columns=st.multiselect(
                'Historical price columns',
                list(historical_frame.columns),
                default=list(historical_frame.columns[:st.session_state.asset_count]),
                key='apex_price_columns',
            )
            if len(price_columns) == st.session_state.asset_count:
                periods=st.number_input(
                    'Historical observations per year',
                    min_value=1,
                    value=252,
                    step=1,
                    key='apex_periods_per_year',
                )
                if st.button('ESTIMATE PARAMETERS FROM CSV'):
                    estimated_returns, estimated_vols, estimated_corr=estimate_gbm_parameters(
                        historical_frame,
                        price_columns,
                        int(periods),
                    )
                    st.session_state.apex_pending_estimates = {
                        'returns': estimated_returns,
                        'volatilities': estimated_vols,
                        'correlation': estimated_corr,
                    }
                    st.rerun()
        except Exception as exc:
            st.error(f'Historical data error: {type(exc).__name__}: {exc}')
    if st.session_state.get('apex_historical_notice'):
        st.success(st.session_state.pop('apex_historical_notice'))

    st.subheader('Market correlation')
    n=st.session_state.asset_count
    corr_default=st.session_state.get('apex_historical_corr')
    if corr_default is None:
        corr_default=np.eye(n)
        if n >= 3:
            corr_default[:3,:3]=np.array([
                [1.0,0.20,0.10],
                [0.20,1.0,0.05],
                [0.10,0.05,1.0],
            ],dtype=float)
    if corr_default.shape != (n,n):
        corr_default=np.eye(n)
    corr_rows=[]
    corr_cols=st.columns(min(4,n))
    for i in range(n):
        vals=[]
        with corr_cols[i % len(corr_cols)]:
            st.caption(f'Correlation row {i+1}')
            for j in range(n):
                vals.append(st.number_input(
                    f'ρ{i+1}{j+1}',
                    -1.0,
                    1.0,
                    float(corr_default[i,j]),
                    .05,
                    key=f'apex_corr_{i}_{j}',
                ))
        corr_rows.append(vals)
    corr=np.array(corr_rows,dtype=float)
    d,e,f=st.columns(3)
    with d: mode=st.radio('Execution mode',['Sequential','Multi-core','Distributed'],horizontal=True,key='apex_mode')
    with e: scheduling=st.radio('Scheduling',['Dynamic','Static'],horizontal=True,help='Static assigns fixed task batches before execution. Dynamic dispatches a new task when a worker becomes available.',key='apex_scheduling')
    with f: market_scenario=st.selectbox('Market scenario', list(MARKET_SCENARIOS.keys()),key='apex_market_scenario')
    repetitions=st.selectbox('Benchmark repetitions',[1,3,5],index=1,key='apex_repetitions')
    inject_failure=st.checkbox(
        'Demonstrate Dask worker failure and recovery',
        value=False,
        help='Only applies to Distributed mode. A controlled worker process is terminated while tasks are running.',
        key='apex_inject_failure',
    )
    run_matrix=st.button(
        'RUN EXECUTION COMPARISON (3 REPEATS)',
        use_container_width=True,
        disabled=st.session_state.experiment_running,
    )
    st.caption('Use 3 or more repetitions for report-quality performance comparisons. 10M simulations can require substantial RAM.')
    start_button, reset_button = st.columns([3, 1])
    start_clicked = start_button.button(
        '▶ RUN EXPERIMENT',
        type='primary',
        use_container_width=True,
        disabled=st.session_state.experiment_running,
    )
    if reset_button.button('RESET CONFIGURATION', use_container_width=True):
        st.session_state.history = []
        st.session_state.latest = None
        st.session_state.benchmarks = []
        st.session_state.latest_benchmark_group_id = None
        st.session_state.experiment_future = None
        st.session_state.experiment_running = False
        st.session_state.experiment_completed = False
        st.session_state.experiment_error = None
        st.session_state.experiment_cancel_event = None
        st.session_state.apex_reset_pending = True
        st.rerun()

    if run_matrix:
        try:
            corr=validate_portfolio(assets,corr)
            stressed_assets, stressed_corr=apply_market_scenario(
                assets,corr,MARKET_SCENARIOS[market_scenario]
            )
            matrix_config=SimulationConfig(
                float(initial),
                float(horizon),
                int(simulations),
                int(chunk_size),
                int(seed),
                .95,
            )
            executor=ThreadPoolExecutor(max_workers=1)
            st.session_state.experiment_cancel_event=threading.Event()
            st.session_state.latest_benchmark_group_id = None
            st.session_state.experiment_progress={'completed':0,'total':0}
            st.session_state.experiment_future=executor.submit(
                execute_benchmark_matrix,
                matrix_config,
                stressed_assets,
                stressed_corr,
                market_scenario,
                st.session_state.experiment_progress,
                st.session_state.experiment_cancel_event,
            )
            st.session_state.experiment_running=True
            st.session_state.experiment_completed=False
            st.session_state.experiment_error=None
            st.success(
                'Execution comparison started: 14 mode/scheduling/worker configurations, '
                '3 repetitions each, using the currently selected workload and chunk size.'
            )
        except Exception as exc:
            st.error(f'Benchmark setup failed: {type(exc).__name__}: {exc}')

    if start_clicked:
        try:
            corr=validate_portfolio(assets,corr)
            scenario=MARKET_SCENARIOS[market_scenario]
            stressed_assets, stressed_corr=apply_market_scenario(assets,corr,scenario)
            config=SimulationConfig(float(initial),float(horizon),int(simulations),int(chunk_size),int(seed),.95)
            executor = ThreadPoolExecutor(max_workers=1)
            st.session_state.experiment_cancel_event=threading.Event()
            st.session_state.latest_benchmark_group_id = None
            st.session_state.experiment_progress={'completed':0,'total':0}
            st.session_state.experiment_future = executor.submit(
                execute_experiment,
                config,
                stressed_assets,
                stressed_corr,
                mode,
                scheduling,
                workers,
                repetitions,
                market_scenario,
                inject_failure,
                st.session_state.experiment_progress,
                st.session_state.experiment_cancel_event,
            )
            st.session_state.experiment_running = True
            st.session_state.experiment_completed = False
            st.session_state.experiment_error = None
            st.success('Experiment started in the background.')
        except Exception as exc:
            st.error(f'Experiment failed: {type(exc).__name__}: {exc}')

elif page=='Live Monitor':
    header('Live Operations Monitor','System telemetry and most recent experiment status.')
    cpu=psutil.cpu_percent(interval=.2)
    ram=psutil.virtual_memory()
    future=st.session_state.experiment_future
    if future is not None and st.session_state.experiment_running:
        if future.done():
            try:
                result=future.result()
                records=result if isinstance(result,list) else [result]
                for record in records:
                    if all(key in record for key in ('returns', 'values', 'chunks')):
                        st.session_state.latest=record
                    if record.get('benchmark_group_id'):
                        st.session_state.latest_benchmark_group_id = (
                            record['benchmark_group_id']
                        )
                    st.session_state.history.append({
                        k:v for k,v in record.items()
                        if k not in ('returns','values','chunks','memory_samples')
                    })
                    st.session_state.benchmarks.append({
                        'mode':record['mode'],
                        'scheduling':record['scheduling'],
                        'workers':record['workers'],
                        'chunk_size':record['chunk_size'],
                        'execution_seconds':record['elapsed'],
                        'std_seconds':record['std_seconds'],
                        'simulations':record['simulations'],
                        'market_scenario':record['market_scenario'],
                        'benchmark_group_id':record.get('benchmark_group_id'),
                        'comparison_group_id':record.get('comparison_group_id'),
                        'master_seed':record['master_seed'],
                    })
                st.session_state.experiment_completed = True
            except Exception as exc:
                st.session_state.experiment_error=f'{type(exc).__name__}: {exc}'
                st.session_state.experiment_completed = False
            st.session_state.experiment_running=False

    status='Completed' if st.session_state.experiment_completed else 'Idle'
    if st.session_state.experiment_running:
        status='Running'
    a,b,c,d=st.columns(4)
    a.metric('CPU utilization',f'{cpu:.1f}%')
    b.metric('RAM utilization',f'{ram.percent:.1f}%')
    c.metric('RAM used',f'{ram.used/1024**3:.2f} GB')
    d.metric('Status',status)
    if st.session_state.experiment_error:
        st.error(st.session_state.experiment_error)
    latest=st.session_state.latest
    if st.session_state.experiment_running:
        progress=st.session_state.experiment_progress
        completed=int(progress.get('completed',0))
        total=int(progress.get('total',0))
        fraction=completed/total if total else 0.5
        st.progress(
            min(1.0,fraction),
            text=f'Execution in progress: {completed:,} / {total:,} tasks'
            if total else 'Execution in progress...',
        )
        st.info('The computation is running in a background worker. Reopen this screen or wait for automatic result collection.')
        if st.button('STOP / CANCEL PENDING EXECUTION', use_container_width=True):
            cancel_event=st.session_state.experiment_cancel_event
            if cancel_event is not None:
                cancel_event.set()
            if future is not None:
                future.cancel()
            st.session_state.experiment_error=(
                'Cancellation requested. Queued work will be cancelled where supported; '
                'an active chunk may finish before the engine stops.'
            )
        time.sleep(1)
        st.rerun()
    elif latest:
        from apex.monitoring.task_monitor import summarize_tasks

        task_summary = summarize_tasks(latest['chunks'])
        st.progress(1.0,text=f"{latest['simulations']:,} / {latest['simulations']:,} simulations completed")
        x,y,z,q=st.columns(4)
        x.metric('Execution mode',latest['mode'])
        y.metric('Scheduling',latest['scheduling'])
        z.metric('Elapsed',f"{latest['elapsed']:.3f}s")
        q.metric('Tasks completed',len(latest['chunks']))
        m1,m2,m3=st.columns(3)
        m1.metric('Peak process-tree RSS',f"{latest.get('peak_rss_mb',latest['ram_mb']):.1f} MB")
        payload=latest.get('result_payload',{})
        m2.metric('Outcome array payload',f"{payload.get('result_payload_mb',0):.2f} MB")
        m3.metric('Retried tasks',task_summary['retried_tasks'])
        st.write(
            f"**Failed tasks:** {task_summary['failed_tasks']}  ·  "
            f"**Completed tasks:** {task_summary['completed_tasks']}  ·  "
            f"**Peak sampled process-tree RSS:** {latest.get('peak_rss_mb', latest['ram_mb']):.1f} MB"
        )
        if payload:
            st.caption(payload.get('method', ''))
        if latest.get('fault_tolerance_requested'):
            fault_events = latest['chunks'][0].get('fault_events', [])
            st.subheader('Dask fault-tolerance events')
            st.dataframe(pd.DataFrame(fault_events), use_container_width=True)
    else:
        st.info('No experiment has been run in this session.')

else:
    header('Results & Performance Analytics','Portfolio risk, execution performance, scheduling and worker utilization.')
    latest=st.session_state.latest
    if latest:
        a,b,c,d=st.columns(4)
        a.metric('Average return',f"{latest['average_return']*100:.3f}%")
        b.metric('Probability of loss',f"{latest['probability_of_loss']*100:.2f}%")
        c.metric('VaR 95%',f"${latest['var_amount']:,.2f}")
        d.metric('Expected Shortfall 95%',f"${latest['expected_shortfall_amount']:,.2f}")
        e,f,g,h=st.columns(4)
        e.metric('VaR 99%',f"${latest['var_99_amount']:,.2f}")
        f.metric('Expected Shortfall 99%',f"${latest['expected_shortfall_99_amount']:,.2f}")
        g.metric('Worst 1% average return',f"{latest['worst_1pct_average_return']*100:.3f}%")
        h.metric('Worst portfolio value',f"${latest['worst_observed_portfolio_value']:,.2f}")
        left,right=st.columns(2)
        with left: st.plotly_chart(plot_theme(px.histogram(x=latest['returns']*100,nbins=80,labels={'x':'Return (%)','y':'Scenarios'}),'Portfolio Return Distribution'),use_container_width=True)
        with right:
            sr=np.sort(latest['returns']); cdf=np.arange(1,len(sr)+1)/len(sr)
            st.plotly_chart(plot_theme(go.Figure(go.Scatter(x=sr*100,y=cdf,mode='lines')),'Cumulative Distribution Function'),use_container_width=True)
        st.subheader('Latest run details')
        st.dataframe(pd.DataFrame([{k:v for k,v in latest.items() if k not in ('returns','values','chunks')}]),use_container_width=True)
        csv=pd.DataFrame({'portfolio_return':latest['returns'],'terminal_value':latest['values']}).to_csv(index=False).encode()
        st.download_button('Download scenario outcomes (CSV)',csv,'red_engine_scenarios.csv','text/csv')
        st.download_button(
            'Download experiment record (CSV)',
            experiment_csv_bytes({k:v for k,v in latest.items() if k not in ('returns','values','chunks')}),
            'red_engine_experiment.csv',
            'text/csv',
        )
        st.download_button(
            'Generate PDF performance report',
            generate_pdf_report(latest, st.session_state.history),
            'red_engine_performance_report.pdf',
            'application/pdf',
        )
        stress_history=pd.DataFrame(st.session_state.history)
        if not stress_history.empty and 'market_scenario' in stress_history:
            stress_columns=[
                'average_return',
                'probability_of_loss',
                'var_95_amount',
                'expected_shortfall_95_amount',
                'worst_1pct_average_return',
            ]
            available=[column for column in stress_columns if column in stress_history]
            if available:
                stress_table=stress_history.groupby('market_scenario',as_index=False)[available].mean()
                stress_long=stress_table.melt(
                    id_vars='market_scenario',
                    var_name='Metric',
                    value_name='Value',
                )
                st.plotly_chart(
                    plot_theme(
                        px.bar(
                            stress_long,
                            x='market_scenario',
                            y='Value',
                            color='Metric',
                            barmode='group',
                        ),
                        'Market Stress Comparison',
                    ),
                    use_container_width=True,
                )
    else: st.info('Run an experiment first.')

    history=pd.DataFrame(st.session_state.history)
    bench=pd.DataFrame(st.session_state.benchmarks)
    if not history.empty:
        st.subheader('Experiment history'); st.dataframe(history,use_container_width=True)
        st.download_button('Export experiment history (CSV)',history.to_csv(index=False).encode(),'red_engine_history.csv','text/csv')
    if not bench.empty:
        st.subheader('Required performance charts')
        comparison=bench
        benchmark_group_id=st.session_state.latest_benchmark_group_id
        if benchmark_group_id and 'benchmark_group_id' in bench:
            comparison=bench[
                bench['benchmark_group_id']==benchmark_group_id
            ]
        elif latest and latest.get('comparison_group_id') and 'comparison_group_id' in bench:
            comparison=bench[
                bench['comparison_group_id']==latest['comparison_group_id']
            ]
        elif 'benchmark_group_id' in bench:
            groups=bench['benchmark_group_id'].dropna()
            if not groups.empty:
                comparison=bench[bench['benchmark_group_id']==groups.iloc[-1]]
        matched= comparison[
            (comparison['scheduling']=='Dynamic')
            & (comparison['workers']==1)
        ]
        if not matched.empty:
            mode_times=matched.groupby('mode',as_index=False)['execution_seconds'].mean()
            st.plotly_chart(
                plot_theme(
                    px.bar(mode_times,x='mode',y='execution_seconds',color='mode'),
                    '1. Execution Time by Mode (dynamic, one worker)',
                ),
                use_container_width=True,
            )
        parallel=comparison[
            (comparison['mode']!='Sequential')
            & (comparison['scheduling']=='Dynamic')
        ].copy()
        sequential=comparison[
            (comparison['mode']=='Sequential')
            & (comparison['workers']==1)
            & (comparison['scheduling']=='Dynamic')
        ]
        if not parallel.empty and not sequential.empty:
            baseline=float(sequential['execution_seconds'].mean())
            parallel['speedup']=baseline/parallel['execution_seconds']
            parallel['efficiency']=parallel['speedup']/parallel['workers'].clip(lower=1)
            perf=parallel.groupby(['mode','workers'],as_index=False)[['speedup','efficiency']].mean()
            perf=perf.melt(['mode','workers'],var_name='metric',value_name='value')
            st.plotly_chart(
                plot_theme(
                    px.line(perf,x='workers',y='value',color='metric',line_dash='mode',markers=True),
                    '2. Speedup & Parallel Efficiency (matched workload)',
                ),
                use_container_width=True,
            )
        chunk_runs=comparison
        if latest:
            chunk_runs=chunk_runs[
                (chunk_runs['mode']==latest['mode'])
                & (chunk_runs['scheduling']==latest['scheduling'])
                & (chunk_runs['workers']==latest['workers'])
            ]
        chunk_impact=chunk_runs.groupby(
            ['mode','chunk_size'],
            as_index=False,
        )['execution_seconds'].mean()
        if chunk_impact['chunk_size'].nunique() > 1:
            st.plotly_chart(
                plot_theme(
                    px.line(chunk_impact,x='chunk_size',y='execution_seconds',color='mode',markers=True),
                    '3. Chunk Size Impact (measured runs)',
                ),
                use_container_width=True,
            )
        else:
            st.info('Run the same workload with multiple chunk sizes to populate the chunk-size comparison.')
        if latest and latest['chunks']:
            from apex.monitoring.worker_monitor import summarize_workers
            worker_summary=summarize_workers(latest['chunks'])
            if worker_summary:
                st.subheader('Worker utilization')
                st.dataframe(
                    pd.DataFrame([
                        {
                            'Worker':worker,
                            'Status':details['status'],
                            'Completed tasks':details['completed_tasks'],
                            'Execution seconds':round(details['execution_seconds'],6),
                        }
                        for worker,details in worker_summary.items()
                    ]),
                    use_container_width=True,
                )
            dask_stream=latest['chunks'][0].get('dask_task_stream',[]) if latest['chunks'] else []
            if dask_stream:
                from apex.monitoring.task_monitor import dask_timeline_rows

                stream_rows=dask_timeline_rows(dask_stream)
                stream_df=pd.DataFrame(stream_rows)
                if not stream_df.empty:
                    stream_df['relative_start']=stream_df['start']-stream_df['start'].min()
                    st.subheader('Dask Scheduler Task Stream')
                    if len(stream_df) > 5000:
                        st.caption(
                            f"Showing the first 5,000 of {len(stream_df):,} actual scheduler events "
                            "to keep the dashboard responsive."
                        )
                        display_df=stream_df.head(5000)
                    else:
                        display_df=stream_df
                    st.dataframe(
                        display_df[['worker','task','action','status','duration','relative_start']].sort_values('relative_start'),
                        use_container_width=True,
                    )
                    fig=px.bar(
                        display_df,
                        x='duration',
                        y='worker',
                        base='relative_start',
                        color='action',
                        hover_data=['task','status'],
                        orientation='h',
                    )
                    st.plotly_chart(
                        plot_theme(fig,'4. Worker Timeline (actual Dask task-stream events)'),
                        use_container_width=True,
                    )
            elif latest['mode'] != 'Distributed':
                worker_rows=[]
                for chunk in latest['chunks']:
                    if chunk.get('started_wall') is None or chunk.get('completed_wall') is None:
                        continue
                    start=float(chunk['started_wall'])
                    stop=float(chunk['completed_wall'])
                    worker_rows.append({
                        'worker':chunk.get('worker_id','worker-unknown'),
                        'task':f"Chunk {chunk['chunk_id']}",
                        'start':start,
                        'duration':max(0.0,stop-start),
                    })
                timeline=pd.DataFrame(worker_rows)
                if not timeline.empty:
                    timeline['relative_start']=timeline['start']-timeline['start'].min()
                    fig=px.bar(
                        timeline,
                        x='duration',
                        y='worker',
                        base='relative_start',
                        color='worker',
                        hover_data=['task'],
                        orientation='h',
                    )
                    st.plotly_chart(
                        plot_theme(fig,'4. Worker Timeline (recorded task timestamps)'),
                        use_container_width=True,
                    )
    else:
        st.caption('Performance charts populate as you run experiments. For valid comparisons, run the same workload across modes and vary workers/chunk sizes.')

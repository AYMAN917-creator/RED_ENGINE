from io import BytesIO

import numpy as np
from reportlab.graphics.charts.barcharts import VerticalBarChart
from reportlab.graphics.charts.linecharts import HorizontalLineChart
from reportlab.graphics.shapes import Drawing, Line, Rect, String
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfgen import canvas
from reportlab.platypus import (
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
)

from apex.monitoring.task_monitor import dask_timeline_rows


_RED = colors.HexColor("#d92d4c")
_DARK = colors.HexColor("#242936")
_MUTED = colors.HexColor("#687080")


class _PageLimitedCanvas(canvas.Canvas):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._page_count = 0

    def showPage(self):
        self._page_count += 1
        if self._page_count > 15:
            raise ValueError("The PDF report exceeds the 15-page limit.")
        super().showPage()


def _styled_table(rows, header_color=_DARK, widths=None):
    return Table(
        rows,
        repeatRows=1,
        colWidths=widths,
        style=[
            ("BACKGROUND", (0, 0), (-1, 0), header_color),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.25, colors.grey),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("LEFTPADDING", (0, 0), (-1, -1), 5),
            ("RIGHTPADDING", (0, 0), (-1, -1), 5),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ],
    )


def _architecture_diagram():
    drawing = Drawing(470, 160)
    boxes = [
        (10, 90, 100, "Portfolio +"),
        (10, 68, 100, "GBM Model"),
        (135, 90, 100, "Chunked RNG"),
        (135, 68, 100, "SeedSequence"),
        (260, 110, 100, "Sequential"),
        (260, 80, 100, "Multiprocessing"),
        (260, 50, 100, "Dask LocalCluster"),
        (385, 90, 75, "Risk"),
        (385, 68, 75, "Exports/UI"),
    ]
    for x, y, width, label in boxes:
        drawing.add(Rect(
            x, y, width, 24,
            rx=3, ry=3,
            fillColor=colors.HexColor("#f5f6f8"),
            strokeColor=_RED,
        ))
        drawing.add(String(x + 5, y + 8, label, fontSize=7, fillColor=_DARK))
    for start_x, start_y, end_x, end_y in (
        (110, 102, 135, 102),
        (235, 102, 260, 122),
        (235, 102, 260, 92),
        (235, 80, 260, 62),
        (360, 122, 385, 102),
        (360, 92, 385, 102),
        (360, 62, 385, 80),
    ):
        drawing.add(Line(
            start_x, start_y, end_x, end_y,
            strokeColor=_MUTED,
            strokeWidth=1,
        ))
    drawing.add(String(
        10, 25,
        "Shared financial model and chunk seeds; complete outcomes are aggregated globally.",
        fontSize=8,
        fillColor=_MUTED,
    ))
    return drawing


def _bar_chart(title, labels, values, height=175):
    drawing = Drawing(470, height)
    drawing.add(String(38, height - 15, title, fontSize=10, fillColor=_DARK))
    chart = VerticalBarChart()
    chart.x = 45
    chart.y = 30
    chart.height = height - 65
    chart.width = 410
    chart.data = [list(values)]
    chart.categoryAxis.categoryNames = [str(label) for label in labels]
    chart.categoryAxis.labels.angle = 35
    chart.categoryAxis.labels.fontSize = 7
    chart.valueAxis.labels.fontSize = 7
    chart.bars[0].fillColor = _RED
    chart.bars[0].strokeColor = _RED
    drawing.add(chart)
    return drawing


def _paired_bar_chart(title, labels, series, series_names, height=175):
    drawing = Drawing(470, height)
    drawing.add(String(38, height - 15, title, fontSize=10, fillColor=_DARK))
    chart = VerticalBarChart()
    chart.x = 45
    chart.y = 35
    chart.height = height - 70
    chart.width = 360
    chart.data = [list(values) for values in series]
    chart.categoryAxis.categoryNames = [str(label) for label in labels]
    chart.categoryAxis.labels.fontSize = 7
    chart.valueAxis.labels.fontSize = 7
    chart.groupSpacing = 8
    chart.barSpacing = 2
    for index, color in enumerate((_RED, colors.HexColor("#344c75"))):
        chart.bars[index].fillColor = color
        chart.bars[index].strokeColor = color
    drawing.add(chart)
    for index, name in enumerate(series_names):
        y = height - 34 - index * 12
        drawing.add(Rect(415, y, 8, 8, fillColor=chart.bars[index].fillColor))
        drawing.add(String(427, y + 1, name, fontSize=7, fillColor=_DARK))
    return drawing


def _line_chart(title, labels, series, series_names, height=175):
    drawing = Drawing(470, height)
    drawing.add(String(38, height - 15, title, fontSize=10, fillColor=_DARK))
    chart = HorizontalLineChart()
    chart.x = 45
    chart.y = 30
    chart.height = height - 65
    chart.width = 410
    chart.data = [list(values) for values in series]
    chart.categoryAxis.categoryNames = [str(label) for label in labels]
    chart.categoryAxis.labels.fontSize = 7
    chart.valueAxis.labels.fontSize = 7
    for index, color in enumerate((_RED, colors.HexColor("#344c75"), colors.HexColor("#32806a"))):
        chart.lines[index].strokeColor = color
        chart.lines[index].strokeWidth = 2
    drawing.add(chart)
    return drawing


def _notice_chart(title, message):
    drawing = Drawing(470, 100)
    drawing.add(String(20, 75, title, fontSize=10, fillColor=_DARK))
    drawing.add(String(20, 48, message, fontSize=8, fillColor=_MUTED))
    return drawing


def _timeline_drawing(record):
    chunks = record.get("chunks", [])
    stream = chunks[0].get("dask_task_stream", []) if chunks else []
    rows = dask_timeline_rows(stream) if stream else []
    if not rows:
        for chunk in chunks:
            if chunk.get("started_wall") is None or chunk.get("completed_wall") is None:
                continue
            start = float(chunk["started_wall"])
            stop = float(chunk["completed_wall"])
            rows.append({
                "worker": str(chunk.get("worker_id", "unknown")),
                "task": f"Chunk {chunk.get('chunk_id', '?')}",
                "start": start,
                "stop": stop,
                "duration": max(0.0, stop - start),
                "status": str(chunk.get("status", "completed")),
            })
    if not rows:
        return _notice_chart(
            "4. Worker Timeline",
            "No timestamped worker events were retained for this experiment.",
        )

    rows = rows[:20]
    start_min = min(row["start"] for row in rows)
    end_max = max(row["stop"] for row in rows)
    span = max(end_max - start_min, 1e-9)
    drawing = Drawing(470, 145)
    drawing.add(String(10, 130, "4. Worker Timeline (actual recorded task intervals)", fontSize=10, fillColor=_DARK))
    for index, row in enumerate(rows):
        y = 112 - index * 5.2
        label = f"{row['worker']} / {row['task']}"
        drawing.add(String(8, y + 1, label[:35], fontSize=5.5, fillColor=_DARK))
        x = 170 + 290 * (row["start"] - start_min) / span
        width = max(1.0, 290 * row["duration"] / span)
        color = _RED if row["status"] in ("failed", "error") else colors.HexColor("#344c75")
        drawing.add(Rect(x, y, width, 4, fillColor=color, strokeColor=color))
    drawing.add(Line(170, 8, 460, 8, strokeColor=_MUTED, strokeWidth=0.5))
    drawing.add(String(170, 1, "relative task start time ->", fontSize=6, fillColor=_MUTED))
    return drawing


def _same_value(item, record, key):
    return item.get(key) == record.get(key)


def _matched_history(record, history):
    records = list(history or [])
    if record:
        records.append(record)
    group_id = record.get("comparison_group_id") or record.get("benchmark_group_id")
    if group_id:
        key = (
            "comparison_group_id"
            if record.get("comparison_group_id")
            else "benchmark_group_id"
        )
        return [item for item in records if item.get(key) == group_id]
    return [
        item for item in records
        if all(
            _same_value(item, record, key)
            for key in ("simulations", "market_scenario")
        )
    ]


def _performance_charts(record, history):
    matched = _matched_history(record, history)
    dynamic_one_worker = [
        item for item in matched
        if item.get("scheduling") == "Dynamic"
        and int(item.get("workers", 0) or 0) == 1
        and item.get("chunk_size") == record.get("chunk_size")
    ]
    mode_times = {}
    for item in dynamic_one_worker:
        value = item.get("elapsed", item.get("execution_seconds"))
        if value is not None:
            mode_times.setdefault(str(item.get("mode", "Unknown")), []).append(float(value))
    if mode_times:
        modes = sorted(mode_times)
        execution = _bar_chart(
            "1. Execution Time (matched workload; dynamic, one worker)",
            modes,
            [float(np.mean(mode_times[mode])) for mode in modes],
        )
    else:
        execution = _notice_chart(
            "1. Execution Time Comparison",
            "Matched execution-mode measurements are unavailable; no comparison is claimed.",
        )

    sequential = [
        item for item in dynamic_one_worker
        if item.get("mode") == "Sequential"
    ]
    parallel = [
        item for item in matched
        if item.get("mode") in ("Multi-core", "Distributed")
        and item.get("scheduling") == "Dynamic"
        and item.get("chunk_size") == record.get("chunk_size")
    ]
    if sequential and parallel:
        baseline = float(np.mean([
            float(item.get("elapsed", item.get("execution_seconds")))
            for item in sequential
        ]))
        worker_values = sorted({
            int(item.get("workers", 0))
            for item in parallel
            if int(item.get("workers", 0) or 0) > 0
        })
        speedups = []
        efficiencies = []
        for worker_count in worker_values:
            times = [
                float(item.get("elapsed", item.get("execution_seconds")))
                for item in parallel
                if int(item.get("workers", 0) or 0) == worker_count
            ]
            speedup = baseline / float(np.mean(times))
            speedups.append(speedup)
            efficiencies.append(speedup / worker_count)
        scaling = _paired_bar_chart(
            "2. Speedup and Efficiency (matched workload)",
            worker_values,
            [speedups, efficiencies],
            ["Speedup", "Efficiency"],
        )
    else:
        scaling = _notice_chart(
            "2. Speedup and Parallel Efficiency",
            "A matched sequential reference and parallel measurement are required.",
        )

    chunk_records = [
        item for item in matched
        if item.get("mode") == record.get("mode")
        and item.get("scheduling") == record.get("scheduling")
        and int(item.get("workers", 0) or 0) == int(record.get("workers", 0) or 0)
    ]
    chunk_times = {}
    for item in chunk_records:
        chunk_size = item.get("chunk_size")
        value = item.get("elapsed", item.get("execution_seconds"))
        if chunk_size is not None and value is not None:
            chunk_times.setdefault(int(chunk_size), []).append(float(value))
    if len(chunk_times) > 1:
        sizes = sorted(chunk_times)
        chunk_chart = _line_chart(
            "3. Chunk Size Impact (same execution settings)",
            sizes,
            [[float(np.mean(chunk_times[size])) for size in sizes]],
            [str(record.get("mode", "Selected mode"))],
        )
    else:
        chunk_chart = _notice_chart(
            "3. Chunk Size Impact",
            "Run this same workload with multiple chunk sizes to measure the effect.",
        )
    return execution, scaling, chunk_chart


def _runtime_checks(record):
    chunks = record.get("chunks", [])
    expected_simulations = int(record.get("simulations", 0))
    chunk_size = max(1, int(record.get("chunk_size", 1)))
    chunk_ids = [int(chunk["chunk_id"]) for chunk in chunks if "chunk_id" in chunk]
    completed_simulations = sum(int(chunk.get("count", 0)) for chunk in chunks)
    returns = np.asarray(record.get("returns", []), dtype=np.float64)
    values = np.asarray(record.get("values", []), dtype=np.float64)
    checks = [
        ("Expected chunk count", str((expected_simulations + chunk_size - 1) // chunk_size), str(len(set(chunk_ids))), len(set(chunk_ids)) == (expected_simulations + chunk_size - 1) // chunk_size),
        ("Completed simulations", str(expected_simulations), str(completed_simulations), completed_simulations == expected_simulations),
        ("Duplicate chunk IDs", "0", str(len(chunk_ids) - len(set(chunk_ids))), len(chunk_ids) == len(set(chunk_ids))),
        ("Finite retained outcomes", "All finite", "All finite" if returns.size and values.size and np.all(np.isfinite(returns)) and np.all(np.isfinite(values)) else "Not retained or invalid", returns.size > 0 and values.size == returns.size and np.all(np.isfinite(returns)) and np.all(np.isfinite(values))),
    ]
    rows = [["Runtime integrity check", "Expected", "Observed", "Result"]]
    rows.extend([
        [name, expected, actual, "PASS" if passed else "FAIL"]
        for name, expected, actual, passed in checks
    ])
    return rows


def generate_pdf_report(record, history=None):
    buffer = BytesIO()
    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        title="RED ENGINE Portfolio Risk Performance Report",
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
    )
    styles = getSampleStyleSheet()
    story = [
        Spacer(1, 30 * mm),
        Paragraph("RED ENGINE - Portfolio Risk Intelligence", styles["Title"]),
        Spacer(1, 8 * mm),
        Paragraph("Distributed Monte Carlo Performance Report", styles["Heading2"]),
        Spacer(1, 35 * mm),
        Paragraph("Per-experiment technical summary", styles["Heading3"]),
        Paragraph(
            "Generated from the selected run and retained experiment history. "
            "No unmeasured performance values are fabricated.",
            styles["BodyText"],
        ),
        Spacer(1, 12 * mm),
        Paragraph(
            f"Experiment: {record.get('timestamp', 'N/A')} | "
            f"Mode: {record.get('mode', 'N/A')} | "
            f"Scenario: {record.get('market_scenario', 'N/A')}",
            styles["BodyText"],
        ),
        PageBreak(),
        Paragraph("1. System Design", styles["Heading1"]),
        Paragraph(
            "A common GBM kernel receives correlated standard normals generated "
            "from a positive-definite correlation matrix. Chunk-specific random "
            "streams are independent of worker assignment. Sequential, "
            "multiprocessing, and Dask engines use the same chunk definitions.",
            styles["BodyText"],
        ),
        Spacer(1, 6),
        _architecture_diagram(),
        Paragraph("2. Experiment Configuration", styles["Heading1"]),
    ]

    parameters = [
        ("Timestamp", record.get("timestamp", "N/A")),
        ("Execution mode", record.get("mode", "N/A")),
        ("Scheduling", record.get("scheduling", "N/A")),
        ("Workers", record.get("workers", "N/A")),
        ("Simulations", record.get("simulations", "N/A")),
        ("Chunk size", record.get("chunk_size", "N/A")),
        ("Master seed", record.get("master_seed", "N/A")),
        ("Market scenario", record.get("market_scenario", "N/A")),
        ("Investment horizon (years)", record.get("horizon_years", "N/A")),
        ("Execution time (mean seconds)", record.get("elapsed", "N/A")),
        ("Repetitions", record.get("repetitions", "N/A")),
        ("Peak sampled process-tree RSS (MB)", record.get("peak_rss_mb", "N/A")),
    ]
    story.append(_styled_table(
        [["Parameter", "Value"]] + [[key, str(value)] for key, value in parameters],
        widths=[210, 260],
    ))

    portfolio = record.get("portfolio", [])
    if portfolio:
        story.append(Spacer(1, 8))
        story.append(Paragraph("Scenario-adjusted portfolio parameters", styles["Heading3"]))
        story.append(_styled_table(
            [["Asset", "Weight", "Annual GBM drift", "Annual volatility"]]
            + [[
                str(asset["name"]),
                f"{float(asset['weight']):.4f}",
                f"{float(asset['annual_return']):.4f}",
                f"{float(asset['annual_volatility']):.4f}",
            ] for asset in portfolio],
            widths=[150, 85, 115, 120],
            header_color=_RED,
        ))

    story.extend([
        PageBreak(),
        Paragraph("3. Financial Risk Results", styles["Heading1"]),
    ])
    risk_fields = (
        ("Average portfolio return", "average_return"),
        ("Probability of loss", "probability_of_loss"),
        ("VaR 95% (positive loss convention)", "var_95_amount"),
        ("VaR 99% (positive loss convention)", "var_99_amount"),
        ("Expected Shortfall 95%", "expected_shortfall_95_amount"),
        ("Expected Shortfall 99%", "expected_shortfall_99_amount"),
        ("Worst 1% average return", "worst_1pct_average_return"),
        ("Worst 1% average portfolio value", "worst_1pct_average_value"),
        ("Worst observed portfolio value", "worst_observed_portfolio_value"),
        ("Worst observed portfolio return", "worst_observed_portfolio_return"),
    )
    story.append(_styled_table(
        [["Metric", "Value"]] + [
            [label, str(record.get(key, "N/A"))]
            for label, key in risk_fields
        ],
        widths=[260, 210],
        header_color=_RED,
    ))
    story.append(Spacer(1, 8))
    story.append(Paragraph(
        "VaR is reported as a non-negative monetary loss threshold. Expected "
        "Shortfall is the empirical average loss over the lower-tail probability "
        "mass; fractional boundary observations are weighted exactly.",
        styles["BodyText"],
    ))

    charts = _performance_charts(record, history)
    story.extend([
        PageBreak(),
        Paragraph("4. Computational Performance", styles["Heading1"]),
        Paragraph(
            "Comparisons use only matching workload records when available. "
            "Execution overhead is not inferred by subtracting summed task times "
            "from wall time; the reported payload is the exact in-memory size of "
            "the two NumPy outcome arrays, not wire traffic.",
            styles["BodyText"],
        ),
        charts[0],
        charts[1],
        charts[2],
        _timeline_drawing(record),
    ])

    history = list(history or [])
    if history:
        rows = [["Mode", "Schedule", "Workers", "Chunk", "Simulations", "Seconds"]]
        for item in history[-15:]:
            rows.append([
                str(item.get("mode", "N/A")),
                str(item.get("scheduling", "N/A")),
                str(item.get("workers", "N/A")),
                str(item.get("chunk_size", "N/A")),
                str(item.get("simulations", "N/A")),
                f"{float(item.get('elapsed', item.get('execution_seconds', 0))):.6f}",
            ])
        story.extend([
            PageBreak(),
            Paragraph("5. Retained Performance Measurements", styles["Heading1"]),
            _styled_table(rows, widths=[85, 80, 55, 60, 90, 85]),
        ])

    story.extend([
        PageBreak(),
        Paragraph("6. Fault Tolerance and Runtime Validation", styles["Heading1"]),
        _styled_table(_runtime_checks(record), widths=[150, 100, 145, 60]),
    ])
    fault_events = (
        record.get("chunks", [{}])[0].get("fault_events", [])
        if record.get("chunks") else []
    )
    if fault_events:
        fault_rows = [["Event", "Task / Worker", "Timestamp"]]
        fault_rows.extend([
            [
                str(event.get("event", "N/A")),
                str(event.get("task", event.get("worker", "N/A"))),
                str(event.get("timestamp", "N/A")),
            ]
            for event in fault_events
        ])
        story.append(Spacer(1, 8))
        story.append(_styled_table(fault_rows, widths=[160, 170, 125], header_color=_RED))
    else:
        story.append(Paragraph(
            "No worker failure was injected in this run. Dask recovery is only "
            "reported when a worker loss and subsequent task completion were observed.",
            styles["BodyText"],
        ))

    story.extend([
        Paragraph("7. Testing and Limitations", styles["Heading1"]),
        Paragraph(
            "The runtime integrity table checks chunk coverage, unique chunk IDs, "
            "simulation totals, and retained finite outcomes for this run. The "
            "automated pytest suite is separate and must be run independently. "
            "RSS is sampled periodically; array payload does not measure "
            "serialization or communication time. Monte Carlo convergence is not "
            "a guarantee of real-world forecast accuracy.",
            styles["BodyText"],
        ),
        Paragraph("8. Conclusion", styles["Heading1"]),
        Paragraph(
            "Interpret execution comparisons only for matched measured workloads. "
            "Local Dask and multiprocessing may be slower than sequential work "
            "when scheduling and process overhead dominate. Stress scenarios are "
            "hypothetical and do not represent actual market events.",
            styles["BodyText"],
        ),
    ])

    document.build(story, canvasmaker=_PageLimitedCanvas)
    return buffer.getvalue()

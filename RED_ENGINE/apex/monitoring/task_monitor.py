def summarize_tasks(chunks):
    unique = {}
    for chunk in chunks:
        if "chunk_id" in chunk:
            unique[int(chunk["chunk_id"])] = chunk
    records = list(unique.values()) if unique else list(chunks)
    completed = sum(
        1 for chunk in records
        if chunk.get("count", 0) > 0
        and chunk.get("status", "completed") in ("completed", "recovered")
    )
    failed = sum(
        1 for chunk in records
        if chunk.get("failed", False) or chunk.get("status") == "failed"
    )
    retries = sum(max(0, int(chunk.get("attempts", 1)) - 1) for chunk in records)
    return {
        "completed_tasks": completed,
        "failed_tasks": failed,
        "retried_tasks": retries,
        "completed_simulations": sum(
            int(chunk.get("count", 0)) for chunk in records
        ),
    }


def dask_timeline_rows(events):
    rows = []
    for event in events:
        intervals = event.get("startstops")
        if intervals is None:
            intervals = [{
                "action": event.get("action", "compute"),
                "start": event.get("start"),
                "stop": event.get("stop"),
            }]
        valid = [
            interval for interval in intervals
            if interval.get("start") is not None
            and interval.get("stop") is not None
        ]
        if not valid:
            continue
        start = min(float(interval["start"]) for interval in valid)
        stop = max(float(interval["stop"]) for interval in valid)
        rows.append({
            "worker": str(event.get("worker", "unknown")),
            "task": str(event.get("key", event.get("task", "unknown"))),
            "start": start,
            "stop": stop,
            "duration": max(0.0, stop - start),
            "action": ", ".join(
                sorted({str(interval.get("action", "compute")) for interval in valid})
            ),
            "status": str(event.get("status", event.get("type", "task"))),
        })
    return rows

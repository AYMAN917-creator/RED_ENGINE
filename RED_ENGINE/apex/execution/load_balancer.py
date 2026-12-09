from collections import defaultdict


def summarize_load(worker_chunks):
    summaries = defaultdict(lambda: {
        "completed_tasks": 0,
        "execution_seconds": 0.0,
    })
    for chunk in worker_chunks:
        worker_id = str(chunk.get("worker_id", "unknown"))
        summaries[worker_id]["completed_tasks"] += 1
        summaries[worker_id]["execution_seconds"] += float(
            chunk.get("task_seconds", 0.0)
        )

    values = [item["execution_seconds"] for item in summaries.values()]
    if not values:
        return {
            "workers": {},
            "load_imbalance": 0.0,
            "average_worker_seconds": 0.0,
        }
    average = sum(values) / len(values)
    maximum = max(values)
    return {
        "workers": dict(summaries),
        "load_imbalance": 0.0 if average == 0 else (maximum - average) / average,
        "average_worker_seconds": average,
    }

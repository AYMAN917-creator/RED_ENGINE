from collections import defaultdict


def summarize_workers(chunks):
    workers = defaultdict(lambda: {
        "status": "completed",
        "active_task": None,
        "completed_tasks": 0,
        "execution_seconds": 0.0,
    })
    for chunk in chunks:
        worker_id = str(chunk.get("worker_id", "unknown"))
        workers[worker_id]["completed_tasks"] += 1
        workers[worker_id]["execution_seconds"] += float(
            chunk.get("task_seconds", 0.0)
        )
    return dict(workers)

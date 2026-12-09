import os
import time

import psutil


def process_tree_rss_mb(root_pid=None):
    root = psutil.Process(root_pid or os.getpid())
    processes = [root]
    try:
        processes.extend(root.children(recursive=True))
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        pass

    total = 0
    for process in processes:
        try:
            total += process.memory_info().rss
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return total / 1024**2


def peak_memory_sample():
    return {
        "timestamp_wall": time.time(),
        "process_tree_rss_mb": process_tree_rss_mb(),
        "system_ram_percent": psutil.virtual_memory().percent,
        "system_ram_used_mb": psutil.virtual_memory().used / 1024**2,
        "cpu_percent": psutil.cpu_percent(interval=0.1),
    }


def result_payload_size(returns, terminal_values):
    """Return exact in-memory bytes of the two transferred outcome arrays."""
    communication_bytes = int(returns.nbytes + terminal_values.nbytes)
    return {
        "result_payload_bytes": communication_bytes,
        "result_payload_mb": communication_bytes / 1024**2,
        "method": (
            "Exact NumPy array payload size; excludes serialization framing, "
            "task inputs, scheduler metadata, and measured transfer time."
        ),
    }

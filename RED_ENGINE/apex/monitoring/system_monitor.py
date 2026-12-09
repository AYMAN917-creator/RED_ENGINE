import psutil


def snapshot_process(process=None):
    process = process or psutil.Process()
    with process.oneshot():
        return {
            "cpu_percent": process.cpu_percent(interval=0.1),
            "rss_bytes": process.memory_info().rss,
            "rss_mb": process.memory_info().rss / 1024**2,
        }


def snapshot_system():
    memory = psutil.virtual_memory()
    return {
        "cpu_percent": psutil.cpu_percent(interval=0.1),
        "ram_percent": memory.percent,
        "ram_used_mb": memory.used / 1024**2,
        "ram_available_mb": memory.available / 1024**2,
    }

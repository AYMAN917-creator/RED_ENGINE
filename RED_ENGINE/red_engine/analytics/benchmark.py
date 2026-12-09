from statistics import mean, stdev


def speedup(sequential_seconds, parallel_seconds):
    if parallel_seconds <= 0:
        return 0.0
    return sequential_seconds / parallel_seconds


def efficiency(sequential_seconds, parallel_seconds, workers):
    if workers <= 0:
        return 0.0
    return speedup(sequential_seconds, parallel_seconds) / workers


def summarize_runs(records):
    if not records:
        return {}
    times = [float(r['elapsed']) for r in records]
    return {'runs': len(times), 'mean_seconds': mean(times),
            'std_seconds': stdev(times) if len(times) > 1 else 0.0,
            'min_seconds': min(times), 'max_seconds': max(times)}


def performance_row(mode, workers, chunk_size, elapsed, sequential_seconds):
    s = speedup(sequential_seconds, elapsed) if sequential_seconds else 1.0
    return {'mode': mode, 'workers': workers, 'chunk_size': chunk_size,
            'execution_seconds': elapsed, 'speedup': s,
            'efficiency': s / max(1, workers)}

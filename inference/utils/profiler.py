from __future__ import annotations

import time
from contextlib import contextmanager
from typing import Dict, Any, Iterator

try:
    import psutil
except ImportError:
    psutil = None


@contextmanager
def profile(label: str) -> Iterator[Dict[str, Any]]:
    
    result: Dict[str, Any] = {"label": label}
    process = psutil.Process() if psutil is not None else None

    if process:
        mem_before = process.memory_info().rss
        result["mem_before_bytes"] = mem_before

    t0 = time.perf_counter()
    try:
        yield result
    finally:
        t1 = time.perf_counter()
        result["latency_ms"] = (t1 - t0) * 1000.0
        if process:
            mem_after = process.memory_info().rss
            result["mem_after_bytes"] = mem_after
            result["mem_delta_bytes"] = mem_after - result["mem_before_bytes"]

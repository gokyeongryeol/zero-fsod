"""Threaded fan-out for API calls.

Detection is I/O-bound (an HTTP round-trip per image), so a thread pool with one
client per worker thread gives concurrency without process overhead. The server
is responsible for batching across the concurrent requests it receives.
"""
from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Iterable, List

from tqdm import tqdm

from zero_fsod.client import ZeroAPIClient


class ThreadLocalClients:
    """Hand each worker thread its own :class:`ZeroAPIClient` (own session)."""

    def __init__(self, base_url: str, api_path: str, healthcheck_path: str, timeout: float):
        self._kwargs = dict(
            base_url=base_url,
            api_path=api_path,
            healthcheck_path=healthcheck_path,
            timeout=timeout,
        )
        self._local = threading.local()

    def get(self) -> ZeroAPIClient:
        client = getattr(self._local, "client", None)
        if client is None:
            client = ZeroAPIClient(**self._kwargs)
            self._local.client = client
        return client


def thread_map(
    fn: Callable,
    items: Iterable,
    num_workers: int,
    desc: str = "",
) -> List:
    """Run ``fn`` over ``items`` with up to ``num_workers`` threads, preserving order."""
    items = list(items)
    if not items:
        return []
    if num_workers <= 1:
        return [fn(item) for item in tqdm(items, desc=desc)]

    results = [None] * len(items)
    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        futures = {executor.submit(fn, item): index for index, item in enumerate(items)}
        for future in tqdm(_as_completed(futures), total=len(items), desc=desc):
            results[futures[future]] = future.result()
    return results


def _as_completed(futures):
    from concurrent.futures import as_completed

    return as_completed(futures)

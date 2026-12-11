"""HTTP load driver for the reviewer app.

Hits a rotation of read-only endpoints, records per-request latency,
and prints p50/p95/p99 per endpoint and overall.

Usage:
    python app_load.py --base-url https://<your-reviewer-app-host> \
        --profile <your-databricks-profile> \
        --concurrency 10 --duration 300 --label baseline
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import subprocess
import time
from collections import defaultdict
from dataclasses import dataclass, field

import httpx

ENDPOINTS: list[str] = [
    "/api/documents/?limit=20",
    "/api/documents/status-counts",
    "/api/analytics/summary",
    "/api/analytics/processing-metrics",
    "/api/analytics/trend?days=14",
    "/api/analytics/recent-reviews?limit=20",
    "/api/analytics/reviewers",
]


@dataclass
class Stats:
    latencies_ms: list[float] = field(default_factory=list)
    errors: int = 0
    statuses: dict[int, int] = field(default_factory=lambda: defaultdict(int))


def get_token(profile: str) -> str:
    out = subprocess.check_output(
        ["databricks", "auth", "token", "-p", profile], text=True
    )
    return json.loads(out)["access_token"]


async def worker(
    worker_id: int,
    client: httpx.AsyncClient,
    endpoints: list[str],
    deadline: float,
    stats: dict[str, Stats],
    overall: Stats,
) -> None:
    i = worker_id
    while time.monotonic() < deadline:
        path = endpoints[i % len(endpoints)]
        i += 1
        t0 = time.monotonic()
        try:
            resp = await client.get(path)
            elapsed_ms = (time.monotonic() - t0) * 1000.0
            stats[path].statuses[resp.status_code] += 1
            overall.statuses[resp.status_code] += 1
            if resp.status_code == 200:
                stats[path].latencies_ms.append(elapsed_ms)
                overall.latencies_ms.append(elapsed_ms)
            else:
                stats[path].errors += 1
                overall.errors += 1
        except Exception:
            stats[path].errors += 1
            overall.errors += 1


def percentile(values: list[float], p: float) -> float:
    if not values:
        return float("nan")
    s = sorted(values)
    k = int(round((p / 100.0) * (len(s) - 1)))
    return s[k]


def fmt_stats(name: str, s: Stats, elapsed_s: float) -> str:
    n = len(s.latencies_ms)
    if not n:
        return f"{name:50s}  n=0  errors={s.errors}  statuses={dict(s.statuses)}"
    return (
        f"{name:50s}  n={n:5d}  "
        f"rps={n/elapsed_s:6.2f}  "
        f"p50={percentile(s.latencies_ms, 50):7.1f}  "
        f"p95={percentile(s.latencies_ms, 95):7.1f}  "
        f"p99={percentile(s.latencies_ms, 99):7.1f}  "
        f"max={max(s.latencies_ms):7.1f}  "
        f"mean={statistics.mean(s.latencies_ms):7.1f}  "
        f"errors={s.errors}  "
        f"statuses={dict(s.statuses)}"
    )


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--profile", required=True, help="Databricks CLI profile")
    ap.add_argument("--concurrency", type=int, default=10)
    ap.add_argument("--duration", type=int, default=120, help="seconds")
    ap.add_argument("--label", default="run", help="label for log output")
    ap.add_argument("--out", default=None, help="optional JSON results file")
    args = ap.parse_args()

    token = get_token(args.profile)
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/json",
    }

    stats: dict[str, Stats] = defaultdict(Stats)
    overall = Stats()

    deadline = time.monotonic() + args.duration
    started = time.monotonic()

    print(
        f"[{args.label}] starting: concurrency={args.concurrency} "
        f"duration={args.duration}s endpoints={len(ENDPOINTS)}"
    )

    limits = httpx.Limits(
        max_connections=args.concurrency * 2,
        max_keepalive_connections=args.concurrency * 2,
    )
    timeout = httpx.Timeout(30.0, connect=10.0)

    async with httpx.AsyncClient(
        base_url=args.base_url,
        headers=headers,
        http2=False,
        limits=limits,
        timeout=timeout,
    ) as client:
        tasks = [
            asyncio.create_task(worker(i, client, ENDPOINTS, deadline, stats, overall))
            for i in range(args.concurrency)
        ]
        await asyncio.gather(*tasks)

    elapsed = time.monotonic() - started
    print(f"\n[{args.label}] done in {elapsed:.1f}s\n")
    print(fmt_stats("OVERALL", overall, elapsed))
    print()
    for path in ENDPOINTS:
        print(fmt_stats(path, stats[path], elapsed))

    if args.out:
        result = {
            "label": args.label,
            "base_url": args.base_url,
            "concurrency": args.concurrency,
            "duration_s": args.duration,
            "elapsed_s": elapsed,
            "overall": {
                "n": len(overall.latencies_ms),
                "errors": overall.errors,
                "statuses": dict(overall.statuses),
                "p50_ms": percentile(overall.latencies_ms, 50),
                "p95_ms": percentile(overall.latencies_ms, 95),
                "p99_ms": percentile(overall.latencies_ms, 99),
                "max_ms": max(overall.latencies_ms) if overall.latencies_ms else None,
            },
            "per_endpoint": {
                path: {
                    "n": len(s.latencies_ms),
                    "errors": s.errors,
                    "statuses": dict(s.statuses),
                    "p50_ms": percentile(s.latencies_ms, 50),
                    "p95_ms": percentile(s.latencies_ms, 95),
                    "p99_ms": percentile(s.latencies_ms, 99),
                }
                for path, s in stats.items()
            },
        }
        with open(args.out, "w") as f:
            json.dump(result, f, indent=2)
        print(f"\n[{args.label}] results -> {args.out}")


if __name__ == "__main__":
    asyncio.run(main())

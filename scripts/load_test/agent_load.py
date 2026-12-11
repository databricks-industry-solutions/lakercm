"""Agent SSE load driver.

Drives N concurrent conversations against /responses, each with `--turns`
sequential turns. Each turn writes a checkpoint row and (depending on the
agent's tools) may write to public.store. Records per-turn latency.

Usage:
    python agent_load.py --base-url https://<your-agent-app-host> \
        --profile <your-databricks-profile> \
        --concurrency 5 --turns 4 --rounds 5 --label agent-only
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import subprocess
import time
import uuid
from dataclasses import dataclass, field

import httpx

PROMPTS: list[str] = [
    "How many documents are there?",
    "Show me the most recent reviews and their accuracy.",
    "Which document types have the lowest extraction accuracy?",
    "Summarize processing throughput over the last 7 days.",
    "List documents that were auto-verified today.",
    "What's the average confidence score by document type?",
]


def get_token(profile: str) -> str:
    out = subprocess.check_output(
        ["databricks", "auth", "token", "-p", profile], text=True
    )
    return json.loads(out)["access_token"]


@dataclass
class Stats:
    turn_latencies_ms: list[float] = field(default_factory=list)
    turn_errors: int = 0
    conversations_completed: int = 0


async def run_conversation(
    conv_idx: int,
    client: httpx.AsyncClient,
    turns: int,
    rounds: int,
    stats: Stats,
) -> None:
    for r in range(rounds):
        conv_id = f"loadtest-{uuid.uuid4().hex[:12]}"
        for t in range(turns):
            prompt = PROMPTS[(conv_idx + r + t) % len(PROMPTS)]
            body = {
                "messages": [{"role": "user", "content": prompt}],
                "conversation_id": conv_id,
            }
            t0 = time.monotonic()
            try:
                async with client.stream(
                    "POST",
                    "/responses",
                    json=body,
                    headers={"Accept": "text/event-stream"},
                ) as resp:
                    if resp.status_code != 200:
                        stats.turn_errors += 1
                        await resp.aread()
                        continue
                    saw_done = False
                    async for line in resp.aiter_lines():
                        if not line:
                            continue
                        if line.startswith("data: "):
                            payload = line[len("data: ") :]
                            if payload == "[DONE]":
                                saw_done = True
                                break
                            try:
                                evt = json.loads(payload)
                                if evt.get("type") == "done":
                                    saw_done = True
                            except Exception:
                                pass
                    elapsed_ms = (time.monotonic() - t0) * 1000.0
                    if saw_done:
                        stats.turn_latencies_ms.append(elapsed_ms)
                    else:
                        stats.turn_errors += 1
            except Exception:
                stats.turn_errors += 1
        stats.conversations_completed += 1


def percentile(values: list[float], p: float) -> float:
    if not values:
        return float("nan")
    s = sorted(values)
    k = int(round((p / 100.0) * (len(s) - 1)))
    return s[k]


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--profile", required=True)
    ap.add_argument("--concurrency", type=int, default=5)
    ap.add_argument("--turns", type=int, default=3, help="turns per conversation")
    ap.add_argument("--rounds", type=int, default=4, help="conversations per worker")
    ap.add_argument("--label", default="agent-load")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    token = get_token(args.profile)
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    }

    stats = Stats()
    started = time.monotonic()

    print(
        f"[{args.label}] starting: workers={args.concurrency} "
        f"turns={args.turns} rounds={args.rounds}"
    )

    limits = httpx.Limits(
        max_connections=args.concurrency * 2,
        max_keepalive_connections=args.concurrency * 2,
    )
    # Long timeout — agent SSE can take 30-60s per turn.
    timeout = httpx.Timeout(180.0, connect=10.0)

    async with httpx.AsyncClient(
        base_url=args.base_url,
        headers=headers,
        limits=limits,
        timeout=timeout,
    ) as client:
        tasks = [
            asyncio.create_task(
                run_conversation(i, client, args.turns, args.rounds, stats)
            )
            for i in range(args.concurrency)
        ]
        await asyncio.gather(*tasks)

    elapsed = time.monotonic() - started
    n = len(stats.turn_latencies_ms)
    print(f"\n[{args.label}] done in {elapsed:.1f}s")
    print(f"  conversations_completed: {stats.conversations_completed}")
    print(f"  turns_completed:         {n}")
    print(f"  turns_errored:           {stats.turn_errors}")
    if n:
        print(
            f"  turn latency  p50={percentile(stats.turn_latencies_ms, 50):.0f}ms  "
            f"p95={percentile(stats.turn_latencies_ms, 95):.0f}ms  "
            f"p99={percentile(stats.turn_latencies_ms, 99):.0f}ms  "
            f"max={max(stats.turn_latencies_ms):.0f}ms  "
            f"mean={statistics.mean(stats.turn_latencies_ms):.0f}ms"
        )

    if args.out:
        result = {
            "label": args.label,
            "base_url": args.base_url,
            "concurrency": args.concurrency,
            "turns": args.turns,
            "rounds": args.rounds,
            "elapsed_s": elapsed,
            "conversations_completed": stats.conversations_completed,
            "turns_completed": n,
            "turns_errored": stats.turn_errors,
            "p50_ms": percentile(stats.turn_latencies_ms, 50) if n else None,
            "p95_ms": percentile(stats.turn_latencies_ms, 95) if n else None,
            "p99_ms": percentile(stats.turn_latencies_ms, 99) if n else None,
            "max_ms": max(stats.turn_latencies_ms) if n else None,
        }
        with open(args.out, "w") as f:
            json.dump(result, f, indent=2)
        print(f"\n[{args.label}] results -> {args.out}")


if __name__ == "__main__":
    asyncio.run(main())

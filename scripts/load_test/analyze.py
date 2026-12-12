"""Compare baseline vs combined load-test results."""

import json
import statistics
from pathlib import Path

RESULTS = Path(__file__).parent / "results"


def load(name: str) -> dict:
    with open(RESULTS / name) as f:
        return json.load(f)


def pct_change(new: float, base: float) -> str:
    if base == 0 or base is None:
        return "n/a"
    delta = (new - base) / base * 100
    sign = "+" if delta >= 0 else ""
    return f"{sign}{delta:.1f}%"


def watcher_stats(jsonl_path: Path) -> dict:
    rows = []
    for line in jsonl_path.read_text().splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if r.get("type") == "top_queries":
            continue
        rows.append(r)
    if not rows:
        return {}
    fields = [
        "total_connections",
        "active_connections",
        "idle_in_tx",
        "waiting_on_lock",
        "waiting_on_io",
    ]
    out = {"samples": len(rows)}
    for f in fields:
        vals = [r[f] for r in rows if f in r]
        if vals:
            out[f] = {
                "max": max(vals),
                "mean": round(statistics.mean(vals), 1),
                "p95": sorted(vals)[int(0.95 * (len(vals) - 1))],
            }
    # Track agent + reviewer connection counts over time
    by_app = {}
    for r in rows:
        for entry in r.get("by_app") or []:
            app = entry["application_name"] or "<empty>"
            by_app.setdefault(app, {"max_total": 0, "max_active": 0})
            by_app[app]["max_total"] = max(by_app[app]["max_total"], entry["n"])
            by_app[app]["max_active"] = max(
                by_app[app]["max_active"], entry.get("active", 0)
            )
    out["by_app_max"] = by_app
    return out


def main() -> None:
    base = load("app_baseline.json")
    comb = load("app_combined.json")
    agent_only = load("agent_only.json")
    agent_comb = load("agent_combined.json")

    print("=" * 90)
    print("APP LATENCY: baseline vs combined")
    print("=" * 90)
    bo, co = base["overall"], comb["overall"]
    print(f"{'metric':12s}  {'baseline':>12s}  {'combined':>12s}  {'delta':>10s}")
    for k in ("p50_ms", "p95_ms", "p99_ms", "max_ms"):
        print(
            f"{k:12s}  {bo[k]:>12.1f}  {co[k]:>12.1f}  {pct_change(co[k], bo[k]):>10s}"
        )
    print(f"{'n':12s}  {bo['n']:>12d}  {co['n']:>12d}")
    print(f"{'errors':12s}  {bo['errors']:>12d}  {co['errors']:>12d}")

    print()
    print("Per-endpoint p95 (ms):")
    print(f"  {'endpoint':50s}  {'base':>8s}  {'comb':>8s}  {'delta':>10s}")
    for path in base["per_endpoint"]:
        b95 = base["per_endpoint"][path]["p95_ms"]
        c95 = comb["per_endpoint"][path]["p95_ms"]
        print(f"  {path:50s}  {b95:>8.0f}  {c95:>8.0f}  {pct_change(c95, b95):>10s}")

    print()
    print("=" * 90)
    print("AGENT TURN LATENCY: agent-only vs combined")
    print("=" * 90)
    print(f"{'metric':12s}  {'agent-only':>12s}  {'combined':>12s}  {'delta':>10s}")
    for k in ("p50_ms", "p95_ms", "p99_ms", "max_ms"):
        print(
            f"{k:12s}  {agent_only[k]:>12.1f}  {agent_comb[k]:>12.1f}  {pct_change(agent_comb[k], agent_only[k]):>10s}"
        )
    print(
        f"{'turns':12s}  {agent_only['turns_completed']:>12d}  {agent_comb['turns_completed']:>12d}"
    )
    print(
        f"{'errors':12s}  {agent_only['turns_errored']:>12d}  {agent_comb['turns_errored']:>12d}"
    )

    print()
    print("=" * 90)
    print("LAKEBASE ACTIVITY (pg_stat_activity samples)")
    print("=" * 90)
    for label, fname in [
        ("baseline", "pg_baseline.jsonl"),
        ("agent-only", "pg_agent_only.jsonl"),
        ("combined", "pg_combined.jsonl"),
    ]:
        path = RESULTS / fname
        if not path.exists():
            continue
        s = watcher_stats(path)
        print(f"\n[{label}] samples={s.get('samples', 0)}")
        for f in (
            "total_connections",
            "active_connections",
            "idle_in_tx",
            "waiting_on_lock",
            "waiting_on_io",
        ):
            if f in s:
                print(
                    f"  {f:24s}  max={s[f]['max']:>4d}  p95={s[f]['p95']:>4d}  mean={s[f]['mean']:>5.1f}"
                )
        if "by_app_max" in s:
            print("  per-app peak connections:")
            for app, d in sorted(
                s["by_app_max"].items(), key=lambda x: -x[1]["max_total"]
            ):
                print(
                    f"    {app:30s}  max_total={d['max_total']:>3d}  max_active={d['max_active']:>3d}"
                )


if __name__ == "__main__":
    main()

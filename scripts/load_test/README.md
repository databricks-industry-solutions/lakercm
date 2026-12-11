# Lakebase noisy-neighbor load test

Three drivers that together test whether the reviewer app (OLTP read traffic)
and the agent (LangGraph checkpointer + PostgresStore writes) contend on the
shared Lakebase instance.

## Files

- `app_load.py` — async HTTP load against reviewer app read endpoints.
- `agent_load.py` — concurrent SSE conversations against `/responses`,
  exercises the LangGraph PostgresSaver checkpointer (writes per turn).
- `pg_watch.py` — samples `pg_stat_activity` + `pg_stat_statements` from
  Lakebase; writes JSONL.

## Setup

```bash
pip install httpx psycopg[binary]
```

You need:

- A Databricks CLI profile with valid auth to the workspace
  (`databricks auth profiles` should show `Valid: YES`).
- Permission to read `pg_stat_activity` on the Lakebase instance. The
  workspace user identity is automatically mapped to a Postgres role.

## Running the three passes

Each pass is 5 minutes by default. Run the watcher in one terminal and the
load drivers in another. Save results into `./results/` (gitignored).

```bash
mkdir -p results

REVIEWER_URL=https://<your-reviewer-app-host>
AGENT_URL=https://<your-agent-app-host>
PROFILE=<your-databricks-profile>
PG_HOST=<your-lakebase-host>
PG_USER="$(whoami)@<your-domain>"   # or your Databricks email
```

### Pass 1 — baseline (app traffic only)

Terminal A:

```bash
python pg_watch.py --profile $PROFILE \
  --pg-host $PG_HOST --pg-user $PG_USER \
  --interval 5 --duration 360 \
  --out results/pg_baseline.jsonl
```

Terminal B:

```bash
python app_load.py --profile $PROFILE \
  --base-url $REVIEWER_URL \
  --concurrency 10 --duration 300 \
  --label baseline --out results/app_baseline.json
```

### Pass 2 — agent only

Terminal A:

```bash
python pg_watch.py --profile $PROFILE \
  --pg-host $PG_HOST --pg-user $PG_USER \
  --interval 5 --duration 600 \
  --out results/pg_agent_only.jsonl
```

Terminal B:

```bash
python agent_load.py --profile $PROFILE \
  --base-url $AGENT_URL \
  --concurrency 5 --turns 3 --rounds 4 \
  --label agent-only --out results/agent_only.json
```

### Pass 3 — combined (run B and C concurrently)

Terminal A:

```bash
python pg_watch.py --profile $PROFILE \
  --pg-host $PG_HOST --pg-user $PG_USER \
  --interval 5 --duration 600 \
  --out results/pg_combined.jsonl
```

Terminal B:

```bash
python app_load.py --profile $PROFILE \
  --base-url $REVIEWER_URL \
  --concurrency 10 --duration 300 \
  --label combined-app --out results/app_combined.json
```

Terminal C (start at the same time as B):

```bash
python agent_load.py --profile $PROFILE \
  --base-url $AGENT_URL \
  --concurrency 5 --turns 3 --rounds 4 \
  --label combined-agent --out results/agent_combined.json
```

## What to look for

- **App p95/p99 jump** between baseline and combined. Anything >2x is a
  meaningful noisy-neighbor signal.
- **Connection pressure**: `pg_watch` lines where `total_connections`
  approaches `max_connections`, or `idle_in_tx` keeps climbing.
- **Lock / IO waits**: non-zero `waiting_on_lock` or sustained
  `waiting_on_io` during combined load.
- **`PoolClosed` / `PoolTimeout` errors** in app or agent logs (you hit
  this before — see commit `5814c61`).
- **Top queries** in `pg_stat_statements` dumps — does checkpointer query
  time start dominating app query time during combined load?

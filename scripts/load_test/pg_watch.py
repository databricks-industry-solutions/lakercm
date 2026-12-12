"""Sample Lakebase activity while a load test runs.

Authenticates with a short-lived OAuth token (refreshed every 50 minutes
since Lakebase tokens last ~1h) and writes one JSON record per sample to
stdout and an output log. Keeps overhead low so it doesn't itself become
the noisy neighbor.

Usage:
    python pg_watch.py --profile <your-databricks-profile> \
        --pg-host <your-lakebase-host> \
        --pg-user <your-email>@<your-domain> \
        --interval 5 --duration 600 \
        --out /tmp/pg_watch_baseline.jsonl

Note on auth: Lakebase accepts the workspace OAuth token as the Postgres
password for the principal mapped to that user.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from datetime import datetime, timezone

import psycopg

SAMPLE_QUERY = """
WITH activity AS (
    SELECT
        application_name,
        state,
        wait_event_type,
        wait_event,
        backend_type,
        query
    FROM pg_stat_activity
    WHERE datname = current_database()
      AND pid <> pg_backend_pid()
)
SELECT
    (SELECT setting::int FROM pg_settings WHERE name = 'max_connections') AS max_connections,
    (SELECT count(*) FROM pg_stat_activity)                                 AS total_connections,
    (SELECT count(*) FROM activity WHERE state = 'active')                  AS active_connections,
    (SELECT count(*) FROM activity WHERE state = 'idle')                    AS idle_connections,
    (SELECT count(*) FROM activity WHERE state = 'idle in transaction')     AS idle_in_tx,
    (SELECT count(*) FROM activity WHERE wait_event_type = 'Lock')          AS waiting_on_lock,
    (SELECT count(*) FROM activity WHERE wait_event_type = 'IO')            AS waiting_on_io,
    (SELECT json_agg(row_to_json(t)) FROM (
        SELECT application_name, count(*) AS n,
               sum((state = 'active')::int) AS active
        FROM activity
        GROUP BY application_name
        ORDER BY count(*) DESC
    ) t)                                                                    AS by_app,
    (SELECT json_agg(row_to_json(t)) FROM (
        SELECT wait_event_type, wait_event, count(*) AS n
        FROM activity
        WHERE wait_event IS NOT NULL
        GROUP BY wait_event_type, wait_event
        ORDER BY count(*) DESC
        LIMIT 10
    ) t)                                                                    AS top_waits;
"""


TOP_QUERIES_SQL = """
SELECT
    query,
    calls,
    round(total_exec_time::numeric, 1) AS total_ms,
    round(mean_exec_time::numeric, 2)  AS mean_ms,
    rows
FROM pg_stat_statements
WHERE dbid = (SELECT oid FROM pg_database WHERE datname = current_database())
ORDER BY total_exec_time DESC
LIMIT 15;
"""


def get_token(profile: str) -> str:
    out = subprocess.check_output(
        ["databricks", "auth", "token", "-p", profile], text=True
    )
    return json.loads(out)["access_token"]


def connect(host: str, user: str, dbname: str, password: str) -> psycopg.Connection:
    return psycopg.connect(
        host=host,
        port=5432,
        dbname=dbname,
        user=user,
        password=password,
        sslmode="require",
        application_name="loadtest-watcher",
        connect_timeout=10,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", required=True)
    ap.add_argument("--pg-host", required=True)
    ap.add_argument("--pg-user", required=True)
    ap.add_argument("--pg-database", default="databricks_postgres")
    ap.add_argument("--interval", type=float, default=5.0)
    ap.add_argument("--duration", type=int, default=600)
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--top-queries-every",
        type=int,
        default=12,
        help="every N samples, also dump pg_stat_statements top 15 (0 to disable)",
    )
    args = ap.parse_args()

    token = get_token(args.profile)
    conn = connect(args.pg_host, args.pg_user, args.pg_database, token)
    conn.autocommit = True
    print(f"connected to {args.pg_host}/{args.pg_database} as {args.pg_user}")

    deadline = time.monotonic() + args.duration
    sample_n = 0
    token_refreshed_at = time.monotonic()

    with open(args.out, "w") as f:
        while time.monotonic() < deadline:
            # Refresh token + reconnect every 50 min.
            if time.monotonic() - token_refreshed_at > 50 * 60:
                try:
                    conn.close()
                except Exception:
                    pass
                token = get_token(args.profile)
                conn = connect(args.pg_host, args.pg_user, args.pg_database, token)
                conn.autocommit = True
                token_refreshed_at = time.monotonic()

            try:
                with conn.cursor() as cur:
                    cur.execute(SAMPLE_QUERY)
                    row = cur.fetchone()
                    cols = [d.name for d in cur.description]
                    sample = dict(zip(cols, row))
                sample["ts"] = datetime.now(timezone.utc).isoformat()
                line = json.dumps(sample, default=str)
                f.write(line + "\n")
                f.flush()
                # One-line summary to stdout.
                print(
                    f"{sample['ts']}  conns={sample['total_connections']:3d}  "
                    f"active={sample['active_connections']:3d}  "
                    f"idle_in_tx={sample['idle_in_tx']:3d}  "
                    f"lock_waits={sample['waiting_on_lock']:3d}  "
                    f"io_waits={sample['waiting_on_io']:3d}"
                )

                sample_n += 1
                if args.top_queries_every and sample_n % args.top_queries_every == 0:
                    try:
                        with conn.cursor() as cur:
                            cur.execute(TOP_QUERIES_SQL)
                            rows = cur.fetchall()
                            cols = [d.name for d in cur.description]
                        dump = {
                            "ts": datetime.now(timezone.utc).isoformat(),
                            "type": "top_queries",
                            "rows": [dict(zip(cols, r)) for r in rows],
                        }
                        f.write(json.dumps(dump, default=str) + "\n")
                        f.flush()
                    except Exception as exc:
                        print(f"  (pg_stat_statements skipped: {exc})")

            except Exception as exc:
                print(f"sample error: {exc}; reconnecting")
                try:
                    conn.close()
                except Exception:
                    pass
                token = get_token(args.profile)
                conn = connect(args.pg_host, args.pg_user, args.pg_database, token)
                conn.autocommit = True

            time.sleep(args.interval)

    try:
        conn.close()
    except Exception:
        pass
    print(f"\ndone. samples written to {args.out}")


if __name__ == "__main__":
    main()

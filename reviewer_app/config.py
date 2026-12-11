"""
LakeRCM Configuration

Pydantic Settings for Lakebase Autoscaling, UC Volume, and SQL Warehouse.
"""

import os
import logging
import math
from typing import List
from pydantic_settings import BaseSettings
from pydantic import Field, field_validator, model_validator

logger = logging.getLogger(__name__)

# The agent app's default tier-high model-call timeout (agent_app/config.py,
# agent_llm_timeout_high), and how much longer the relays to the agent wait.
AGENT_LLM_TIMEOUT_HIGH_DEFAULT = 180.0
AGENT_STREAM_READ_MARGIN_S = 30.0
# The relays' read timeout; a smaller agent timeout never lowers it.
AGENT_STREAM_READ_TIMEOUT_FLOOR_S = 120.0


class Settings(BaseSettings):
    databricks_host: str = Field(default="", env="DATABRICKS_HOST")
    databricks_token: str = Field(default="", env="DATABRICKS_TOKEN")

    # Lakebase Autoscaling
    endpoint_name: str = Field(
        default="projects/lakercm/branches/prod/endpoints/primary",
        env="ENDPOINT_NAME",
    )
    pg_database: str = Field(default="databricks_postgres", env="PGDATABASE")
    pg_host: str = Field(default="", env="PGHOST")
    pg_port: int = Field(default=5432, env="PGPORT")
    pg_user: str = Field(default="", env="PGUSER")
    pg_sslmode: str = Field(default="require", env="PGSSLMODE")
    pg_appname: str = Field(default="lakercm", env="PGAPPNAME")

    # The analytics routes read the Lakehouse//RT warehouse. The bundle
    # injects its id as SQL_WAREHOUSE_ID; the name is the discovery fallback.
    sql_warehouse_id: str = Field(default="", env="SQL_WAREHOUSE_ID")
    warehouse_name: str = Field(default="lakercm_rt_warehouse", env="WAREHOUSE_NAME")

    catalog: str = Field(default="main", env="DATABRICKS_CATALOG")
    lakercm_schema: str = Field(default="lakercm", env="LAKERCM_SCHEMA")
    # Knowledge-graph panel. Both are required at runtime: without the schema the
    # triplestore view cannot be qualified, so the panel stays off rather than
    # issuing a query against a half-known name. The agent app learned this the
    # hard way: its two env vars were missing and the KG tool shipped
    # dark, with nothing to say so.
    kg_enabled: bool = Field(default=False, env="LAKERCM_KG_ENABLED")
    kg_schema: str = Field(default="", env="LAKERCM_KG_SCHEMA")

    pipeline_id: str = Field(default="", env="PIPELINE_ID")
    analytics_pipeline_id: str = Field(default="", env="ANALYTICS_PIPELINE_ID")
    # lakercm-documents-refresh, the one ingest path (pipeline, analytics,
    # chunks). The apps bundle looks its id up by name. An upload starts it, and
    # so does the ingest poll (services/ingest_poll.py). Both read the field by
    # its own name, like pipeline_id, so no bridge in the validator below.
    documents_refresh_job_id: str = Field(default="", env="DOCUMENTS_REFRESH_JOB_ID")
    # Seconds between ingest-poll ticks: blank is 120, 0 turns the poll off. A
    # string, so a bad value turns the poll off instead of failing the import.
    ingest_poll_seconds: str = Field(default="", env="INGEST_POLL_SECONDS")

    @model_validator(mode="before")
    @classmethod
    def load_from_bundle_vars(cls, data: dict) -> dict:
        logger.info("Loading LakeRCM configuration from environment...")

        def get_env_value(
            field_name: str, bundle_var_name: str, default: str = ""
        ) -> str:
            value = os.getenv(field_name.upper())
            if value:
                return value
            value = os.getenv(f"BUNDLE_VAR_{bundle_var_name}")
            if value:
                return value
            return default

        data["sql_warehouse_id"] = get_env_value(
            "sql_warehouse_id", "sql_warehouse_id", ""
        )
        data["warehouse_name"] = get_env_value(
            "warehouse_name", "rt_warehouse_name", "lakercm_rt_warehouse"
        )
        data["catalog"] = get_env_value("databricks_catalog", "catalog", "main")
        data["lakercm_schema"] = get_env_value(
            "lakercm_schema", "lakercm_schema", "lakercm"
        )
        # Explicit bridge, like every other field here: pydantic's `env=` alone
        # does not populate these through this validator.
        data["kg_enabled"] = get_env_value("lakercm_kg_enabled", "kg_enabled", "false")
        data["kg_schema"] = get_env_value(
            "lakercm_kg_schema", "ontobricks_registry_schema", ""
        )
        data["endpoint_name"] = get_env_value(
            "endpoint_name",
            "endpoint_name",
            "projects/lakercm/branches/prod/endpoints/primary",
        )
        data["transcription_endpoint"] = get_env_value(
            "transcription_endpoint",
            "transcription_endpoint",
            "databricks-gemini-3-5-flash",
        )
        data["transcription_engine"] = get_env_value(
            "transcription_engine", "transcription_engine", "fm"
        )
        data["agent_app_url"] = get_env_value(
            "lakercm_agent_app_url",
            "agent_app_url",
            "",
        )
        # The agent's tier-high model-call timeout, from the bundle variable the
        # agent app reads as LLM_TIMEOUT_HIGH. A value that isn't a positive
        # number falls back to the default rather than stopping the app.
        raw_timeout = get_env_value(
            "agent_llm_timeout_high",
            "agent_llm_timeout_high",
            str(AGENT_LLM_TIMEOUT_HIGH_DEFAULT),
        )
        try:
            agent_timeout = float(raw_timeout)
        except (TypeError, ValueError):
            agent_timeout = AGENT_LLM_TIMEOUT_HIGH_DEFAULT
        if not math.isfinite(agent_timeout) or agent_timeout <= 0:
            agent_timeout = AGENT_LLM_TIMEOUT_HIGH_DEFAULT
        data["agent_llm_timeout_high"] = agent_timeout
        # Apps runtime auto-injects DATABRICKS_CLIENT_ID = the running SP's
        # client_id, which IS the Postgres role name for Lakebase OAuth.
        # Fall back to it if PGUSER isn't set explicitly.
        if not data.get("pg_user"):
            data["pg_user"] = os.getenv("PGUSER") or os.getenv(
                "DATABRICKS_CLIENT_ID", ""
            )
        return data

    # Agent app URL (standalone agent service)
    agent_app_url: str = Field(default="", env="LAKERCM_AGENT_APP_URL")

    # The agent's tier-high model-call timeout (bundle variable
    # agent_llm_timeout_high, which the agent app reads as LLM_TIMEOUT_HIGH).
    # That timeout bounds each read of the model's stream, and while the model
    # reasons the agent sends nothing, so the relays below must outwait it.
    agent_llm_timeout_high: float = Field(
        default=AGENT_LLM_TIMEOUT_HIGH_DEFAULT, env="AGENT_LLM_TIMEOUT_HIGH"
    )

    @property
    def agent_stream_read_timeout_s(self) -> float:
        """Read timeout for the streams relayed from the agent app.

        The agent's tier-high model-call timeout plus a margin, so a reasoning
        call that streams nothing ends at the agent, which reports it, and not
        here, which cuts the reviewer's stream. Never below the old 120 s.
        """
        return max(
            AGENT_STREAM_READ_TIMEOUT_FLOOR_S,
            self.agent_llm_timeout_high + AGENT_STREAM_READ_MARGIN_S,
        )

    llm_endpoint: str = Field(default="databricks-claude-opus-4-6", env="LLM_ENDPOINT")

    # Speech-to-text: a managed multimodal FM serving endpoint that accepts an
    # OpenAI-compatible `audio_url` content block (see services/transcription.py).
    # `transcription_engine` switches to a self-hosted Whisper path when != "fm".
    transcription_endpoint: str = Field(
        default="databricks-gemini-3-5-flash", env="TRANSCRIPTION_ENDPOINT"
    )
    transcription_engine: str = Field(default="fm", env="TRANSCRIPTION_ENGINE")
    transcription_rate_per_min: int = Field(
        default=60, env="TRANSCRIPTION_RATE_PER_MIN"
    )

    api_port: int = Field(default=8000)
    api_host: str = Field(default="0.0.0.0")
    log_level: str = Field(default="INFO", env="LOG_LEVEL")
    # Origins allowed to call the API cross-origin, with the user's credentials
    # (main.py's CORSMiddleware). None by default: the app serves its own
    # frontend, and the Vite dev server proxies /api, so neither is
    # cross-origin. "*" here would let any website read the API as the
    # signed-in reviewer. Set CORS_ORIGINS='["https://..."]' only for a known
    # front end on another origin.
    cors_origins: List[str] = Field(default=[])

    @field_validator("cors_origins")
    @classmethod
    def _refuse_a_wildcard_origin(cls, origins: List[str]) -> List[str]:
        # main.py allows credentials, and Starlette answers a "*" entry, alone
        # or next to real origins, by echoing whatever Origin the caller sends.
        # Refused here, so the app fails to start (settings load at import)
        # rather than serve the API to any website as the signed-in reviewer.
        if any(origin.strip() == "*" for origin in origins):
            raise ValueError(
                'CORS_ORIGINS must not contain "*": the API allows credentials, '
                "so a wildcard would let any website call it as the signed-in "
                "reviewer. List each front-end origin instead."
            )
        return origins

    db_pool_min_connections: int = Field(default=1)
    db_pool_max_connections: int = Field(default=10)
    # How long a request waits for a working pooled connection before it errors
    # (psycopg_pool's PoolTimeout). The wait covers a Lakebase endpoint waking
    # from scale-to-zero. 30 s was the pool's implicit default. The pool checks
    # this deadline between checks, so one check that starts near it can run
    # past it by up to db_pool_check_timeout_seconds.
    db_pool_timeout_seconds: float = Field(default=30.0)
    # The reply deadline for the pre-ping on checkout. On expiry the connection
    # is closed and discarded, and the pool tries another.
    db_pool_check_timeout_seconds: float = Field(default=5.0)
    # Per connect attempt. psycopg's own default is 130 s, so one hung attempt
    # could hold a pool worker long after the request gave up. The pool retries
    # a failed attempt with backoff.
    db_connect_timeout_seconds: int = Field(default=10)
    # How long sent bytes may go unacknowledged before the kernel drops the
    # connection (libpq tcp_user_timeout). This bounds a pool check or a query
    # on a socket whose peer vanished without closing it.
    db_tcp_user_timeout_seconds: int = Field(default=15)
    # The bound B of one generic query, LakeRCMDatabase._execute_query, on the
    # request path (routes and the relay). From checkout, every
    # wait for the server, the COMMIT included, ends by B plus a 0.5 s reply
    # slack, and a cleanup ROLLBACK gets 1 s more. Its pool wait is
    # db_pool_timeout_seconds. B is also each pooled connection's
    # session statement_timeout, so the server ends a slow statement first
    # and a live connection stays. Env: DB_QUERY_TIMEOUT_SECONDS.
    db_query_timeout_seconds: float = Field(default=5.0)
    # health_check's bound (/health, /api/admin/health), its pool wait
    # included: a SELECT 1 should go red fast, and "not ready" during a wake
    # is true. Env: DB_HEALTH_TIMEOUT_SECONDS.
    db_health_timeout_seconds: float = Field(default=2.0)
    # The Lakebase monitor's reads and writes (services/lakebase_monitor.py),
    # its pool wait included. Env: DB_MONITOR_TIMEOUT_SECONDS.
    db_monitor_timeout_seconds: float = Field(default=5.0)

    # Auto-verdict threshold, for display only (the confidence marker in the
    # review UI). Routing is the pipeline's: the app reads
    # gold_extraction_labels.is_automated, which also sends a confident document
    # to review for a code or member-ID problem. The bundle sets this from the
    # same `auto_verdict_threshold` variable the pipeline uses.
    auto_verdict_threshold: float = Field(default=0.92, env="AUTO_VERDICT_THRESHOLD")
    automated_reviewer_email: str = Field(
        default="<automated>", env="AUTOMATED_REVIEWER_EMAIL"
    )

    def discover_warehouse_id(self, workspace_client) -> str:
        if self.sql_warehouse_id:
            return self.sql_warehouse_id

        try:
            logger.info(
                "Auto-discovering warehouse ID for name: %s", self.warehouse_name
            )
            warehouses = list(workspace_client.warehouses.list())

            for wh in warehouses:
                if wh.name == self.warehouse_name:
                    self.sql_warehouse_id = wh.id
                    logger.info(
                        "Discovered warehouse ID: %s (exact match: %s)", wh.id, wh.name
                    )
                    return self.sql_warehouse_id

            for wh in warehouses:
                name = wh.name or ""
                # Personal dev warehouses (Databricks auto-prefixes them with
                # `[dev <user>]`) are never the right answer for an app SP —
                # the SP doesn't have CAN_USE. Skip so we don't silently lock
                # onto one when the bundle-managed warehouse is missing.
                if name.startswith("[dev "):
                    continue
                if name.endswith(self.warehouse_name):
                    self.sql_warehouse_id = wh.id
                    logger.info(
                        "Discovered warehouse ID: %s (suffix match: '%s')",
                        wh.id,
                        wh.name,
                    )
                    return self.sql_warehouse_id

            available = [wh.name for wh in warehouses]
            logger.warning(
                "No warehouse found matching name '%s'. Available: %s",
                self.warehouse_name,
                available,
            )
        except Exception as e:
            logger.error("Failed to auto-discover warehouse ID: %s", e)

        return self.sql_warehouse_id

    def get_warehouse_id(self) -> str:
        if not self.sql_warehouse_id:
            raise ValueError(
                "SQL Warehouse ID is not configured. "
                "Set SQL_WAREHOUSE_ID or ensure WAREHOUSE_NAME is valid for auto-discovery."
            )
        return self.sql_warehouse_id

    model_config = {
        "env_file": ".env",
        "case_sensitive": False,
        "extra": "allow",
    }


settings = Settings()

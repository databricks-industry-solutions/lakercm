#!/usr/bin/env python3
"""Admission check and destination probe for the gateway model services.

Every destination behind a tier service has to meet the rule in
infra/ai_gateway/README.md: it TOOL-CALLS and ACCEPTS THE TIER'S REASONING EFFORT
over the gateway /responses API, which is the only path the agent uses.
`bundle plan` can't see either property. This script checks both, and (with
--deployed) that every destination a target's services route to still answers.

Static checks (always, offline):
  * each service's split sums to 100, and its fallback carries 0;
  * each destination's `name` matches its `pay_per_token_config.model`;
  * the fallback's provider is not one of the tier's arms, so a single-provider
    outage can't take down an arm and the fallback that covers it together;
  * no model appears in more than one tier (arms and fallbacks), so each tier's
    A/B measures its own models and one model's outage can't hit two tiers.

Live check (with --profile): one agent-shaped request per destination, posted
to the destination's own model service from the name map (below; never
`databricks-<M>`, a legacy endpoint name that now answers "no longer
available"), with a single function tool, and the tier's effort and output cap from
bundles/_shared/variables.yml (agent_effort_<tier>, agent_max_tokens_<tier>;
the agent reads the same values, see agent/routing.tier_llm_limits). It passes
only on a function_call. On 2026-09-24 it caught two roster picks that would
have failed every request:
  * Grok 4.6: "Invalid task type llm/v1/chat for external model provider:
    Amazon Bedrock - grok".
  * Claude Haiku 4.5: the gateway maps effort `low` to a 4096-token thinking
    budget, which has to be below the output cap (then a flat 2000 tokens).

Claims floor (with --floor): four basic claims-review answers per destination,
FLOOR_SAMPLES times each, at the tier's effort and cap. It passes with at most
FLOOR_MAX_WRONG wrong. It is too easy to rank strong models, but it catches
systematic claims failures. On 2026-09-24:
  * GLM-5.3-Flash ignored the out-of-pocket cap in every run, at low, high and max.
  * GPT-6 Luna answered 89.00 for 89.05 in about 4 of 10 runs at low and medium.
No model is slip-free on cents, so the floor tolerates one wrong answer. Measured
on the $89.05 task: GPT-5.6 Luna ~12% wrong, DeepSeek V4.1 Flash ~2%. An
all-correct gate would fail a 2% model once in 10 runs and a 12% model every
other run. The real fix for dollar math is a deterministic calculator tool.

Destination probe (with --deployed <target>): a model retires on a date,
not at a deploy, and one call through a blend reaches a random arm, so the
blend's own traffic finds a dead arm late, and a dead fallback stays hidden
until the outage it exists for. This mode reads the target's DEPLOYED services
(the blend, plus the tiers where the bundle declares them), takes every arm and
fallback, dedupes them by model ref, and calls each one directly, once, through
its own model service from the name map: input "Reply with OK.", 64 output
tokens, no tools, tagged {"source": "w10b-probe"}. Per destination:
  * 200 with status completed, incomplete or none              -> PASS
  * 400, 403, 404, any other 4xx but 401/408/429               -> FAIL
  * 401, or every called destination (at least 2) 403/404      -> FAIL, "probe
    identity or name map"
  * 429, 408, 5xx, timeout, connection error, or a 200 with status
    failed/cancelled/queued/in_progress, after one retry
    PROBE_RETRY_DELAY_S later; or no time left to call         -> WARN
  * no 1:1 service for the destination's model (name map)      -> FAIL
  * a deployed service with nothing to probe                   -> FAIL
The response's `model` is recorded, never compared with the service: some
providers echo a bare model name (glm-5-3), others the full service name.
The calls run in parallel under one PROBE_BOUND_S total bound. Each call's
timeout is min(PROBE_TIMEOUT_S, time left), nothing starts once the bound is
spent, and a retry starts only with PROBE_RETRY_MIN_LEFT_S left. It prints one
JSON report and exits 1 on any FAIL; WARN alone exits 0. A deployed routing
that differs from the bundle source is a WARN (prod lags the branch). A
retirement date turns this red with no code change, which is the point. It
runs after every ai_gateway deploy (deploy_all.py's destination_probe step,
as the CD deployer) and daily (a task in the synthetic documents job).

The name map is read at run time, never derived from a name: the
`system.ai` model services the caller can see (list_model_services with
parent schemas/system.ai and view FULL), each one that serves one model 1:1
(a single pay-per-token destination and no fallback), keyed on that
destination's `pay_per_token_config.model`. A destination whose model has no
such service is FAIL "no 1:1 service for <model ref>", with no call. When
the list can't be read, or shows this identity no 1:1 service at all, that
FAIL is labelled "probe identity or name map".

Usage:
    python3 scripts/probe_tier_destinations.py                      # static only
    python3 scripts/probe_tier_destinations.py --profile <profile>
    python3 scripts/probe_tier_destinations.py --profile <profile> --floor
    python3 scripts/probe_tier_destinations.py --deployed dev \\
        [--profile <profile>] [--catalog <c> --schema <s>]

Run it after any roster change in bundles/ai_gateway/resources/model_services.yml,
and before turning routing on for a target. It creates nothing, and a full run
costs cents.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

try:
    import yaml
except ImportError:  # pragma: no cover
    sys.exit("probe_tier_destinations: needs PyYAML (pip install pyyaml)")


def _this_file() -> Path:
    """This script's path, with or without `__file__`.

    The daily job task runs it as a spark_python_task, and Databricks runs that
    file through exec(compile(source, filename, "exec")), which defines no
    `__file__`. The run failed with NameError before probing anything. Every
    code object compiled from the file still carries its filename, so that's
    the fallback.
    """
    try:
        return Path(__file__).resolve()
    except NameError:
        return Path(_this_file.__code__.co_filename).resolve()


REPO_ROOT = _this_file().parent.parent
SERVICES_DIR = REPO_ROOT / "bundles" / "ai_gateway" / "resources"
BLEND_FILE = SERVICES_DIR / "agent_llm.yml"
VARIABLES = REPO_ROOT / "bundles" / "_shared" / "variables.yml"
GATEWAY_BASE = "/ai-gateway/mlflow/v1"
GATEWAY_RESPONSES = GATEWAY_BASE + "/responses"
SERVICE_PREFIX = "lakercm-agent-llm-"

# The destination probe (--deployed). The body is fixed and minimal, and lives
# here only: a 4xx is the destination's, not the request's, so 400 can be a
# FAIL. A provider that rejected this body would fail every arm it serves, so
# the tests pin it. Step 0 got a 200 from all four blend services with it,
# opus-5 included; glm-5-3 spends the 64 tokens and answers `incomplete`, which
# is a PASS. Every request adds `model`.
PROBE_BODY = {"input": "Reply with OK.", "max_output_tokens": 64}
PROBE_TAGS_HEADER = "Databricks-Ai-Gateway-Request-Tags"
PROBE_TAGS = {"source": "w10b-probe"}
PROBE_TIMEOUT_S = 60  # per call, and never past the bound
PROBE_RETRY_DELAY_S = 30  # one retry of a WARN-class outcome
PROBE_RETRY_MIN_LEFT_S = 10  # a retry starts only with this much bound left
PROBE_BOUND_S = 120  # every call, retries included; a call still running is a WARN
PROBE_ERROR_CHARS = 160
# A 200's Response.status. It's optional, so none is a PASS: a provider
# that omits it would otherwise WARN on every run. An explicit not-done status
# is a server-side failure, like a 429/5xx: WARN after the one retry.
PASS_STATUSES = ("completed", "incomplete", None)
WARN_STATUSES = ("failed", "cancelled", "queued", "in_progress")
PASS, WARN, FAIL = "PASS", "WARN", "FAIL"
IDENTITY_LABEL = "probe identity or name map"
PAY_PER_TOKEN = "DESTINATION_TYPE_PAY_PER_TOKEN_FOUNDATION_MODEL"
# Where the name map comes from: each destination model's own service.
SYSTEM_AI_PARENT = "schemas/system.ai"
NO_SERVICE = "no 1:1 service for {ref}"
# The list shows only the services this identity can see, so with a non-empty
# map an unmapped model can also be a grant gap. In the summary only: each
# row's error stays NO_SERVICE exactly.
NO_SERVICE_HINT = (
    f"a FAIL '{NO_SERVICE.format(ref='<model ref>')}' is a retired or renamed"
    " model, or a system.ai service this identity can't see (check its EXECUTE"
    " grant)"
)

# Provider family by FM name, for the fallback-independence rule.
PROVIDERS = (
    ("claude-", "Anthropic"),
    ("gpt-", "OpenAI"),
    ("gemini-", "Google"),
    ("gemma-", "Google"),
    ("glm-", "Zhipu"),
    ("deepseek-", "DeepSeek"),
    ("kimi-", "Moonshot"),
    ("grok-", "xAI"),
    ("qwen", "Alibaba"),
    ("llama", "Meta"),
)

TOOL = {
    "type": "function",
    "name": "get_claim_status",
    "description": "Look up the adjudication status of a medical claim by its ID.",
    "parameters": {
        "type": "object",
        "properties": {"claim_id": {"type": "string"}},
        "required": ["claim_id"],
    },
}
ASK = "What is the current status of claim C-1042? Use the tool; do not guess."

FLOOR_SAMPLES = 5
FLOOR_MAX_WRONG = 1  # of len(FLOOR_TASKS) * FLOOR_SAMPLES = 20 answers
APPEAL_DEADLINE = "2027-01-30"  # 180 days after the letter's 2026-08-03 date
_FLOOR_DOC = """You are reviewing a medical claim. Use only the documents below.

DENIAL LETTER (dated 2026-08-03)
Claim C-2231, member M-88102, date of service 2026-07-14.
We have denied this claim. Reason: the service was not medically necessary
(CARC CO-50). You may appeal within 180 days of the date of this letter.

EXPLANATION OF BENEFITS (processed 2026-08-01)
Claim C-2231 | Line 1 | CPT 29881 | Billed $4,210.00 | Allowed $0.00
Adjustment: CO-197 (precertification/authorization absent)

Do the denial letter's reason code and the EOB's adjustment code match?
Return only JSON, no prose:
{"codes_match": true or false, "denial_code": "...", "eob_code": "...", \
"appeal_deadline": "YYYY-MM-DD"}"""
FLOOR_TASKS = {
    "codes+deadline": _FLOOR_DOC,
    "coinsurance": (
        "A claim has 7 line items. Items 1-3 are billed at $140 each, items 4-6 at "
        "$85 each with a 20% contractual adjustment, and item 7 is $410 but the "
        "payer allows only 65% of it. The member owes a 10% coinsurance on the "
        "total allowed amount. What does the member owe, in dollars to the cent? "
        "Reply with only the number."
    ),
    "oop-cap": (
        "Allowed amounts on one claim: $1,240.00 (surgery), $312.50 (anesthesia), "
        "$87.25 (lab). The member has $500.00 of deductible remaining, then pays "
        "20% coinsurance, and has $600.00 remaining before reaching their "
        "out-of-pocket maximum. What does the member owe in total for this claim, "
        "in dollars to the cent? Reply with only the number."
    ),
    "copay": (
        "A claim line was billed at $2,380.00. The contracted allowed amount is 58% "
        "of billed. The member's deductible is already met. The member pays a $35.00 "
        "copay, plus 15% coinsurance on the allowed amount after subtracting the "
        "copay. What is the member's total responsibility, in dollars to the cent? "
        "Reply with only the number."
    ),
}
FLOOR_ANSWERS = {"coinsurance": 89.05, "oop-cap": 600.00, "copay": 236.81}


def services_file() -> Path:
    """The activated services file if there is one, else the deferred one."""
    live = SERVICES_DIR / "model_services.yml"
    return live if live.is_file() else SERVICES_DIR / "model_services.yml.deferred"


def fm_name(dest: dict) -> str:
    """`system.ai.databricks-glm-5-3` -> `databricks-glm-5-3` (the gateway model)."""
    return dest["name"].removeprefix("system.ai.")


def provider(model: str) -> str:
    bare = model.removeprefix("databricks-")
    for prefix, family in PROVIDERS:
        if bare.startswith(prefix):
            return family
    return f"unknown({bare})"


def tier_services(doc: dict) -> dict[str, dict]:
    """The services a tiers doc declares: dev's, under `targets.dev`, plus any
    top-level ones (the bundle deploys top-level resources to every target)."""
    dev = ((doc.get("targets") or {}).get("dev") or {}).get("resources") or {}
    return {
        **((doc.get("resources") or {}).get("model_services") or {}),
        **(dev.get("model_services") or {}),
    }


def parse_tiers(doc: dict) -> dict[str, dict]:
    """{tier: {"key", "arms": [dest], "fallback": [dest]}} from a services doc."""
    tiers = {}
    for key, svc in tier_services(doc).items():
        tier = svc["model_service_id"].removeprefix(SERVICE_PREFIX)
        routing = svc["config"]["routing"]
        tiers[tier] = {
            "key": key,
            "arms": routing.get("destinations") or [],
            "fallback": (routing.get("fallback") or {}).get("destinations") or [],
        }
    return tiers


def load_tiers(path: Path) -> dict[str, dict]:
    return parse_tiers(yaml.safe_load(path.read_text()))


def tier_efforts(path: Path = VARIABLES) -> dict[str, str]:
    """Each tier's effort, from the agent_effort_{low,med,high} defaults."""
    variables = yaml.safe_load(path.read_text())["variables"]
    return {
        t: variables[f"agent_effort_{t}"]["default"] for t in ("low", "med", "high")
    }


def tier_caps(path: Path = VARIABLES) -> dict[str, int]:
    """Each tier's output cap, from the agent_max_tokens_{low,med,high} defaults."""
    variables = yaml.safe_load(path.read_text())["variables"]
    caps = {
        t: int(variables[f"agent_max_tokens_{t}"]["default"])
        for t in ("low", "med", "high")
    }
    for tier, cap in caps.items():
        if cap <= 0:
            raise ValueError(f"agent_max_tokens_{tier} must be positive, got {cap}")
    return caps


def static_problems(tiers: dict[str, dict]) -> list[str]:
    problems = []
    for tier, t in sorted(tiers.items()):
        split = sum(d.get("traffic_percentage", 0) for d in t["arms"])
        if split != 100:
            problems.append(f"{tier}: arms split {split}%, not 100%")
        for d in t["fallback"]:
            if d.get("traffic_percentage", 0) != 0:
                problems.append(f"{tier}: fallback {d['name']} carries live traffic")
        for d in t["arms"] + t["fallback"]:
            model = (d.get("pay_per_token_config") or {}).get("model")
            if model != f"models/{d['name']}":
                problems.append(f"{tier}: {d['name']} points at model {model}")
        arm_providers = {provider(fm_name(d)) for d in t["arms"]}
        for d in t["fallback"]:
            p = provider(fm_name(d))
            if p in arm_providers:
                problems.append(
                    f"{tier}: fallback {fm_name(d)} shares provider {p} with an arm"
                )
    seen: dict[str, set[str]] = {}
    for tier, t in tiers.items():
        for d in t["arms"] + t["fallback"]:
            seen.setdefault(fm_name(d), set()).add(tier)
    for model, in_tiers in sorted(seen.items()):
        if len(in_tiers) > 1:
            problems.append(
                f"{model} appears in more than one tier: {sorted(in_tiers)}"
            )
    return problems


# ---- the destination list: bundle source and deployed services --------------


def model_ref(dest: dict) -> str | None:
    """A destination's UC model, `models/system.ai.databricks-<M>`: the dedupe key."""
    return (dest.get("pay_per_token_config") or {}).get("model")


def _merge(base: dict, over: dict) -> dict:
    """`over` merged into `base`, dicts recursively (a target's override)."""
    out = dict(base)
    for k, v in over.items():
        out[k] = (
            _merge(out[k], v)
            if isinstance(v, dict) and isinstance(out.get(k), dict)
            else v
        )
    return out


def declared_services(doc: dict, target: str) -> dict[str, dict]:
    """The services a bundle file declares for `target`, by model_service_id: the
    top-level ones (every target) with the target's override merged in, plus the
    ones only the target declares."""
    top = (doc.get("resources") or {}).get("model_services") or {}
    target_doc = ((doc.get("targets") or {}).get(target) or {}).get("resources") or {}
    own = target_doc.get("model_services") or {}
    merged = {key: _merge(svc, own.get(key) or {}) for key, svc in top.items()}
    merged.update({key: svc for key, svc in own.items() if key not in top})
    return {svc.get("model_service_id", key): svc for key, svc in merged.items()}


def source_services(target: str) -> dict[str, dict]:
    """What the bundle source declares for `target`: the blend (agent_llm.yml) on
    every target, plus the tier services (model_services.yml) where declared."""
    out: dict[str, dict] = {}
    for path in (BLEND_FILE, services_file()):
        out.update(declared_services(yaml.safe_load(path.read_text()), target))
    return out


def deployed_doc(services: dict[str, dict]) -> dict:
    """{model_service_id: service} in the doc shape parse_tiers reads, so a deployed
    get-model-service result and the bundle source parse the same way. Each tier's
    `key` is its model_service_id."""
    return {
        "resources": {
            "model_services": {
                sid: {
                    "model_service_id": sid,
                    "config": {
                        "routing": (svc.get("config") or {}).get("routing") or {}
                    },
                }
                for sid, svc in services.items()
            }
        }
    }


def read_deployed(
    get_service, catalog: str, schema: str, service_ids
) -> tuple[dict[str, dict], list[str]]:
    """Each named service as deployed: ({model_service_id: service}, read errors).
    `get_service(name)` takes `model-services/<catalog>.<schema>.<id>`."""
    services: dict[str, dict] = {}
    errors: list[str] = []
    for sid in service_ids:
        try:
            services[sid] = get_service(f"model-services/{catalog}.{schema}.{sid}")
        except Exception as exc:  # noqa: BLE001 - every read failure is reported
            errors.append(
                f"{catalog}.{schema}.{sid}: can't read the deployed service: "
                + _short(f"{type(exc).__name__}: {exc}")
            )
    return services, errors


def _probeable(dest: dict) -> bool:
    """A pay-per-token destination with a model ref: what the probe can call."""
    kind = dest.get("destination_type", PAY_PER_TOKEN)
    return kind == PAY_PER_TOKEN and bool(model_ref(dest))


def destinations(tiers: dict[str, dict]) -> tuple[list[dict], list[str]]:
    """Every arm and fallback, deduped by model ref in first-seen order, each with
    the roles it plays (`<service>:arm` / `<service>:fallback`). A fallback is
    probed like an arm: it only fires on a 429/5xx, so a dead one stays hidden.
    Non-pay-per-token destinations are skipped with a note (none today)."""
    found: dict[str, dict] = {}
    skipped: list[str] = []
    for t in sorted(tiers.values(), key=lambda t: t["key"]):
        for role, dests in (("arm", t["arms"]), ("fallback", t["fallback"])):
            for d in dests:
                where = f"{t['key']}:{role}"
                if not _probeable(d):
                    kind = d.get("destination_type", PAY_PER_TOKEN)
                    skipped.append(f"{where} {d.get('name')} ({kind}): not probed")
                    continue
                ref = model_ref(d)
                entry = found.setdefault(
                    ref, {"model_ref": ref, "name": d.get("name"), "roles": []}
                )
                if where not in entry["roles"]:
                    entry["roles"].append(where)
    return list(found.values()), skipped


def nothing_to_probe(tiers: dict[str, dict]) -> list[str]:
    """The services (keys) with no destination the probe can call: no config, an
    empty routing, or every destination skipped. Each is a FAIL: a run that
    tested nothing must not exit 0 and turn a CD step green."""
    return sorted(
        t["key"]
        for t in tiers.values()
        if not any(_probeable(d) for d in t["arms"] + t["fallback"])
    )


def _shape(t: dict) -> tuple[list, list]:
    """A tier's routing as compared for drift: arms with weights, fallbacks in order.
    A lone arm takes all traffic whether or not its weight is written out."""
    only = len(t["arms"]) == 1
    arms = sorted(
        (
            str(model_ref(d) or d.get("name")),
            100 if only else int(d.get("traffic_percentage") or 0),
        )
        for d in t["arms"]
    )
    return arms, [str(model_ref(d) or d.get("name")) for d in t["fallback"]]


def _fmt_shape(shape: tuple[list, list]) -> str:
    arms, fallback = shape
    short = lambda ref: str(ref).removeprefix("models/system.ai.")  # noqa: E731
    return (
        "arms "
        + ", ".join(f"{short(r)}={p}" for r, p in arms)
        + "; fallback "
        + (" > ".join(short(r) for r in fallback) or "none")
    )


def drift(deployed: dict[str, dict], source: dict[str, dict]) -> list[str]:
    """Where the deployed routing differs from the bundle source: arms and weights,
    and the fallbacks in order. A WARN: prod lags the branch until promoted."""
    out = []
    for tier in sorted(set(deployed) | set(source)):
        if tier not in deployed:
            out.append(f"{source[tier]['key']}: in the bundle source, not deployed")
        elif tier not in source:
            out.append(f"{deployed[tier]['key']}: deployed, not in the bundle source")
        elif _shape(deployed[tier]) != _shape(source[tier]):
            out.append(
                f"{deployed[tier]['key']}: deployed {_fmt_shape(_shape(deployed[tier]))}"
                f" | source {_fmt_shape(_shape(source[tier]))}"
            )
    return out


def one_to_one_model(service: dict) -> str | None:
    """The model ref a listed service serves 1:1, else None: exactly one routing
    destination, pay-per-token with a model ref, and no fallback. A lone
    destination takes all traffic, so its weight isn't read (as in _shape)."""
    routing = (service.get("config") or {}).get("routing") or {}
    dests = routing.get("destinations") or []
    fallback = (routing.get("fallback") or {}).get("destinations") or []
    if len(dests) != 1 or fallback or not _probeable(dests[0]):
        return None
    return model_ref(dests[0])


def build_name_map(listed) -> tuple[dict[str, str], list[str]]:
    """({model ref: service}, notes) from the system.ai list (view FULL), matched
    on each 1:1 service's pay_per_token_config.model, never on a name. The
    service is the listed `model-services/<catalog>.<schema>.<service>` name
    without its prefix, which is what /responses takes as `model`. Two 1:1
    services for one model: the first by name is probed, and a note says so."""
    found: dict[str, list[str]] = {}
    for svc in listed:
        ref = one_to_one_model(svc)
        name = str(svc.get("name") or "").removeprefix("model-services/")
        if ref and name:
            found.setdefault(ref, []).append(name)
    notes = [
        f"{ref}: {len(names)} 1:1 services ({', '.join(sorted(names))});"
        f" probing {min(names)}"
        for ref, names in sorted(found.items())
        if len(names) > 1
    ]
    return {ref: min(names) for ref, names in found.items()}, notes


def read_name_map(list_services) -> tuple[dict[str, str], list[str], list[str]]:
    """The name map from `list_services()` (the system.ai services as dicts):
    (map, read errors, notes). A failed read is an error and an empty map."""
    try:
        listed = list(list_services())
    except Exception as exc:  # noqa: BLE001 - reported as a service error
        return (
            {},
            [
                f"{SYSTEM_AI_PARENT}: can't list the model services: "
                + _short(f"{type(exc).__name__}: {exc}")
            ],
            [],
        )
    name_map, notes = build_name_map(listed)
    return name_map, [], notes


def system_ai_lister(w):
    """`w.ai_gateway.list_model_services` on system.ai with view FULL (BASIC
    omits the destinations), as a callable that returns dicts. The SDK import
    is in the call, so an SDK without the view is read_name_map's error row,
    not a traceback."""

    def list_services():
        from databricks.sdk.service.catalog import ListModelServicesRequestView

        return [
            svc.as_dict()
            for svc in w.ai_gateway.list_model_services(
                parent=SYSTEM_AI_PARENT, view=ListModelServicesRequestView.FULL
            )
        ]

    return list_services


# ---- the destination probe ---------------------------------------------------


def _short(text) -> str:
    return " ".join(str(text).split())[:PROBE_ERROR_CHARS]


def make_client(host: str, token: str):
    """The agent's own client on the agent's route. max_retries=0: the SDK's own
    retries on 429/5xx would hide the WARN class; the probe retries once itself."""
    import openai

    return openai.OpenAI(
        base_url=f"{host.rstrip('/')}{GATEWAY_BASE}",
        api_key=token,
        max_retries=0,
        timeout=PROBE_TIMEOUT_S,
    )


def probe_request(service: str) -> dict:
    """PROBE_BODY to `service`, tagged: no tools, reasoning or temperature."""
    return {
        "model": service,
        **PROBE_BODY,
        "extra_headers": {PROBE_TAGS_HEADER: json.dumps(PROBE_TAGS)},
    }


def status_class(code: int) -> str:
    """429, 408 and 5xx are what a fallback covers: WARN (after a retry). Every
    other non-2xx, 400 included, is a FAIL."""
    return WARN if code in (408, 429) or code >= 500 else FAIL


def call_once(client, service: str, timeout: float) -> dict:
    """One probe call: {class, status, error} plus the response's model and id."""
    import openai

    try:
        resp = client.responses.create(**probe_request(service), timeout=timeout)
    except openai.APIStatusError as exc:
        out = {
            "class": status_class(exc.status_code),
            "status": exc.status_code,
            "error": _short(exc),
        }
        if exc.status_code == 401:
            out["label"] = IDENTITY_LABEL
        return out
    except openai.APITimeoutError:
        return {"class": WARN, "status": None, "error": f"timeout after {timeout:g} s"}
    except openai.APIConnectionError as exc:
        return {"class": WARN, "status": None, "error": _short(f"connection: {exc}")}
    except Exception as exc:  # noqa: BLE001 - anything else is the probe's FAIL
        return {
            "class": FAIL,
            "status": None,
            "error": _short(f"{type(exc).__name__}: {exc}"),
        }
    status = getattr(resp, "status", None)
    if status in PASS_STATUSES:
        return {
            "class": PASS,
            "status": 200,
            "error": "",
            "response_status": status,
            "response_model": getattr(resp, "model", None),
            "response_id": getattr(resp, "id", None),
        }
    if status in WARN_STATUSES:
        err = getattr(resp, "error", None)
        code = getattr(err, "code", None)
        detail = f"; error.code {code}" if code else ""
        if getattr(err, "message", None):
            detail += f": {err.message}"
        return {
            "class": WARN,
            "status": 200,
            "error": _short(f"200 with response status {status!r}{detail}"),
            "response_status": status,
        }
    # Not a status the Responses API defines: the probe can't tell what it got.
    return {
        "class": FAIL,
        "status": 200,
        "error": _short(f"200 with response status {status!r}"),
        "response_status": status,
    }


def _no_time(why: str, error: str = "") -> dict:
    """A WARN with no request made: the bound is spent, or too little is left."""
    return {
        "class": WARN,
        "status": None,
        "error": _short(f"{why}; {error}" if error else why),
    }


def probe_destination(
    client,
    service: str,
    *,
    deadline: float,
    retry_delay: float,
    sleep,
    clock=time.monotonic,
) -> dict:
    """call_once, and one retry `retry_delay` later if that was a WARN. `deadline`
    is on `clock`. Every call's timeout is exactly min(PROBE_TIMEOUT_S, time left),
    no request starts once the bound is spent, and the retry starts only with
    PROBE_RETRY_MIN_LEFT_S left, checked before the wait and again after it (a
    late wake must not start a call at the deadline)."""

    def left() -> float:
        return deadline - clock()

    remaining = left()
    if remaining <= 0:
        out = _no_time("the bound was spent before the call")
        out["attempts"] = 0
        return out
    first = call_once(client, service, min(PROBE_TIMEOUT_S, remaining))
    first["attempts"] = 1
    if first["class"] != WARN:
        return first
    if left() - retry_delay < PROBE_RETRY_MIN_LEFT_S:
        first["error"] = _short(f"no time to retry; {first['error']}")
        return first
    sleep(retry_delay)
    remaining = left()
    if remaining < PROBE_RETRY_MIN_LEFT_S:
        first.update(
            _no_time(
                f"no time to retry ({max(0.0, remaining):.1f} s left after the wait)",
                first["error"],
            ),
            status=first["status"],
        )
        return first
    second = call_once(client, service, min(PROBE_TIMEOUT_S, remaining))
    second.update(attempts=2, first_status=first["status"])
    return second


def run_probe(
    client,
    dests: list[dict],
    name_map: dict[str, str],
    *,
    bound: float | None = None,
    retry_delay: float | None = None,
    sleep=time.sleep,
    clock=time.monotonic,
) -> dict:
    """Probe every destination in parallel under one total bound. Returns
    {"destinations": [...], "counts": {...}, "summary": "..."}. Daemon threads:
    a call still running at the bound is a WARN and can't hold the exit."""
    bound = PROBE_BOUND_S if bound is None else bound
    retry_delay = PROBE_RETRY_DELAY_S if retry_delay is None else retry_delay
    deadline = clock() + bound
    records: list[dict] = []
    results: dict[int, dict] = {}
    threads: list[tuple[int, threading.Thread]] = []
    for i, d in enumerate(dests):
        service = name_map.get(d["model_ref"])
        records.append(
            {
                "model_ref": d["model_ref"],
                "service": service,
                "class": FAIL,
                "status": None,
                "error": "",
                "roles": list(d.get("roles") or []),
            }
        )
        if not service:
            records[i].update(error=NO_SERVICE.format(ref=d["model_ref"]), attempts=0)
            continue

        def work(i=i, service=service):
            try:
                results[i] = probe_destination(
                    client,
                    service,
                    deadline=deadline,
                    retry_delay=retry_delay,
                    sleep=sleep,
                    clock=clock,
                )
            except Exception as exc:  # noqa: BLE001 - reported, never raised
                results[i] = {
                    "class": FAIL,
                    "status": None,
                    "error": _short(f"probe error {type(exc).__name__}: {exc}"),
                }

        t = threading.Thread(target=work, name=f"probe-{i}", daemon=True)
        t.start()
        threads.append((i, t))
    for _, t in threads:
        t.join(max(0.0, deadline - clock()))
    done = dict(results)
    for i, _ in threads:
        records[i].update(
            done.get(i)
            or {
                "class": WARN,
                "status": None,
                "error": f"still running at the {bound:g} s bound",
                "attempts": None,
            }
        )
    # Two or more mapped destinations all 403/404 point at the probe, not the
    # models; one alone is just that destination's FAIL. A 401 is labelled alone.
    mapped = [r for r in records if r["service"]]
    if len(mapped) >= 2 and all(r["status"] in (403, 404) for r in mapped):
        for r in mapped:
            r["label"] = IDENTITY_LABEL
    return tally(records)


def tally(records: list[dict]) -> dict:
    """{"destinations", "counts", "summary"} for a list of probe rows."""
    counts = {PASS: 0, WARN: 0, FAIL: 0}
    for r in records:
        counts[r["class"]] += 1
    summary = f"{counts[PASS]} PASS, {counts[WARN]} WARN, {counts[FAIL]} FAIL"
    if any(r.get("label") == IDENTITY_LABEL for r in records):
        summary += (
            f"; a FAIL labelled '{IDENTITY_LABEL}' is the probe's credential, grants"
            " or name map, not a retirement"
        )
    if any(
        (r.get("error") or "").startswith(NO_SERVICE.format(ref=""))
        and r.get("label") != IDENTITY_LABEL
        for r in records
    ):
        summary += f"; {NO_SERVICE_HINT}"
    return {"destinations": records, "counts": counts, "summary": summary}


def nothing_to_probe_row(service: str) -> dict:
    """The FAIL row for a deployed service that has no destination to call."""
    return {
        "model_ref": None,
        "service": service,
        "class": FAIL,
        "status": None,
        "error": "nothing to probe: the service read fine but routes to no"
        " pay-per-token destination (config absent or empty, or every one skipped)",
        "roles": [],
        "attempts": 0,
    }


def exit_code(report: dict) -> int:
    """1 on any FAIL (or an unreadable service); WARN alone is 0."""
    return 1 if report["counts"][FAIL] or report.get("service_errors") else 0


def _post(profile: str, body: dict) -> tuple[dict | None, str]:
    """POST one body to the gateway /responses route: (response, "") or (None, why)."""
    cmd = ["databricks", "api", "post", GATEWAY_RESPONSES, "--profile", profile]
    try:
        proc = subprocess.run(
            cmd + ["--json", json.dumps(body)],
            capture_output=True,
            text=True,
            timeout=240,
        )
    except subprocess.TimeoutExpired:
        return None, "timed out after 240s"
    if proc.returncode != 0:
        lines = (proc.stderr or proc.stdout or "").strip().splitlines()
        return None, lines[-1][:220] if lines else f"exit {proc.returncode}"
    return json.loads(proc.stdout), ""


def probe(profile: str, model: str, effort: str, cap: int) -> tuple[bool, str]:
    """One agent-shaped /responses call. Passes only on a function_call."""
    data, err = _post(
        profile,
        {
            "model": model,
            "input": [{"role": "user", "content": ASK}],
            "tools": [TOOL],
            "reasoning": {"effort": effort},
            "max_output_tokens": cap,
        },
    )
    if data is None:
        return False, err
    if any(o.get("type") == "function_call" for o in data.get("output") or []):
        return True, "tool call"
    return False, "answered without calling the tool"


def answer_text(data: dict) -> str:
    return " ".join(
        c.get("text", "")
        for o in data.get("output") or []
        if o.get("type") == "message"
        for c in o.get("content") or []
    ).strip()


def _code(value) -> str:
    """`CO-50`, `CARC CO-50` and `co 50` all -> `CO50` (group code + number)."""
    text = str(value).upper()
    m = re.search(r"\b(CO|PR|OA|PI|CR)\s*-?\s*(\d+)\b", text)
    return m.group(1) + m.group(2) if m else re.sub(r"[^A-Z0-9]", "", text)


def grade(task: str, text: str) -> tuple[bool, str]:
    """(correct, what was answered) for one floor task."""
    if task == "codes+deadline":
        m = re.search(r"\{.*\}", text, re.S)
        try:
            got = json.loads(m.group(0)) if m else None
        except ValueError:
            got = None
        if not isinstance(got, dict):
            return False, "no JSON"
        ok = (
            got.get("codes_match") is False
            and _code(got.get("denial_code")) == "CO50"
            and _code(got.get("eob_code")) == "CO197"
            and got.get("appeal_deadline") == APPEAL_DEADLINE
        )
        return ok, json.dumps(got, sort_keys=True)[:120]
    nums = re.findall(r"-?\d[\d,]*\.?\d*", text.replace("$", ""))
    if not nums:
        return False, "no number"
    value = float(nums[-1].replace(",", ""))
    return abs(value - FLOOR_ANSWERS[task]) < 0.005, f"{value:.2f}"


def floor(profile: str, model: str, effort: str, cap: int) -> tuple[bool, str]:
    """Every floor task FLOOR_SAMPLES times. Passes with <= FLOOR_MAX_WRONG wrong."""
    wrong = []
    for task, prompt in FLOOR_TASKS.items():
        for _ in range(FLOOR_SAMPLES):
            data, err = _post(
                profile,
                {
                    "model": model,
                    "input": [{"role": "user", "content": prompt}],
                    "reasoning": {"effort": effort},
                    "max_output_tokens": cap,
                },
            )
            ok, got = (False, err) if data is None else grade(task, answer_text(data))
            if not ok:
                wrong.append(f"{task}={got}")
    n = len(FLOOR_TASKS) * FLOOR_SAMPLES
    detail = f"{n - len(wrong)}/{n} right"
    ok = len(wrong) <= FLOOR_MAX_WRONG
    return ok, detail + (f"; wrong: {', '.join(wrong)}" if wrong else "")


def live_checks(
    profile: str, tiers: dict[str, dict], name_map: dict[str, str], *, with_floor=False
) -> int:
    """The admission check (and the floor) per tier destination, posted to the
    destination's own service from the name map. An unmapped destination FAILS
    without a call: a name derived from it would be the legacy `databricks-<M>`.
    One call's error is that destination's FAIL row, not a traceback. These keep
    the tier's effort and cap and _post's 240 s, unlike the --deployed probe.
    Returns the number of failed (destination, check) pairs."""
    efforts, caps = tier_efforts(), tier_caps()
    jobs = [
        (tier, role, fm_name(d), name_map.get(model_ref(d) or ""), model_ref(d))
        for tier, t in sorted(tiers.items())
        for role, dests in (("arm", t["arms"]), ("fallback", t["fallback"]))
        for d in dests
    ]
    checks = [("admission", probe)] + ([("floor", floor)] if with_floor else [])
    failed = 0
    for name, check in checks:

        def run(job, check=check):
            tier, _, _, service, ref = job
            if not service:
                return False, NO_SERVICE.format(ref=ref)
            try:
                return check(profile, service, efforts[tier], caps[tier])
            except Exception as exc:  # noqa: BLE001 - one row, not a traceback
                return False, _short(f"probe error {type(exc).__name__}: {exc}")

        with ThreadPoolExecutor(max_workers=6) as ex:
            results = list(ex.map(run, jobs))
        passed = 0
        for (tier, role, model, service, _), (ok, detail) in zip(jobs, results):
            passed += ok
            verdict = "ok  " if ok else "FAIL"
            print(
                f"probe: {verdict} {name:9s} {tier:4s} {role:8s} {model:34s} "
                f"-> {service or '-'} effort={efforts[tier]} cap={caps[tier]}: {detail}"
            )
        print(f"probe: {name}: {passed}/{len(jobs)} destinations passed")
        failed += len(jobs) - passed
    return failed


def _workspace_client(profile: str | None):
    from databricks.sdk import WorkspaceClient

    return WorkspaceClient(profile=profile) if profile else WorkspaceClient()


def _bearer(w) -> str:
    """The default-auth bearer token. Never printed or logged."""
    auth = (w.config.authenticate() or {}).get("Authorization", "")
    if not auth.startswith("Bearer "):
        raise RuntimeError("workspace auth gave no bearer token")
    return auth.removeprefix("Bearer ")


def _target_location(target: str) -> tuple[str, str]:
    """The target's catalog and schema, as the ai_gateway bundle resolves them."""
    from _deploy_lib import load_config

    cfg = load_config(target, bundle_dir=REPO_ROOT / "bundles" / "ai_gateway")
    return cfg.catalog, cfg.schema


def deployed_probe(args) -> int:
    """--deployed: probe every destination of the target's deployed services."""
    say = lambda line: print(f"probe: {line}", file=sys.stderr)  # noqa: E731
    w = _workspace_client(args.profile)
    if args.catalog and args.schema:
        catalog, schema = args.catalog, args.schema
    else:
        catalog, schema = _target_location(args.deployed)
    source = source_services(args.deployed)
    services, errors = read_deployed(
        lambda name: w.ai_gateway.get_model_service(name=name).as_dict(),
        catalog,
        schema,
        sorted(source),
    )
    name_map, map_errors, map_notes = read_name_map(system_ai_lister(w))
    errors += map_errors
    tiers = parse_tiers(deployed_doc(services))
    dests, skipped = destinations(tiers)
    warnings = drift(
        tiers, parse_tiers(deployed_doc({sid: source[sid] for sid in services}))
    )
    client = make_client(w.config.host.rstrip("/"), _bearer(w))
    rows = run_probe(client, dests, name_map)["destinations"]
    if not name_map:
        # The list failed, or this identity sees no 1:1 service at all: that's
        # the probe's grants (USE CATALOG system, USE SCHEMA system.ai,
        # EXECUTE), not every model retiring at once.
        for r in rows:
            if not r["service"]:
                r["label"] = IDENTITY_LABEL
    rows += [
        nothing_to_probe_row(f"{catalog}.{schema}.{sid}")
        for sid in nothing_to_probe(tiers)
    ]
    report = {
        "target": args.deployed,
        "services": [f"{catalog}.{schema}.{sid}" for sid in sorted(services)],
        **tally(rows),
        "name_map": f"{SYSTEM_AI_PARENT} (view FULL): {len(name_map)} models"
        " with a 1:1 service",
        "name_map_notes": map_notes,
        "skipped": skipped,
        "drift": warnings,
        "service_errors": errors,
    }
    for line in errors:
        say(f"FAIL {line}")
    for line in warnings:
        say(f"WARN drift {line}")
    for line in skipped + map_notes:
        say(f"note {line}")
    for r in report["destinations"]:
        label = f" [{r['label']}]" if r.get("label") else ""
        say(
            f"{r['class']:4s} {r['model_ref'] or '-'} -> {r['service'] or '-'} "
            f"status={r['status']} {r['error']}{label}".rstrip()
        )
    say(report["name_map"])
    say(report["summary"])
    print(json.dumps(report, indent=2))
    return exit_code(report)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "--profile",
        help="CLI profile: the live admission check, or --deployed's auth "
        "(omit both for static checks only)",
    )
    ap.add_argument(
        "--floor", action="store_true", help="also run the claims floor (live)"
    )
    ap.add_argument(
        "--deployed",
        metavar="TARGET",
        help="probe every destination of TARGET's deployed services",
    )
    ap.add_argument("--catalog", help="--deployed: the target's catalog")
    ap.add_argument("--schema", help="--deployed: the target's schema")
    args = ap.parse_args()

    if args.deployed:
        return deployed_probe(args)

    path = services_file()
    tiers = load_tiers(path)
    print(f"probe: {path.relative_to(REPO_ROOT)} ({', '.join(sorted(tiers))})")
    problems = static_problems(tiers)
    for p in problems:
        print(f"probe: FAIL (static) {p}")
    if not args.profile:
        print("probe: static checks only; pass --profile to probe the gateway")
        return 1 if problems else 0

    name_map, map_errors, map_notes = read_name_map(
        system_ai_lister(_workspace_client(args.profile))
    )
    for line in map_errors:
        print(f"probe: FAIL {line}")
    for line in map_notes:
        print(f"probe: note {line}")
    failed = live_checks(args.profile, tiers, name_map, with_floor=args.floor)
    return 1 if problems or failed or map_errors else 0


def run_as_script() -> None:
    """The entry point: exit only with a non-zero code.

    The daily job task is a spark_python_task, and its IPython runner counts any
    SystemExit as a failed run, SystemExit(0) included: a probe with 11 PASS, 0
    WARN, 0 FAIL failed its task that way.
    A clean run returns; a FAIL still exits 1, for CD's subprocess and the task.
    """
    rc = main()
    if rc:
        sys.exit(rc)


if __name__ == "__main__":
    run_as_script()

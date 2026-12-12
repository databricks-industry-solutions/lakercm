"""Unit tests for scripts/probe_tier_destinations.py.

Run from the repo root (stdlib unittest, matching the other script suites):

  python3 -m unittest scripts.tests.test_probe_tier_destinations

The live calls need a workspace, so these cover the static rules (against the
committed roster and deliberately broken copies of it), the claims-floor
grader, and the destination probe against a fake openai client: the
request it sends, the class each outcome gets, the retry, the total bound, and
the destination list it reads from a deployed service.
"""

from __future__ import annotations

import contextlib
import copy
import io
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

_SCRIPTS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

import openai  # noqa: E402
import yaml  # noqa: E402

try:  # the HTTP package openai's exceptions are built on
    import httpx2 as _http  # noqa: E402
except ImportError:  # pragma: no cover - older openai releases use httpx
    import httpx as _http  # noqa: E402

import probe_tier_destinations as P  # noqa: E402


def _doc():
    return yaml.safe_load(P.services_file().read_text())


def _routing(doc, tier):
    for svc in P.tier_services(doc).values():
        if svc["model_service_id"] == P.SERVICE_PREFIX + tier:
            return svc["config"]["routing"]
    raise KeyError(tier)


class CommittedRoster(unittest.TestCase):
    def test_the_tiers_are_declared_for_dev_only(self):
        # The bundle deploys top-level resources to prod too, and prod's tiers
        # wait on the routing eval.
        doc = _doc()
        self.assertNotIn("resources", doc)
        self.assertEqual(set(doc["targets"]), {"dev"})

    # The convention is one fallback per tier (model_services.yml, "80% / 20% /
    # fallback"). LOW is the one named exception, pinned at ZERO: its fallback,
    # DeepSeek V4 Flash (0731), was retired for pay-per-token on 2026-11-05
    # (Databricks retired-models policy), and it never fired, so nothing showed
    # it dead. A checked replacement waits for the proven call form.
    # Adding one back has to change this line on purpose.
    FALLBACKS_PER_TIER = {"low": 0, "med": 1, "high": 1}

    def test_three_tiers_each_with_arms_and_one_fallback(self):
        tiers = P.parse_tiers(_doc())
        self.assertEqual(set(tiers), {"low", "med", "high"})
        for tier, t in tiers.items():
            self.assertGreaterEqual(len(t["arms"]), 1, tier)
            self.assertEqual(len(t["fallback"]), self.FALLBACKS_PER_TIER[tier], tier)

    def test_committed_roster_passes_the_static_rules(self):
        self.assertEqual(P.static_problems(P.parse_tiers(_doc())), [])

    def test_every_tier_has_an_effort_and_a_cap(self):
        self.assertEqual(set(P.tier_efforts()), {"low", "med", "high"})
        caps = P.tier_caps()
        self.assertEqual(set(caps), {"low", "med", "high"})
        self.assertTrue(all(cap > 0 for cap in caps.values()), caps)

    def test_the_caps_rise_with_the_tier(self):
        # Reasoning shares the cap on the responses API, so a higher-effort tier
        # needs at least as much room (tier high ran out at a flat 2000).
        caps = P.tier_caps()
        self.assertLessEqual(caps["low"], caps["med"])
        self.assertLessEqual(caps["med"], caps["high"])

    def test_a_non_positive_cap_is_refused(self):
        doc = yaml.safe_load(P.VARIABLES.read_text())
        doc["variables"]["agent_max_tokens_med"]["default"] = "0"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "variables.yml"
            path.write_text(yaml.safe_dump(doc))
            with self.assertRaises(ValueError):
                P.tier_caps(path)


class BrokenRosters(unittest.TestCase):
    def test_fallback_sharing_a_provider_with_an_arm_is_flagged(self):
        doc = copy.deepcopy(_doc())
        routing = _routing(doc, "high")
        arm = routing["destinations"][0]["name"]
        routing["fallback"]["destinations"][0].update(
            name=arm, pay_per_token_config={"model": f"models/{arm}"}
        )
        problems = P.static_problems(P.parse_tiers(doc))
        self.assertTrue(any("shares provider" in p for p in problems), problems)

    def test_split_that_does_not_sum_to_100_is_flagged(self):
        doc = copy.deepcopy(_doc())
        _routing(doc, "med")["destinations"][0]["traffic_percentage"] += 1
        problems = P.static_problems(P.parse_tiers(doc))
        self.assertTrue(any("not 100%" in p for p in problems), problems)

    def test_name_and_model_mismatch_is_flagged(self):
        doc = copy.deepcopy(_doc())
        dest = _routing(doc, "low")["destinations"][0]
        dest["pay_per_token_config"]["model"] = "models/system.ai.databricks-other"
        problems = P.static_problems(P.parse_tiers(doc))
        self.assertTrue(any("points at model" in p for p in problems), problems)

    def test_a_model_in_two_tiers_is_flagged(self):
        doc = copy.deepcopy(_doc())
        low_arm = _routing(doc, "low")["destinations"][0]["name"]
        _routing(doc, "high")["fallback"]["destinations"][0].update(
            name=low_arm, pay_per_token_config={"model": f"models/{low_arm}"}
        )
        problems = P.static_problems(P.parse_tiers(doc))
        self.assertTrue(any("more than one tier" in p for p in problems), problems)

    def test_provider_families(self):
        self.assertEqual(P.provider("databricks-gpt-6-luna"), "OpenAI")
        self.assertEqual(P.provider("databricks-claude-opus-5-5"), "Anthropic")
        self.assertEqual(P.provider("databricks-glm-5-3-flash"), "Zhipu")
        self.assertEqual(P.provider("databricks-kimi-k3"), "Moonshot")


class FloorGrader(unittest.TestCase):
    RIGHT = (
        '{"codes_match": false, "denial_code": "CO-50", "eob_code": "CO-197", '
        '"appeal_deadline": "2027-01-30"}'
    )

    def test_expected_answers_match_the_arithmetic(self):
        allowed = 3 * 140 + 3 * 85 * 0.8 + 410 * 0.65
        self.assertAlmostEqual(P.FLOOR_ANSWERS["coinsurance"], allowed * 0.10)
        owed = 500 + (1240 + 312.50 + 87.25 - 500) * 0.20
        self.assertAlmostEqual(P.FLOOR_ANSWERS["oop-cap"], min(owed, 600.00))
        allowed = 2380 * 0.58
        copay = 35 + (allowed - 35) * 0.15
        self.assertAlmostEqual(P.FLOOR_ANSWERS["copay"], round(copay, 2))

    def test_the_right_json_passes_even_in_a_code_fence(self):
        self.assertTrue(P.grade("codes+deadline", self.RIGHT)[0])
        self.assertTrue(P.grade("codes+deadline", f"```json\n{self.RIGHT}\n```")[0])

    def test_codes_are_compared_by_group_and_number(self):
        carc = self.RIGHT.replace('"CO-50"', '"CARC CO-50"')
        self.assertTrue(P.grade("codes+deadline", carc)[0])
        self.assertTrue(P.grade("codes+deadline", carc.replace("CO-197", "co 197"))[0])
        self.assertFalse(P.grade("codes+deadline", carc.replace("CO-197", "CO-50"))[0])

    def test_a_wrong_field_fails(self):
        wrong = self.RIGHT.replace("2027-01-30", "2026-10-31")
        self.assertFalse(P.grade("codes+deadline", wrong)[0])
        wrong = self.RIGHT.replace("false", "true")
        self.assertFalse(P.grade("codes+deadline", wrong)[0])
        self.assertFalse(P.grade("codes+deadline", "The codes do not match.")[0])

    def test_numbers_are_exact_to_the_cent(self):
        self.assertTrue(P.grade("coinsurance", "$89.05")[0])
        self.assertFalse(P.grade("coinsurance", "89.00")[0])
        self.assertTrue(P.grade("oop-cap", "The member owes $600.00.")[0])
        self.assertFalse(P.grade("oop-cap", "727.95")[0])
        self.assertTrue(P.grade("copay", "236.81")[0])
        self.assertFalse(P.grade("copay", "no idea")[0])


# ---- The destination probe -------------------------------------------

_REQUEST = _http.Request("POST", "https://ws.test/ai-gateway/mlflow/v1/responses")


def _status(code: int, message: str = "") -> openai.APIStatusError:
    return openai.APIStatusError(
        message or f"Error code: {code}",
        response=_http.Response(code, request=_REQUEST),
        body=None,
    )


def _ok(
    status: str | None = "completed",
    model: str = "served-model",
    rid: str = "resp_1",
    error=None,
):
    return SimpleNamespace(status=status, model=model, id=rid, error=error)


class FakeClock:
    """A monotonic clock the test moves by hand (a slow call, a late wake)."""

    def __init__(self, now: float = 0.0):
        self.now = now

    def __call__(self) -> float:
        return self.now


class FakeResponses:
    """`client.responses` with a script per service: each call takes the next
    outcome (the last one repeats). An outcome is a response, an exception to
    raise, or a callable that returns or raises one."""

    def __init__(self, script: dict):
        self.script = {k: list(v) for k, v in script.items()}
        self.calls: list[dict] = []
        self._lock = threading.Lock()

    def create(self, **kwargs):
        with self._lock:
            self.calls.append(kwargs)
            queue = self.script[kwargs["model"]]
            outcome = queue.pop(0) if len(queue) > 1 else queue[0]
        if callable(outcome) and not isinstance(outcome, BaseException):
            outcome = outcome()
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


class FakeClient:
    def __init__(self, script: dict):
        self.responses = FakeResponses(script)


def _ref(model: str) -> str:
    return f"models/system.ai.databricks-{model}"


def _svc(model: str) -> str:
    """A stand-in service name. The real map is decided by the probe."""
    return f"probe.test.{model}"


def _dests(*models: str) -> list[dict]:
    return [
        {"model_ref": _ref(m), "name": f"system.ai.databricks-{m}", "roles": ["t:arm"]}
        for m in models
    ]


def _map(*models: str) -> dict[str, str]:
    return {_ref(m): _svc(m) for m in models}


def _run(script: dict, models: tuple, *, mapped=None, **kwargs):
    """run_probe on a fake client with no real waiting; returns (report, client, sleeps)."""
    client = FakeClient({_svc(m): outcomes for m, outcomes in script.items()})
    sleeps: list[float] = []
    report = P.run_probe(
        client,
        _dests(*models),
        _map(*(models if mapped is None else mapped)),
        sleep=sleeps.append,
        **kwargs,
    )
    return report, client, sleeps


def _by_model(report: dict) -> dict[str, dict]:
    return {
        r["model_ref"].removeprefix("models/system.ai.databricks-"): r
        for r in report["destinations"]
    }


class ProbeRequest(unittest.TestCase):
    def test_the_body_is_fixed_and_minimal(self):
        report, client, _ = _run({"gpt-5-6-sol": [_ok()]}, ("gpt-5-6-sol",))
        self.assertEqual(report["counts"]["PASS"], 1)
        (call,) = client.responses.calls
        timeout = call.pop("timeout")
        self.assertLessEqual(timeout, 60)
        headers = call.pop("extra_headers")
        self.assertEqual(
            call,
            {
                "model": _svc("gpt-5-6-sol"),
                "input": "Reply with OK.",
                "max_output_tokens": 64,
            },
        )
        # No tools, reasoning or temperature: a provider that rejects the
        # minimal body would FAIL every arm it serves (400 is a FAIL).
        self.assertEqual(
            {k.lower(): v for k, v in headers.items()},
            {
                "databricks-ai-gateway-request-tags": json.dumps(
                    {"source": "w10b-probe"}
                )
            },
        )

    def test_the_client_does_not_retry_on_its_own(self):
        client = P.make_client("https://ws.test/", "not-a-real-token")
        self.assertEqual(client.max_retries, 0)
        self.assertEqual(client.timeout, 60)
        self.assertEqual(str(client.base_url), "https://ws.test/ai-gateway/mlflow/v1/")

    def test_the_post_never_names_a_legacy_endpoint(self):
        # databricks-<M> answers "no longer available": the probe posts the
        # service from the name map, never a name derived from the destination.
        report, client, _ = _run({"kimi-k3": [_ok()]}, ("kimi-k3",))
        (call,) = client.responses.calls
        self.assertFalse(call["model"].startswith("databricks-"), call["model"])


class ProbeClasses(unittest.TestCase):
    def test_200_completed_passes_with_the_served_model_and_id(self):
        report, _, sleeps = _run(
            {"opus-5": [_ok("completed", "claude-opus-5-20261101", "resp_9")]},
            ("opus-5",),
        )
        (r,) = report["destinations"]
        self.assertEqual((r["class"], r["status"]), ("PASS", 200))
        self.assertEqual(r["response_model"], "claude-opus-5-20261101")
        self.assertEqual(r["response_id"], "resp_9")
        self.assertEqual((r["attempts"], sleeps), (1, []))
        self.assertEqual(P.exit_code(report), 0)

    def test_200_incomplete_passes(self):
        # 64 tokens can run out on a reasoning model; it was still reached.
        report, _, _ = _run({"glm-5-3": [_ok("incomplete")]}, ("glm-5-3",))
        self.assertEqual(report["destinations"][0]["class"], "PASS")

    def test_400_fails_without_a_retry(self):
        # The retirement arrived as a 400 ("This endpoint ... is deprecated").
        report, _, sleeps = _run(
            {"opus-5": [_ok()], "glm-5-3": [_status(400, "endpoint is deprecated")]},
            ("opus-5", "glm-5-3"),
        )
        r = _by_model(report)["glm-5-3"]
        self.assertEqual((r["class"], r["status"], r["attempts"]), ("FAIL", 400, 1))
        self.assertIn("deprecated", r["error"])
        self.assertEqual(sleeps, [])
        self.assertEqual(P.exit_code(report), 1)

    def test_403_fails(self):
        report, _, _ = _run(
            {"opus-5": [_ok()], "kimi-k3": [_status(403)]}, ("opus-5", "kimi-k3")
        )
        r = _by_model(report)["kimi-k3"]
        self.assertEqual((r["class"], r["status"]), ("FAIL", 403))
        self.assertNotIn("label", r)
        self.assertEqual(P.exit_code(report), 1)

    def test_404_fails(self):
        # A retired model answers 404 "Pay-per-token for this model is disabled".
        report, _, _ = _run(
            {
                "opus-5": [_ok()],
                "kimi-k3": [_status(404, "Pay-per-token ... disabled")],
            },
            ("opus-5", "kimi-k3"),
        )
        r = _by_model(report)["kimi-k3"]
        self.assertEqual((r["class"], r["status"]), ("FAIL", 404))
        self.assertNotIn("label", r)

    def test_another_4xx_fails(self):
        report, _, _ = _run(
            {"opus-5": [_ok()], "kimi-k3": [_status(422)]}, ("opus-5", "kimi-k3")
        )
        self.assertEqual(_by_model(report)["kimi-k3"]["class"], "FAIL")

    def test_401_fails_as_the_probe_identity(self):
        report, _, sleeps = _run(
            {"opus-5": [_ok()], "kimi-k3": [_status(401)]}, ("opus-5", "kimi-k3")
        )
        r = _by_model(report)["kimi-k3"]
        self.assertEqual((r["class"], r["status"]), ("FAIL", 401))
        self.assertEqual(r["label"], P.IDENTITY_LABEL)
        self.assertEqual(sleeps, [])

    def test_a_lone_401_still_gets_the_identity_label(self):
        report, _, _ = _run({"kimi-k3": [_status(401)]}, ("kimi-k3",))
        r = report["destinations"][0]
        self.assertEqual((r["class"], r["label"]), ("FAIL", P.IDENTITY_LABEL))

    def test_one_destination_403_is_a_plain_fail(self):
        # One mapped destination's 403 is that destination's FAIL, not the
        # probe's identity: the label needs at least 2.
        for code in (403, 404):
            with self.subTest(code=code):
                report, _, _ = _run({"kimi-k3": [_status(code)]}, ("kimi-k3",))
                r = report["destinations"][0]
                self.assertEqual((r["class"], r["status"]), ("FAIL", code))
                self.assertNotIn("label", r)
                self.assertNotIn(P.IDENTITY_LABEL, report["summary"])
                # Mapped, so not the "no 1:1 service" hint either.
                self.assertNotIn(P.NO_SERVICE_HINT, report["summary"])
                self.assertEqual(P.exit_code(report), 1)

    def test_two_destinations_403_and_404_get_the_identity_label(self):
        report, _, _ = _run(
            {"opus-5": [_status(403)], "kimi-k3": [_status(404)]},
            ("opus-5", "kimi-k3"),
        )
        for r in report["destinations"]:
            self.assertEqual(r["label"], P.IDENTITY_LABEL)

    def test_every_destination_404_fails_as_the_probe_identity(self):
        models = ("opus-5", "gpt-5-6-sol", "glm-5-3")
        report, _, _ = _run(
            {
                "opus-5": [_status(404)],
                "gpt-5-6-sol": [_status(403)],
                "glm-5-3": [_status(404)],
            },
            models,
        )
        for r in report["destinations"]:
            self.assertEqual(r["class"], "FAIL")
            self.assertEqual(r["label"], P.IDENTITY_LABEL)
        self.assertIn(P.IDENTITY_LABEL, report["summary"])
        self.assertEqual(P.exit_code(report), 1)

    def test_429_then_200_passes_after_one_retry_30s_later(self):
        report, client, sleeps = _run(
            {"gpt-5-6-sol": [_status(429), _ok()]}, ("gpt-5-6-sol",)
        )
        r = report["destinations"][0]
        self.assertEqual((r["class"], r["status"], r["attempts"]), ("PASS", 200, 2))
        self.assertEqual(r["first_status"], 429)
        self.assertEqual(sleeps, [30])
        self.assertEqual(len(client.responses.calls), 2)

    def test_429_twice_warns_and_exits_0(self):
        report, client, sleeps = _run({"gpt-5-6-sol": [_status(429)]}, ("gpt-5-6-sol",))
        r = report["destinations"][0]
        self.assertEqual((r["class"], r["status"], r["attempts"]), ("WARN", 429, 2))
        self.assertEqual(len(client.responses.calls), 2)
        self.assertEqual(P.exit_code(report), 0)

    def test_429_then_404_fails(self):
        report, _, _ = _run(
            {"opus-5": [_ok()], "kimi-k3": [_status(429), _status(404)]},
            ("opus-5", "kimi-k3"),
        )
        self.assertEqual(_by_model(report)["kimi-k3"]["class"], "FAIL")

    def test_503_warns_after_a_retry(self):
        report, _, sleeps = _run({"glm-5-3": [_status(503)]}, ("glm-5-3",))
        r = report["destinations"][0]
        self.assertEqual((r["class"], r["status"], r["attempts"]), ("WARN", 503, 2))
        self.assertEqual(sleeps, [30])

    def test_408_warns(self):
        report, _, _ = _run({"glm-5-3": [_status(408)]}, ("glm-5-3",))
        self.assertEqual(report["destinations"][0]["class"], "WARN")

    def test_a_timeout_warns_after_a_retry(self):
        report, _, _ = _run(
            {"glm-5-3": [openai.APITimeoutError(request=_REQUEST)]}, ("glm-5-3",)
        )
        r = report["destinations"][0]
        self.assertEqual((r["class"], r["attempts"]), ("WARN", 2))
        self.assertIn("timeout", r["error"])

    def test_a_connection_error_warns_after_a_retry(self):
        report, _, sleeps = _run(
            {"glm-5-3": [openai.APIConnectionError(request=_REQUEST)]}, ("glm-5-3",)
        )
        r = report["destinations"][0]
        self.assertEqual((r["class"], r["status"], r["attempts"]), ("WARN", None, 2))
        self.assertIn("connection", r["error"])
        self.assertEqual(sleeps, [30])
        self.assertEqual(P.exit_code(report), 0)

    def test_a_connection_error_then_200_passes(self):
        report, _, _ = _run(
            {"glm-5-3": [openai.APIConnectionError(request=_REQUEST), _ok()]},
            ("glm-5-3",),
        )
        self.assertEqual(report["destinations"][0]["class"], "PASS")

    def test_any_other_exception_is_a_fail_row(self):
        report, _, _ = _run({"glm-5-3": [ValueError("bad JSON")]}, ("glm-5-3",))
        r = report["destinations"][0]
        self.assertEqual((r["class"], r["attempts"]), ("FAIL", 1))
        self.assertIn("ValueError", r["error"])

    def test_an_unlisted_destination_fails_without_a_call(self):
        report, client, _ = _run(
            {"opus-5": [_ok()]}, ("opus-5", "deepseek-v4-1-flash"), mapped=("opus-5",)
        )
        r = _by_model(report)["deepseek-v4-1-flash"]
        self.assertEqual(r["class"], "FAIL")
        self.assertIsNone(r["service"])
        # The error wording, with the model ref.
        self.assertEqual(
            r["error"], f"no 1:1 service for {_ref('deepseek-v4-1-flash')}"
        )
        self.assertNotIn("label", r)
        self.assertEqual([c["model"] for c in client.responses.calls], [_svc("opus-5")])
        self.assertEqual(P.exit_code(report), 1)

    def _step0(self, model: str, response):
        """One call to the model's own system.ai service, as the first probe did."""
        client = FakeClient({f"system.ai.{model}": [response]})
        sleeps: list[float] = []
        report = P.run_probe(
            client,
            _dests(model),
            {_ref(model): f"system.ai.{model}"},
            sleep=sleeps.append,
        )
        (r,) = report["destinations"]
        return r, client, sleeps

    def test_a_glm_style_200_incomplete_with_a_bare_name_passes(self):
        # glm-5-3 spends the 64-token cap and answers status
        # incomplete, echoing "glm-5-3", not "system.ai.glm-5-3".
        r, client, sleeps = self._step0("glm-5-3", _ok("incomplete", "glm-5-3"))
        self.assertEqual((r["class"], r["status"], r["attempts"]), ("PASS", 200, 1))
        self.assertEqual(
            (r["service"], r["response_status"], r["response_model"]),
            ("system.ai.glm-5-3", "incomplete", "glm-5-3"),
        )
        self.assertEqual((sleeps, len(client.responses.calls)), ([], 1))

    def test_a_bare_name_echo_on_a_completed_200_passes(self):
        # kimi-k3 completes, also with a bare name: never compared to the service.
        r, _, _ = self._step0("kimi-k3", _ok("completed", "kimi-k3"))
        self.assertEqual((r["class"], r["response_model"]), ("PASS", "kimi-k3"))
        self.assertNotEqual(r["response_model"], r["service"])

    def test_a_200_with_no_status_passes(self):
        # Response.status is optional: a provider that leaves it out
        # would otherwise WARN on every run.
        report, client, sleeps = _run({"glm-5-3": [_ok(None)]}, ("glm-5-3",))
        r = report["destinations"][0]
        self.assertEqual((r["class"], r["status"], r["attempts"]), ("PASS", 200, 1))
        self.assertIn("response_status", r)
        self.assertIsNone(r["response_status"])
        self.assertEqual((sleeps, len(client.responses.calls)), ([], 1))
        self.assertEqual(P.exit_code(report), 0)

    def test_a_200_failed_then_completed_passes_after_one_retry(self):
        report, client, sleeps = _run(
            {"glm-5-3": [_ok("failed"), _ok("completed")]}, ("glm-5-3",)
        )
        r = report["destinations"][0]
        self.assertEqual((r["class"], r["status"], r["attempts"]), ("PASS", 200, 2))
        self.assertEqual(r["first_status"], 200)
        self.assertEqual((sleeps, len(client.responses.calls)), ([30], 2))

    def test_a_200_failed_twice_warns_with_the_error_code(self):
        failed = _ok(
            "failed",
            error=SimpleNamespace(code="server_error", message="upstream overloaded"),
        )
        report, client, sleeps = _run({"glm-5-3": [failed]}, ("glm-5-3",))
        r = report["destinations"][0]
        self.assertEqual((r["class"], r["status"], r["attempts"]), ("WARN", 200, 2))
        self.assertEqual(r["response_status"], "failed")
        self.assertIn("'failed'", r["error"])
        self.assertIn("server_error", r["error"])
        self.assertLessEqual(len(r["error"]), 160)
        self.assertEqual((sleeps, len(client.responses.calls)), ([30], 2))
        self.assertEqual(P.exit_code(report), 0)

    def test_every_not_done_status_is_in_the_warn_family(self):
        for status in ("failed", "cancelled", "queued", "in_progress"):
            with self.subTest(status=status):
                report, client, _ = _run({"glm-5-3": [_ok(status)]}, ("glm-5-3",))
                r = report["destinations"][0]
                self.assertEqual((r["class"], r["attempts"]), ("WARN", 2))
                self.assertIn(status, r["error"])

    def test_a_status_the_api_does_not_define_fails(self):
        report, _, sleeps = _run({"glm-5-3": [_ok("bogus")]}, ("glm-5-3",))
        r = report["destinations"][0]
        self.assertEqual((r["class"], r["status"], r["attempts"]), ("FAIL", 200, 1))
        self.assertIn("bogus", r["error"])
        self.assertEqual(sleeps, [])

    def test_the_error_is_cut_to_160_characters(self):
        report, _, _ = _run(
            {"opus-5": [_ok()], "kimi-k3": [_status(404, "x" * 500)]},
            ("opus-5", "kimi-k3"),
        )
        self.assertLessEqual(len(_by_model(report)["kimi-k3"]["error"]), 160)

    def test_counts_and_warn_only_exit_0(self):
        report, _, _ = _run(
            {"opus-5": [_ok()], "glm-5-3": [_status(503)]}, ("opus-5", "glm-5-3")
        )
        self.assertEqual(report["counts"], {"PASS": 1, "WARN": 1, "FAIL": 0})
        self.assertEqual(P.exit_code(report), 0)


class ProbeBound(unittest.TestCase):
    def setUp(self):
        self.release = threading.Event()

    def tearDown(self):
        self.release.set()  # let the parked fake calls finish

    def test_the_calls_run_in_parallel(self):
        # Serial calls would each wait out the barrier and break it.
        models = ("opus-5", "gpt-5-6-sol", "glm-5-3", "kimi-k3")
        barrier = threading.Barrier(len(models), timeout=5)

        def meet():
            barrier.wait()
            return _ok()

        report, _, _ = _run({m: [meet] for m in models}, models)
        self.assertEqual(report["counts"]["PASS"], len(models), report)

    def test_a_call_still_running_at_the_bound_warns(self):
        def hang():
            self.release.wait(10)
            return _ok()

        started = time.monotonic()
        report, _, _ = _run(
            {"opus-5": [_ok()], "glm-5-3": [hang]}, ("opus-5", "glm-5-3"), bound=0.3
        )
        self.assertLess(time.monotonic() - started, 3)
        r = _by_model(report)["glm-5-3"]
        self.assertEqual(r["class"], "WARN")
        self.assertIn("bound", r["error"])
        self.assertEqual(_by_model(report)["opus-5"]["class"], "PASS")
        self.assertEqual(P.exit_code(report), 0)

    def test_no_retry_when_the_bound_leaves_no_room(self):
        report, client, sleeps = _run(
            {"glm-5-3": [_status(429), _ok()]}, ("glm-5-3",), bound=5, retry_delay=30
        )
        r = report["destinations"][0]
        self.assertEqual((r["class"], r["status"], r["attempts"]), ("WARN", 429, 1))
        self.assertTrue(r["error"].startswith("no time to retry"), r["error"])
        self.assertEqual(sleeps, [])
        self.assertEqual(len(client.responses.calls), 1)

    def test_a_retry_needs_10s_left_after_its_wait(self):
        # The fake sleep doesn't advance the clock: with a 30 s wait, a 35 s
        # bound leaves under 10 s for the retry (skip), a 45 s bound over (retry).
        report, client, sleeps = _run(
            {"glm-5-3": [_status(503), _ok()]}, ("glm-5-3",), bound=35, retry_delay=30
        )
        self.assertEqual(report["destinations"][0]["class"], "WARN")
        self.assertEqual((sleeps, len(client.responses.calls)), ([], 1))
        report, client, sleeps = _run(
            {"glm-5-3": [_status(503), _ok()]}, ("glm-5-3",), bound=45, retry_delay=30
        )
        self.assertEqual(report["destinations"][0]["class"], "PASS")
        self.assertEqual((sleeps, len(client.responses.calls)), ([30], 2))

    def test_each_call_timeout_is_capped_by_the_time_left(self):
        report, client, _ = _run({"glm-5-3": [_ok()]}, ("glm-5-3",), bound=20)
        (call,) = client.responses.calls
        self.assertLessEqual(call["timeout"], 20)
        report, client, _ = _run({"glm-5-3": [_ok()]}, ("glm-5-3",))
        (call,) = client.responses.calls
        self.assertEqual(round(call["timeout"]), 60)

    # The retry check used to run before the wait only, so a late wake
    # started a call at 111 s and 121 s of a 120 s bound, and a 1 s floor
    # gave a call with 0.25 s left a 1 s timeout.
    def _late_wake(self, wake_at: float):
        """A 429 that took 80 s (40 s left: the retry passes the pre-wait check),
        then a 30 s wait that wakes at `wake_at` on a 120 s deadline."""
        clock, sleeps = FakeClock(0.0), []

        def slow_429():
            clock.now = 80.0
            return _status(429)

        def sleep(seconds):
            sleeps.append(seconds)
            clock.now = wake_at

        client = FakeClient({_svc("glm-5-3"): [slow_429, _ok()]})
        r = P.probe_destination(
            client,
            _svc("glm-5-3"),
            deadline=120.0,
            retry_delay=30,
            sleep=sleep,
            clock=clock,
        )
        return r, client, sleeps

    def test_a_late_wake_with_under_10s_left_makes_no_request(self):
        for wake_at in (111.0, 121.0):
            with self.subTest(wake_at=wake_at):
                r, client, sleeps = self._late_wake(wake_at)
                self.assertEqual(sleeps, [30])
                self.assertEqual(len(client.responses.calls), 1)
                self.assertEqual(
                    (r["class"], r["status"], r["attempts"]), ("WARN", 429, 1)
                )
                self.assertTrue(r["error"].startswith("no time to retry"), r["error"])
                self.assertIn("429", r["error"])

    def test_a_wake_with_exactly_10s_left_retries_with_a_10s_timeout(self):
        r, client, _ = self._late_wake(110.0)
        self.assertEqual((r["class"], r["attempts"]), ("PASS", 2))
        self.assertEqual([c["timeout"] for c in client.responses.calls], [60, 10.0])

    def test_a_call_with_a_quarter_second_left_gets_that_timeout(self):
        client = FakeClient({_svc("glm-5-3"): [_status(429)]})
        sleeps: list[float] = []
        r = P.probe_destination(
            client,
            _svc("glm-5-3"),
            deadline=120.0,
            retry_delay=30,
            sleep=sleeps.append,
            clock=FakeClock(119.75),
        )
        (call,) = client.responses.calls
        self.assertLessEqual(call["timeout"], 0.25)
        self.assertEqual(call["timeout"], 0.25)
        self.assertEqual((r["class"], r["attempts"], sleeps), ("WARN", 1, []))

    def test_no_request_starts_once_the_bound_is_spent(self):
        for now in (120.0, 121.0):
            with self.subTest(now=now):
                client = FakeClient({_svc("glm-5-3"): [_ok()]})
                r = P.probe_destination(
                    client,
                    _svc("glm-5-3"),
                    deadline=120.0,
                    retry_delay=30,
                    sleep=lambda s: None,
                    clock=FakeClock(now),
                )
                self.assertEqual(client.responses.calls, [])
                self.assertEqual((r["class"], r["attempts"]), ("WARN", 0))
                self.assertIn("bound", r["error"])

    def test_run_probe_checks_the_wait_on_its_clock(self):
        # The same late wake through run_probe: the clock reaches the thread.
        clock = FakeClock(0.0)

        def slow_429():
            clock.now = 80.0
            return _status(429)

        def sleep(seconds):
            clock.now = 111.0

        client = FakeClient({_svc("glm-5-3"): [slow_429, _ok()]})
        report = P.run_probe(
            client, _dests("glm-5-3"), _map("glm-5-3"), sleep=sleep, clock=clock
        )
        r = report["destinations"][0]
        self.assertEqual((r["class"], r["attempts"]), ("WARN", 1))
        self.assertTrue(r["error"].startswith("no time to retry"), r["error"])
        self.assertEqual(len(client.responses.calls), 1)

    def test_the_defaults_are_the_spec(self):
        self.assertEqual(P.PROBE_BOUND_S, 120)
        self.assertEqual(P.PROBE_RETRY_DELAY_S, 30)
        self.assertEqual(P.PROBE_RETRY_MIN_LEFT_S, 10)
        self.assertEqual(P.PROBE_TIMEOUT_S, 60)
        # The body lives in one constant, and the request is that plus `model`.
        self.assertEqual(
            P.PROBE_BODY, {"input": "Reply with OK.", "max_output_tokens": 64}
        )
        request = P.probe_request("system.ai.x")
        request.pop("extra_headers")
        self.assertEqual(request, {"model": "system.ai.x", **P.PROBE_BODY})


# Deployed get-model-service shapes (ModelService.as_dict()): fallbacks carry
# no traffic_percentage, and there's no model_service_id, only `name`.
def _dest(model: str, pct: int | None = None) -> dict:
    d = {
        "destination_type": "DESTINATION_TYPE_PAY_PER_TOKEN_FOUNDATION_MODEL",
        "name": f"system.ai.databricks-{model}",
        "pay_per_token_config": {"model": _ref(model)},
    }
    if pct is not None:
        d["traffic_percentage"] = pct
    return d


def _deployed(sid: str, arms: list, fallback: list, schema: str = "c.s") -> dict:
    routing = {"destinations": arms}
    if fallback:
        routing["fallback"] = {"destinations": fallback}
    return {"name": f"model-services/{schema}.{sid}", "config": {"routing": routing}}


BLEND = _deployed(
    "lakercm-agent-llm",
    [
        _dest("claude-opus-5", 25),
        _dest("gpt-5-6-sol", 25),
        _dest("glm-5-3", 25),
        _dest("kimi-k3", 25),
    ],
    [_dest("claude-opus-5"), _dest("gpt-5-6-sol")],
)


class DeployedDestinations(unittest.TestCase):
    def test_fallbacks_are_probed_and_duplicates_collapse(self):
        tiers = P.parse_tiers(P.deployed_doc({"lakercm-agent-llm": BLEND}))
        dests, skipped = P.destinations(tiers)
        self.assertEqual(skipped, [])
        self.assertEqual(
            [d["model_ref"] for d in dests],
            [
                _ref("claude-opus-5"),
                _ref("gpt-5-6-sol"),
                _ref("glm-5-3"),
                _ref("kimi-k3"),
            ],
        )
        roles = {d["model_ref"]: d["roles"] for d in dests}
        self.assertEqual(
            roles[_ref("claude-opus-5")],
            ["lakercm-agent-llm:arm", "lakercm-agent-llm:fallback"],
        )
        self.assertEqual(
            roles[_ref("gpt-5-6-sol")],
            ["lakercm-agent-llm:arm", "lakercm-agent-llm:fallback"],
        )

    def test_a_fallback_only_model_gets_its_own_call(self):
        med = _deployed(
            "lakercm-agent-llm-med",
            [_dest("gpt-6-sol", 80), _dest("kimi-k3", 20)],
            [_dest("gemini-3-8-flash")],
        )
        tiers = P.parse_tiers(
            P.deployed_doc({"lakercm-agent-llm": BLEND, "lakercm-agent-llm-med": med})
        )
        dests, _ = P.destinations(tiers)
        refs = [d["model_ref"] for d in dests]
        self.assertEqual(len(refs), len(set(refs)))
        self.assertIn(_ref("gemini-3-8-flash"), refs)
        kimi = next(d for d in dests if d["model_ref"] == _ref("kimi-k3"))
        self.assertEqual(
            kimi["roles"], ["lakercm-agent-llm:arm", "lakercm-agent-llm-med:arm"]
        )
        name_map = {
            r: _svc(r.removeprefix("models/system.ai.databricks-")) for r in refs
        }
        client = FakeClient({svc: [_ok()] for svc in name_map.values()})
        report = P.run_probe(client, dests, name_map, sleep=lambda s: None)
        called = sorted(c["model"] for c in client.responses.calls)
        self.assertEqual(called, sorted(name_map.values()))
        self.assertEqual(report["counts"]["PASS"], len(refs))

    def test_a_non_pay_per_token_destination_is_skipped_with_a_note(self):
        blend = copy.deepcopy(BLEND)
        blend["config"]["routing"]["destinations"].append(
            {
                "destination_type": "DESTINATION_TYPE_EXTERNAL_FOUNDATION_MODEL",
                "name": "my-external",
                "traffic_percentage": 0,
                "external_model_config": {"model_provider_service": "x"},
            }
        )
        dests, skipped = P.destinations(
            P.parse_tiers(P.deployed_doc({"lakercm-agent-llm": blend}))
        )
        self.assertEqual(len(dests), 4)
        self.assertEqual(len(skipped), 1)
        self.assertIn("my-external", skipped[0])

    def test_a_service_with_no_destination_to_call_is_nothing_to_probe(self):
        external = {
            "destination_type": "DESTINATION_TYPE_EXTERNAL_FOUNDATION_MODEL",
            "name": "my-external",
            "external_model_config": {"model_provider_service": "x"},
        }
        cases = {
            "no config": {"name": "model-services/c.s.x"},
            "empty config": {"name": "model-services/c.s.x", "config": {}},
            "empty routing": {"config": {"routing": {}}},
            "every destination skipped": _deployed("x", [external], []),
        }
        for case, svc in cases.items():
            with self.subTest(case=case):
                tiers = P.parse_tiers(
                    P.deployed_doc(
                        {"lakercm-agent-llm": BLEND, "lakercm-agent-llm-low": svc}
                    )
                )
                self.assertEqual(P.nothing_to_probe(tiers), ["lakercm-agent-llm-low"])
        self.assertEqual(
            P.nothing_to_probe(P.parse_tiers(P.deployed_doc({"x": BLEND}))), []
        )

    def test_the_declared_services_per_target(self):
        self.assertEqual(
            sorted(P.source_services("dev")),
            [
                "lakercm-agent-llm",
                "lakercm-agent-llm-high",
                "lakercm-agent-llm-low",
                "lakercm-agent-llm-med",
            ],
        )
        self.assertEqual(sorted(P.source_services("staging")), ["lakercm-agent-llm"])
        self.assertEqual(sorted(P.source_services("prod")), ["lakercm-agent-llm"])

    def test_the_committed_source_read_back_as_deployed_has_no_drift(self):
        source = P.source_services("dev")
        tiers = P.parse_tiers(P.deployed_doc(source))
        self.assertEqual(P.drift(tiers, tiers), [])
        # And the blend source is the 4 x 25 + [opus-5, gpt-5-6-sol] fixture.
        self.assertEqual(
            P.drift(
                P.parse_tiers(P.deployed_doc({"lakercm-agent-llm": BLEND})),
                P.parse_tiers(
                    P.deployed_doc({"lakercm-agent-llm": source["lakercm-agent-llm"]})
                ),
            ),
            [],
        )

    def test_a_weight_or_fallback_change_is_drift(self):
        source = P.parse_tiers(P.deployed_doc({"lakercm-agent-llm": BLEND}))
        edited = copy.deepcopy(BLEND)
        edited["config"]["routing"]["destinations"][0]["traffic_percentage"] = 40
        edited["config"]["routing"]["destinations"][1]["traffic_percentage"] = 10
        warnings = P.drift(
            P.parse_tiers(P.deployed_doc({"lakercm-agent-llm": edited})), source
        )
        self.assertEqual(len(warnings), 1, warnings)
        self.assertIn("lakercm-agent-llm", warnings[0])
        reordered = copy.deepcopy(BLEND)
        reordered["config"]["routing"]["fallback"]["destinations"].reverse()
        self.assertEqual(
            len(
                P.drift(
                    P.parse_tiers(P.deployed_doc({"lakercm-agent-llm": reordered})),
                    source,
                )
            ),
            1,
        )

    def test_a_service_missing_on_either_side_is_drift(self):
        source = P.parse_tiers(P.deployed_doc(P.source_services("dev")))
        deployed = P.parse_tiers(P.deployed_doc({"lakercm-agent-llm": BLEND}))
        warnings = P.drift(deployed, source)
        self.assertTrue(any("lakercm-agent-llm-low" in w for w in warnings), warnings)

    def test_read_deployed_names_each_service_and_reports_a_failed_read(self):
        asked = []

        def get(name):
            asked.append(name)
            if name.endswith("-low"):
                raise RuntimeError("RESOURCE_DOES_NOT_EXIST")
            return {"name": name, "config": {"routing": {"destinations": []}}}

        services, errors = P.read_deployed(
            get, "cat", "sch", ["lakercm-agent-llm", "lakercm-agent-llm-low"]
        )
        self.assertEqual(
            sorted(asked),
            [
                "model-services/cat.sch.lakercm-agent-llm",
                "model-services/cat.sch.lakercm-agent-llm-low",
            ],
        )
        self.assertEqual(list(services), ["lakercm-agent-llm"])
        self.assertEqual(len(errors), 1)
        self.assertIn("lakercm-agent-llm-low", errors[0])


def _sys(model: str) -> str:
    """A blend model's own system.ai service, as the first probe listed it."""
    return f"system.ai.{model}"


def _listed(service: str, *models: str, fallback=(), view_full=True) -> dict:
    """One system.ai service from list_model_services (ModelService.as_dict()).
    One model is a 1:1 service at 100%, as the first probe read every one it lists."""
    svc = {"name": f"model-services/{service}"}
    if view_full:
        arms = [_dest(m, 100 if len(models) == 1 else 50) for m in models]
        svc["config"] = {"routing": {"destinations": arms}}
        if fallback:
            svc["config"]["routing"]["fallback"] = {
                "destinations": [_dest(m) for m in fallback]
            }
    return svc


# The first probe's system.ai list (call 1), cut to the blend's models,
# the deepseek service that backs a DIFFERENT model, and two shapes that are
# not 1:1 (made up: a split and a fallback).
SYSTEM_AI = [
    _listed(_sys("claude-opus-5"), "claude-opus-5"),
    _listed(_sys("gpt-5-6-sol"), "gpt-5-6-sol"),
    _listed(_sys("glm-5-3"), "glm-5-3"),
    _listed(_sys("kimi-k3"), "kimi-k3"),
    _listed(_sys("deepseek-v4-1-flash-1017"), "deepseek-v4-1-flash-1017"),
    _listed("system.ai.some-split", "gpt-5-6-sol", "kimi-k3"),
    _listed("system.ai.with-fallback", "glm-5-3", fallback=("kimi-k3",)),
]
BLEND_MODELS = ("claude-opus-5", "gpt-5-6-sol", "glm-5-3", "kimi-k3")


class SystemAiNameMap(unittest.TestCase):
    """The name map is the system.ai list (view FULL), matched on each
    1:1 service's pay_per_token_config.model, never a rewrite of a name."""

    def test_each_blend_model_maps_to_its_own_service(self):
        name_map, notes = P.build_name_map(SYSTEM_AI)
        self.assertEqual(
            name_map,
            {
                **{_ref(m): _sys(m) for m in BLEND_MODELS},
                _ref("deepseek-v4-1-flash-1017"): _sys("deepseek-v4-1-flash-1017"),
            },
        )
        self.assertEqual(notes, [])

    def test_the_match_is_on_the_model_not_the_name(self):
        # A service named like one model but backing another maps the model it
        # backs; an oddly named 1:1 service still maps its model.
        name_map, _ = P.build_name_map(
            [
                _listed("system.ai.glm-5-3", "glm-5-3-flash"),
                _listed("system.ai.odd-name", "kimi-k3"),
            ]
        )
        self.assertEqual(
            name_map,
            {
                _ref("glm-5-3-flash"): "system.ai.glm-5-3",
                _ref("kimi-k3"): "system.ai.odd-name",
            },
        )

    def test_a_retired_model_has_no_service_even_with_a_near_name(self):
        # deepseek-v4-1-flash has none: -1017 backs another model.
        name_map, _ = P.build_name_map(SYSTEM_AI)
        self.assertNotIn(_ref("deepseek-v4-1-flash"), name_map)

    def test_only_a_lone_pay_per_token_destination_with_no_fallback_is_1_to_1(self):
        lone = _listed("system.ai.x", "kimi-k3")
        unweighted = copy.deepcopy(lone)
        del unweighted["config"]["routing"]["destinations"][0]["traffic_percentage"]
        self.assertEqual(P.one_to_one_model(lone), _ref("kimi-k3"))
        self.assertEqual(P.one_to_one_model(unweighted), _ref("kimi-k3"))
        external = copy.deepcopy(lone)
        external["config"]["routing"]["destinations"][0][
            "destination_type"
        ] = "DESTINATION_TYPE_EXTERNAL_MODEL"
        no_ref = copy.deepcopy(lone)
        del no_ref["config"]["routing"]["destinations"][0]["pay_per_token_config"]
        for why, svc in {
            "two destinations": _listed("system.ai.x", "kimi-k3", "glm-5-3"),
            "a fallback": _listed("system.ai.x", "kimi-k3", fallback=("glm-5-3",)),
            "BASIC view (no config)": _listed(
                "system.ai.x", "kimi-k3", view_full=False
            ),
            "not pay-per-token": external,
            "no model ref": no_ref,
        }.items():
            with self.subTest(why):
                self.assertIsNone(P.one_to_one_model(svc))

    def test_two_services_for_one_model_probe_the_first_by_name_with_a_note(self):
        name_map, notes = P.build_name_map(
            [
                _listed("system.ai.kimi-k3-b", "kimi-k3"),
                _listed(_sys("kimi-k3"), "kimi-k3"),
            ]
        )
        self.assertEqual(name_map, {_ref("kimi-k3"): _sys("kimi-k3")})
        (note,) = notes
        self.assertIn("2 1:1 services", note)
        self.assertIn(f"probing {_sys('kimi-k3')}", note)

    def test_a_failed_list_is_an_error_and_an_empty_map(self):
        def boom():
            raise RuntimeError("PERMISSION_DENIED: USE CATALOG on system")

        name_map, errors, notes = P.read_name_map(boom)
        self.assertEqual((name_map, notes), ({}, []))
        (error,) = errors
        self.assertIn("schemas/system.ai: can't list the model services", error)
        self.assertIn("PERMISSION_DENIED", error)

    def test_the_list_is_system_ai_with_view_full(self):
        from databricks.sdk.service.catalog import ListModelServicesRequestView

        calls = []

        def list_model_services(**kwargs):
            calls.append(kwargs)
            return [
                SimpleNamespace(as_dict=lambda s=s: copy.deepcopy(s)) for s in SYSTEM_AI
            ]

        w = SimpleNamespace(
            ai_gateway=SimpleNamespace(list_model_services=list_model_services)
        )
        self.assertEqual(P.system_ai_lister(w)(), SYSTEM_AI)
        self.assertEqual(
            calls,
            [
                {
                    "parent": "schemas/system.ai",
                    "view": ListModelServicesRequestView.FULL,
                }
            ],
        )

    def test_an_sdk_without_the_view_is_an_error_row_not_a_traceback(self):
        # The import runs inside read_name_map's try.
        import types

        w = SimpleNamespace(
            ai_gateway=SimpleNamespace(
                list_model_services=mock.Mock(side_effect=AssertionError("called"))
            )
        )
        old_sdk = {"databricks.sdk.service.catalog": types.ModuleType("catalog")}
        with mock.patch.dict(sys.modules, old_sdk):
            lister = P.system_ai_lister(w)
            name_map, errors, notes = P.read_name_map(lister)
        self.assertEqual((name_map, notes), ({}, []))
        (error,) = errors
        self.assertIn("can't list the model services: ImportError", error)
        w.ai_gateway.list_model_services.assert_not_called()


class LiveModeNames(unittest.TestCase):
    """The --profile admission check posts the mapped service, never databricks-<M>."""

    def test_admission_posts_the_mapped_service_and_fails_an_unmapped_one(self):
        tiers = P.parse_tiers(_doc())
        posted = []

        def fake_post(profile, body):
            posted.append(body["model"])
            return {"output": [{"type": "function_call"}]}, ""

        dests, _ = P.destinations(tiers)
        name_map = {d["model_ref"]: _svc(P.fm_name(d)) for d in dests[1:]}
        out = io.StringIO()
        with mock.patch.object(P, "_post", fake_post), contextlib.redirect_stdout(out):
            failed = P.live_checks("prof", tiers, name_map, with_floor=False)
        self.assertEqual(failed, 1)
        self.assertTrue(posted)
        self.assertFalse([m for m in posted if m.startswith("databricks-")], posted)
        self.assertEqual(sorted(set(posted)), sorted(set(name_map.values())))
        self.assertIn(f"no 1:1 service for {dests[0]['model_ref']}", out.getvalue())

    def _admission_main(self, listed):
        """main --profile prof on the committed tiers, with fake calls."""
        posted = []

        def fake_post(profile, body):
            posted.append(body["model"])
            return {"output": [{"type": "function_call"}]}, ""

        def list_model_services(**kwargs):
            if isinstance(listed, BaseException):
                raise listed
            return [SimpleNamespace(as_dict=lambda s=s: s) for s in listed]

        w = SimpleNamespace(
            ai_gateway=SimpleNamespace(list_model_services=list_model_services)
        )
        out = io.StringIO()
        with (
            mock.patch.object(
                sys, "argv", ["probe_tier_destinations.py", "--profile", "prof"]
            ),
            mock.patch.object(P, "_workspace_client", lambda profile: w),
            mock.patch.object(P, "_post", fake_post),
            contextlib.redirect_stdout(out),
        ):
            code = P.main()
        return code, posted, out.getvalue()

    def test_main_posts_each_tier_model_to_its_service_from_the_list(self):
        dests, _ = P.destinations(P.parse_tiers(_doc()))
        models = [P.fm_name(d).removeprefix("databricks-") for d in dests]
        code, posted, out = self._admission_main([_listed(_sys(m), m) for m in models])
        self.assertEqual(code, 0, out)
        self.assertEqual(sorted(set(posted)), sorted(_sys(m) for m in models))

    def test_main_fails_when_the_list_cant_be_read(self):
        code, posted, out = self._admission_main(RuntimeError("403 Forbidden"))
        self.assertEqual((code, posted), (1, []))
        self.assertIn("FAIL schemas/system.ai: can't list the model services", out)

    def test_one_broken_call_is_a_fail_row_not_a_traceback(self):
        tiers = P.parse_tiers(_doc())
        dests, _ = P.destinations(tiers)
        name_map = {d["model_ref"]: _svc(P.fm_name(d)) for d in dests}
        broken = name_map[dests[0]["model_ref"]]

        def fake_post(profile, body):
            if body["model"] == broken:
                raise ValueError("Expecting value: line 1 column 1 (char 0)")
            return {"output": [{"type": "function_call"}]}, ""

        out = io.StringIO()
        with mock.patch.object(P, "_post", fake_post), contextlib.redirect_stdout(out):
            failed = P.live_checks("prof", tiers, name_map, with_floor=False)
        self.assertEqual(failed, 1)
        self.assertIn("probe error ValueError", out.getvalue())


class DeployedMain(unittest.TestCase):
    """--deployed end to end on fakes: JSON out, exit code, token never printed."""

    TOKEN = "dapi-sekrit-token-value"

    def _workspace(self, services: dict, listed):
        def get_model_service(name):
            if name not in services:
                raise RuntimeError(f"{name} does not exist")
            return SimpleNamespace(as_dict=lambda: copy.deepcopy(services[name]))

        def list_model_services(**kwargs):
            self.list_calls.append(kwargs)
            if isinstance(listed, BaseException):
                raise listed
            return [
                SimpleNamespace(as_dict=lambda s=s: copy.deepcopy(s)) for s in listed
            ]

        return SimpleNamespace(
            config=SimpleNamespace(
                host="https://ws.test/",
                authenticate=lambda: {"Authorization": f"Bearer {self.TOKEN}"},
            ),
            ai_gateway=SimpleNamespace(
                get_model_service=get_model_service,
                list_model_services=list_model_services,
            ),
        )

    def _main(self, services, script, listed=SYSTEM_AI, target="staging"):
        made = {}
        self.list_calls = []

        def make_client(host, token):
            made["args"] = (host, token)
            made["client"] = FakeClient(script)
            return made["client"]

        argv = [
            "probe_tier_destinations.py",
            "--deployed",
            target,
            "--catalog",
            "c",
            "--schema",
            "s",
        ]
        out, err = io.StringIO(), io.StringIO()
        with (
            mock.patch.object(sys, "argv", argv),
            mock.patch.object(
                P,
                "_workspace_client",
                lambda profile: self._workspace(services, listed),
            ),
            mock.patch.object(P, "make_client", make_client),
            mock.patch.object(P, "PROBE_RETRY_DELAY_S", 0),
            contextlib.redirect_stdout(out),
            contextlib.redirect_stderr(err),
        ):
            code = P.main()
        return code, out.getvalue(), err.getvalue(), made

    def _report(self, stdout: str) -> dict:
        # stdout is the JSON report alone; the human lines go to stderr.
        return json.loads(stdout)

    def _called(self, made) -> list[str]:
        return sorted(c["model"] for c in made["client"].responses.calls)

    def test_step_0s_answers_all_pass_and_exit_0_with_no_token(self):
        # The blend replayed as the first probe saw it (call 3), each
        # model through its own service from the list: opus-5 and gpt-5-6-sol
        # complete and echo the service name; glm-5-3 is incomplete at the cap
        # and kimi-k3 completes, and both echo a bare name.
        code, out, err, made = self._main(
            {"model-services/c.s.lakercm-agent-llm": BLEND},
            {
                _sys("claude-opus-5"): [_ok("completed", _sys("claude-opus-5"))],
                _sys("gpt-5-6-sol"): [_ok("completed", _sys("gpt-5-6-sol"))],
                _sys("glm-5-3"): [_ok("incomplete", "glm-5-3")],
                _sys("kimi-k3"): [_ok("completed", "kimi-k3")],
            },
        )
        self.assertEqual(code, 0, out + err)
        report = self._report(out)
        self.assertEqual(report["target"], "staging")
        self.assertEqual(report["services"], ["c.s.lakercm-agent-llm"])
        self.assertEqual(report["counts"], {"PASS": 4, "WARN": 0, "FAIL": 0})
        self.assertEqual(report["drift"], [])
        self.assertEqual(report["service_errors"], [])
        self.assertIn("schemas/system.ai (view FULL): 5 models", report["name_map"])
        self.assertEqual(
            {r["model_ref"]: r["service"] for r in report["destinations"]},
            {_ref(m): _sys(m) for m in BLEND_MODELS},
        )
        for r in report["destinations"]:
            self.assertEqual(
                set(r) >= {"model_ref", "service", "class", "status", "error"}, True, r
            )
        # One call per model, never a legacy name or the some-split service.
        self.assertEqual(self._called(made), sorted(_sys(m) for m in BLEND_MODELS))
        self.assertEqual(len(self.list_calls), 1)
        self.assertEqual(made["args"], ("https://ws.test", self.TOKEN))
        self.assertNotIn(self.TOKEN, out + err)

    def test_a_fail_exits_1(self):
        script = {_sys(m): [_ok()] for m in BLEND_MODELS}
        script[_sys("kimi-k3")] = [_status(404)]
        code, out, err, _ = self._main(
            {"model-services/c.s.lakercm-agent-llm": BLEND}, script
        )
        self.assertEqual(code, 1)
        self.assertEqual(self._report(out)["counts"]["FAIL"], 1)
        self.assertNotIn(self.TOKEN, out + err)

    def test_a_destination_with_no_1_to_1_service_fails_without_a_call(self):
        # An earlier blend had deepseek-v4-1-flash as an arm. It
        # has no service (only -1017, another model), so it FAILs by name and
        # nothing is posted for it.
        blend = copy.deepcopy(BLEND)
        blend["config"]["routing"]["destinations"][3] = _dest("deepseek-v4-1-flash", 25)
        live = ("claude-opus-5", "gpt-5-6-sol", "glm-5-3")
        code, out, err, made = self._main(
            {"model-services/c.s.lakercm-agent-llm": blend},
            {_sys(m): [_ok()] for m in live},
        )
        self.assertEqual(code, 1, out + err)
        report = self._report(out)
        self.assertEqual(report["counts"], {"PASS": 3, "WARN": 0, "FAIL": 1})
        (row,) = [r for r in report["destinations"] if r["class"] == "FAIL"]
        self.assertEqual(
            (row["model_ref"], row["service"], row["attempts"]),
            (_ref("deepseek-v4-1-flash"), None, 0),
        )
        self.assertEqual(
            row["error"], f"no 1:1 service for {_ref('deepseek-v4-1-flash')}"
        )
        # The other models' services are listed, so this isn't the identity.
        self.assertNotIn("label", row)
        self.assertEqual(self._called(made), sorted(_sys(m) for m in live))
        self.assertIn("no 1:1 service for", err)
        # The list is filtered by caller, so the summary says it can
        # also be a grant gap; the row's error stays the exact string.
        self.assertIn(P.NO_SERVICE_HINT, report["summary"])
        self.assertIn(P.NO_SERVICE_HINT, err)
        self.assertIn("EXECUTE", P.NO_SERVICE_HINT)

    def test_a_failed_system_ai_list_fails_every_destination_as_the_identity(self):
        code, out, err, made = self._main(
            {"model-services/c.s.lakercm-agent-llm": BLEND},
            {},
            listed=RuntimeError("PERMISSION_DENIED: USE SCHEMA on system.ai"),
        )
        self.assertEqual(code, 1)
        report = self._report(out)
        self.assertEqual(report["counts"], {"PASS": 0, "WARN": 0, "FAIL": 4})
        for r in report["destinations"]:
            self.assertEqual((r["class"], r["label"]), ("FAIL", P.IDENTITY_LABEL))
            self.assertTrue(r["error"].startswith("no 1:1 service for "), r)
        (error,) = report["service_errors"]
        self.assertIn("can't list the model services", error)
        self.assertIn(P.IDENTITY_LABEL, report["summary"])
        # Labelled rows already say "identity": no second hint.
        self.assertNotIn(P.NO_SERVICE_HINT, report["summary"])
        self.assertEqual(made["client"].responses.calls, [])

    def test_an_empty_system_ai_list_is_labelled_the_identity(self):
        # The list read fine but shows this caller nothing (it lists only what
        # the caller can EXECUTE or read): a grant, not four retirements.
        code, out, err, _ = self._main(
            {"model-services/c.s.lakercm-agent-llm": BLEND}, {}, listed=[]
        )
        self.assertEqual(code, 1)
        report = self._report(out)
        self.assertEqual(report["service_errors"], [])
        self.assertEqual(
            {r.get("label") for r in report["destinations"]}, {P.IDENTITY_LABEL}
        )

    def test_an_unreadable_service_fails(self):
        code, out, err, _ = self._main({}, {})
        self.assertEqual(code, 1)
        self.assertTrue(self._report(out)["service_errors"])

    def test_a_service_with_nothing_to_probe_fails_closed(self):
        # A service that reads fine but routes nowhere gave
        # 0/0/0 and exit 0, a green CD step from a probe that tested nothing.
        for svc in (
            {"name": "model-services/c.s.lakercm-agent-llm", "config": {}},
            {"name": "model-services/c.s.lakercm-agent-llm"},
        ):
            with self.subTest(svc=svc):
                code, out, err, _ = self._main(
                    {"model-services/c.s.lakercm-agent-llm": svc}, {}
                )
                self.assertEqual(code, 1, out + err)
                report = self._report(out)
                self.assertEqual(report["counts"], {"PASS": 0, "WARN": 0, "FAIL": 1})
                self.assertEqual(report["service_errors"], [])
                (row,) = report["destinations"]
                self.assertEqual(
                    (row["class"], row["service"], row["model_ref"]),
                    ("FAIL", "c.s.lakercm-agent-llm", None),
                )
                self.assertTrue(row["error"].startswith("nothing to probe"), row)
                self.assertIn("nothing to probe", err)
                self.assertNotIn(self.TOKEN, out + err)

    def test_drift_from_the_source_warns_but_exits_0(self):
        edited = copy.deepcopy(BLEND)
        edited["config"]["routing"]["fallback"]["destinations"].reverse()
        code, out, err, _ = self._main(
            {"model-services/c.s.lakercm-agent-llm": edited},
            {_sys(m): [_ok()] for m in BLEND_MODELS},
        )
        self.assertEqual(code, 0)
        self.assertEqual(len(self._report(out)["drift"]), 1)
        self.assertIn("WARN", out + err)


class CdPostStep(unittest.TestCase):
    """After the ai_gateway bundle deploys, deploy_all probes the
    target's deployed services as the deployer, and a FAIL fails the deploy.
    At the end, once the later bundles have deployed."""

    CFG = SimpleNamespace(catalog="cat", schema="lakercm_dev")

    def _step(self, *, skip=False, dry_run=False, run_effect=None, args=None):
        import bundle_registry as R
        import deploy_all as D

        self.args = args or SimpleNamespace(
            skip_destination_probe=skip, dry_run=dry_run
        )
        with mock.patch.object(D.subprocess, "run", side_effect=run_effect) as run:
            self.assertIsNone(
                D._run_step(
                    "destination_probe",
                    R.BY_KEY["ai_gateway"],
                    mock.Mock(),
                    self.CFG,
                    "dev",
                    self.args,
                )
            )
        return run

    def test_it_is_the_ai_gateway_bundles_post_step_and_no_one_elses(self):
        import bundle_registry as R

        self.assertEqual(R.BY_KEY["ai_gateway"].post, ("destination_probe",))
        owners = [s.key for s in R.BUNDLES if "destination_probe" in s.pre + s.post]
        self.assertEqual(owners, ["ai_gateway"])
        # Every target, staging and prod included.
        self.assertEqual(R.BY_KEY["ai_gateway"].targets, ())

    def test_it_runs_deployed_mode_for_the_targets_schema_and_checks_the_exit(self):
        run = self._step()
        (call,) = run.call_args_list
        self.assertEqual(
            call.args[0],
            [
                sys.executable,
                str(Path(P.__file__).resolve()),
                "--deployed",
                "dev",
                "--catalog",
                "cat",
                "--schema",
                "lakercm_dev",
            ],
        )
        # check=True: the probe's exit 1 (any FAIL) fails the deploy. No
        # --profile, so it authenticates as the deploy does (the deployer SP's
        # environment in CD), and no --floor.
        self.assertIs(call.kwargs["check"], True)
        self.assertNotIn("--profile", call.args[0])
        self.assertNotIn("--floor", call.args[0])

    def test_a_probe_fail_is_recorded_for_the_end_not_raised(self):
        import subprocess

        import deploy_all as D

        failed = subprocess.CalledProcessError(1, ["probe"])
        with mock.patch("sys.stdout", new_callable=io.StringIO) as out:
            self._step(run_effect=failed)
        (failure,) = D.deferred_failures(self.args)
        self.assertIn("destination_probe: the probe exited 1", failure)
        self.assertIn("ERROR: destination_probe", out.getvalue())
        self.assertIn("exits 1 at the end", out.getvalue())

    def test_a_pass_records_nothing(self):
        import deploy_all as D

        self._step()
        self.assertEqual(D.deferred_failures(self.args), [])

    def test_skip_and_dry_run_make_no_call(self):
        import deploy_all as D

        self._step(skip=True).assert_not_called()
        self.assertEqual(D.deferred_failures(self.args), [])
        self._step(dry_run=True).assert_not_called()
        self.assertEqual(D.deferred_failures(self.args), [])

    def test_without_openai_it_records_a_reason_not_a_traceback(self):
        import deploy_all as D

        with (
            mock.patch.object(D.importlib.util, "find_spec", return_value=None),
            mock.patch("sys.stdout", new_callable=io.StringIO),
        ):
            self._step().assert_not_called()
        (failure,) = D.deferred_failures(self.args)
        self.assertIn("openai", failure)
        self.assertIn("setup-deploy-tools", failure)

    @staticmethod
    def _dev_order():
        """Every bundle dev deploys that this tree has (the release copy leaves
        the optional ones out)."""
        import deploy_all as D

        return D.in_tree(k for k in D.DEPLOY_ORDER if D.BY_KEY[k].deploys_to("dev"))[0]

    def _main_with_the_probe(self, argv, run_effect):
        """deploy_all.main on dev: the real deploy_bundle for ai_gateway (its
        services deploy, then the probe step), a recorder for every other
        bundle. Returns (exit code, bundles deployed in order, stdout)."""
        import deploy_all as D

        real = D.deploy_bundle
        deployed = []

        def deploy(spec, target, args):
            deployed.append(spec.key)
            return real(spec, target, args) if spec.key == "ai_gateway" else True

        def run(cmd, **kw):
            if cmd[1] == str(D.PROBE_SCRIPT):
                return run_effect(cmd)
            raise AssertionError(f"unexpected subprocess {cmd}")

        argv = ["deploy_all.py", "--target", "dev", "--skip-workspace-pre", *argv]
        with (
            mock.patch.object(sys, "argv", argv),
            mock.patch.dict(os.environ, {D.PINNED_TARGET_ENV: "dev"}),
            mock.patch.object(D, "_assert_cli_supports"),
            mock.patch.object(D, "gate_for"),
            mock.patch.object(D, "deploy_bundle", side_effect=deploy),
            # vs_bind's bind phase is test_vs_bind.py's to cover.
            mock.patch.object(D, "bind_phase", return_value=[]),
            mock.patch.object(D, "apply_bundle_state_isolation"),
            mock.patch.object(D, "load_config", return_value=self.CFG),
            mock.patch.object(D, "Runner"),
            mock.patch.object(D.importlib.util, "find_spec", return_value=object()),
            mock.patch.object(D.subprocess, "run", side_effect=run),
            mock.patch("sys.stdout", new_callable=io.StringIO) as out,
        ):
            code = D.main()
        return code, deployed, out.getvalue()

    def test_a_probe_fail_deploys_the_later_bundles_then_exits_1(self):
        # A FAIL comes from a date, not the commit; aborting would leave
        # the target with foundation and ai_gateway new and the apps not rolled.
        import subprocess

        def fail(cmd):
            raise subprocess.CalledProcessError(1, cmd)

        code, deployed, out = self._main_with_the_probe(["--skip-validate"], fail)
        self.assertEqual(code, 1)
        self.assertEqual(deployed, self._dev_order())
        later = deployed[deployed.index("ai_gateway") + 1 :]
        self.assertIn("apps", later)
        summary = out[out.index("=== deploy_all complete ===") :]
        self.assertIn("FAILED:  destination_probe: the probe exited 1", summary)

    def test_a_probe_pass_exits_0(self):
        code, deployed, out = self._main_with_the_probe(
            ["--skip-validate"], lambda cmd: None
        )
        self.assertEqual(code, 0)
        self.assertEqual(deployed, self._dev_order())
        self.assertNotIn("FAILED", out)

    def test_deploy_bundle_probes_after_the_services_deploy(self):
        import bundle_registry as R
        import deploy_all as D

        events = []
        runner = mock.Mock()
        runner.bundle_deploy.side_effect = lambda: events.append("deploy")
        args = SimpleNamespace(
            dry_run=False, skip_validate=True, skip_destination_probe=False
        )
        with (
            mock.patch.object(D, "apply_bundle_state_isolation"),
            mock.patch.object(D, "load_config", return_value=self.CFG),
            mock.patch.object(D, "Runner", return_value=runner),
            mock.patch.object(
                D.subprocess, "run", side_effect=lambda cmd, **kw: events.append(cmd[2])
            ),
        ):
            self.assertIs(
                D.deploy_bundle(R.BY_KEY["ai_gateway"], "staging", args), True
            )
        self.assertEqual(events, ["deploy", "--deployed"])

    def test_the_skip_flag_is_a_deploy_all_argument(self):
        import deploy_all as D

        self.assertIn('"--skip-destination-probe"', Path(D.__file__).read_text())


class RunsAsASparkPythonTask(unittest.TestCase):
    """The daily job task runs this file as a spark_python_task. Databricks runs
    that file through exec(compile(source, filename, "exec")), which defines no
    __file__, and the module failed at import with NameError before probing
    anything."""

    def test_it_loads_with_no_dunder_file(self):
        path = Path(P.__file__).resolve()
        namespace = {"__name__": "spark_python_task"}  # not "__main__": no run
        exec(compile(path.read_text(), str(path), "exec"), namespace)
        self.assertNotIn("__file__", namespace)
        self.assertEqual(namespace["REPO_ROOT"], path.parent.parent)
        self.assertTrue(namespace["BLEND_FILE"].is_file())

    def test_a_clean_run_returns_instead_of_exiting(self):
        # The task's runner fails the run on any SystemExit, 0 included.
        with mock.patch.object(P, "main", return_value=0):
            self.assertIsNone(P.run_as_script())

    def test_a_fail_still_exits_non_zero(self):
        with mock.patch.object(P, "main", return_value=1):
            with self.assertRaises(SystemExit) as ctx:
                P.run_as_script()
        self.assertEqual(ctx.exception.code, 1)

    def test_the_script_runs_through_run_as_script(self):
        import ast

        tree = ast.parse(Path(P.__file__).read_text())
        guard = tree.body[-1]
        self.assertIsInstance(guard, ast.If)
        self.assertEqual(ast.unparse(guard.test), "__name__ == '__main__'")
        self.assertEqual([ast.unparse(s) for s in guard.body], ["run_as_script()"])


if __name__ == "__main__":
    unittest.main()

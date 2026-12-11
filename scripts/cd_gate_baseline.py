#!/usr/bin/env python3
"""Print the deploy gate's baseline: the commit CD last deployed from this branch.

A gated dev deploy (scripts/deploy_gating.py) skips an app's pod roll, the Genie
eval and the OntoBricks roll when nothing they're built from changed since the
baseline. The baseline used to be github.event.before, the previous push. CD
supersedes queued runs, so the previous push may never have been deployed. In
one burst the runs for three pushes were cancelled, and the run that did go (a
jobs-only change) diffed against the last cancelled commit, rolled no app, and
succeeded while both apps kept running code from before all three.

The baseline is now the head commit of the last SUCCESSFUL push run of CD on
this branch. A run succeeds only when every roll it decided on succeeded
(scripts/_deploy_lib.py raises on a failed roll), so by induction the apps run
the baseline's code or newer, and diffing from it misses nothing.

"Last" means the run that STARTED most recently, so re-running an old run
counts as deploying its (older) commit. Fail closed, printing no baseline (a
full, ungated deploy), whenever the history can't vouch for it:

  * no successful push run in the branch's run history, or the API can't be
    read, or the history can't be read in full (see GitHub.runs);
  * a run that started after that success got as far as running its Deploy
    job without becoming the new baseline (it failed, was cancelled
    mid-deploy, or was a manual run, whose extra arguments can deploy part of
    the system). What such a run left running is unknown.

Runs cancelled while queued, and runs whose CI or Security gate failed, never
started their Deploy job and are ignored: they deployed nothing. That's checked
across every attempt of a run, so a re-run whose gate failed can't hide an
earlier attempt that deployed part of the system.

Output, for $GITHUB_OUTPUT: one line, `sha=<40 hex>` or `sha=`. The reason goes
to stderr, into the job log.

Environment (set by GitHub Actions): GH_TOKEN (needs `actions: read`),
GITHUB_API_URL, GITHUB_REPOSITORY, GITHUB_REF_NAME, GITHUB_RUN_ID.
"""

from __future__ import annotations

import json
import os
import re
import sys
import urllib.parse
import urllib.request
from typing import Callable

WORKFLOW_FILE = "cd.yml"
DEPLOY_JOB_PREFIX = "Deploy"  # cd.yml: `name: Deploy (<target>)`
# The whole run history is read, page by page: GitHub lists runs by creation,
# so an old run re-run today can sit on any page. CD's run_number reached 105
# across both branches, so 10 pages of 100 cover dev about ten
# times over. Past the cap, the history is incomplete and the deploy is full.
RUNS_PER_PAGE = 100
MAX_RUN_PAGES = 10
# Each non-baseline run after the baseline costs one jobs lookup; past this
# many, give up and deploy in full.
MAX_LATER_RUNS = 20
# A run's jobs across all its attempts (about a dozen per attempt).
JOBS_PER_PAGE = 100
MAX_JOB_PAGES = 5
TIMEOUT_S = 15

_SHA = re.compile(r"[0-9a-f]{40}")


class IncompleteHistory(RuntimeError):
    """Not every run of the workflow on the branch could be read."""


def _started(run: dict) -> str:
    # ISO 8601 UTC ("2026-11-20T02:23:40Z"), so string order is time order.
    return str(run.get("run_started_at") or run.get("created_at") or "")


def _deploy_job_ran(jobs: list[dict]) -> bool:
    """Whether a run's Deploy job got a runner in ANY attempt: any of its
    steps executed. `jobs` holds every attempt's jobs (GitHub.jobs)."""
    for job in jobs:
        if not str(job.get("name", "")).startswith(DEPLOY_JOB_PREFIX):
            continue
        if job.get("conclusion") == "skipped":
            continue
        if job.get("steps"):
            return True
    return False


def choose_baseline(
    runs: list[dict],
    jobs_of: Callable[[int], list[dict]],
    *,
    branch: str,
    current_run_id: str | None,
) -> tuple[str | None, str]:
    """The baseline commit and why, or (None, why not)."""
    mine = [
        r
        for r in runs
        if r.get("head_branch") == branch and str(r.get("id")) != str(current_run_id)
    ]
    mine.sort(key=_started, reverse=True)
    pushes = [
        r
        for r in mine
        if r.get("event") == "push"
        and r.get("status") == "completed"
        and r.get("conclusion") == "success"
    ]
    if not pushes:
        return None, f"no successful push run of {WORKFLOW_FILE} on {branch}"
    base = pushes[0]
    sha = base.get("head_sha")
    if not isinstance(sha, str) or not _SHA.fullmatch(sha):
        return None, f"run {base.get('id')} has no usable head_sha"

    later = [r for r in mine if r is not base and _started(r) > _started(base)]
    if len(later) > MAX_LATER_RUNS:
        return None, f"{len(later)} runs since run {base.get('id')}; too many to vet"
    for run in later:
        try:
            jobs = jobs_of(int(run["id"]))
        except Exception as e:  # noqa: BLE001 - can't vet it, so don't trust
            return (
                None,
                f"cannot read the jobs of run {run.get('id')}: {type(e).__name__}",
            )
        if _deploy_job_ran(jobs):
            return None, (
                f"run {run.get('id')} ({run.get('event')}, "
                f"{run.get('conclusion') or run.get('status')}) ran its Deploy job "
                f"after run {base.get('id')}, so what it left running is unknown"
            )
    return sha, f"run {base.get('id')}, the last successful push run on {branch}"


class GitHub:
    """The two read-only Actions API calls this needs."""

    def __init__(self, api: str, repo: str, token: str):
        self.api = api.rstrip("/")
        self.repo = repo
        self.token = token

    def _get(self, path: str, query: dict) -> dict:
        url = f"{self.api}/repos/{self.repo}{path}?{urllib.parse.urlencode(query)}"
        req = urllib.request.Request(
            url,
            headers={
                "Accept": "application/vnd.github+json",
                "Authorization": f"Bearer {self.token}",
                "X-GitHub-Api-Version": "2022-11-28",
            },
        )
        with urllib.request.urlopen(req, timeout=TIMEOUT_S) as resp:
            return json.load(resp)

    def runs(self, branch: str) -> list[dict]:
        """Every run of the workflow on the branch, from every page.

        The list is ordered by creation, but the baseline is ordered by start:
        re-running an old run starts it again without moving it up the list.
        A history read only in part could therefore miss the run that deployed
        last and trust a newer commit than the apps run. So this reads until
        it holds total_count runs, and raises IncompleteHistory (the caller
        then deploys in full) if it can't: the page cap is reached, or the
        pages run out before total_count. Runs repeated across pages (a run
        created mid-read shifts the list) are counted once.
        """
        found: dict = {}
        total = 0
        complete = False
        for page in range(1, MAX_RUN_PAGES + 1):
            body = self._get(
                f"/actions/workflows/{WORKFLOW_FILE}/runs",
                {
                    "branch": branch,
                    "per_page": RUNS_PER_PAGE,
                    "page": page,
                    "exclude_pull_requests": "true",
                },
            )
            batch = list(body.get("workflow_runs") or [])
            total = max(total, int(body.get("total_count") or 0))
            for item in batch:
                found[item.get("id")] = item
            if len(batch) < RUNS_PER_PAGE or (total and len(found) >= total):
                complete = True
                break
        if not complete or len(found) < total:
            raise IncompleteHistory(
                f"read {len(found)} of {total or 'an unknown number of'} "
                f"{WORKFLOW_FILE} runs on {branch} "
                f"(at most {MAX_RUN_PAGES} pages of {RUNS_PER_PAGE})"
            )
        return list(found.values())

    def jobs(self, run_id: int) -> list[dict]:
        """Every job of EVERY attempt of the run.

        The endpoint defaults to the latest attempt (filter=latest). A re-run
        whose gate failed would then hide an earlier attempt that deployed
        part of the system before failing, so this asks for all of them, page
        by page. Raises past MAX_JOB_PAGES (the caller then deploys in full).
        """
        jobs: list[dict] = []
        for page in range(1, MAX_JOB_PAGES + 1):
            body = self._get(
                f"/actions/runs/{run_id}/jobs",
                {"filter": "all", "per_page": JOBS_PER_PAGE, "page": page},
            )
            batch = list(body.get("jobs") or [])
            jobs += batch
            if len(batch) < JOBS_PER_PAGE or len(jobs) >= int(
                body.get("total_count") or 0
            ):
                return jobs
        raise RuntimeError(f"run {run_id} has more than {len(jobs)} jobs to vet")


def resolve(env: dict, github_factory=GitHub) -> tuple[str | None, str]:
    token = env.get("GH_TOKEN") or env.get("GITHUB_TOKEN")
    repo = env.get("GITHUB_REPOSITORY")
    branch = env.get("GITHUB_REF_NAME")
    if not (token and repo and branch):
        return None, "GH_TOKEN, GITHUB_REPOSITORY or GITHUB_REF_NAME is unset"
    gh = github_factory(
        env.get("GITHUB_API_URL") or "https://api.github.com", repo, token
    )
    try:
        runs = gh.runs(branch)
    except IncompleteHistory as e:
        return None, f"incomplete run history: {e}"
    except Exception as e:  # noqa: BLE001 - unreadable history gates nothing
        return None, f"cannot list {WORKFLOW_FILE} runs: {type(e).__name__}"
    return choose_baseline(
        runs, gh.jobs, branch=branch, current_run_id=env.get("GITHUB_RUN_ID")
    )


def main() -> int:
    sha, why = resolve(dict(os.environ))
    if sha:
        print(f"gate baseline: {sha} ({why})", file=sys.stderr)
    else:
        print(f"no gate baseline, so a full deploy: {why}", file=sys.stderr)
    print(f"sha={sha or ''}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

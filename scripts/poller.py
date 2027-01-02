"""Self-redispatching question poller (council F1, 2 Jan 2027).

GitHub stopped firing most scheduled runs from mid-November 2026, and every FutureEval and
MiniBench question is open for only 3 hours, so about half the questions were missed. This
poller runs inside one long GitHub Actions job:

- every ``POLLER_INTERVAL_SECONDS`` (default 240 s) it lists the OPEN questions of the
  FutureEval tournament and MiniBench and checks, for each, only whether the bot already
  has a forecast on it (existence of ``my_forecasts.latest``; no forecast value, community
  prediction or comment is read or logged);
- when an open question has no bot forecast and the matching forecast workflow has no run
  already waiting in its queue, it dispatches that workflow (``workflow_dispatch``);
- after ``POLLER_LOOP_SECONDS`` (default ~5.5 h, under the 6 h job limit) it dispatches
  itself again, so the chain never depends on the cron scheduler. The workflow's crons
  stay as a resurrection net.

It is fully automatic: nothing here puts a human in the loop. It never exits non-zero on a
transient API error; it logs and tries again on the next tick.
"""

from __future__ import annotations

import logging
import os
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logger = logging.getLogger("poller")

GITHUB_API = "https://api.github.com"
DEFAULT_LOOP_SECONDS = 19_800  # 5.5 h
DEFAULT_INTERVAL_SECONDS = 240
# A question closing sooner than this cannot be forecast by a freshly started run (setup ~2 min + budget).
MIN_TIME_TO_CLOSE = timedelta(minutes=6)
# Do not re-dispatch for the same question more often than this (a run may still be starting).
REDISPATCH_COOLDOWN = timedelta(minutes=25)
HTTP_TIMEOUT_S = 30.0
PAGE_LIMIT = 100


@dataclass(frozen=True)
class Target:
    workflow: str
    tournament: str


@dataclass
class PollerState:
    last_dispatch_for_post: dict[int, datetime] = field(default_factory=dict)
    dispatches: int = 0


def _parse_time(raw: Any) -> datetime | None:
    if not isinstance(raw, str) or not raw:
        return None
    try:
        parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def _has_bot_forecast(question: dict) -> bool:
    my_forecasts = question.get("my_forecasts")
    if not isinstance(my_forecasts, dict):
        return False
    return bool(my_forecasts.get("latest"))


def unforecasted_open_posts(posts: list[dict], now: datetime) -> list[int]:
    """Post ids with at least one open (sub)question lacking a bot forecast and not closing imminently."""
    due: list[int] = []
    for post in posts:
        post_id = post.get("id")
        if not isinstance(post_id, int):
            continue
        questions: list[dict] = []
        if isinstance(post.get("question"), dict):
            questions.append(post["question"])
        group = post.get("group_of_questions")
        if isinstance(group, dict) and isinstance(group.get("questions"), list):
            questions.extend(q for q in group["questions"] if isinstance(q, dict))
        for question in questions:
            close = _parse_time(question.get("scheduled_close_time")) or _parse_time(post.get("scheduled_close_time"))
            if close is not None and close - now < MIN_TIME_TO_CLOSE:
                continue
            status = question.get("status")
            if status is not None and status != "open":
                continue
            if not _has_bot_forecast(question):
                due.append(post_id)
                break
    return due


def fetch_open_posts(tournament: str, token: str, base_url: str) -> list[dict]:
    posts: list[dict] = []
    offset = 0
    while True:
        response = requests.get(
            f"{base_url}/posts/",
            params={
                "tournaments": tournament,
                "statuses": "open",
                "with_cp": "true",  # required for my_forecasts; only its existence is read
                "limit": PAGE_LIMIT,
                "offset": offset,
            },
            headers={"Authorization": f"Token {token}"},
            timeout=HTTP_TIMEOUT_S,
        )
        response.raise_for_status()
        data = response.json()
        results = data.get("results") or []
        posts.extend(r for r in results if isinstance(r, dict))
        if not results or not data.get("next"):
            return posts
        offset += PAGE_LIMIT


class GitHub:
    def __init__(self, token: str, repo: str) -> None:
        self._headers = {
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        }
        self._repo = repo

    def has_waiting_run(self, workflow: str) -> bool:
        for status in ("queued", "pending", "waiting", "requested"):
            response = requests.get(
                f"{GITHUB_API}/repos/{self._repo}/actions/workflows/{workflow}/runs",
                params={"status": status, "per_page": 1},
                headers=self._headers,
                timeout=HTTP_TIMEOUT_S,
            )
            response.raise_for_status()
            if response.json().get("total_count", 0):
                return True
        return False

    def dispatch(self, workflow: str, ref: str) -> None:
        response = requests.post(
            f"{GITHUB_API}/repos/{self._repo}/actions/workflows/{workflow}/dispatches",
            json={"ref": ref},
            headers=self._headers,
            timeout=HTTP_TIMEOUT_S,
        )
        response.raise_for_status()


def poll_once(
    targets: list[Target],
    state: PollerState,
    *,
    fetch: Callable[[str], list[dict]],
    github: GitHub,
    ref: str,
    now: datetime,
) -> None:
    for target in targets:
        try:
            posts = fetch(target.tournament)
        except Exception as exc:  # noqa: BLE001 - transient; next tick retries
            logger.warning("POLLER: listing %s failed (%s)", target.tournament, type(exc).__name__)
            continue
        due = [
            post_id
            for post_id in unforecasted_open_posts(posts, now)
            if now - state.last_dispatch_for_post.get(post_id, datetime.min.replace(tzinfo=UTC)) >= REDISPATCH_COOLDOWN
        ]
        logger.info("POLLER: %s open=%d due=%s", target.tournament, len(posts), ",".join(map(str, due)) or "-")
        if not due:
            continue
        try:
            if github.has_waiting_run(target.workflow):
                logger.info("POLLER: %s already has a queued run; not dispatching", target.workflow)
                continue
            github.dispatch(target.workflow, ref)
        except Exception as exc:  # noqa: BLE001
            logger.warning("POLLER: dispatching %s failed (%s)", target.workflow, type(exc).__name__)
            continue
        state.dispatches += 1
        for post_id in due:
            state.last_dispatch_for_post[post_id] = now
        logger.info("POLLER_DISPATCH: workflow=%s posts=%s", target.workflow, ",".join(map(str, due)))


def default_targets() -> list[Target]:
    from metaculus_bot.constants import TOURNAMENT_ID  # noqa: PLC0415  # after the sys.path insert

    return [
        Target("run_bot_on_tournament.yaml", TOURNAMENT_ID),
        Target("run_bot_on_minibench.yaml", "minibench"),
    ]


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    metaculus_token = os.environ.get("METACULUS_TOKEN", "")
    github_token = os.environ.get("GITHUB_TOKEN", "")
    repo = os.environ.get("GITHUB_REPOSITORY", "")
    ref = os.environ.get("GITHUB_REF_NAME", "main")
    base_url = os.environ.get("METACULUS_API_BASE_URL", "https://www.metaculus.com/api").rstrip("/")
    loop_s = int(os.environ.get("POLLER_LOOP_SECONDS", DEFAULT_LOOP_SECONDS))
    interval_s = int(os.environ.get("POLLER_INTERVAL_SECONDS", DEFAULT_INTERVAL_SECONDS))
    redispatch_self = os.environ.get("POLLER_REDISPATCH", "true").lower() not in ("0", "false", "no")
    if not metaculus_token or not github_token or not repo:
        logger.error("POLLER: METACULUS_TOKEN, GITHUB_TOKEN and GITHUB_REPOSITORY are required")
        return 1

    github = GitHub(github_token, repo)
    targets = default_targets()
    state = PollerState()
    started = time.monotonic()
    logger.info("POLLER: start targets=%s loop_s=%d interval_s=%d", [t.tournament for t in targets], loop_s, interval_s)
    while True:
        poll_once(
            targets,
            state,
            fetch=lambda slug: fetch_open_posts(slug, metaculus_token, base_url),
            github=github,
            ref=ref,
            now=datetime.now(UTC),
        )
        if time.monotonic() - started + interval_s >= loop_s:
            break
        time.sleep(interval_s)

    logger.info("POLLER: loop done, dispatches=%d", state.dispatches)
    if redispatch_self:
        for attempt in range(3):
            try:
                github.dispatch("poller.yaml", ref)
                logger.info("POLLER: re-dispatched itself")
                break
            except Exception as exc:  # noqa: BLE001
                logger.warning("POLLER: self re-dispatch attempt %d failed (%s)", attempt + 1, type(exc).__name__)
                time.sleep(20)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

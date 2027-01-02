"""scripts/poller.py: existence-only due detection and dispatch rules."""

from __future__ import annotations

import importlib.util
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

_SPEC = importlib.util.spec_from_file_location(
    "poller", Path(__file__).resolve().parent.parent / "scripts" / "poller.py"
)
assert _SPEC
assert _SPEC.loader
poller = importlib.util.module_from_spec(_SPEC)
sys.modules["poller"] = poller
_SPEC.loader.exec_module(poller)

NOW = datetime(2027, 1, 11, 12, 0, tzinfo=UTC)


def _post(post_id: int, *, forecasted: bool, closes_in: timedelta = timedelta(hours=2)) -> dict:
    close = (NOW + closes_in).isoformat()
    my_forecasts = {"latest": {"start_time": 1}} if forecasted else {"latest": None}
    return {"id": post_id, "question": {"status": "open", "scheduled_close_time": close, "my_forecasts": my_forecasts}}


class FakeGitHub:
    def __init__(self, waiting: bool = False) -> None:
        self.waiting = waiting
        self.dispatched: list[str] = []

    def has_waiting_run(self, workflow: str) -> bool:
        return self.waiting

    def dispatch(self, workflow: str, ref: str) -> None:
        self.dispatched.append(workflow)


TARGETS = [poller.Target("run_bot_on_tournament.yaml", "spring-futureeval-2027")]


def test_only_unforecasted_questions_are_due() -> None:
    posts = [_post(1, forecasted=True), _post(2, forecasted=False)]
    assert poller.unforecasted_open_posts(posts, NOW) == [2]


def test_questions_closing_imminently_are_not_due() -> None:
    assert poller.unforecasted_open_posts([_post(3, forecasted=False, closes_in=timedelta(minutes=3))], NOW) == []


def test_group_subquestions_are_checked() -> None:
    post = {
        "id": 4,
        "group_of_questions": {
            "questions": [
                {"status": "open", "my_forecasts": {"latest": {"x": 1}}},
                {"status": "open", "my_forecasts": None},
            ]
        },
    }
    assert poller.unforecasted_open_posts([post], NOW) == [4]


def test_dispatches_once_then_respects_cooldown() -> None:
    github = FakeGitHub()
    state = poller.PollerState()
    posts = [_post(5, forecasted=False)]

    poller.poll_once(TARGETS, state, fetch=lambda _slug: posts, github=github, ref="main", now=NOW)
    poller.poll_once(
        TARGETS, state, fetch=lambda _slug: posts, github=github, ref="main", now=NOW + timedelta(minutes=4)
    )
    assert github.dispatched == ["run_bot_on_tournament.yaml"]

    poller.poll_once(
        TARGETS, state, fetch=lambda _slug: posts, github=github, ref="main", now=NOW + timedelta(minutes=30)
    )
    assert len(github.dispatched) == 2


def test_no_dispatch_when_a_run_is_already_queued() -> None:
    github = FakeGitHub(waiting=True)
    state = poller.PollerState()
    poller.poll_once(
        TARGETS, state, fetch=lambda _slug: [_post(6, forecasted=False)], github=github, ref="main", now=NOW
    )
    assert github.dispatched == []
    assert state.last_dispatch_for_post == {}


def test_listing_failure_is_survived() -> None:
    github = FakeGitHub()

    def boom(_slug: str) -> list[dict]:
        raise RuntimeError("api down")

    poller.poll_once(TARGETS, poller.PollerState(), fetch=boom, github=github, ref="main", now=NOW)
    assert github.dispatched == []


def test_nothing_due_when_everything_is_forecasted() -> None:
    github = FakeGitHub()
    poller.poll_once(
        TARGETS, poller.PollerState(), fetch=lambda _s: [_post(7, forecasted=True)], github=github, ref="main", now=NOW
    )
    assert github.dispatched == []

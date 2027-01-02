"""Catch-up for forecast-but-uncommented questions (metaculus_bot.comment_catchup)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
import requests

from metaculus_bot import comment_catchup
from tests.pipeline_test_helpers import make_real_binary_question

_NOW = datetime(2027, 1, 10, 12, 0, tzinfo=UTC)


class _Resp:
    def __init__(self, results: Any, status: int = 200) -> None:
        self._results = results
        self.status_code = status

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code}")

    def json(self) -> dict:
        return {"results": self._results}


@pytest.fixture(autouse=True)
def _env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("METACULUS_TOKEN", "test-token")
    monkeypatch.delenv(comment_catchup.METACULUS_BOT_USER_ID_ENV, raising=False)
    monkeypatch.delenv(comment_catchup.COMMENT_CATCHUP_ENABLED_ENV, raising=False)


def _patch_get(monkeypatch: pytest.MonkeyPatch, handler: Any) -> list[dict]:
    calls: list[dict] = []

    def fake_get(url: str, params: dict, headers: dict, timeout: float) -> _Resp:
        calls.append({"url": url, "params": dict(params), "headers": headers})
        return handler(params)

    monkeypatch.setattr(comment_catchup.requests, "get", fake_get)
    return calls


def _open_question(qid: int, hours_left: float = 2.0):
    return make_real_binary_question(qid=qid, close_time=_NOW + timedelta(hours=hours_left))


def test_uncommented_open_question_is_selected(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _patch_get(monkeypatch, lambda params: _Resp([]))
    question = _open_question(1)

    selected = comment_catchup.select_uncommented_for_catchup([question], now=_NOW)

    assert selected == [question]
    assert {c["params"]["author"] for c in calls} == {comment_catchup.DEFAULT_METACULUS_BOT_USER_ID}
    assert all(c["params"]["post"] == question.id_of_post for c in calls)


def test_private_comment_counts_as_commented(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_get(monkeypatch, lambda params: _Resp([{"id": 9}] if params.get("is_private") else []))

    assert comment_catchup.select_uncommented_for_catchup([_open_question(1)], now=_NOW) == []


def test_public_comment_counts_as_commented(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_get(monkeypatch, lambda params: _Resp([] if params.get("is_private") else [{"id": 9}]))

    assert comment_catchup.select_uncommented_for_catchup([_open_question(1)], now=_NOW) == []


def test_lookup_errors_fail_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_get(monkeypatch, lambda params: _Resp([], status=500))

    assert comment_catchup.select_uncommented_for_catchup([_open_question(1)], now=_NOW) == []


def test_question_closing_soon_is_left_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _patch_get(monkeypatch, lambda params: _Resp([]))

    assert comment_catchup.select_uncommented_for_catchup([_open_question(1, hours_left=0.1)], now=_NOW) == []
    assert calls == []


def test_per_run_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_get(monkeypatch, lambda params: _Resp([]))
    questions = [_open_question(i) for i in range(1, 6)]

    selected = comment_catchup.select_uncommented_for_catchup(questions, now=_NOW)

    assert len(selected) == comment_catchup.COMMENT_CATCHUP_MAX_PER_RUN


def test_disabled_by_flag_or_missing_token(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _patch_get(monkeypatch, lambda params: _Resp([]))
    monkeypatch.setenv(comment_catchup.COMMENT_CATCHUP_ENABLED_ENV, "false")
    assert comment_catchup.select_uncommented_for_catchup([_open_question(1)], now=_NOW) == []
    monkeypatch.delenv(comment_catchup.COMMENT_CATCHUP_ENABLED_ENV)
    monkeypatch.delenv("METACULUS_TOKEN")
    assert comment_catchup.select_uncommented_for_catchup([_open_question(1)], now=_NOW) == []
    assert calls == []


def test_author_id_override(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _patch_get(monkeypatch, lambda params: _Resp([{"id": 1}]))
    monkeypatch.setenv(comment_catchup.METACULUS_BOT_USER_ID_ENV, "42")

    comment_catchup.select_uncommented_for_catchup([_open_question(1)], now=_NOW)

    assert calls[0]["params"]["author"] == 42

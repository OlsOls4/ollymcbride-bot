"""Comment guarantee: a prediction POST that may have landed must still get its comment.

Council finding F3 (24 Nov 2026, q46895): both prediction attempts timed out client-side,
the prediction was stored server-side anyway, and ft's publish body raised before posting
the comment, leaving a forecast with no reasoning comment. These tests pin the fix in
``metaculus_bot.publish_hardening``.
"""

from __future__ import annotations

import time
from types import SimpleNamespace
from typing import Any

import pytest
import requests

from metaculus_bot import publish_hardening


class _RecordingClient:
    def __init__(self) -> None:
        self.comments: list[tuple[int, str]] = []

    def post_question_comment(self, post_id: int, text: str) -> None:
        self.comments.append((post_id, text))


def _report(post_id: int | None = 123, explanation: str = "reasoning") -> SimpleNamespace:
    return SimpleNamespace(question=SimpleNamespace(id_of_post=post_id), explanation=explanation)


def test_ambiguous_prediction_failure_still_posts_the_comment() -> None:
    client = _RecordingClient()

    async def publish(report: Any, metaculus_client: Any = None) -> None:
        publish_hardening._PUBLISH_THREAD_STATE.prediction_outcome_ambiguous = True
        raise TimeoutError("prediction POST timed out")

    with pytest.raises(TimeoutError):
        publish_hardening._run_publish_with_comment_guarantee(publish, (_report(),), {"metaculus_client": client})

    assert client.comments == [(123, "reasoning")]
    assert publish_hardening._PUBLISH_THREAD_STATE.prediction_outcome_ambiguous is False


def test_definitive_failure_posts_no_extra_comment() -> None:
    client = _RecordingClient()

    async def publish(report: Any, metaculus_client: Any = None) -> None:
        raise requests.HTTPError("405 Client Error: closed")

    with pytest.raises(requests.HTTPError):
        publish_hardening._run_publish_with_comment_guarantee(publish, (_report(),), {"metaculus_client": client})

    assert client.comments == []


def test_successful_publish_posts_no_extra_comment() -> None:
    client = _RecordingClient()

    async def publish(report: Any, metaculus_client: Any = None) -> str:
        return "ok"

    result = publish_hardening._run_publish_with_comment_guarantee(publish, (_report(),), {"metaculus_client": client})

    assert result == "ok"
    assert client.comments == []


def test_comment_failure_does_not_mask_the_original_error() -> None:
    class _FailingClient:
        def post_question_comment(self, post_id: int, text: str) -> None:
            raise requests.ConnectionError("still down")

    async def publish(report: Any, metaculus_client: Any = None) -> None:
        publish_hardening._PUBLISH_THREAD_STATE.prediction_outcome_ambiguous = True
        raise TimeoutError("prediction POST timed out")

    with pytest.raises(TimeoutError):
        publish_hardening._run_publish_with_comment_guarantee(
            publish, (_report(),), {"metaculus_client": _FailingClient()}
        )


def test_prediction_timeout_marks_the_outcome_ambiguous(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(publish_hardening, "PUBLISH_POST_TIMEOUT", 0.05)
    monkeypatch.setattr(publish_hardening, "PUBLISH_POST_RETRIES", 0)
    publish_hardening._PUBLISH_THREAD_STATE.prediction_outcome_ambiguous = False

    def slow_post(*_args: Any, **_kwargs: Any) -> None:
        time.sleep(0.3)

    wrapped = publish_hardening._wrap_with_timeout_retry("_post_question_prediction", slow_post)
    with pytest.raises(TimeoutError):
        wrapped(object(), 1, 0.5)

    assert publish_hardening._PUBLISH_THREAD_STATE.prediction_outcome_ambiguous is True
    publish_hardening._PUBLISH_THREAD_STATE.prediction_outcome_ambiguous = False


def test_comment_timeout_does_not_mark_the_prediction_ambiguous(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(publish_hardening, "PUBLISH_POST_TIMEOUT", 0.05)
    monkeypatch.setattr(publish_hardening, "PUBLISH_POST_RETRIES", 0)
    publish_hardening._PUBLISH_THREAD_STATE.prediction_outcome_ambiguous = False

    def slow_post(*_args: Any, **_kwargs: Any) -> None:
        time.sleep(0.3)

    wrapped = publish_hardening._wrap_with_timeout_retry("post_question_comment", slow_post)
    with pytest.raises(TimeoutError):
        wrapped(object(), 1, "text")

    assert publish_hardening._PUBLISH_THREAD_STATE.prediction_outcome_ambiguous is False


def test_http_status_failures_are_not_ambiguous() -> None:
    response = requests.Response()
    response.status_code = 405
    exc = requests.HTTPError("405", response=response)

    assert publish_hardening._is_ambiguous_transport_failure(exc) is False
    assert publish_hardening._is_ambiguous_transport_failure(requests.ConnectionError("reset")) is True
    assert publish_hardening._is_ambiguous_transport_failure(TimeoutError()) is True

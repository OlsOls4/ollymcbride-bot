"""Catch-up for forecast-but-uncommented questions (council F3 follow-up, 2 Jan 2027).

The tournament requires every forecast to carry a comment that reflects the bot's reasoning.
``publish_hardening`` now posts the comment even when the prediction POST times out, but a run
can still die between the two POSTs (runner killed, comment POST exhausted). The next run then
sees the question as "previously forecasted" and skips it forever, leaving a bare forecast.

This module finds those questions: already forecast by the bot, still open with enough time
left, and with no comment by the bot on the post. The caller re-runs the normal pipeline on
them, which publishes a fresh forecast together with its own reasoning comment. That is a fully
automatic path (no human reads or judges anything), so it stays inside the no-human-in-the-loop
rule.

Safety rails:
- Fails CLOSED: any error reading the comments API counts as "has a comment", so a flaky API
  can never trigger repeat forecasting.
- At most ``COMMENT_CATCHUP_MAX_PER_RUN`` questions per run.
- Metaculus questions only; ``COMMENT_CATCHUP_ENABLED=false`` turns it off.
- The bot's author id comes from ``METACULUS_BOT_USER_ID`` (default: this repo's bot, 275109).
  A fork must set it, or the check will never find its own comments (the per-run cap bounds the
  damage).
"""

from __future__ import annotations

import logging
import os
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta

import requests
from forecasting_tools import MetaculusQuestion

from metaculus_bot.constants import PLATFORM_METACULUS, TIME_BUDGET_MIN_VIABLE_S, env_flag_enabled
from metaculus_bot.question_platform import question_platform
from metaculus_bot.time_utils import _as_utc

logger = logging.getLogger(__name__)

COMMENT_CATCHUP_ENABLED_ENV = "COMMENT_CATCHUP_ENABLED"
METACULUS_BOT_USER_ID_ENV = "METACULUS_BOT_USER_ID"
DEFAULT_METACULUS_BOT_USER_ID = 275109
COMMENT_CATCHUP_MAX_PER_RUN = 2
COMMENT_LOOKUP_TIMEOUT_S = 15.0
# Re-forecasting needs a viable budget plus publish time; below this, leave the question alone.
COMMENT_CATCHUP_MIN_TIME_LEFT_S = TIME_BUDGET_MIN_VIABLE_S + 300


def _bot_user_id() -> int | None:
    raw = os.environ.get(METACULUS_BOT_USER_ID_ENV, "").strip()
    if not raw:
        return DEFAULT_METACULUS_BOT_USER_ID
    try:
        return int(raw)
    except ValueError:
        logger.warning("COMMENT_CATCHUP: %s=%r is not an integer; catch-up disabled", METACULUS_BOT_USER_ID_ENV, raw)
        return None


def _api_base_url() -> str:
    return os.environ.get("METACULUS_API_BASE_URL", "https://www.metaculus.com/api").rstrip("/")


def _post_has_bot_comment(post_id: int, author_id: int, token: str) -> bool:
    """True when the bot has any comment (private or public) on the post. True on any error (fail closed)."""
    headers = {"Authorization": f"Token {token}"}
    url = f"{_api_base_url()}/comments/"
    for extra in ({"is_private": "true"}, {}):
        params = {"post": post_id, "author": author_id, "limit": 1, **extra}
        try:
            response = requests.get(url, params=params, headers=headers, timeout=COMMENT_LOOKUP_TIMEOUT_S)
            response.raise_for_status()
            results = response.json().get("results")
        except Exception as exc:  # noqa: BLE001 - fail closed on anything
            logger.warning(
                "COMMENT_CATCHUP: comment lookup for post %s failed (%s); assuming it has a comment",
                post_id,
                type(exc).__name__,
            )
            return True
        if not isinstance(results, list):
            return True
        if results:
            return True
    return False


def select_uncommented_for_catchup(
    forecasted_questions: Sequence[MetaculusQuestion], *, now: datetime | None = None
) -> list[MetaculusQuestion]:
    """Return already-forecast, still-open Metaculus questions that carry no bot comment (capped)."""
    if not forecasted_questions or not env_flag_enabled(COMMENT_CATCHUP_ENABLED_ENV, default=True):
        return []
    token = os.environ.get("METACULUS_TOKEN", "").strip()
    author_id = _bot_user_id()
    if not token or author_id is None:
        return []
    moment = _as_utc(now or datetime.now(UTC))
    horizon = moment + timedelta(seconds=COMMENT_CATCHUP_MIN_TIME_LEFT_S)

    selected: list[MetaculusQuestion] = []
    for question in forecasted_questions:
        if len(selected) >= COMMENT_CATCHUP_MAX_PER_RUN:
            break
        if question.id_of_post is None or question.close_time is None:
            continue
        if question_platform(question) != PLATFORM_METACULUS:
            continue
        if _as_utc(question.close_time) <= horizon:
            continue
        if _post_has_bot_comment(question.id_of_post, author_id, token):
            continue
        logger.warning(
            "COMMENT_CATCHUP: post %s has a bot forecast but no bot comment; re-forecasting so it gets one",
            question.id_of_post,
        )
        selected.append(question)
    return selected

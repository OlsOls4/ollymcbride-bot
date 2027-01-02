"""Date-driven season rollover (constants.select_futureeval_season / select_market_pulse_season)."""

from __future__ import annotations

import logging
from datetime import UTC, datetime

import pytest

from metaculus_bot import cli, constants


@pytest.mark.parametrize(
    ("now", "expected"),
    [
        (datetime(2027, 1, 5, 23, 59, tzinfo=UTC), ("fall-futureeval-2026", "2027-01-06")),
        (datetime(2027, 1, 6, 0, 0, tzinfo=UTC), ("spring-futureeval-2027", "2027-05-01")),
        (datetime(2027, 3, 1, tzinfo=UTC), ("spring-futureeval-2027", "2027-05-01")),
    ],
)
def test_futureeval_season_rolls_to_spring_on_6_january(now: datetime, expected: tuple[str, str]) -> None:
    assert constants.select_futureeval_season(now) == expected


def test_market_pulse_rolls_to_27q1_before_it_opens() -> None:
    assert constants.select_market_pulse_season(datetime(2027, 1, 2, 23, 0, tzinfo=UTC))[1] == "market-pulse-26q4"
    assert constants.select_market_pulse_season(datetime(2027, 1, 3, 0, 0, tzinfo=UTC)) == (
        33235,
        "market-pulse-27q1",
        "2027-03-31",
    )


def test_market_pulse_season_over_only_after_the_last_open_day() -> None:
    assert constants.market_pulse_season_over(datetime(2027, 2, 1, tzinfo=UTC)) is False
    assert constants.market_pulse_season_over(datetime(2027, 3, 31, 23, 0, tzinfo=UTC)) is False
    assert constants.market_pulse_season_over(datetime(2027, 4, 1, 0, 0, tzinfo=UTC)) is True


def test_spring_is_never_stale_before_its_end() -> None:
    # check_tournament_dates returns True only past the end date; Spring must be clean through April.
    assert (
        constants.check_tournament_dates(
            tournament_id=constants.SPRING_2027_TOURNAMENT_ID,
            end_date_str=constants.SPRING_2027_TOURNAMENT_END_DATE,
        )
        is False
    )


def test_market_pulse_mode_is_idle_green_past_the_quarter(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(cli, "market_pulse_season_over", lambda: True)
    monkeypatch.setattr(cli, "MARKET_PULSE_END_DATE", "2020-01-01")  # far past the hard stop

    with caplog.at_level(logging.INFO):
        assert cli._check_tournament_dates("market_pulse") is False

    assert any("MARKET_PULSE_IDLE" in message for message in caplog.messages)

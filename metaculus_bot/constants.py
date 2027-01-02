"""
Central configuration constants to avoid magic numbers and strings.

These are intentionally minimal and focused on operational tuning knobs that
need to be shared across modules. Each value's receipt, meaning the measurement,
incident or operator decision behind it, lives in docs/constants.md under a
heading named for the constant.
"""

from __future__ import annotations

import logging
import os
from datetime import UTC, date, datetime, timedelta

from metaculus_bot.config import load_environment
from metaculus_bot.time_utils import _as_utc

# =============================================================================
# TOURNAMENT IDs - UPDATE THESE EACH QUARTER/SEASON
# =============================================================================
# The end date is the project's forecasting_end_date. Receipt: docs/constants.md "TOURNAMENT_ID".
# Seasons roll over by date (2 Jan 2027, council F4), so a fresh process always points at the live season
# without a code push on the night. Every run is a new process, so import-time selection is enough.
FALL_2026_TOURNAMENT_ID: str = "fall-futureeval-2026"  # Fall 2026 FutureEval Bot Tournament (project ID: 33121)
FALL_2026_TOURNAMENT_END_DATE: str = "2027-01-06"  # forecasting_end_date 2027-01-06 00:00 UTC (API-verified 2027-01-02)
SPRING_2027_TOURNAMENT_ID: str = "spring-futureeval-2027"  # Spring 2027 FutureEval Bot Tournament (project ID: 33232)
SPRING_2027_TOURNAMENT_END_DATE: str = "2027-05-01"  # forecasting_end_date 2027-05-01 05:59 UTC; opens 2027-01-25
# Fall's last questions close at 2027-01-06 00:00 UTC; from then on the bot tournament is Spring.
SPRING_2027_ROLLOVER_AT: datetime = datetime(2027, 1, 6, 0, 0, tzinfo=UTC)
TOURNAMENT_HARD_STOP_WEEKS: int = 2  # ~2 weeks of wiggle room past close before erroring

# Market Pulse Challenge (spot-scored numeric groups; bots must keep updating). See docs/market-pulse.md.
MARKET_PULSE_26Q4 = (33131, "market-pulse-26q4", "2026-12-31")  # runs 7 Oct - 31 Dec 2026
MARKET_PULSE_27Q1 = (
    33235,
    "market-pulse-27q1",
    "2027-03-31",
)  # 3 Jan 12:00 UTC - 31 Mar 12:00 UTC (API-verified 2027-01-02)
# 26Q4 has had no open questions since late December, so 27Q1 takes over before it opens.
MARKET_PULSE_27Q1_ROLLOVER_AT: datetime = datetime(2027, 1, 3, 0, 0, tzinfo=UTC)


def select_futureeval_season(now: datetime | None = None) -> tuple[str, str]:
    """The (slug, end date) of the FutureEval bot tournament that is live at ``now`` (default: now, UTC)."""
    moment = _as_utc(now or datetime.now(UTC))
    if moment >= SPRING_2027_ROLLOVER_AT:
        return SPRING_2027_TOURNAMENT_ID, SPRING_2027_TOURNAMENT_END_DATE
    return FALL_2026_TOURNAMENT_ID, FALL_2026_TOURNAMENT_END_DATE


def select_market_pulse_season(now: datetime | None = None) -> tuple[int, str, str]:
    """The (project id, slug, end date) of the Market Pulse quarter that is current at ``now``."""
    moment = _as_utc(now or datetime.now(UTC))
    if moment >= MARKET_PULSE_27Q1_ROLLOVER_AT:
        return MARKET_PULSE_27Q1
    return MARKET_PULSE_26Q4


def market_pulse_season_over(now: datetime | None = None) -> bool:
    """True once the current Market Pulse quarter is past its end date (no newer quarter configured)."""
    _, _, end_date_str = select_market_pulse_season(now)
    end = _as_utc(datetime.strptime(end_date_str, "%Y-%m-%d"))  # noqa: DTZ007  # stamped UTC by _as_utc
    return _as_utc(now or datetime.now(UTC)) >= end + timedelta(days=1)


TOURNAMENT_ID, TOURNAMENT_END_DATE = select_futureeval_season()
MARKET_PULSE_TOURNAMENT_ID, MARKET_PULSE_TOURNAMENT_SLUG, MARKET_PULSE_END_DATE = select_market_pulse_season()

# The undated `metaculus-cup` slug now answers HTTP 400. Receipt: docs/constants.md "METACULUS_CUP_ID".
METACULUS_CUP_ID: str = "metaculus-cup-fall-2026"

# Mantic's Crucible competition, a Metaculus fork. Receipt: docs/constants.md "MANTIC_HOST".
MANTIC_HOST: str = "competitions.mantic.com"
MANTIC_SITE_URL: str = f"https://{MANTIC_HOST}"
MANTIC_API_BASE_URL: str = f"{MANTIC_SITE_URL}/api"
MANTIC_TOURNAMENT_ID: str = "series-2"
MANTIC_TOURNAMENT_END_DATE: str = "2026-12-16"  # forecasting_end_date on project 5 (API-verified 2026-09-24)
# Mantic advertises `next` past the last page. Receipt: docs/constants.md "MANTIC_FETCH_QUESTION_CEILING".
MANTIC_FETCH_QUESTION_CEILING: int = 500
# The bot's own account (``nostreambot-bot``, ``/api/users/81/``): an unauthenticated read has no ``my_forecasts``.
MANTIC_BOT_USER_ID: int = 81
# Scored against a fixed 0.05 reference. Receipt: docs/constants.md "MANTIC_OUT_OF_RANGE_TAIL_FLOOR".
MANTIC_OUT_OF_RANGE_TAIL_FLOOR: float = 0.05

# The hosts we publish to are research self-references. Receipt: docs/constants.md "METACULUS_HOST".
METACULUS_HOST: str = "metaculus.com"
QUESTION_PLATFORM_HOSTS: tuple[str, ...] = (METACULUS_HOST, MANTIC_HOST)

# Data-contract tokens: add, never re-spell. Receipt: docs/constants.md "PLATFORM_METACULUS".
PLATFORM_METACULUS: str = "metaculus"
PLATFORM_MANTIC: str = "mantic"


def gemini_use_donated_openrouter_key() -> bool:
    """Whether OpenRouter Gemini calls should route through the Metaculus-donated key.

    Default True: the donated key (``OAI_ANTH_OPENROUTER_KEY``) serves most Gemini models
    since Metaculus raised the Google rate limits on 2026-06-16. A false-y value
    (``"false"`` / ``"0"`` / ``"no"``) forces personal-key-only routing. Read at call time
    (not import) so workflow env changes take effect without re-importing.

    The ``gemini-3.1-pro-preview`` forecaster slot is PINNED to the personal key regardless,
    and this toggle does not touch the google-genai grounded-search provider. Both
    exceptions, with their receipts: docs/constants.md "gemini_use_donated_openrouter_key".
    """
    return env_flag_enabled(GEMINI_USE_DONATED_OPENROUTER_KEY_ENV, default=True)


def donated_openrouter_key_enabled() -> bool:
    """Whether ANY OpenRouter call may route through the Metaculus-donated key.

    Default True, so Metaculus runs are unchanged. A Mantic run sets
    ``DONATED_OPENROUTER_KEY_ENABLED=false`` so it spends only the operator's personal keys;
    ``should_route_via_donated_key`` (fallback_openrouter) consults this before any provider
    match, so one false-y value covers every OpenRouter key choice in the process. Read at
    call time (not import) so a workflow env change needs no re-import.

    Why an env var set before process start rather than a CLI flag, and how Mantic mode fails
    shut on it: docs/constants.md "donated_openrouter_key_enabled".
    """
    return env_flag_enabled(DONATED_OPENROUTER_KEY_ENABLED_ENV, default=True)


class TournamentExpiredError(Exception):
    """Raised when the tournament has ended and the ID needs to be updated."""


def check_tournament_dates(
    logger: logging.Logger | None = None,
    *,
    tournament_id: str | None = None,
    end_date_str: str | None = None,
) -> bool:
    """Check if tournament dates are stale and warn/error accordingly; True when past the end date.

    - Warns, and returns True, once the current UTC date is past the tournament's end date. The
      end date is the LAST open day, not the first dead one: Series 2 forecasts until 23:59 UTC
      on ``MANTIC_TOURNAMENT_END_DATE``, and a run in those hours publishes normally.
    - Raises TournamentExpiredError if past end date + TOURNAMENT_HARD_STOP_WEEKS

    Defaults to the Metaculus bot tournament (``TOURNAMENT_ID`` / ``TOURNAMENT_END_DATE``);
    the Mantic mode passes ``MANTIC_TOURNAMENT_ID`` / ``MANTIC_TOURNAMENT_END_DATE``. The
    defaults resolve at CALL time (None sentinels), so a module-level patch of the constants
    is honored. Call this at bot startup to catch stale tournament IDs. The verdict is what lets
    a caller make staleness alertable rather than advisory: cli reddens a Mantic run on it, while
    the Metaculus modes keep the warning only (their questions stay open for weeks, so a fortnight
    of warnings costs nothing; on Mantic the same fortnight forfeits every Series 2 question).
    """
    log = logger or logging.getLogger(__name__)
    tournament_id = TOURNAMENT_ID if tournament_id is None else tournament_id
    end_date_str = TOURNAMENT_END_DATE if end_date_str is None else end_date_str

    # Both operands go through _as_utc. Receipt: docs/constants.md "check_tournament_dates".
    try:
        end_date = _as_utc(datetime.strptime(end_date_str, "%Y-%m-%d"))  # noqa: DTZ007  # stamped UTC by _as_utc
    except ValueError:
        log.warning(f"Invalid tournament end date format for '{tournament_id}': {end_date_str}")
        return False

    today = _as_utc(datetime.now(UTC))
    stale_from = end_date + timedelta(days=1)
    hard_stop_date = end_date + timedelta(weeks=TOURNAMENT_HARD_STOP_WEEKS)

    if today > hard_stop_date:
        raise TournamentExpiredError(
            f"Tournament '{tournament_id}' ended on {end_date_str} and hard stop "
            f"date ({hard_stop_date.date()}) has passed. Please update its tournament id and "
            f"end date (and TOURNAMENT_HARD_STOP_WEEKS if needed) in constants.py for the new season."
        )
    if today >= stale_from:
        days_past = (today - end_date).days
        days_until_error = (hard_stop_date - today).days
        log.warning(
            f"⚠️  Tournament '{tournament_id}' likely ended on {end_date_str} "
            f"({days_past} days ago). Update constants.py for the new season! "
            f"Bot will error out in {days_until_error} days."
        )
        return True
    return False


# --- Cup-season configuration reminder (dated, DISCHARGED for fall 2026, re-armable) ---

# Discharged 2026-09-03; re-arm instructions: docs/constants.md "FALL_CUP_SLUG".
FALL_CUP_SLUG: str = METACULUS_CUP_ID  # one definition, so the probe's slug list and the reminder can't drift
FALL_CUP_REMINDER_DATE: str = "2026-09-15"
FALL_CUP_CONFIGURED: bool = True  # set False to re-arm the reminder for the next cup season


def fall_cup_reminder_due(today: date | None = None) -> bool:
    """Whether the cup-season configuration reminder should redden runs.

    False before ``FALL_CUP_REMINDER_DATE``, and always False while
    ``FALL_CUP_CONFIGURED`` is True — which it is, so this returns False on every date
    until somebody re-arms it. ``today`` defaults to the system clock read at CALL time,
    same contract as ``credit_alerts_active`` below: tests inject a fixed date, and a
    long-lived process crosses the date without a redeploy.
    """
    if FALL_CUP_CONFIGURED:
        return False
    # Local calendar day is deliberate here. Receipt: docs/constants.md "fall_cup_reminder_due".
    return (today or date.today()) >= date.fromisoformat(FALL_CUP_REMINDER_DATE)  # noqa: DTZ011  # see comment above


def check_fall_cup_reminder(logger: logging.Logger | None = None, today: date | None = None) -> bool:
    """Log the loud FALL_CUP_REMINDER line when due; return whether it fired.

    Dormant while ``FALL_CUP_CONFIGURED`` is True (the shipped state since 2026-09-03).
    When re-armed, the caller (cli.main) holds the returned bool and exits non-zero at end
    of run, the same shape as the credit-floor path: forecasting and publishing complete
    normally, and the red exit is purely the reminder signal.
    """
    if not fall_cup_reminder_due(today):
        return False
    log = logger or logging.getLogger(__name__)
    log.error(
        f"FALL_CUP_REMINDER: the Metaculus Cup season constants look unconfigured. "
        f"METACULUS_CUP_ID still points at {FALL_CUP_SLUG} — re-point it at the new season's "
        f"DATED slug (there is no auto-resolving 'metaculus-cup' spelling left; Metaculus "
        f"answers HTTP 400 for that one) and enable the 'Forecast on Metaculus Cup' workflow "
        f"on GitHub. Flip FALL_CUP_CONFIGURED=True in constants.py to retire this reminder. "
        f"This run will exit non-zero as the reminder signal."
    )
    return True


load_environment()  # early, so ASKNEWS_* values are read correctly at import time in local runs

DEFAULT_MAX_CONCURRENT_RESEARCH: int = 6  # conservative for AskNews; adjust after observing rate limits

BENCHMARK_BATCH_SIZE: int = 4  # modest, to balance concurrency against provider rate limits

# One budget per section, trimmed before assembly. Receipt: docs/constants.md "FORECASTS_SECTION_CHAR_LIMIT".
FORECASTS_SECTION_CHAR_LIMIT: int = 89_999
RESEARCH_SECTION_CHAR_LIMIT: int = 44_999
SUMMARY_SECTION_CHAR_LIMIT: int = 13_999
COMMENT_CHAR_LIMIT: int = 149_999

RESEARCH_PROVIDER_ENV: str = "RESEARCH_PROVIDER"  # auto|asknews|exa|perplexity|openrouter, case-insensitive

# A URL list here replaces cli.py's EXAMPLE_QUESTIONS. Receipt: docs/constants.md "TEST_QUESTIONS_OVERRIDE_ENV".
TEST_QUESTIONS_OVERRIDE_ENV: str = "TEST_QUESTIONS_OVERRIDE"

# Named so the literals are not duplicated. Receipt: docs/constants.md "OPENROUTER_API_KEY_ENV".
OPENROUTER_API_KEY_ENV: str = "OPENROUTER_API_KEY"
OAI_ANTH_OPENROUTER_KEY_ENV: str = "OAI_ANTH_OPENROUTER_KEY"
ASKNEWS_CLIENT_ID_ENV: str = "ASKNEWS_CLIENT_ID"
ASKNEWS_SECRET_ENV: str = "ASKNEWS_SECRET"  # noqa: S105  # env var NAME, not a credential
EXA_API_KEY_ENV: str = "EXA_API_KEY"
PERPLEXITY_API_KEY_ENV: str = "PERPLEXITY_API_KEY"
METACULUS_TOKEN_ENV: str = "METACULUS_TOKEN"  # noqa: S105  # env var NAME, not a credential
MANTIC_TOKEN_ENV: str = "MANTIC_TOKEN"  # noqa: S105  # env var NAME, not a credential; personal, never donated
# Master switch; a Mantic run sets it false and fails shut. Receipt: docs/constants.md "donated_openrouter_key_enabled".
DONATED_OPENROUTER_KEY_ENABLED_ENV: str = "DONATED_OPENROUTER_KEY_ENABLED"


def env_flag_enabled(env_name: str, *, default: bool = False) -> bool:
    """Return True iff env var is set to "true"/"1"/"yes" (case-insensitive).

    When the env var is unset (or empty string), returns ``default``.
    Explicit "false"/"0"/"no" always returns False, regardless of default.
    """
    if env_name in _FREE_MODE_FORCED_OFF_FLAGS and free_mode_enabled():
        # FREE_MODE hard-off: a paid research path stays off whatever its own env var says,
        # so a stray workflow flag cannot spend money. See the FREE MODE section at the bottom.
        return False
    if env_name == GEMINI_SEARCH_ENABLED_ENV and free_mode_blocks_gemini_search():
        return False
    raw = os.getenv(env_name, "").lower()
    if raw == "":
        return default
    if raw in ("true", "1", "yes"):
        return True
    if raw in ("false", "0", "no"):
        return False
    return default


def _int_env(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None:
        return default
    raw = raw.strip()
    if raw == "":
        return default
    try:
        return int(raw)
    except (ValueError, TypeError):
        return default


def _float_env(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None:
        return default
    raw = raw.strip()
    if raw == "":
        return default
    try:
        return float(raw)
    except (ValueError, TypeError):
        return default


def _date_env(name: str, default: date) -> date:
    """Parse an ISO ``YYYY-MM-DD`` env var into a date, falling back on garbage."""
    raw = os.getenv(name)
    if raw is None:
        return default
    raw = raw.strip()
    if raw == "":
        return default
    try:
        return date.fromisoformat(raw)
    except ValueError:
        return default


# Global in-process and conservative for pro plans. Receipt: docs/constants.md "ASKNEWS_MAX_CONCURRENCY".
ASKNEWS_MAX_CONCURRENCY: int = max(1, _int_env("ASKNEWS_MAX_CONCURRENCY", 1))
ASKNEWS_MAX_RPS: float = max(0.1, _float_env("ASKNEWS_MAX_RPS", 0.8))

ASKNEWS_MAX_TRIES: int = max(1, _int_env("ASKNEWS_MAX_TRIES", 3))
ASKNEWS_BACKOFF_SECS: float = max(0.0, _float_env("ASKNEWS_BACKOFF_SECS", 2.0))
# Above the whole two-phase retry envelope. Receipt: docs/constants.md "ASKNEWS_WALL_TIMEOUT".
ASKNEWS_WALL_TIMEOUT: int = 300

# --- OpenRouter credit telemetry ---

# Early warning with lead time; only Metaculus can refill. Receipt: docs/constants.md "OPENROUTER_CREDIT_FLOOR_USD".
OPENROUTER_CREDIT_FLOOR_USD: float = _float_env("OPENROUTER_CREDIT_FLOOR_USD", 100.0)

# Suppresses the ALERTS, never the CREDIT_* logs. Receipt: docs/constants.md "CREDIT_ALERT_RESUME_DATE".
CREDIT_ALERT_RESUME_DATE: date = _date_env("OPENROUTER_CREDIT_ALERT_RESUME_DATE", date(2026, 9, 3))

# Well above the 41k gap-fill v2 peak, so a fire is a blow-up. Receipt: docs/constants.md "PROMPT_TOKENS_ALERT_THRESHOLD".
PROMPT_TOKENS_ALERT_THRESHOLD: int = 150_000


def credit_alerts_active(today: date | None = None) -> bool:
    """Whether credit shortfalls should still exit non-zero.

    False during the suppression window, True from ``CREDIT_ALERT_RESUME_DATE``
    onward. ``today`` defaults to the system clock read at CALL time (not at
    import), so a long-lived process crosses the resume date without a redeploy
    and tests can inject a fixed date instead of depending on the wall clock.
    """

    # Local calendar day is deliberate here. Receipt: docs/constants.md "fall_cup_reminder_due".
    return (today or date.today()) >= CREDIT_ALERT_RESUME_DATE  # noqa: DTZ011  # see comment above


# Ships EMPTY; dated and per-venue. Receipt: docs/constants.md "PROVIDER_DEGRADATION_SUPPRESSED_UNTIL".
PROVIDER_DEGRADATION_SUPPRESSED_UNTIL: dict[str, date] = {}


def provider_degradation_alerts_active(venue: str, today: date | None = None) -> bool:
    """Whether ``venue``'s provider-degradation findings should still exit non-zero.

    ``today`` defaults to the system clock read at CALL time (not at import), so a
    resume needs no redeploy and tests can inject a fixed date. A venue with no
    entry is always alertable.
    """
    resume = PROVIDER_DEGRADATION_SUPPRESSED_UNTIL.get(venue)
    # Local calendar day is deliberate here. Receipt: docs/constants.md "fall_cup_reminder_due".
    return resume is None or (today or date.today()) >= resume  # noqa: DTZ011  # see comment above


# --- Forecasting clamps and numeric smoothing ---

# The clip half of Preseen-Atlas's tail protection. Receipt: docs/constants.md "BINARY_PROB_MIN".
BINARY_PROB_MIN: float = 0.02
BINARY_PROB_MAX: float = 0.98

# Telemetry only, inclusive at both edges. Receipt: docs/constants.md "EXTREME_CALL_LOW".
EXTREME_CALL_LOW: float = 0.05
EXTREME_CALL_HIGH: float = 0.95

# Aliased so telemetry and clamp cannot drift. Receipt: docs/constants.md "THIN_PUBLISH_BINARY_FLOOR".
THIN_PUBLISH_BINARY_FLOOR: float = EXTREME_CALL_LOW
THIN_PUBLISH_BINARY_CEIL: float = EXTREME_CALL_HIGH

# A no-op on our output under ft 0.2.92's PredictedOptionList validator. Receipt: docs/constants.md "MC_PROB_MIN".
MC_PROB_MIN: float = 0.01
MC_PROB_MAX: float = 0.99

# Present only where that bound is OPEN; they share ``bin_probs`` with the labels so one object sums to 1.
PMF_BELOW_RANGE_KEY: str = "below_range"
PMF_ABOVE_RANGE_KEY: str = "above_range"

# --- Post-hoc Platt calibration of the final published probability ---

# Hard absolute caps after the logistic transform. Receipt: docs/constants.md "PLATT_CALIBRATION_ENABLED_ENV".
PLATT_CALIBRATION_ENABLED_ENV: str = "PLATT_CALIBRATION_ENABLED"
PLATT_BINARY_MAX_ABS_DEVIATION: float = 0.10
PLATT_MC_MAX_ABS_DEVIATION: float = 0.05

# Numeric CDF smoothing and spacing; the pipeline that consumes them is docs/numeric_pipeline.md.
NUM_VALUE_EPSILON_MULT: float = 1e-9
NUM_SPREAD_DELTA_MULT: float = 1e-6
NUM_MIN_PROB_STEP: float = 5e-5
NUM_MAX_STEP: float = 0.2
NUM_RAMP_K_FACTOR: float = 3.0

DISCRETE_SNAP_MAX_INTEGERS: int = 200  # snapping for integer-outcome "continuous" questions
DISCRETE_SNAP_UNIFORM_MIX: float = 0.0

# --- Conditional Stacking Thresholds ---

# Probability range, not log-odds. Receipt: docs/constants.md "CONDITIONAL_STACKING_BINARY_PROB_RANGE_THRESHOLD".
CONDITIONAL_STACKING_BINARY_PROB_RANGE_THRESHOLD: float = 0.15
# Multiple choice: max per-option probability spread (max - min across models for worst option).
CONDITIONAL_STACKING_MC_MAX_OPTION_THRESHOLD: float = 0.20
# Numeric: max percentile spread normalized by question range (at 10th/50th/90th percentiles).
CONDITIONAL_STACKING_NUMERIC_NORMALIZED_THRESHOLD: float = 0.15

# --- Native Search Provider ---
NATIVE_SEARCH_ENABLED_ENV: str = "NATIVE_SEARCH_ENABLED"
NATIVE_SEARCH_MODEL_ENV: str = "NATIVE_SEARCH_MODEL"
# Critical-path research; sol->terra 2026-07-17, terra->sol (GPT-6, no Terra successor) 2026-09-22.
# gpt-6-sol -> gpt-6.1-sol 2026-09-29; request settings unchanged.
# Receipt: docs/constants.md "NATIVE_SEARCH_DEFAULT_MODEL".
NATIVE_SEARCH_DEFAULT_MODEL: str = "openai/gpt-6.1-sol"
NATIVE_SEARCH_MAX_TOKENS: int = 16_000  # no temperature / top_p: temperature=None, so litellm omits it
# The litellm per-request timeout, 240->360 on 2026-05-17. Receipt: docs/constants.md "NATIVE_SEARCH_TIMEOUT".
NATIVE_SEARCH_TIMEOUT: int = 360
# A hard wall the HTTP layer cannot defeat (2026-05-20). Receipt: docs/constants.md "NATIVE_SEARCH_WALL_TIMEOUT".
NATIVE_SEARCH_WALL_TIMEOUT: int = 420
# Low since 2026-05-20, ~4.5x faster. Receipt: docs/constants.md "NATIVE_SEARCH_REASONING_EFFORT_DEFAULT".
NATIVE_SEARCH_REASONING_EFFORT_ENV: str = "NATIVE_SEARCH_REASONING_EFFORT"
NATIVE_SEARCH_REASONING_EFFORT_DEFAULT: str = "low"
NATIVE_SEARCH_VERBOSITY_ENV: str = "NATIVE_SEARCH_VERBOSITY"
NATIVE_SEARCH_VERBOSITY_DEFAULT: str = "low"
NATIVE_SEARCH_MAX_RESULTS: int = 20  # web options passed to the OpenRouter plugins
NATIVE_SEARCH_CONTEXT_SIZE: str = "high"  # "low", "medium", "high"

# --- Perplexity (fallback research provider; dormant while AskNews wins the ladder) ---

# One constant; the two call sites drifted apart. Receipt: docs/constants.md "PERPLEXITY_RESEARCH_MODEL".
PERPLEXITY_RESEARCH_MODEL: str = "perplexity/sonar-reasoning-pro"
PERPLEXITY_RESEARCH_MODEL_VIA_OPENROUTER: str = f"openrouter/{PERPLEXITY_RESEARCH_MODEL}"

# Both call sites had NO wall bound at all. Receipt: docs/constants.md "PERPLEXITY_WALL_TIMEOUT".
PERPLEXITY_WALL_TIMEOUT: float = 300.0

# --- Resolution-Source Fetcher (Tier 1) ---

# The char caps here bound RAW fetched content only; LLM-emitted research is never truncated.
RESOLUTION_SOURCE_ENABLED_ENV: str = "RESOLUTION_SOURCE_ENABLED"
RESOLUTION_SOURCE_HTTP_TIMEOUT: float = 20.0  # per-request (probe: 0-2s typical; slack for slow gov sites)
RESOLUTION_SOURCE_WALL_TIMEOUT: float = 45.0  # hard cap on the whole provider
RESOLUTION_SOURCE_MAX_URLS: int = 5  # 58 URLs / 40 Qs ≈ 1.45 avg; bounds pathological multi-URL Qs
RESOLUTION_SOURCE_MAX_RESPONSE_BYTES: int = 5 * 1024 * 1024  # CISA KEV JSON ~1.5 MB; 5 MiB headroom
LOCAL_SOURCE_MAX_EXPANDED_BYTES: int = 20 * 1024 * 1024
LOCAL_SOURCE_MAX_ENTRIES: int = 128
LOCAL_SOURCE_MAX_SHEETS: int = 32
LOCAL_SOURCE_MAX_CELLS: int = 250_000
LOCAL_SOURCE_MAX_CHARS: int = 2_000_000
LOCAL_SOURCE_CACHE_MAX_BYTES: int = 64 * 1024 * 1024
LOCAL_SOURCE_READ_CHUNK_BYTES: int = 64 * 1024
LOCAL_SOURCE_CSV_SNIFF_CHARS: int = 8192
# The elbow of the full-extraction distribution. Receipt: docs/constants.md "RESOLUTION_SOURCE_PER_URL_MAX_CHARS".
RESOLUTION_SOURCE_PER_URL_MAX_CHARS: int = 6000
RESOLUTION_SOURCE_TOTAL_MAX_CHARS: int = 18000
# Above the longest provenance lead. Receipt: docs/constants.md "RESOLUTION_SOURCE_MIN_SECTION_CHARS".
RESOLUTION_SOURCE_MIN_SECTION_CHARS: int = 300
RESOLUTION_SOURCE_JS_WALL_MIN_CHARS: int = 100  # 200-OK with < this extracted text == JS wall (FINDINGS)
RESOLUTION_SOURCE_GLOBAL_CONCURRENCY: int = 5  # TCPConnector limit; per-host serialized separately
# The observed elbow: under this, chrome. Receipt: docs/constants.md "RESOLUTION_SOURCE_EMBED_SHELL_MAX_CHARS".
RESOLUTION_SOURCE_EMBED_SHELL_MAX_CHARS: int = 400
# Chrome tops out at 0.329; thinnest content 0.431. Receipt: docs/constants.md "RESOLUTION_SOURCE_CONTENT_SHARE_MIN".
RESOLUTION_SOURCE_CONTENT_LINE_MIN_CHARS: int = 60
RESOLUTION_SOURCE_CONTENT_SHARE_MIN: float = 0.38
# CPU spent after the body is in hand. Receipt: docs/constants.md "RESOLUTION_SOURCE_PRECISION_RETRY_MIN_BUDGET_S".
RESOLUTION_SOURCE_PRECISION_RETRY_MIN_BUDGET_S: float = 5.0
# --- Inline chart configs (Highcharts), read straight out of the page we already hold ---

# Zero LLM calls and no second request. Receipt: docs/constants.md "Inline chart configs".
RESOLUTION_SOURCE_CHART_MAX_CHARTS: int = 3
RESOLUTION_SOURCE_CHART_MAX_SERIES: int = 4  # IOM's widest chart is 3 series (Undetermined / Female / Male)
# Kept from the END; the resolving value is newest. Receipt: docs/constants.md "RESOLUTION_SOURCE_CHART_MAX_POINTS".
RESOLUTION_SOURCE_CHART_MAX_POINTS: int = 16
# Budgeted out of the per-URL page cap. Receipt: docs/constants.md "RESOLUTION_SOURCE_CHART_BLOCK_MAX_CHARS".
RESOLUTION_SOURCE_CHART_BLOCK_MAX_CHARS: int = 2000
# So a pathological page costs fixed work. Receipt: docs/constants.md "RESOLUTION_SOURCE_CHART_MAX_CANDIDATES".
RESOLUTION_SOURCE_CHART_MAX_CANDIDATES: int = 20
RESOLUTION_SOURCE_CHART_MAX_CONFIG_CHARS: int = 200_000
# --- Datawrapper second hop (Tier 2) ---

# Trackers hide their daily series in iframes trafilatura drops. Receipt: docs/constants.md "Datawrapper second hop".
RESOLUTION_SOURCE_DATAWRAPPER_MAX_CHARTS: int = 3
# One CDN host serializes the datasets. Receipt: docs/constants.md "RESOLUTION_SOURCE_DATAWRAPPER_MIN_HOP_BUDGET_S".
RESOLUTION_SOURCE_DATAWRAPPER_MIN_HOP_BUDGET_S: float = 3.0
RESOLUTION_SOURCE_DATAWRAPPER_HOP_WALL_MARGIN_S: float = 2.0  # so the inner bound fires before the outer wait_for
# Well under the page cap. Receipt: docs/constants.md "RESOLUTION_SOURCE_DATAWRAPPER_PER_DATASET_MAX_CHARS".
RESOLUTION_SOURCE_DATAWRAPPER_PER_DATASET_MAX_CHARS: int = 3000
# Months-old snapshots came back as HTTP 200. Receipt: docs/constants.md "RESOLUTION_SOURCE_DATAWRAPPER_MAX_AGE_DAYS".
RESOLUTION_SOURCE_DATAWRAPPER_MAX_AGE_DAYS: float = 30.0
# About OUR clock, shared by both guards. Receipt: docs/constants.md "RESOLUTION_SOURCE_CLOCK_SKEW_TOLERANCE".
RESOLUTION_SOURCE_CLOCK_SKEW_TOLERANCE: timedelta = timedelta(hours=6)

# --- Local document text (PDFs read with pypdf, `research/document_text.py`) ---

# A PDF we already hold is read locally. Receipt: docs/constants.md "Local document text".
DOCUMENT_TEXT_MAX_PAGES: int = 400
# A BETWEEN-PAGES checkpoint, not an elapsed bound. Receipt: docs/constants.md "DOCUMENT_TEXT_MAX_SECONDS".
DOCUMENT_TEXT_MAX_SECONDS: float = 20.0
DOCUMENT_TEXT_PDF_MAX_BYTES: int = 40 * 1024 * 1024  # ~6x the measured 6.7 MB file; refused before pypdf allocates
# Together ~3.6k chars, one cited page's order. Receipt: docs/constants.md "DOCUMENT_DIGEST_TOP_K".
DOCUMENT_DIGEST_TOP_K: int = 6
DOCUMENT_DIGEST_WINDOW_CHARS: int = 600
# Above this the digest serves it, not a paid read. Receipt: docs/constants.md "URL_CONTEXT_SIZE_GATE_TOKENS".
URL_CONTEXT_SIZE_GATE_TOKENS: int = 100_000

# --- Page digest (`research/page_digest.py`, the `page_digest_extractor` support role) ---

# "Luna is dirt cheap and medium will still be fast enough" (operator). luna->GPT-6 luna 2026-09-22,
# effort unchanged pending a decision. Receipt: docs/constants.md "PAGE_DIGEST_EXTRACTOR_MODEL".
PAGE_DIGEST_EXTRACTOR_MODEL: str = "openrouter/openai/gpt-6-luna"
PAGE_DIGEST_EXTRACTOR_EFFORT: str = "medium"
# 20 -> 30 s 2026-09-22; gpt-6-luna digests measured 1.4-4.8 s. Receipt: docs/constants.md "PAGE_DIGEST_EXTRACTOR_TIMEOUT_S".
PAGE_DIGEST_EXTRACTOR_TIMEOUT_S: float = 30.0
# Left to the caller's outer wait_for so the digest returns first. Receipt: docs/constants.md "PAGE_DIGEST_WALL_MARGIN_S".
PAGE_DIGEST_WALL_MARGIN_S: float = 2.0
# Under this a paid call cannot finish, so none is made. Receipt: docs/constants.md "PAGE_DIGEST_MIN_CALL_BUDGET_S".
PAGE_DIGEST_MIN_CALL_BUDGET_S: float = 5.0
# About 4k tokens, a third of the smallest probed prompt. Receipt: docs/constants.md "PAGE_DIGEST_PREFILTER_MAX_CHARS".
PAGE_DIGEST_PREFILTER_MAX_CHARS: int = 16_000

# --- Resolution-source escalation rungs (free ones: meta-refresh hop, local PDF read) ---

# Every rung self-bounds inside the 45 s wall. Receipt: docs/constants.md "RESOLUTION_SOURCE_RUNG_WALL_MARGIN_S".
RESOLUTION_SOURCE_RUNG_WALL_MARGIN_S: float = 2.0
RESOLUTION_SOURCE_META_REFRESH_MIN_BUDGET_S: float = 3.0  # one page GET; the "0-2 s typical" probe basis
# Doubles as extract_pdf_text's minimum max_seconds. Receipt: docs/constants.md "RESOLUTION_SOURCE_PDF_MIN_BUDGET_S".
RESOLUTION_SOURCE_PDF_MIN_BUDGET_S: float = 3.0

# --- Resolution-source escalation rungs that need a browser ---

# Pre-gate floor, under the transport's 15 s need. Receipt: docs/constants.md "RESOLUTION_SOURCE_RENDER_MIN_BUDGET_S".
RESOLUTION_SOURCE_RENDER_MIN_BUDGET_S: float = 12.0
# A CHARACTER count on page.content(), sized to the byte cap. Receipt: docs/constants.md "RENDERED_DOM_MAX_CHARS".
RENDERED_DOM_MAX_CHARS: int = RESOLUTION_SOURCE_MAX_RESPONSE_BYTES
# One GET against an already-probed host. Receipt: docs/constants.md "RESOLUTION_SOURCE_DERIVED_API_MIN_BUDGET_S".
RESOLUTION_SOURCE_DERIVED_API_MIN_BUDGET_S: float = 3.0
# --- The impersonated retry (research/impersonated_fetch.py, shared with gap-fill v2) ---

# A 403 is a TLS fingerprint verdict, recoverable client-side. Receipt: docs/constants.md "The impersonated retry".
RESOLUTION_SOURCE_IMPERSONATE_MIN_BUDGET_S: float = 3.0
# ON by default: free and triple-bounded. Receipt: docs/constants.md "RESOLUTION_SOURCE_IMPERSONATE_ENABLED_ENV".
RESOLUTION_SOURCE_IMPERSONATE_ENABLED_ENV: str = "RESOLUTION_SOURCE_IMPERSONATE_ENABLED"
# A spent budget still gets a token attempt. Receipt: docs/constants.md "RESOLUTION_SOURCE_MIN_HOP_TIMEOUT_S".
RESOLUTION_SOURCE_MIN_HOP_TIMEOUT_S: float = 0.5
# Pinned, not the floating "chrome" alias. Receipt: docs/constants.md "IMPERSONATE_BROWSER_TARGET".
IMPERSONATE_BROWSER_TARGET: str = "chrome146"
# --- Wayback Machine snapshots ---

# The one free route whose egress is not ours. Receipt: docs/constants.md "Wayback Machine snapshots".
RESOLUTION_SOURCE_WAYBACK_MAX_AGE_DAYS: float = 30.0
# The archive is slower and adds a redirect hop. Receipt: docs/constants.md "RESOLUTION_SOURCE_WAYBACK_MIN_BUDGET_S".
RESOLUTION_SOURCE_WAYBACK_MIN_BUDGET_S: float = 8.0
# One netloc, so Semaphore(1) serializes them. Receipt: docs/constants.md "RESOLUTION_SOURCE_WAYBACK_MAX_ATTEMPTS".
RESOLUTION_SOURCE_WAYBACK_MAX_ATTEMPTS: int = 2
# --- The one PAID rung: Gemini url_context, last and behind its own flag ---

# Default OFF in code, on per workflow yaml since 2026-09-04. Receipt: docs/constants.md "The one PAID rung".
RESOLUTION_SOURCE_URL_CONTEXT_ENABLED_ENV: str = "RESOLUTION_SOURCE_URL_CONTEXT_ENABLED"
# A model round-trip that also fetches. Receipt: docs/constants.md "RESOLUTION_SOURCE_URL_CONTEXT_MIN_BUDGET_S".
RESOLUTION_SOURCE_URL_CONTEXT_MIN_BUDGET_S: float = 15.0
# One SDK attempt, against gap-fill v2's two. Receipt: docs/constants.md "RESOLUTION_SOURCE_URL_CONTEXT_ATTEMPTS".
RESOLUTION_SOURCE_URL_CONTEXT_ATTEMPTS: int = 1
# Billed READS per question, not attempts. Receipt: docs/constants.md "RESOLUTION_SOURCE_URL_CONTEXT_MAX_ATTEMPTS".
RESOLUTION_SOURCE_URL_CONTEXT_MAX_ATTEMPTS: int = 2
# Tells not_addressed from a challenge page. Receipt: docs/constants.md "RESOLUTION_SOURCE_WITHHELD_REPLY_LOG_CHARS".
RESOLUTION_SOURCE_WITHHELD_REPLY_LOG_CHARS: int = 300

# --- Gemini Search Provider (Google AI Studio direct SDK) ---

# First-party Google Search grounding, a new index beside OpenRouter's Exa-backed one.
GEMINI_SEARCH_ENABLED_ENV: str = "GEMINI_SEARCH_ENABLED"
GEMINI_SEARCH_MODEL_ENV: str = "GEMINI_SEARCH_MODEL"
# Personal AI Studio key with no donated equivalent. Receipt: docs/constants.md "GOOGLE_API_KEY_ENV".
GOOGLE_API_KEY_ENV: str = "GOOGLE_API_KEY"
# OpenRouter Gemini routing only. Receipt: docs/constants.md "GEMINI_USE_DONATED_OPENROUTER_KEY_ENV".
GEMINI_USE_DONATED_OPENROUTER_KEY_ENV: str = "GEMINI_USE_DONATED_OPENROUTER_KEY"
# Verified live on the native SDK 2026-09-03. Receipt: docs/constants.md "GEMINI_SEARCH_DEFAULT_MODEL".
GEMINI_SEARCH_DEFAULT_MODEL: str = "gemini-3.8-flash"
# 6 min: a 10-round AFC chain takes 150-200 s. Receipt: docs/constants.md "GEMINI_SEARCH_TIMEOUT".
GEMINI_SEARCH_TIMEOUT: int = 360
# Per-call wall for resolving all cited search links; use the remaining search wall. Receipt: docs/constants.md "GEMINI_SEARCH_LINK_RESOLVE_TIMEOUT_S".
GEMINI_SEARCH_LINK_RESOLVE_TIMEOUT_S: float = 10.0
# Explicit (operator, 2026-09-03); the default is HIGH. Receipt: docs/constants.md "GEMINI_SEARCH_THINKING_LEVEL".
GEMINI_SEARCH_THINKING_LEVEL: str = "medium"
# Per-attempt cap just under the outer wall. Receipt: docs/constants.md "GEMINI_SEARCH_HTTP_TIMEOUT_MS".
GEMINI_SEARCH_HTTP_TIMEOUT_MS: int = 350_000
GEMINI_SEARCH_HTTP_ATTEMPTS: int = 2
# A tier lower (operator, 2026-09-03). Receipt: docs/constants.md "GAP_FILL_V2_READER_THINKING_LEVEL".
GAP_FILL_V2_READER_THINKING_LEVEL: str = "low"
GAP_FILL_V2_READER_HTTP_ATTEMPTS: int = 2

# --- Second-pass gap-fill ---

# Analyzer then parallel resolvers, failing soft to first-pass research alone.
GAP_FILL_ENABLED_ENV: str = "GAP_FILL_ENABLED"
# Non-grounded decomposition under a tight wall. terra->sol (GPT-6, no Terra successor) 2026-09-22.
# gpt-6-sol -> gpt-6.1-sol 2026-09-29; request settings unchanged.
# Receipt: docs/constants.md "GAP_FILL_ANALYZER_MODEL".
GAP_FILL_ANALYZER_MODEL: str = "openrouter/openai/gpt-6.1-sol"
# 5 -> 4 on 2026-07-20; do NOT go below 4. Receipt: docs/constants.md "GAP_FILL_MAX_GAPS".
GAP_FILL_MAX_GAPS: int = 4
GAP_FILL_ANALYZER_TIMEOUT: int = 120  # tight, so a hung analyzer cannot hold a research slot
# Headroom over the request timeout. Receipt: docs/constants.md "GAP_FILL_ANALYZER_WALL_TIMEOUT".
GAP_FILL_ANALYZER_WALL_TIMEOUT: int = 135
GAP_FILL_MIN_RESEARCH_CHARS: int = 200  # under this every provider likely soft-failed
# Moved off grounded Gemini 2026-06-25; sol->terra 2026-07-20; terra->sol (GPT-6, no Terra successor)
# 2026-09-22; gpt-6-sol -> gpt-6.1-sol 2026-09-29. Receipt: docs/constants.md "GAP_FILL_RESOLVER_MODEL".
GAP_FILL_RESOLVER_MODEL: str = "openai/gpt-6.1-sol"
GAP_FILL_RESOLVER_REASONING_EFFORT: str = "low"

# --- Agentic gap-fill v2 (bounded research loop) ---

# A bounded loop, concurrent with v1 and soft-failing to "". Receipt: docs/agentic_gap_fill.md.
GAP_FILL_V2_ENABLED_ENV: str = "GAP_FILL_V2_ENABLED"
GAP_FILL_IMAGE_MAX_SOURCE_PIXELS: int = 25_000_000
GAP_FILL_IMAGE_MAX_EDGE: int = 2048
GAP_FILL_IMAGE_MAX_PIXELS: int = 2_000_000
GAP_FILL_IMAGE_MAX_BYTES: int = 2 * 1024 * 1024
GAP_FILL_IMAGE_MAX_VIEWS: int = 4
GAP_FILL_IMAGE_MAX_LEADS: int = 3
GAP_FILL_IMAGE_LEADS_MAX_CHARS: int = 1000
GAP_FILL_IMAGE_METADATA_MAX_CHARS: int = 160
GAP_FILL_V2_TOOL_BUDGET_LINE_RESERVE_CHARS: int = 512
# terra-low won the blind 5-arm replay eval 2026-07-17; terra->sol (GPT-6, no Terra successor)
# 2026-09-22; gpt-6-sol -> gpt-6.1-sol 2026-09-29, effort default unchanged at low.
# Receipt: docs/constants.md "GAP_FILL_V2_DRIVER_MODEL".
GAP_FILL_V2_DRIVER_MODEL: str = os.getenv("GAP_FILL_V2_DRIVER_MODEL") or "openai/gpt-6.1-sol"
GAP_FILL_V2_DRIVER_EFFORT: str = os.getenv("GAP_FILL_V2_DRIVER_EFFORT") or "low"
# A wrong id, or a robots-gated host, kills the rung silently. Receipt: docs/constants.md "GAP_FILL_V2_READER_MODEL".
GAP_FILL_V2_READER_MODEL: str = os.getenv("GAP_FILL_V2_READER_MODEL") or "gemini-3.8-flash"
# Raised with the W2 ambition floor 2026-07-21. Receipt: docs/constants.md "GAP_FILL_V2_MAX_TOOL_CALLS".
GAP_FILL_V2_MAX_TOOL_CALLS: int = _int_env("GAP_FILL_V2_MAX_TOOL_CALLS", 30)
# Inside v1's worst-case envelope. Receipt: docs/constants.md "GAP_FILL_V2_WALL_DEADLINE".
GAP_FILL_V2_WALL_DEADLINE: float = _float_env("GAP_FILL_V2_WALL_DEADLINE", 540.0)
# Under this, only the conclude tool is accepted, forcing a wrap-up inside the wall deadline.
GAP_FILL_V2_CONCLUDE_THRESHOLD: float = _float_env("GAP_FILL_V2_CONCLUDE_THRESHOLD", 90.0)
# The JS-wall heuristic that escalates plain HTTP to headless Chromium; tools.py consumes it.
GAP_FILL_V2_MIN_CONTENT_CHARS: int = _int_env("GAP_FILL_V2_MIN_CONTENT_CHARS", 500)
# Independent of v1's cap; v2 gaps share one tool budget. Receipt: docs/constants.md "GAP_FILL_V2_MAX_GAPS".
GAP_FILL_V2_MAX_GAPS: int = _int_env("GAP_FILL_V2_MAX_GAPS", 4)

# --- Financial Data Provider ---
FINANCIAL_DATA_ENABLED_ENV: str = "FINANCIAL_DATA_ENABLED"
FRED_API_KEY_ENV: str = "FRED_API_KEY"
# Capability-saturated, so the cheapest capable tier. luna->GPT-6 luna 2026-09-22.
# Receipt: docs/constants.md "FINANCIAL_CLASSIFIER_MODEL".
FINANCIAL_CLASSIFIER_MODEL: str = "openrouter/openai/gpt-6-luna"
FINANCIAL_CLASSIFIER_TIMEOUT: int = 30
# Never spent as a bare period="Nd". Receipt: docs/constants.md "FINANCIAL_YFINANCE_LOOKBACK_DAYS".
FINANCIAL_YFINANCE_LOOKBACK_DAYS: int = 390
FINANCIAL_YFINANCE_RECENT_DAYS: int = 30
# Screens a vendor-noise-dominated series (q44797). Receipt: docs/constants.md "FINANCIAL_VARIANCE_RATIO_LAG".
FINANCIAL_VARIANCE_RATIO_LAG: int = 5
FINANCIAL_VARIANCE_RATIO_FLOOR: float = 0.6
FINANCIAL_VARIANCE_RATIO_MIN_RETURNS: int = 120
# Revising series resolve on the FIRST print. Receipt: docs/constants.md "FINANCIAL_FRED_VINTAGE_PRINTS".
FINANCIAL_FRED_VINTAGE_PRINTS: int = 4
# Unbounded before, and the executor is shared. Receipt: docs/constants.md "MAX_FINANCIAL_IDENTIFIERS".
MAX_FINANCIAL_IDENTIFIERS: int = 12

# --- SEC EDGAR client (research/sec_edgar.py; standalone, not yet a ladder rung) ---

# Unset means the client refuses to dial: no anonymous User-Agent. Receipt: docs/constants.md "SEC_EDGAR_CONTACT_EMAIL_ENV".
SEC_EDGAR_CONTACT_EMAIL_ENV: str = "SEC_EDGAR_CONTACT_EMAIL"
# SEC's fair-access form is "<company or person> <contact email>". Receipt: docs/constants.md "SEC_EDGAR_USER_AGENT_TEMPLATE".
SEC_EDGAR_USER_AGENT_TEMPLATE: str = "metaculus-bot {contact_email}"
# Under SEC's published 10/s ceiling, with margin for sleep granularity. Receipt: docs/constants.md "SEC_EDGAR_MAX_REQUESTS_PER_SECOND".
SEC_EDGAR_MAX_REQUESTS_PER_SECOND: float = 8.0
# A large filer's companyfacts and an inline-XBRL 10-K both pass 5 MiB. Receipt: docs/constants.md "SEC_EDGAR_MAX_RESPONSE_BYTES".
SEC_EDGAR_MAX_RESPONSE_BYTES: int = 16 * 1024 * 1024

# --- Soft deadlines to keep batch wall-clock inside the tournament cron window ---

# Caps one stuck forecaster at a loud drop. Receipt: docs/constants.md "FORECASTER_SOFT_DEADLINE".
FORECASTER_SOFT_DEADLINE: int = 600

# 1 since 2026-07-20; drops stay CI-visible. Receipt: docs/constants.md "MIN_FORECASTERS_TO_PUBLISH".
MIN_FORECASTERS_TO_PUBLISH: int = 1

# Named because two deadlines are sized against it. Receipt: docs/constants.md "METACULUS_CLOSE_WINDOW_SECONDS".
METACULUS_CLOSE_WINDOW_SECONDS: int = 3600

# The remainder is exactly the stacking budget. Receipt: docs/constants.md "PER_QUESTION_WALL_CLOCK_DEADLINE".
PER_QUESTION_WALL_CLOCK_DEADLINE: int = 3400

# Clears both publish POSTs plus headroom. Receipt: docs/constants.md "WALL_CLOCK_STACKING_MIN_BUDGET".
WALL_CLOCK_STACKING_MIN_BUDGET: int = 200

# --- Close-aware per-question time budget (metaculus_bot/time_budget.py) ---

# Held back so the PREDICTION POST can still land. Receipt: docs/constants.md "PUBLISH_RESERVE_SECONDS".
PUBLISH_RESERVE_SECONDS: int = 100

# Exactly the full pipeline's configured worst case. Receipt: docs/constants.md "TIME_BUDGET_FAST_PATH_THRESHOLD".
TIME_BUDGET_FAST_PATH_THRESHOLD: int = 1815

# Below ~5 minutes nothing lands, so intake forfeits. Receipt: docs/constants.md "TIME_BUDGET_MIN_VIABLE_S".
TIME_BUDGET_MIN_VIABLE_S: int = 150

# ONE fixed window; a rolling share compounds to ~75%. Receipt: docs/constants.md "RESEARCH_PHASE_BUDGET_SHARE".
RESEARCH_PHASE_BUDGET_SHARE: float = 0.5

# Stock forecasting-tools POSTs with no timeout. Receipt: docs/constants.md "PUBLISH_POST_TIMEOUT".
PUBLISH_POST_TIMEOUT: int = 45
PUBLISH_POST_RETRIES: int = 1

# Sized for a CDN/WAF overload that clears in 10-60 s. Receipt: docs/constants.md "FETCH_GET_TIMEOUT".
FETCH_GET_TIMEOUT: int = 60
FETCH_GET_RETRIES: int = 2
FETCH_GET_BACKOFF_BASE: float = 10.0
FETCH_GET_BACKOFF_JITTER: float = 3.0

# Just above the stacker LLM's own litellm timeout. Receipt: docs/constants.md "STACKER_SOFT_DEADLINE".
STACKER_SOFT_DEADLINE: int = 500
STACKER_FALLBACK_SOFT_DEADLINE: int = 300

# The analyzer's own bound is looser than the crux's use. Receipt: docs/constants.md "CRUX_SOFT_DEADLINE".
CRUX_SOFT_DEADLINE: int = 180

# Matches the summarizer's litellm per-request timeout. Receipt: docs/constants.md "SUMMARIZER_WALL_TIMEOUT".
SUMMARIZER_WALL_TIMEOUT: int = 300

# --- Benchmark driver tuning ---
HEARTBEAT_INTERVAL: int = 60
FETCH_RETRY_BACKOFFS: list[int] = [5, 15]
TYPE_MIX: tuple[float, float, float] = (0.5, 0.25, 0.25)  # (binary, numeric, multiple_choice)
FETCH_PACING_SECONDS: int = 2

# =============================================================================
# BACKTEST SETTINGS
# =============================================================================
BACKTEST_DEFAULT_RESOLVED_AFTER: str = "2025-12-01"
BACKTEST_DEFAULT_TOURNAMENT: str = "fall-aib-2025"
BACKTEST_DEFAULT_MIN_FORECASTERS: int = 40
BACKTEST_OVERFETCH_RATIO: int = 3
# Saturated backtest-only screen, cheapest capable tier. luna->GPT-6 luna 2026-09-22.
# Receipt: docs/constants.md "LEAKAGE_DETECTOR_MODEL".
LEAKAGE_DETECTOR_MODEL: str = "openrouter/openai/gpt-6-luna"

# --- Per-type stacking gates ---

# All three default DISABLED; numeric is evidence-backed. Receipt: docs/constants.md "BINARY_STACKING_ENABLED_ENV".
BINARY_STACKING_ENABLED_ENV: str = "BINARY_STACKING_ENABLED"
MC_STACKING_ENABLED_ENV: str = "MC_STACKING_ENABLED"
NUMERIC_STACKING_ENABLED_ENV: str = "NUMERIC_STACKING_ENABLED"

# --- Prediction-market provider (Workstream G) ---

# Hard-disabled under is_benchmarking. Receipt: docs/constants.md "PREDICTION_MARKETS_ENABLED_ENV".
PREDICTION_MARKETS_ENABLED_ENV: str = "PREDICTION_MARKETS_ENABLED"

# 150 is the ranked pipeline's 131.5 s worst case plus margin. Receipt: docs/constants.md "PREDICTION_MARKET_TIMEOUT".
PREDICTION_MARKET_TIMEOUT: float = float(os.environ.get("PREDICTION_MARKET_TIMEOUT", "150.0"))

# --- Ranked market retrieval (the two LLM stages and the catalogue pull) ---

# The ranker gets NO retry (36/36 parsed first try). Receipt: docs/constants.md "MARKET_QUERY_AUTHOR_WALL_TIMEOUT".
MARKET_QUERY_AUTHOR_WALL_TIMEOUT: float = 20.0
MARKET_QUERY_AUTHOR_BACKOFFS: tuple[float, ...] = (1.0,)
MARKET_RANKER_WALL_TIMEOUT: float = 60.0
MARKET_RANKER_BACKOFFS: tuple[float, ...] = ()

# KALSHI_PAGE_SLEEP_S is measured on the value itself. Receipt: docs/constants.md "KALSHI_CATALOGUE_WALL_TIMEOUT".
KALSHI_CATALOGUE_WALL_TIMEOUT: float = 40.0
KALSHI_PAGE_SLEEP_S: float = 0.25
KALSHI_PREFETCH_EVENT_LIMIT: int = 20_000
KALSHI_PREFETCH_MAX_PAGES: int = 120

# --- Time-Series Anchor Provider (Phase B) ---

# An empirical band, no model selection, backtest-safe. Receipt: docs/constants.md "TS_ANCHOR_ENABLED_ENV".
TS_ANCHOR_ENABLED_ENV: str = "TS_ANCHOR_ENABLED"
# OFF until the text-vs-image A/B; matplotlib is dev-only. Receipt: docs/constants.md "TS_ANCHOR_CHART_ENABLED_ENV".
TS_ANCHOR_CHART_ENABLED_ENV: str = "TS_ANCHOR_CHART_ENABLED"
# Fetches run in to_thread under wait_for; a hung endpoint soft-fails to "".
TS_ANCHOR_TIMEOUT: float = float(os.environ.get("TS_ANCHOR_TIMEOUT", "20.0"))
TS_ANCHOR_HTTP_TIMEOUT: float = 15.0
# The spread window excludes negative WTI (2020-04-20). Receipt: docs/constants.md "TS_ANCHOR_LOOKBACK_YEARS".
TS_ANCHOR_LOOKBACK_YEARS: int = 15
TS_ANCHOR_SPREAD_LOOKBACK_YEARS: int = 5
TS_ANCHOR_SECTION_MAX_CHARS: int = 6000  # self-budgeted, so multi-leg spreads stay bounded
TS_ANCHOR_NATIVE_TABLE_ROWS: int = 10  # last-N native rows; weekly ~3 months, monthly ~2 years
TS_ANCHOR_WEEKLY_TABLE_ROWS: int = 13
TS_ANCHOR_MONTHLY_TABLE_ROWS: int = 24
# Without it the backstop disarms on open bounds. Receipt: docs/constants.md "TS_ANCHOR_OPEN_BOUND_SPAN_TOLERANCE".
TS_ANCHOR_OPEN_BOUND_SPAN_TOLERANCE: float = 0.25

# --- Research persistence (write path for backtest replay) ---
PERSIST_RESEARCH_ENABLED_ENV: str = "PERSIST_RESEARCH_ENABLED"

# --- Raw research-provider payload logging (durable GHA-artifact tape) ---

# Each provider's RAW return as JSONL. Receipt: docs/constants.md "RAW_RESEARCH_LOG_ENABLED_ENV".
RAW_RESEARCH_LOG_ENABLED_ENV: str = "RAW_RESEARCH_LOG_ENABLED"
# run_logs/ is already teed and uploaded wholesale. Receipt: docs/constants.md "RAW_RESEARCH_LOG_DIR_ENV".
RAW_RESEARCH_LOG_DIR_ENV: str = "RAW_RESEARCH_LOG_DIR"
RAW_RESEARCH_LOG_DIR_DEFAULT: str = "run_logs"
# Beyond this a payload becomes a truncation marker. Receipt: docs/constants.md "RAW_RESEARCH_MAX_PAYLOAD_CHARS".
RAW_RESEARCH_MAX_PAYLOAD_CHARS: int = 200_000


# =============================================================================
# FREE MODE (ollymcbride-bot fork): zero-cost operation on free-tier models only
# =============================================================================
#
# FREE_MODE=true swaps EVERY LLM call onto free-tier models (OpenRouter ``:free`` variants,
# Google AI Studio free-tier Gemini, optional NVIDIA NIM free endpoints) behind per-slot fallback
# chains (``metaculus_bot/free_mode.py``), and hard-disables every research path that spends
# money. Unset (or false), nothing below changes behaviour: the paid path is untouched, so donated
# credits are switched on by adding secrets and setting FREE_MODE=false.
#
# Read at import by llm_configs (after load_environment above, so a .env FREE_MODE is honoured)
# and at call time everywhere else.
FREE_MODE_ENV: str = "FREE_MODE"
NVIDIA_API_KEY_ENV: str = "NVIDIA_API_KEY"
# Optional free LLM keys (2026-10-12). Absent key => that provider's links drop out of every chain.
# Groq Free plan: no card; gpt-oss-120b / gpt-oss-20b / qwen3.8-27b at 30 RPM, 1K RPD, 8K TPM,
# 200K TPD per org (console.groq.com/docs/rate-limits). Upgrading needs a card, so a card-less
# org cannot be billed.
GROQ_API_KEY_ENV: str = "GROQ_API_KEY"
# Mistral Studio "Free mode": no card (phone verification), monthly token allowance, lowest rate
# limits; Mistral describes it as for evaluation/prototyping and may train on free-mode traffic
# unless opted out (help.mistral.ai). Usage stops at the allowance unless pay-as-you-go is enabled.
MISTRAL_API_KEY_ENV: str = "MISTRAL_API_KEY"
# Opt-in for Gemini grounded search under FREE_MODE. Free Google Search grounding exists ONLY on
# gemini-2.5-flash / -flash-lite (500 RPD, shared; every Gemini 3.x model reads "Not available" on
# the free tier per ai.google.dev/gemini-api/docs/pricing, checked 2026-10-12), and 2.5 is reported
# closed to newly created keys, so it stays off unless the operator confirms their key reaches it.
FREE_MODE_ALLOW_GEMINI_GROUNDING_ENV: str = "FREE_MODE_ALLOW_GEMINI_GROUNDING"
FREE_MODE_GEMINI_GROUNDING_MODEL: str = "gemini-2.5-flash"
# Gemini 2.x takes a thinking budget and rejects ``thinking_level``; the grounding call omits it.
GEMINI_NO_THINKING_LEVEL_PREFIX: str = "gemini-2."
# How many ensemble slots to run (each slot is a fallback chain). Median aggregation is unchanged.
FREE_MODE_ENSEMBLE_SIZE_ENV: str = "FREE_MODE_ENSEMBLE_SIZE"
FREE_MODE_ENSEMBLE_SIZE_DEFAULT: int = 4


def free_mode_enabled() -> bool:
    """Whether the zero-cost FREE_MODE is on (``FREE_MODE=true``). Default off: the paid path."""
    raw = os.getenv(FREE_MODE_ENV, "").strip().lower()
    return raw in ("true", "1", "yes")


def free_mode_gemini_grounding_allowed() -> bool:
    """FREE_MODE only: whether the operator opted in to free-tier Gemini grounded search."""
    raw = os.getenv(FREE_MODE_ALLOW_GEMINI_GROUNDING_ENV, "").strip().lower()
    return raw in ("true", "1", "yes")


def free_mode_ensemble_size() -> int:
    """FREE_MODE ensemble slot count, clamped to the chains defined below."""
    return max(
        1, min(_int_env(FREE_MODE_ENSEMBLE_SIZE_ENV, FREE_MODE_ENSEMBLE_SIZE_DEFAULT), len(FREE_MODE_FORECASTER_CHAINS))
    )


# Every flag here is forced OFF under FREE_MODE by ``env_flag_enabled``. Most drive a paid model
# or API (gpt-6.1-sol native search, gap-fill v1/v2's sol driver + Exa + paid reads, the Gemini
# url_context paid rung); stacking stays off as in prod, and the TS chart image is off because
# it is a vision side-channel most free models cannot take. GEMINI_SEARCH_ENABLED is handled by
# ``free_mode_blocks_gemini_search`` below because it has an opt-in.
_FREE_MODE_FORCED_OFF_FLAGS: frozenset[str] = frozenset(
    {
        NATIVE_SEARCH_ENABLED_ENV,
        GAP_FILL_ENABLED_ENV,
        GAP_FILL_V2_ENABLED_ENV,
        RESOLUTION_SOURCE_URL_CONTEXT_ENABLED_ENV,
        BINARY_STACKING_ENABLED_ENV,
        MC_STACKING_ENABLED_ENV,
        NUMERIC_STACKING_ENABLED_ENV,
        TS_ANCHOR_CHART_ENABLED_ENV,
    }
)


def free_mode_blocks_gemini_search() -> bool:
    """True iff FREE_MODE is on and the operator has NOT opted in to free-tier grounding."""
    return free_mode_enabled() and not free_mode_gemini_grounding_allowed()


# --- Free model ids (live-checked 2026-10-12; see docs in the fork's README "Free mode") ---
#
# Slugs use litellm provider prefixes: ``openrouter/...:free`` (OPENROUTER_API_KEY),
# ``gemini/...`` (Google AI Studio, GOOGLE_API_KEY) and ``nvidia_nim/...`` (NVIDIA_API_KEY). A link
# whose key is absent is dropped from its chain at build time. ``free_mode.assert_free_model``
# refuses any OpenRouter slug without ``:free`` and any Gemini id outside the free-tier list.
#
# Gemini models that are "Free of charge" on the Standard free tier per the pricing page
# (2026-10-12). gemini-3.1-pro-preview is NOT free and is deliberately absent.
FREE_MODE_GEMINI_FREE_TIER_MODELS: frozenset[str] = frozenset(
    {
        "gemini-3.8-flash",
        "gemini-3.6-flash",
        "gemini-3-flash-preview",
        "gemini-3.5-flash-lite",
        "gemini-3.1-flash-lite",
        "gemini-2.5-pro",
        "gemini-2.5-flash",
        "gemini-2.5-flash-lite",
        # Gemma 4 on the Gemini API: the pricing page lists it "Free of charge" on the free tier
        # and "Not available" on the paid tier, so it can never bill (ai.google.dev/gemini-api/
        # docs/pricing, Gemma 4 rows, checked 2026-10-13). Its quota is separate from Flash's.
        "gemma-4-31b-it",
        "gemma-4-26b-a4b-it",
    }
)

# Groq Free-plan chat models (console.groq.com/docs/rate-limits "Free Plan Limits", 2026-10-12).
# Its 8K tokens-per-minute cap means a long forecasting prompt is rejected (413/429) and the chain
# simply moves on; Groq links therefore sit near the END of chains as an extra fallback.
FREE_MODE_GROQ_FREE_TIER_MODELS: frozenset[str] = frozenset(
    {"openai/gpt-oss-120b", "openai/gpt-oss-20b", "qwen/qwen3.8-27b"}
)
# Mistral Free mode covers the API catalogue within the monthly allowance; only these aliases
# are wired, so a typo cannot reach an unknown id. mistral-large-latest was dropped 2026-10-12:
# the free key's /v1/models list does not include it (free_keys_health.yaml run 38313534110;
# Large 4 is a preview with no -latest alias and is reported as tier_not_allowed on Free).
#
# 2026-10-13: every call to medium/small returned 429 in the ForecastBench backtest and the key
# probe. Free mode reports ``x-ratelimit-limit-req-minute: 0`` for those models (i.e. they are not
# on the Free tier at all; waiting does not help), while the small open models (ministral-*,
# open-mistral-nemo) are served. Those are no stronger than the Flash-Lite floor, so no forecaster
# chain carries a Mistral link any more; the allow-list keeps the path testable.
FREE_MODE_MISTRAL_FREE_TIER_MODELS: frozenset[str] = frozenset(
    {"mistral-medium-latest", "mistral-small-latest", "ministral-14b-latest", "ministral-8b-latest"}
)

# Z.ai (Zhipu) API: GLM-4.7-Flash and GLM-4.5-Flash are listed "Free" in every price column
# (docs.z.ai/guides/overview/pricing, checked 2026-10-13); no card is needed and Z.ai publishes no
# numeric limit (third-party trackers report 1 concurrent request). GLM-5.3-Flash is PAID there and
# is deliberately absent. OpenAI-compatible base https://api.z.ai/api/paas/v4.
ZAI_API_KEY_ENV: str = "ZAI_API_KEY"
FREE_MODE_ZAI_API_BASE: str = "https://api.z.ai/api/paas/v4"
FREE_MODE_ZAI_FREE_TIER_MODELS: frozenset[str] = frozenset({"glm-4.7-flash", "glm-4.5-flash"})
FREE_MODE_ZAI_PROBE_MODEL: str = "glm-4.7-flash"

# Cloudflare Workers AI on the Workers FREE plan: 10,000 Neurons/day, reset 00:00 UTC; past the
# allocation calls FAIL (error 4006) rather than bill, because the Free plan has no overage
# (developers.cloudflare.com/workers-ai/platform/pricing, checked 2026-10-13). gpt-oss-120b costs
# ~31.8K neurons per M input and ~68.2K per M output, so ~25 forecasts/day. Kimi K2.6 / GLM-5.2
# return 403 on the Free plan and are absent. OpenAI-compatible base
# https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/v1.
CLOUDFLARE_API_TOKEN_ENV: str = "CLOUDFLARE_API_TOKEN"  # noqa: S105  # an env-var NAME, not a secret
CLOUDFLARE_ACCOUNT_ID_ENV: str = "CLOUDFLARE_ACCOUNT_ID"
FREE_MODE_CLOUDFLARE_API_BASE_TEMPLATE: str = "https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/v1"
FREE_MODE_CLOUDFLARE_FREE_TIER_MODELS: frozenset[str] = frozenset(
    {
        "@cf/openai/gpt-oss-120b",
        "@cf/zai-org/glm-4.7-flash",
        "@cf/google/gemma-4-26b-a4b-it",
    }
)
FREE_MODE_CLOUDFLARE_PROBE_MODEL: str = "@cf/openai/gpt-oss-120b"


def free_openai_compat_endpoint(provider: str) -> tuple[str | None, str | None]:
    """(api_base, api_key) for an OpenAI-compatible optional free provider, or (None, None)."""
    if provider == "zai":
        key = os.getenv(ZAI_API_KEY_ENV, "").strip()
        return (FREE_MODE_ZAI_API_BASE, key) if key else (None, None)
    if provider == "cloudflare":
        key = os.getenv(CLOUDFLARE_API_TOKEN_ENV, "").strip()
        account = os.getenv(CLOUDFLARE_ACCOUNT_ID_ENV, "").strip()
        if key and account:
            return FREE_MODE_CLOUDFLARE_API_BASE_TEMPLATE.format(account_id=account), key
        return None, None
    return None, None


# Models refused at build time even though they look free: they never serve this bot.
FREE_MODE_DENIED_MODELS: dict[str, str] = {
    "openrouter/thinkingmachines/inkling:free": "403 'only available on agentic harnesses' on every call (2026-10-12/13)",
    "openrouter/thinkingmachines/inkling-small:free": "same agentic-harness-only restriction as inkling:free",
    "cloudflare/@cf/nvidia/nemotron-3-120b-a12b": "410 'deprecated on 2026-11-20' on every call (50x in Nov-Dec 2026 logs)",
}

# One chain per ensemble slot, strongest first. Each slot LEADS with a different model so a
# healthy run keeps a diverse ensemble; the tails fall back across providers so a 429 / daily
# cap / 5xx on one provider still yields a forecast. OpenRouter :free shares ONE account-wide
# budget (20 RPM; 50 RPD under $10 lifetime credits, 1000 RPD at >= $10), so only slot 2 leads
# on OpenRouter; NIM (~40 RPM per key, community-observed) and Gemini carry the rest.
#
# 2026-10-13 revision (docs/free-mode.md "Serving fixes, 13 Oct"):
# * thinkingmachines/inkling:free removed: OpenRouter answers 403 "only available on agentic
#   harnesses" on every call (24 h of live runs), so slot 2 was silently a second kimi-k3.
#   It is now on FREE_MODE_DENIED_MODELS so it cannot come back by accident.
# * Mistral links removed: the free key gets 429 on every call to medium/small (see
#   FREE_MODE_MISTRAL_FREE_TIER_MODELS); the code path stays for a future key.
# * groq/qwen/qwen3.8-27b removed: its Free-plan 1K output-tokens/min cap rejects a forecast.
# * Floors: gemini-3.5-flash-lite before gemini-3.1-flash-lite in every slot. In the
#   ForecastBench backtest (run 38324248999, n=60, not used for any tuning) 3.1 Flash-Lite had
#   the worst log score of any member (dL -0.117 [-0.233, -0.012] vs the chain median); 3.5 is
#   tried first and 3.1 only serves once 3.5's per-model daily quota is gone.
# * Optional free providers (Z.ai GLM Flash, Cloudflare Workers AI, AI Studio Gemma) sit in the
#   tails and drop out until their key exists.
# 2026-10-13 health run 38381214605: NIM kimi-k2.6 404, AI Studio gemma-4-31b-it 500 and Z.ai
# glm-4.7-flash 429 (code 1305 overloaded) failed, so their chain slots were swapped for links that
# passed the same run (NIM nemotron-3-super, Cloudflare gpt-oss-120b, Groq gpt-oss-120b). They stay
# allow-listed and can return once a health run shows them OK.
# 2026-11-04 revision (docs/free-mode.md "4 Nov review fixes"): free_keys_health.yaml run
# 41799726145 and ~145 live run logs showed NIM kimi-k3 and glm-5.3 answering HTTP 410 (gone),
# NIM nemotron-3-super 404, and NIM glm-5.3-flash / deepseek-v4.1-flash timing out on every call
# (glm-5.3-flash never served once). All five are out of slots 1-4; they stay allow-listed (NIM is
# not an allow-listed provider) and can return once a health run shows them OK. Slots 1 and 2 no
# longer share a tail, so one Cloudflare gpt-oss-120b outage cannot turn both into the same model.
# Slot 4 is led by the capped OpenAI link when it is opted in (free_mode.FREE_MODE_OPENAI_SLOT).
# 2027-01-02 revision (council F6): Cloudflare nemotron-3-120b retired by Cloudflare on 2026-11-20
# (HTTP 410) and removed from slot 2, which now falls back to Cloudflare glm-4.7-flash before the
# Flash-Lite floor. Flash-Lite stays the last resort of every slot.
FREE_MODE_FORECASTER_CHAINS: tuple[tuple[str, ...], ...] = (
    (
        "cloudflare/@cf/openai/gpt-oss-120b",
        "nvidia_nim/nvidia/nemotron-3-ultra-550b-a55b",
        "groq/openai/gpt-oss-120b",
        "gemini/gemini-3.5-flash-lite",
        "gemini/gemini-3.1-flash-lite",
    ),
    (
        "openrouter/nvidia/nemotron-3-ultra-550b-a55b:free",
        "zai/glm-4.5-flash",
        "cloudflare/@cf/zai-org/glm-4.7-flash",
        "gemini/gemini-3.5-flash-lite",
        "gemini/gemini-3.1-flash-lite",
    ),
    (
        "gemini/gemini-3.8-flash",
        "cloudflare/@cf/zai-org/glm-4.7-flash",
        "nvidia_nim/nvidia/nemotron-3-ultra-550b-a55b",
        "gemini/gemini-3.5-flash-lite",
        "gemini/gemini-3.1-flash-lite",
    ),
    (
        "zai/glm-4.7-flash",
        "cloudflare/@cf/openai/gpt-oss-120b",
        "nvidia_nim/nvidia/nemotron-3-ultra-550b-a55b",
        "gemini/gemini-3.5-flash-lite",
        "gemini/gemini-3.1-flash-lite",
    ),
    (
        "openrouter/apodex/apodex-1.1-mini:free",
        "openrouter/dots-studio/dots-3-note-preview:free",
        "groq/openai/gpt-oss-20b",
        "gemini/gemini-3.5-flash-lite",
        "gemini/gemini-3.1-flash-lite",
    ),
)
# Providers whose key is OPTIONAL: their links sit in a chain's tail (never the lead, never the
# floor) and drop out entirely while the key is unset.
FREE_MODE_OPTIONAL_PROVIDERS: frozenset[str] = frozenset({"groq", "mistral", "zai", "cloudflare"})

# Parser, summarizer, market ranker/author, page digest, financial classifier and the (disabled)
# stacker/analyzer slots. Flash-Lite leads because it has the largest free daily allowance
# (measured 15 RPM / 500 RPD per model, aiplug.work 2026-09-02) and keeps OpenRouter's small
# daily budget for the forecasters; gemma-4-31b-it was the only free OpenRouter model to pass
# the ablation parser bake-off (ablation/forecaster_lineup.py FREE_PARSER_MODEL).
FREE_MODE_UTILITY_CHAIN: tuple[str, ...] = (
    "gemini/gemini-3.5-flash-lite",
    "gemini/gemini-3.1-flash-lite",
    "nvidia_nim/google/gemma-4-31b-it",
    "groq/openai/gpt-oss-20b",
    "openrouter/google/gemma-4-31b-it:free",
)

# Request pacing: minimum seconds between call STARTS per quota bucket, kept under each free
# limit with margin. OpenRouter's 20 RPM is account-wide across :free models; NIM's ~40 RPM is per
# key; Gemini quotas are per project PER MODEL, so Gemini buckets are per model.
FREE_MODE_MIN_INTERVAL_S: dict[str, float] = {
    "openrouter": 60.0 / 16,  # 20 RPM limit
    "nvidia_nim": 60.0 / 30,  # ~40 RPM limit
    "gemini-flash": 60.0 / 4,  # 3.x Flash measured 5 RPM / 20 RPD on the free tier
    "gemini-flash-lite": 60.0 / 12,  # Flash-Lite measured 15 RPM / 500 RPD
    # Groq Free: the binding limit is 8K TOKENS/min per org, and Groq counts max_tokens up front.
    # A forecast is ~4.5K prompt + FREE_MODE_GROQ_MAX_TOKENS, so at most one per ~55 s.
    "groq": 55.0,
    "mistral": 2.0,  # Free mode is ~1 request/s (unpublished; read from the console)
    "gemma": 20.0,  # Gemma on AI Studio: small free TPM (historically 15K/min), so <= 3/min
    "zai": 5.0,  # GLM Flash free: reported 1 concurrent request
    "cloudflare": 4.0,  # Workers AI: 20 RPM on standard billing
}
# --- Timeouts and the chain budget (2026-10-13) ---
# Before this revision a chain had no total budget and each link could take 240 s TIMES the
# OpenAI SDK's 2 hidden retries, so slot 4 (glm-5.3 first) and slot 3 (3.8 Flash -> glm-5.3)
# hit the 600 s forecaster soft deadline and the WHOLE slot was dropped, floor included
# (live runs 12-13 Oct; ForecastBench run 38324248999: glm-5.3 0/60). Now:
# * every link is built with max_retries=0 (the chain is the only retry layer);
# * FREE_MODE forecasters get a 900 s soft deadline (forecaster.py), and each forecaster chain a
#   total budget below it that keeps FREE_MODE_FLOOR_RESERVE_S for the last link, so a slow head
#   can never starve the floor;
# * slow NIM reasoning models are STREAMED with an idle-read timeout and a longer total cap;
# * a plain 429 on NIM is retried on the same link with backoff while the budget allows.
# 900 s still fits the cadence: a run takes questions concurrently and the job cap is 80 min;
# a run that outlasts the 20/30-min cron slot only delays the next one (concurrency group,
# cancel-in-progress false), it never overlaps or cancels it.
FREE_MODE_FORECASTER_SOFT_DEADLINE_S: int = 900
# Parser/structured-output calls after the chain answers also run inside the soft deadline.
FREE_MODE_FORECASTER_CHAIN_BUDGET_S: float = 780.0
# Per-attempt wall cap the forecaster runners hand ``invoke_with_broad_retry`` in FREE_MODE: the
# chain budget plus a little slack, so the paid-path FORECASTER_SOFT_DEADLINE (600 s) can no longer
# kill a free chain before its Flash-Lite floor (reserved after ~660 s) answers. Must stay below
# FREE_MODE_FORECASTER_SOFT_DEADLINE_S (pinned by tests/test_free_mode_wall_timeout.py). Added 4 Nov 2026.
FREE_MODE_FORECASTER_WALL_TIMEOUT_S: float = FREE_MODE_FORECASTER_CHAIN_BUDGET_S + 20.0


def forecaster_wall_timeout() -> float:
    """Per-attempt wall cap for one forecaster LLM call: free-mode chain budget + slack, else 600 s."""
    if free_mode_enabled():
        return FREE_MODE_FORECASTER_WALL_TIMEOUT_S
    return float(FORECASTER_SOFT_DEADLINE)


FREE_MODE_FLOOR_RESERVE_S: float = 120.0
FREE_MODE_MIN_LINK_S: float = 45.0
FREE_MODE_FORECASTER_LINK_TIMEOUT_S: float = 240.0
FREE_MODE_UTILITY_LINK_TIMEOUT_S: float = 90.0
# Slow NIM reasoning models: streamed, so a model that is producing tokens is not killed by a
# whole-response read timeout, and a dead one is caught by the idle timeout instead.
FREE_MODE_NIM_SLOW_MODELS: tuple[str, ...] = ("nvidia_nim/z-ai/glm-5.3", "nvidia_nim/deepseek-ai/deepseek-v4.1-flash")
FREE_MODE_NIM_SLOW_LINK_TIMEOUT_S: float = 600.0
FREE_MODE_STREAM_IDLE_TIMEOUT_S: float = 180.0
# Same-link retries for a plain (non-daily) 429, per provider, and the backoff before each.
FREE_MODE_RATE_LIMIT_RETRY_PROVIDERS: frozenset[str] = frozenset({"nvidia_nim"})
FREE_MODE_RATE_LIMIT_BACKOFF_S: tuple[float, ...] = (10.0, 30.0)
FREE_MODE_FORECASTER_MAX_TOKENS: int = 32_000
FREE_MODE_NIM_MAX_TOKENS: int = 16_384
# Groq Free counts max_tokens against its 8K TPM up front, so prompt (~4.5K) + max_tokens must
# stay under 8K: 4,096 made every forecast call 413/429. gpt-oss reasons inside max_tokens, so
# it is asked for low reasoning effort to leave room for the answer.
FREE_MODE_GROQ_MAX_TOKENS: int = 2_500
# Groq's free tier caps a request at 8,000 tokens per minute INCLUDING the max_tokens reservation, so
# a prompt above ~5K tokens can never be served (all 16 Groq forecaster failures in Nov-Dec 2026 were
# "Request too large"). Skip the link instead of spending a call on a guaranteed 413/429 (council F7).
FREE_MODE_GROQ_TPM_LIMIT: int = 8_000
# One short retry on a Gemini 5xx (gemini-3.8-flash answered 503 80 times in Nov-Dec, council F6).
FREE_MODE_SERVER_ERROR_RETRY_PROVIDERS: frozenset[str] = frozenset({"gemini"})
FREE_MODE_SERVER_ERROR_RETRY_S: float = 6.0
FREE_MODE_GROQ_EXTRA_PARAMS: dict[str, str] = {"reasoning_effort": "low"}
# Groq links that take FREE_MODE_GROQ_EXTRA_PARAMS (reasoning models only).
FREE_MODE_GROQ_REASONING_MODELS: frozenset[str] = frozenset({"groq/openai/gpt-oss-120b", "groq/openai/gpt-oss-20b"})
FREE_MODE_UTILITY_MAX_TOKENS: int = 16_000

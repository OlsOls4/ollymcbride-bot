"""Uniform tail mixture on the published numeric/discrete CDF (council quality fix, 2 Jan 2027).

Why: a few Fall 2026 numeric questions resolved where the ensemble had put almost no mass, and a
log score punishes a near-zero bin without limit. Mixing a small uniform share into the published
CDF caps that loss for a small, bounded cost elsewhere.

Evidence (resolved questions only; work/council_quality/replay_floors.py in the Hark project): on
the bot's 201 published numeric/discrete forecasts from Fall 2026, MiniBench and Market Pulse, a
2% mixture changed the bot's own score by +0.61 per question (paired bootstrap 95% CI -0.00 to
+1.42; worst single question -1.0), 3% by +0.78 (-0.02 to +1.85), and leave-one-round-out picked
the largest weight tried in every fold. The default is the conservative 2%.

What it does: ``cdf' = (1 - w) * cdf + w * u``, where ``u`` is the CDF of a uniform over the
grid's bins, counting each OPEN bound's out-of-range bucket as one more bin. A closed bound stays
at its exact 0.0 or 1.0 (both CDFs are), so count questions keep their mass at zero and the server's
closed-bound rule holds. A mixture of two monotone CDFs is monotone, each step is a convex mix of
two steps that both satisfy the min step (``u``'s step, 1/(bins), is far above it), and no step
grows past the larger of the two, so the server's step rules still hold; the pipeline's min-step
sweep runs anyway.

Switch: ``NUMERIC_UNIFORM_MIX_WEIGHT`` (default 0.02, clamped to 0..0.10; 0 turns it off).
Metaculus questions only (Mantic has its own out-of-range floor); date questions are left alone.
"""

from __future__ import annotations

import logging
import os

import numpy as np

logger = logging.getLogger(__name__)

NUMERIC_UNIFORM_MIX_WEIGHT_ENV = "NUMERIC_UNIFORM_MIX_WEIGHT"
DEFAULT_NUMERIC_UNIFORM_MIX_WEIGHT = 0.02
MAX_NUMERIC_UNIFORM_MIX_WEIGHT = 0.10


def uniform_mix_weight() -> float:
    raw = os.environ.get(NUMERIC_UNIFORM_MIX_WEIGHT_ENV, "").strip()
    if not raw:
        return DEFAULT_NUMERIC_UNIFORM_MIX_WEIGHT
    try:
        value = float(raw)
    except ValueError:
        logger.warning(
            "%s=%r is not a number; using %s", NUMERIC_UNIFORM_MIX_WEIGHT_ENV, raw, DEFAULT_NUMERIC_UNIFORM_MIX_WEIGHT
        )
        return DEFAULT_NUMERIC_UNIFORM_MIX_WEIGHT
    return min(max(value, 0.0), MAX_NUMERIC_UNIFORM_MIX_WEIGHT)


def uniform_cdf(num_points: int, *, open_lower: bool, open_upper: bool) -> np.ndarray:
    """CDF on a ``num_points`` grid of a uniform over the inner bins plus one bucket per open bound."""
    inner = num_points - 1
    bins = inner + int(open_lower) + int(open_upper)
    return (np.arange(num_points, dtype=float) + int(open_lower)) / bins


def mix_with_uniform(cdf: np.ndarray, *, open_lower: bool, open_upper: bool, weight: float) -> np.ndarray:
    """``(1 - weight) * cdf + weight * uniform``, with closed endpoints pinned exactly."""
    cdf = np.asarray(cdf, dtype=float)
    mixed = (1.0 - weight) * cdf + weight * uniform_cdf(cdf.size, open_lower=open_lower, open_upper=open_upper)
    if not open_lower:
        mixed[0] = 0.0
    if not open_upper:
        mixed[-1] = 1.0
    return np.clip(mixed, 0.0, 1.0)

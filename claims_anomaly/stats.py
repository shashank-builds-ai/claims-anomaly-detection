"""Statistics from scratch (stdlib only): mean, stdev, median, MAD, z-scores."""
from __future__ import annotations

import math


def mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def stdev(xs: list[float]) -> float:
    """Sample standard deviation; 0.0 for fewer than 2 points."""
    if len(xs) < 2:
        return 0.0
    m = mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def median(xs: list[float]) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    mid = len(s) // 2
    return s[mid] if len(s) % 2 else (s[mid - 1] + s[mid]) / 2


def mad(xs: list[float]) -> float:
    """Median absolute deviation — robust spread, resistant to the outliers
    we are trying to detect (unlike stdev, which they inflate)."""
    if not xs:
        return 0.0
    med = median(xs)
    return median([abs(x - med) for x in xs])


def robust_z(x: float, xs: list[float]) -> float:
    """Modified z-score (Iglewicz–Hoaglin): 0.6745 * (x - median) / MAD.

    Zero MAD happens with fixed fee schedules (most claims at one price);
    any deviation from the median is then extreme, reported as a capped
    large z rather than 0. Callers pair this with a magnitude check
    (e.g. >2x median) so trivial deviations don't flag.
    """
    spread = mad(xs)
    med = median(xs)
    if spread == 0:
        return 0.0 if x == med else (99.9 if x > med else -99.9)
    return 0.6745 * (x - med) / spread


def z_score(x: float, xs: list[float]) -> float:
    sd = stdev(xs)
    if sd:
        return (x - mean(xs)) / sd
    # Zero peer spread: identical peers, different provider = extreme.
    return 0.0 if x == mean(xs) else (99.9 if x > mean(xs) else -99.9)


def proportion_z(successes: int, n: int, peer_rate: float) -> float:
    """z-statistic for a provider's rate vs the peer-group rate."""
    if n == 0 or peer_rate in (0.0, 1.0):
        return 0.0
    se = math.sqrt(peer_rate * (1 - peer_rate) / n)
    return (successes / n - peer_rate) / se if se else 0.0

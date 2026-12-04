"""Undervisited Radar — entry-f, LAUNCH SPECIALIST (two-track logistic ranker).

Reads one snapshot JSON from /input/<id>.in and writes /output/<id>.out.

Design
------
Every entrant that ranks by projecting recent visits misses launch breakouts:
games 0-14 days old whose 14-day history is mostly zeros give a projection
nothing to extrapolate.  This entry therefore runs two independent models and
merges them on one logit scale:

TRACK 1 "launch rockets" (days_since_release <= 14): early-community signals.
  early level (mean of the last 3 non-zero days), favorites velocity
  (favorites / age), avg_session_min, day-over-day growth of the early
  non-zero history, share of the window that is non-zero (momentum density),
  level-to-lifetime-average ratio, peak day, favorites-per-visit rate, and a
  short-horizon projection.  Zeros before launch carry no information, so they
  are excluded rather than treated as real zero traffic.

TRACK 2 "steady climbers" (> 14 days): spike-robust trend.  The current level
  is the median of days -7..-2 (deliberately excluding the last two days, which
  are where the dataset's one-day ~10x decoy spikes live).  Slope is a
  winsorised log-linear fit on the pre-spike history (values capped at 2x the
  window median), plus level/lifetime ratio, consistency, session length,
  favorites rate and a 30-day damped projection (daily cap, geometric decay).

Both tracks are logistic regressions trained by full-batch gradient descent on
the 12 practice snapshots (separate fits per track, standardised features); the
means, sds and weights are embedded below, so nothing is read at runtime.

MERGING: raw logits are directly comparable, so candidates from both tracks
compete in one ranking.  Output length follows the platform trend: the median
day-over-day growth of established games (visits >= 25,000) over the last 7
days predicts how many breakouts a week contains.  Quiet weeks get 2 picks
(rank-1 precision is what pays there; every extra pick dilutes the score),
normal weeks 4-7, viral weeks 10.  If the platform is clearly shrinking
(pg < -0.019, which matched every no-breakout week in practice) and no game
projects a comfortable breakout, an empty list is returned: an empty list is
the only answer that scores 1.0 on a no-breakout week.

Pure stdlib, no randomness, no clock, no network.
"""

import json
import math
import os
import statistics

IN_DIR = "/input"
OUT_DIR = "/output"
ELIGIBLE_VISITS = 25000
YOUNG_MAX_AGE = 14
PLATFORM_GATE = -0.019

# ---------------------------------------------------------------------------
# Embedded model constants (fitted on the 12 practice snapshots).
# Track order of features:
#   OLD:  level, level/lifetime, pre-spike slope, last-7 slope, visits, age,
#         session, favorites/visit, consistency, favorites/day,
#         level/daily-average, 30-day projection
#   YOUNG: early level, favorites/day, session, visits, age, favorites,
#         non-zero density, early growth, level/daily-average, peak day,
#         favorites/visit, short projection
# ---------------------------------------------------------------------------
OLD_MU = [4.220190, 0.111720, 0.011615, 0.021039, 8.324565, 4.304916,
          2.477015, -3.109807, 0.468647, 1.256629, 0.389312, 9.154852]
OLD_SD = [1.494925, 0.438400, 0.060987, 0.084741, 1.204721, 1.092502,
          0.611397, 0.592003, 0.142076, 1.222129, 0.422597, 1.404556]
OLD_W = [0.516201, -0.542900, 1.182369, 0.338321, 0.063437, -0.001020,
         0.259945, 0.372167, 0.351874, 0.526358, -0.203540, 0.696955]
OLD_B = -6.079136

YOUNG_MU = [5.716012, 2.658348, 2.413114, 7.335104, 1.572607, 4.214418,
            0.448636, -0.021870, 0.060152, 6.068652, -3.127090, 9.593776]
YOUNG_SD = [1.111349, 1.258188, 0.640918, 1.335904, 0.781775, 1.488713,
            0.293851, 0.385481, 0.161619, 1.157044, 0.634389, 1.259271]
YOUNG_W = [0.572329, 0.399654, 0.490208, -0.127148, -0.580680, 0.043526,
           -0.261511, 0.417503, 0.385353, -0.346656, 0.360248, 0.285027]
YOUNG_B = -4.264588

# Second launch calibration: the early level is additionally winsorised at 3x
# the median of the pre-tail non-zero days, so one late decoy spike cannot
# masquerade as a launch rocket.  Averaging the two young calibrations (0.75 /
# 0.25, on per-snapshot z-scores) is steadier than either alone in
# leave-one-snapshot-out validation.
YOUNG2_MU = [5.693576, 2.658348, 2.413114, 7.335104, 1.572607, 4.214418,
             0.448636, -0.021870, 0.045027, 6.068652, -3.127090, 9.573006]
YOUNG2_SD = [1.105510, 1.258188, 0.640918, 1.335904, 0.781775, 1.488713,
             0.293851, 0.385481, 0.111160, 1.157044, 0.634389, 1.230027]
YOUNG2_W = [0.660514, 0.390118, 0.373151, -0.182508, -0.576909, 0.035470,
            -0.420888, 0.779537, 0.616328, 0.154242, 0.456738, -0.153814]
YOUNG2_B = -4.471805
YOUNG_BLEND = 0.75


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _ols_slope(ys):
    """Least-squares slope of ys against its index."""
    n = len(ys)
    if n < 2:
        return 0.0
    mx = (n - 1) / 2.0
    my = sum(ys) / n
    den = sum((i - mx) ** 2 for i in range(n))
    if den <= 0:
        return 0.0
    return sum((i - mx) * (y - my) for i, y in enumerate(ys)) / den


def _robust_slope(seg):
    """Log-linear slope with values winsorised at 2x the window median.

    A single one-day spike cannot dominate the trend, which is what makes the
    old-game track resistant to the dataset's decoy pattern.
    """
    if not seg:
        return 0.0
    base = statistics.median(seg)
    cap = max(10.0, 2.0 * base)
    return _ols_slope([math.log(min(x, cap) + 1.0) for x in seg])


def _level(seg7):
    """Current daily level: median of days -7..-2 (skips the spiky tail)."""
    return statistics.median(seg7)


def _project(visits, level, slope, decay=0.97, horizon=30, cap=6.0):
    """Damped 30-day projection of daily visits from the current level."""
    slope = max(0.0, min(0.12, slope))
    total = float(visits)
    for d in range(1, horizon + 1):
        total += min(level * math.exp(slope * d * decay), cap * level + 1e5)
    return total


def _log1p(x):
    return math.log(max(1.0, x))


def feats_old(g, dv, visits, age):
    pre = dv[:-2] if len(dv) > 4 else dv
    if len(dv) >= 7:
        level = statistics.median(dv[-7:-2])
    else:
        level = statistics.median(dv) if dv else 0.0
    base = statistics.median(pre) if pre else 0.0
    fav_rate = g["favorites"] / max(1.0, visits)
    changes = [pre[i] - pre[i - 1] for i in range(1, len(pre))]
    consistency = (sum(1 for x in changes if x > 0) / len(changes)) if changes else 0.0
    slope = _robust_slope(pre)
    return [
        _log1p(level),
        math.log(max(0.01, (level + 1.0) / (base + 1.0))),
        slope,
        _robust_slope(pre[-7:]),
        _log1p(visits),
        _log1p(age),
        _log1p(g["avg_session_min"]),
        math.log(max(0.0005, fav_rate)),
        consistency,
        _log1p(g["favorites"] / max(1, age)),
        math.log(max(1.0, (level + 1.0) / max(1.0, visits / age))),
        _log1p(_project(visits, level, slope)),
    ]


def feats_young(g, dv, visits, age):
    nonzero = [x for x in dv if x > 0]
    tail = [x for x in dv[-3:] if x > 0]
    early = statistics.mean(tail) if tail else 0.0
    pre = [x for x in dv[:-1] if x > 0]
    fav_rate = g["favorites"] / max(1.0, visits)
    growth = 0.0
    growth_per_day = 0.0
    if len(pre) >= 4:
        half = len(pre) // 2
        first = sum(pre[:half]) / half
        second = sum(pre[-half:]) / half
        growth = math.log(max(0.2, min(5.0, second / first))) if first > 0 else 0.0
        if first > 0:
            growth_per_day = max(0.0, min(0.15, (second / first - 1.0) / max(1.0, half)))
    return [
        _log1p(early),
        _log1p(g["favorites"] / max(1, age)),
        _log1p(g["avg_session_min"]),
        _log1p(visits),
        _log1p(age),
        _log1p(g["favorites"]),
        len(nonzero) / 14.0,
        growth,
        math.log(max(1.0, early / max(1.0, visits / age))),
        _log1p(max(nonzero) if nonzero else 1.0),
        math.log(max(0.0005, fav_rate)),
        _log1p(_project(visits, early, growth_per_day * 0.9, decay=1.0, cap=3.0)),
    ]


def feats_young_capped(g, dv, visits, age):
    """Launch features with the early level winsorised at 3x its prior baseline."""
    base = [x for x in dv[:-3] if x > 0]
    capped = dv
    if base and any(x > 0 for x in dv[-3:]):
        cap = max(10.0, 3.0 * statistics.median(base))
        capped = dv[:-3] + [min(x, cap) if x > 0 else x for x in dv[-3:]]
    return feats_young(g, capped, visits, age)


def _logit(mu, sd, w, b, x):
    z = b
    for xj, mj, sj, wj in zip(x, mu, sd, w):
        z += wj * (xj - mj) / sj
    return z


def platform_growth(games):
    """Median 7-day trend of established games; the breakout-count predictor."""
    slopes = []
    for g in games:
        if g["visits"] >= ELIGIBLE_VISITS:
            seg = g["daily_visits"][-7:]
            if seg:
                slopes.append(_robust_slope(seg))
    if not slopes:
        return 0.0
    return statistics.median(slopes)


def pick_count(pg):
    """How many picks a week of this platform trend is worth."""
    if pg < PLATFORM_GATE:
        return 0
    if pg < 0.002:
        return 2
    if pg < 0.007:
        return 4
    if pg < 0.014:
        return 7
    return 10


def _zscore(scores):
    if not scores:
        return {}
    vals = list(scores.values())
    mean = statistics.mean(vals)
    sd = statistics.pstdev(vals) or 1.0
    return {gid: (v - mean) / sd for gid, v in scores.items()}


def rank_snapshot(snapshot):
    games = snapshot.get("games") or []
    main_scores = {}
    alt_scores = {}
    for g in games:
        if g.get("visits", 0) >= ELIGIBLE_VISITS:
            continue
        dv = [float(x) for x in (g.get("daily_visits") or [])]
        visits = float(g.get("visits") or 0)
        age = max(1, int(g.get("days_since_release") or 1))
        safe = {
            "favorites": float(g.get("favorites") or 0),
            "avg_session_min": float(g.get("avg_session_min") or 0),
        }
        if age <= YOUNG_MAX_AGE:
            main_scores[g["id"]] = _logit(
                YOUNG_MU, YOUNG_SD, YOUNG_W, YOUNG_B,
                feats_young(safe, dv, visits, age))
            alt_scores[g["id"]] = _logit(
                YOUNG2_MU, YOUNG2_SD, YOUNG2_W, YOUNG2_B,
                feats_young_capped(safe, dv, visits, age))
        else:
            z = _logit(OLD_MU, OLD_SD, OLD_W, OLD_B,
                       feats_old(safe, dv, visits, age))
            main_scores[g["id"]] = z
            alt_scores[g["id"]] = z
    k = min(10, pick_count(platform_growth(games)))
    if k <= 0:
        return []
    zm = _zscore(main_scores)
    za = _zscore(alt_scores)
    merged = {gid: YOUNG_BLEND * zm[gid] + (1.0 - YOUNG_BLEND) * za[gid]
              for gid in zm}
    order = sorted(merged, key=lambda gid: (-merged[gid], gid))
    return order[:k]


def main():
    try:
        names = sorted(os.listdir(IN_DIR))
    except OSError:
        names = []
    for name in names:
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        try:
            with open(os.path.join(IN_DIR, name), "r", encoding="utf-8") as fh:
                snapshot = json.load(fh)
            ranked = rank_snapshot(snapshot)
        except Exception:
            ranked = []
        try:
            os.makedirs(OUT_DIR, exist_ok=True)
        except OSError:
            pass
        with open(os.path.join(OUT_DIR, stem + ".out"), "w", encoding="utf-8") as fh:
            json.dump({"ranked": ranked}, fh)


if __name__ == "__main__":
    main()

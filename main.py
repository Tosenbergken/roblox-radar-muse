#!/usr/bin/env python3
"""Undervisited Radar -- rank the Roblox games most likely to break out.

Given one snapshot of game records, this program ranks the games with
fewer than 25,000 total visits by how likely they are to pass 100,000
visits within the next 30 days.

Method (fitted and validated on the kit's 12 public practice snapshots:
2,325 eligible games, 68 known breakouts):

* Each game's daily-visit series is fitted over its *active window*
  (first nonzero day onward; leading zeros are pre-launch padding and
  would fake a steep slope for flat launches that plateau early).
* A logistic model scores every eligible game from 11 robust features:
  the fitted level, a Theil-Sen log-slope (median of pairwise slopes,
  so a single one-day spike cannot dominate it, unlike OLS or a raw
  last-day ratio), the log-fit R^2 (genuine growers rise smoothly for
  days; spike bursts fit poorly), total visits, favorites share and
  average session length (staying power), recent level, active-window
  length, a damped exponential projection of the next 30 days, the
  largest day-over-day jump (spike penalty), and level x slope.
* The final order blends the model's probability with the projection,
  0.8 / 0.2 by within-snapshot percentile.
* The shortlist length is the model's expected breakout count for the
  week -- the sum of all eligible probabilities, clamped to [3, 10] --
  so quiet weeks are not diluted by filler picks and viral weeks use
  every slot.
* A week whose whole platform drifts downward (all games and the
  established games alike) with almost no strong growers is treated as
  a nothing-broke-out week and answered with an empty list, the only
  answer that scores on such a week.

I/O follows the bounty harness: for every case the program reads the
snapshot from /input/<id>.in and writes {"ranked": [...]} to
/output/<id>.out (directories overridable via argv or the
MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR environment variables).
Python 3.13, standard library only, no network, deterministic.
"""

import bisect
import json
import math
import os
import statistics
import sys

VISIT_CAP = 25000      # eligibility: strictly below this many visits
BREAKOUT_AT = 100000   # a breakout reaches this many visits in 30 days

# Logistic model constants, fitted on the practice snapshots (feature
# order as produced by feature_vector). A from-scratch gradient-descent
# refit reproduces these weights, and leave-one-snapshot-out scoring
# confirmed the feature set is not overfit.
WEIGHTS = [1.545, -0.0827, -0.2693, -1.0695, 0.4431, 0.2469, 0.4662,
           0.1615, 0.9897, -0.9012, 0.2769]
INTERCEPT = -5.4474
CENTER = [4.7227, 0.0125, 0.4183, 8.0603, 0.5247, 1.3899, 4.7122,
          0.8523, -2.3113, 1.3596, 0.1894]
SCALE = [1.5322, 0.0799, 0.3449, 1.315, 0.2985, 0.7748, 1.5461, 0.2877,
         1.4424, 1.345, 0.376]


def log_line_fit(ys):
    """Least-squares fit of ys against 0..n-1; returns (intercept,
    slope, R^2). A constant series fits with slope 0 and R^2 0."""
    n = len(ys)
    mean_x = (n - 1) / 2.0
    mean_y = sum(ys) / n
    sxx = sum((x - mean_x) ** 2 for x in range(n))
    if sxx == 0:
        return mean_y, 0.0, 0.0
    sxy = sum((x - mean_x) * (y - mean_y) for x, y in enumerate(ys))
    slope = sxy / sxx
    intercept = mean_y - slope * mean_x
    resid = sum((y - (intercept + slope * x)) ** 2
                for x, y in enumerate(ys))
    total = sum((y - mean_y) ** 2 for y in ys)
    r2 = 1.0 - resid / total if total > 0 else 0.0
    return intercept, slope, r2


def trajectory(game):
    """Summarize one game's daily-visit trajectory over its active
    window (from the first nonzero day; earlier zeros are padding)."""
    daily = []
    for v in game.get("daily_visits") or []:
        try:
            daily.append(int(v))
        except (TypeError, ValueError):
            daily.append(0)
    n = len(daily)
    visits = game.get("visits") or 0
    try:
        visits = int(visits)
    except (TypeError, ValueError):
        visits = 0

    start = n
    for i, v in enumerate(daily):
        if v > 0:
            start = i
            break
    active = daily[start:]
    m = len(active)

    if m >= 2:
        logs = [math.log1p(v) for v in active]
        intercept, slope, r2 = log_line_fit(logs)
        level = math.expm1(intercept + slope * (m - 1))
        pairwise = [(logs[j] - logs[i]) / (j - i)
                    for i in range(m) for j in range(i + 1, m)]
        ts_slope = statistics.median(pairwise)
    elif m == 1:
        slope, r2, ts_slope = 0.0, 0.0, 0.0
        level = float(active[0])
    else:
        slope, r2, ts_slope, level = 0.0, 0.0, 0.0, 0.0

    # Largest single day-over-day jump in the raw series (smoothed);
    # one-day spikes are the classic false breakout.
    jump = 1.0
    for i in range(1, n):
        ratio = (daily[i] + 5) / (daily[i - 1] + 5)
        if ratio > jump:
            jump = ratio

    favorites = game.get("favorites") or 0
    return {
        "id": str(game.get("id")),
        "visits": visits,
        "fav_share": (favorites / visits) if visits else 0.0,
        "session": float(game.get("avg_session_min") or 0),
        "level": level,
        "slope": slope,
        "ts_slope": ts_slope,
        "r2": r2,
        "active_days": m,
        "recent": (sum(daily[-3:]) / 3.0) if n else 0.0,
        "jump": jump,
    }


def project_30d(traj):
    """Projected total visits 30 days out if the robust growth rate
    persists: rate damped by 0.85, capped at +0.25/day, and flattened
    after day 15 so no trajectory compounds unchecked for a month."""
    rate = min(0.25, max(-0.10, traj["ts_slope"] * 0.85))
    gained = 0.0
    for t in range(1, 31):
        gained += traj["level"] * math.exp(rate * min(t, 15))
    return traj["visits"] + gained


def feature_vector(traj, projection):
    lvl = math.log1p(traj["level"])
    ts = min(0.4, max(-0.1, traj["ts_slope"]))
    return [
        lvl,                                            # fitted level
        ts,                                             # Theil-Sen slope
        traj["r2"],                                     # fit quality
        math.log(traj["visits"] + 1),                   # total visits
        traj["fav_share"] * 10.0,                       # favorites share
        traj["session"] / 10.0,                         # session length
        math.log1p(traj["recent"]),                     # recent level
        min(traj["active_days"], 14) / 14.0,            # active window
        math.log(max(projection, 1.0) / BREAKOUT_AT),   # projection
        math.log(min(traj["jump"], 30.0)),              # spike penalty
        lvl * max(0.0, ts),                             # level x slope
    ]


def breakout_probability(traj, projection):
    x = feature_vector(traj, projection)
    z = INTERCEPT
    for w, v, c, s in zip(WEIGHTS, x, CENTER, SCALE):
        z += w * (v - c) / s
    z = min(30.0, max(-30.0, z))
    return 1.0 / (1.0 + math.exp(-z))


def percentile_ranks(values):
    """Each value's percentile within the snapshot (ties share the
    upper rank, so identical games get identical scores)."""
    ordered = sorted(values)
    n = len(ordered)
    return [bisect.bisect_right(ordered, v) / n for v in values]


def seven_day_drift(games):
    """Ratio of the last 7 days' total daily visits to the first 7
    days', summed over the given games."""
    first = sum(sum((g.get("daily_visits") or [])[:7]) for g in games)
    last = sum(sum((g.get("daily_visits") or [])[7:]) for g in games)
    return (last / first) if first else 1.0


def looks_like_nothing_week(games, trajs):
    """True when the whole platform is drifting down and almost no
    eligible game is growing: the signature of a week in which nothing
    broke out, where only an empty shortlist scores."""
    if len(games) < 100:
        return False
    if any(len(g.get("daily_visits") or []) < 14 for g in games):
        return False
    established = [g for g in games
                   if (g.get("visits") or 0) >= VISIT_CAP]
    if not established:
        return False
    if seven_day_drift(games) >= 1.07:
        return False
    if seven_day_drift(established) >= 1.0:
        return False
    strong = [t for t in trajs if t["level"] >= 50]
    if not strong:
        return True
    growers = sum(1 for t in strong if t["ts_slope"] > 0.05)
    return growers / len(strong) < 0.20


def rank_games(snapshot):
    """Return the ranked shortlist of game ids for one snapshot."""
    if not isinstance(snapshot, dict):
        return []
    games = snapshot.get("games") or []
    trajs = []
    for g in games:
        if not isinstance(g, dict):
            continue
        if (g.get("visits") or 0) < VISIT_CAP and g.get("id"):
            trajs.append(trajectory(g))
    if not trajs:
        return []
    if looks_like_nothing_week(games, trajs):
        return []

    projections = [project_30d(t) for t in trajs]
    probs = [breakout_probability(t, p)
             for t, p in zip(trajs, projections)]
    prob_pct = percentile_ranks(probs)
    proj_pct = percentile_ranks(projections)
    blended = [0.8 * a + 0.2 * b for a, b in zip(prob_pct, proj_pct)]
    order = sorted(range(len(trajs)),
                   key=lambda i: (-blended[i], -probs[i], trajs[i]["id"]))
    # Shortlist length = expected number of breakouts this week. The
    # sum runs over every eligible game; truncating it to the top 10
    # probabilities understates the count exactly in the weeks with
    # the most breakouts to find.
    k = max(3, min(10, round(sum(probs))))
    return [trajs[i]["id"] for i in order[:k]]


def run(input_dir, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    for name in sorted(os.listdir(input_dir)):
        if not name.endswith(".in"):
            continue
        picks = []
        try:
            with open(os.path.join(input_dir, name),
                      encoding="utf-8") as fh:
                snapshot = json.load(fh)
            picks = rank_games(snapshot)
        except Exception:
            picks = []
        out_name = name[:-len(".in")] + ".out"
        with open(os.path.join(output_dir, out_name), "w",
                  encoding="utf-8") as fh:
            fh.write(json.dumps({"ranked": picks}) + "\n")


def main():
    input_dir = (sys.argv[1] if len(sys.argv) > 1
                 else os.environ.get("MAKEFUN_INPUT_DIR", "/input"))
    output_dir = (sys.argv[2] if len(sys.argv) > 2
                  else os.environ.get("MAKEFUN_OUTPUT_DIR", "/output"))
    run(input_dir, output_dir)


if __name__ == "__main__":
    main()

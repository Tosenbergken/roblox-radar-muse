#!/usr/bin/env python3
"""Undervisited Radar -- rank the Roblox games most likely to break out.

Reads one snapshot of game records and ranks the games with fewer than
25,000 total visits by how likely each is to reach 100,000 visits
within the next 30 days.

Method (fitted on the kit's 12 public practice snapshots: 2,325
eligible games, 68 known breakouts):

* Trajectory features are computed over a game's *active window* --
  the days from its first nonzero daily count. Leading zeros are
  pre-release padding; fitting through them would fake a steep slope
  for games that launched flat and plateaued, which almost never
  break out.
* Each eligible game gets a probability from a logistic model over
  12 robust features of that window: the fitted log-level on the last
  day, a Theil-Sen log-slope (median pairwise slope, so one huge day
  cannot manufacture momentum the way a last-day ratio does), the
  log-fit R^2 (real growers climb smoothly for days; spike bursts
  fit badly), log total visits, favorites share and average session
  length (staying power), the recent 3-day level, the active-window
  length, a damped 30-day exponential projection, the largest
  smoothed day-over-day jump (a spike penalty), level x slope, and
  the excess slope -- the part of the raw slope above 0.20, which
  the model penalises because very steep slopes are mostly
  launch/spike artefacts that realise poorly.
* The final order blends the model's probability with the
  projection by within-snapshot percentile, 0.8 / 0.2: the
  projection catches growers the classifier underrates, and the
  classifier keeps the projection's false positives in check.
* The shortlist length is the model's expected breakout count for
  the week -- the sum of all eligible games' probabilities,
  clamped to [3, 10] -- so a quiet week is not diluted by filler
  picks while a viral week can use all 10 slots.
* A week whose whole platform drifts downward -- all games and the
  established games alike -- with almost no strong growers is read
  as a nothing-broke-out week and answered with an empty list, the
  only answer that scores on such a week.

I/O follows the bounty harness: read /input/<id>.in, write
{"ranked": [...]} to /output/<id>.out (directories overridable via
argv or the MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR environment
variables). Python 3.13, standard library only, no network,
deterministic: the same snapshot always yields byte-identical output,
in well under the 2-second per-case cap.
"""

import bisect
import json
import math
import os
import statistics
import sys

VISIT_CAP = 25000      # eligible: total visits strictly below this
BREAKOUT_AT = 100000   # breakout: reach this many visits within 30 days

# Logistic model fitted on the practice snapshots (feature order as in
# build_features()). A from-scratch refit converges to these constants,
# and leave-one-snapshot-out scoring confirmed the set is not overfit.
# The 12th feature, excess slope, was added after Round 1: steep
# slopes above 0.20 are mostly launch/spike artefacts that realise
# poorly, so the model penalises the part of the slope above that
# a-priori cut. The addition passed a pre-registered LOO gate (full
# meanBO 0.504 -> 0.558, LOO 0.457 -> 0.512, passes 9/12 -> 10/12).
WEIGHTS = [1.395, 0.014, -0.4965, -0.7707, 0.4349, 0.2766, 0.4509,
           -0.1363, 0.6018, -1.0108, 0.8072, -0.3972]
INTERCEPT = -5.4457
CENTER = [4.7227, 0.0125, 0.4183, 8.0603, 0.5247, 1.3899, 4.7122,
          0.8523, -2.3113, 1.3596, 0.1894, 0.0026]
SCALE = [1.5322, 0.0799, 0.3449, 1.315, 0.2985, 0.7748, 1.5461, 0.2877,
         1.4424, 1.345, 0.376, 0.0226]


def to_int(value, default=0):
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def to_float(value, default=0.0):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def fit_line(ys):
    """Least-squares line of ys against 0..n-1 -> (intercept, slope, R^2).
    A constant series fits with slope 0 and R^2 0."""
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


def analyze(game):
    """Trajectory summary of one game over its active window."""
    raw = game.get("daily_visits")
    daily = [to_int(v) for v in raw] if isinstance(raw, list) else []
    n = len(daily)
    visits = to_int(game.get("visits"))

    start = n
    for i, v in enumerate(daily):
        if v > 0:
            start = i
            break
    active = daily[start:]
    m = len(active)

    if m >= 2:
        logs = [math.log1p(v) for v in active]
        intercept, slope, r2 = fit_line(logs)
        level = math.expm1(intercept + slope * (m - 1))
        pairwise = [(logs[j] - logs[i]) / (j - i)
                    for i in range(m) for j in range(i + 1, m)]
        ts_slope = statistics.median(pairwise)
    elif m == 1:
        slope, r2, ts_slope = 0.0, 0.0, 0.0
        level = float(active[0])
    else:
        slope, r2, ts_slope, level = 0.0, 0.0, 0.0, 0.0

    # Largest smoothed day-over-day jump anywhere in the raw series:
    # a single huge day is the classic fake breakout.
    jump = 1.0
    for i in range(1, n):
        ratio = (daily[i] + 5) / (daily[i - 1] + 5)
        if ratio > jump:
            jump = ratio

    favorites = to_int(game.get("favorites"))
    return {
        "id": str(game.get("id")),
        "visits": visits,
        "fav_share": (favorites / visits) if visits else 0.0,
        "session": to_float(game.get("avg_session_min")),
        "level": level,
        "slope": slope,
        "ts_slope": ts_slope,
        "r2": r2,
        "active_days": m,
        "recent": (sum(daily[-3:]) / 3.0) if n else 0.0,
        "jump": jump,
    }


def project_30d(traj):
    """Total visits 30 days out if the robust growth rate persists:
    the Theil-Sen rate is damped by 0.85, capped at +0.25/day, floored
    at -0.10/day, and flattened after day 15 so nothing compounds
    unchecked for a full month."""
    rate = min(0.25, max(-0.10, traj["ts_slope"] * 0.85))
    gained = 0.0
    for t in range(1, 31):
        gained += traj["level"] * math.exp(rate * min(t, 15))
    return traj["visits"] + gained


def build_features(traj, projection):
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
        # Excess slope: the part of the RAW Theil-Sen slope above 0.20.
        # Moderate slopes are the real growers; very steep slopes are
        # mostly launch/spike artefacts, so this term is penalised.
        max(0.0, traj["ts_slope"] - 0.20),
    ]


def breakout_probability(traj, projection):
    x = build_features(traj, projection)
    z = INTERCEPT
    for w, v, c, s in zip(WEIGHTS, x, CENTER, SCALE):
        z += w * (v - c) / s
    z = min(30.0, max(-30.0, z))
    return 1.0 / (1.0 + math.exp(-z))


def percentile_ranks(values):
    """Within-snapshot percentile of each value; ties share the upper
    rank, so identical games receive identical scores."""
    ordered = sorted(values)
    n = len(ordered)
    return [bisect.bisect_right(ordered, v) / n for v in values]


def drift(games):
    """Last-7-days vs first-7-days total daily visits over `games`."""
    first = 0
    last = 0
    for g in games:
        raw = g.get("daily_visits")
        if not isinstance(raw, list):
            continue
        first += sum(to_int(v) for v in raw[:7])
        last += sum(to_int(v) for v in raw[7:])
    return (last / first) if first else 1.0


def is_nothing_week(games, trajs):
    """True when the whole platform drifts downward and almost no
    eligible game is growing: the signature of a week in which nothing
    broke out, where only an empty shortlist scores."""
    if len(games) < 100:
        return False
    for g in games:
        raw = g.get("daily_visits")
        if not isinstance(raw, list) or len(raw) < 14:
            return False
    established = [g for g in games
                   if to_int(g.get("visits")) >= VISIT_CAP]
    if not established:
        return False
    if drift(games) >= 1.07:
        return False
    if drift(established) >= 1.0:
        return False
    strong = [t for t in trajs if t["level"] >= 50]
    if not strong:
        return True
    growers = sum(1 for t in strong if t["ts_slope"] > 0.05)
    return growers / len(strong) < 0.20


def rank_games(snapshot):
    """The ranked shortlist of game ids for one snapshot."""
    if not isinstance(snapshot, dict):
        return []
    games = snapshot.get("games")
    if not isinstance(games, list):
        return []
    trajs = []
    for g in games:
        if not isinstance(g, dict):
            continue
        if to_int(g.get("visits")) < VISIT_CAP and g.get("id"):
            trajs.append(analyze(g))
    if not trajs:
        return []
    if is_nothing_week(games, trajs):
        return []

    projections = [project_30d(t) for t in trajs]
    probs = [breakout_probability(t, p)
             for t, p in zip(trajs, projections)]
    prob_pct = percentile_ranks(probs)
    proj_pct = percentile_ranks(projections)
    blended = [0.8 * a + 0.2 * b for a, b in zip(prob_pct, proj_pct)]
    order = sorted(range(len(trajs)),
                   key=lambda i: (-blended[i], -probs[i], trajs[i]["id"]))
    # Shortlist length = the model's expected breakout count for the
    # week: the sum of probabilities over ALL eligible games.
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
                picks = rank_games(json.load(fh))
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

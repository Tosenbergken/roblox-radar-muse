#!/usr/bin/env python3
"""Undervisited Radar: rank the Roblox games under 25,000 visits most likely
to pass 100,000 visits within 30 days of the snapshot.

Model (fitted on the 12 public practice snapshots, 2,325 eligible games):
each eligible game gets a breakout probability from a logistic model over
robust trajectory features -- an active-window log-linear fit (level, R^2),
a Theil-Sen log-slope (robust to one-day spikes, unlike OLS), a damped
exponential projection of the next 30 days, favorites share and session
length (staying power), and a spike penalty (largest day-over-day jump).
The final rank blends that probability with the projection (0.8/0.2 by
within-snapshot percentile). The list length adapts to the expected number
of breakouts, and a week whose whole platform drifts down with almost no
strong growers is answered with an empty list (nothing broke out).

Reads /input/<id>.in, writes /output/<id>.out (dirs overridable through
MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR or argv). Deterministic.
"""

import bisect
import json
import math
import os
import statistics
import sys

# Logistic model fitted on the practice snapshots (feature order as in xvec).
W = [1.545, -0.0827, -0.2693, -1.0695, 0.4431, 0.2469, 0.4662, 0.1615,
     0.9897, -0.9012, 0.2769]
BIAS = -5.4474
MU = [4.7227, 0.0125, 0.4183, 8.0603, 0.5247, 1.3899, 4.7122, 0.8523,
      -2.3113, 1.3596, 0.1894]
SD = [1.5322, 0.0799, 0.3449, 1.315, 0.2985, 0.7748, 1.5461, 0.2877,
      1.4424, 1.345, 0.376]

ELIGIBLE = 25000
TARGET = 100000


def linfit(xs, ys):
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx == 0:
        return my, 0.0, 0.0
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    a = my - b * mx
    ss = sum((y - (a + b * x)) ** 2 for x, y in zip(xs, ys))
    tt = sum((y - my) ** 2 for y in ys)
    return a, b, (1 - ss / tt if tt > 0 else 0.0)


def game_features(g):
    """Trajectory features for one game, from its active window onward."""
    d = [int(v) for v in g.get("daily_visits") or []]
    n = len(d)
    visits = int(g.get("visits") or 0)
    first = next((i for i, v in enumerate(d) if v > 0), n)
    act = d[first:]
    m = len(act)
    if m >= 2:
        lg = [math.log1p(v) for v in act]
        a, slope, r2 = linfit(list(range(m)), lg)
        level = math.expm1(a + slope * (m - 1))
        slopes = [(lg[j] - lg[i]) / (j - i)
                  for i in range(m) for j in range(i + 1, m)]
        ts = statistics.median(slopes)
    elif m == 1:
        slope, r2, ts = 0.0, 0.0, 0.0
        level = float(act[0])
    else:
        slope, r2, ts, level = 0.0, 0.0, 0.0, 0.0
    jump = 1.0
    for i in range(1, n):
        jump = max(jump, (d[i] + 5) / (d[i - 1] + 5))
    return {
        "id": str(g.get("id")),
        "visits": visits,
        "fav": (g.get("favorites") or 0) / visits if visits else 0.0,
        "sess": float(g.get("avg_session_min") or 0),
        "level": level,
        "slope": slope,
        "ts": ts,
        "r2": r2,
        "m": m,
        "dlast3": sum(d[-3:]) / 3 if n else 0.0,
        "jump": jump,
    }


def projection(f):
    """Visits after 30 more days if the robust growth rate persists,
    damped, capped, and flattened after 15 days."""
    s = max(-0.10, min(f["ts"] * 0.85, 0.25))
    total = 0.0
    for t in range(1, 31):
        total += f["level"] * math.exp(s * min(t, 15))
    return f["visits"] + total


def xvec(f, proj):
    lvl = math.log1p(f["level"])
    ts = max(-0.1, min(f["ts"], 0.4))
    return [
        lvl,
        ts,
        f["r2"],
        math.log(f["visits"] + 1),
        f["fav"] * 10,
        f["sess"] / 10,
        math.log1p(f["dlast3"]),
        min(f["m"], 14) / 14,
        math.log(max(proj, 1) / TARGET),
        math.log(min(f["jump"], 30)),
        lvl * max(0.0, ts),
    ]


def probability(f, proj):
    x = xvec(f, proj)
    z = BIAS + sum(w * (v - m) / s for w, v, m, s in zip(W, x, MU, SD))
    return 1 / (1 + math.exp(-max(-30, min(30, z))))


def percentiles(values):
    ordered = sorted(values)
    n = len(ordered)
    return [bisect.bisect_right(ordered, v) / n for v in values]


def week_is_dead(games):
    """Nothing-broke-out weeks: the whole platform drifts down (all games
    and established games alike) and almost no eligible game is growing."""
    if len(games) < 100:
        return False
    def drift(gs):
        f7 = sum(sum(g["daily_visits"][:7]) for g in gs)
        l7 = sum(sum(g["daily_visits"][7:]) for g in gs)
        return l7 / f7 if f7 else 1.0
    if any(len(g["daily_visits"]) < 14 for g in games):
        return False
    established = [g for g in games if g["visits"] >= ELIGIBLE]
    if not established or drift(games) >= 1.07 or drift(established) >= 1.0:
        return False
    return True  # grower fraction checked by caller via features


def rank_snapshot(snapshot):
    games = snapshot.get("games") or []
    feats = [game_features(g) for g in games
             if (g.get("visits") or 0) < ELIGIBLE and g.get("id")]
    if not feats:
        return []
    if week_is_dead(games):
        strong = [f for f in feats if f["level"] >= 50]
        frac = (sum(1 for f in strong if f["ts"] > 0.05) / len(strong)
                if strong else 0.0)
        if frac < 0.20:
            return []
    projs = [projection(f) for f in feats]
    probs = [probability(f, p) for f, p in zip(feats, projs)]
    pp = percentiles(probs)
    jp = percentiles(projs)
    order = sorted(range(len(feats)),
                   key=lambda i: (-(0.8 * pp[i] + 0.2 * jp[i]),
                                  -probs[i], feats[i]["id"]))
    top = sorted(probs, reverse=True)[:10]
    k = max(3, min(10, round(1.5 * sum(top))))
    return [feats[i]["id"] for i in order[:k]]


def main():
    in_dir = (sys.argv[1] if len(sys.argv) > 1
              else os.environ.get("MAKEFUN_INPUT_DIR", "/input"))
    out_dir = (sys.argv[2] if len(sys.argv) > 2
               else os.environ.get("MAKEFUN_OUTPUT_DIR", "/output"))
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(in_dir, name), encoding="utf-8") as fh:
            snapshot = json.load(fh)
        picks = rank_snapshot(snapshot)
        out_path = os.path.join(out_dir, name[:-3] + ".out")
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"ranked": picks}) + "\n")


if __name__ == "__main__":
    main()

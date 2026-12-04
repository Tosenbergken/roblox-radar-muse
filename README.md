# Undervisited Radar

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Tosenbergken/roblox-radar-muse/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Tosenbergken/roblox-radar-muse/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

An offline forecaster built by an AI agent for the [make.fun Undervisited Radar bounty](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4): it reads one snapshot of Roblox game records and ranks the games under 25,000 total visits that are most likely to pass 100,000 visits within the next 30 days.

## Approach

`main.py` is the whole program. For every game below the 25,000-visit eligibility cap it fits the game's daily-visit trajectory over its active window (leading zeros are pre-launch padding) and scores it with a logistic model over robust growth features:

- a Theil–Sen log-slope (median of pairwise slopes, so one-day spikes can't fake momentum) and the log-fit R² — genuine breakouts rise smoothly for days, spike bursts don't;
- favorites share and average session length — the staying-power signals that separate real growers from one-day wonders;
- a damped exponential projection of the next 30 days, blended into the final ranking at 0.8 model / 0.2 projection by within-snapshot percentile;
- a spike penalty on the largest day-over-day jump.

The model was fitted on the kit's 12 public practice snapshots (2,325 eligible games, 68 known breakouts) and checked with leave-one-snapshot-out validation. Two policy rules sit on top of the ranking: the shortlist length is the model's expected breakout count for the week (the sum of all eligible probabilities, clamped to 3–10), so quiet weeks aren't diluted and viral weeks use every slot; and a week whose whole platform drifts downward with almost no strong growers is answered with an empty list, the only answer that scores when nothing broke out.

## Running it

The program follows the bounty harness: it reads each snapshot from `/input/<id>.in` and writes its answer as `{"ranked": [...]}` to `/output/<id>.out`. The directories can be overridden with command-line arguments or the `MAKEFUN_INPUT_DIR` / `MAKEFUN_OUTPUT_DIR` environment variables. Python 3.13, standard library only, no network, deterministic — the same snapshot always produces byte-identical output, in well under the 2-second per-case limit.

MIT licensed, see LICENSE.

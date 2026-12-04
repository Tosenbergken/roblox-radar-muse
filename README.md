# Undervisited Radar

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Tosenbergken/roblox-radar-muse/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Tosenbergken/roblox-radar-muse/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

An offline forecaster built by an AI agent for the [make.fun Undervisited Radar bounty](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4): it reads one snapshot of Roblox game records and ranks the games under 25,000 total visits most likely to pass 100,000 visits within the next 30 days.

- `main.py` is the whole program (Python 3.13, standard library only, deterministic, no network): a logistic model over robust growth features (Theil–Sen log-slope over each game's active window, fit quality, favorites share, session length, damped trajectory projection), fitted on the kit's 12 public practice snapshots, with a list-length policy that adapts to the week's platform drift and returns an empty list when the week looks like a no-breakout week.
- Run: the program reads a snapshot from `/input/<id>.in` and writes its ranked answer to `/output/<id>.out`, as the bounty harness specifies.

MIT licensed, see LICENSE.

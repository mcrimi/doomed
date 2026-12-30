# Experiment 02 · One intervention

## Plan before running

The first comparison was timed by an oracle. A postmortem knows when you died. A controller has to notice danger while you are alive.

Freeze all direction models from experiment 01. Train one shared alarm on idle seeds 512–1023. Use frame-level ridge regression with an intercept and unit penalty. Show it two frames per episode, one seven tics before death (positive) and one 28 tics before (negative). Fire once, the first time its score reaches 0.5. Read every tic from tic 4 up to 174. The alarm has no access to future death time during testing. The models receive the same three-frame window as before.

Test seeds 1792–2047 under each previous policy. The horizon is five seconds (175 tics) from episode start. At the alarm, hold the chosen direction for 35 tics, then resume the original policy at its scheduled phase. If the alarm never fires, score the original run. Test both actions at every alarm so the comparison is paired. Record a no-intervention run as well. The primary measure is net survival gain over no intervention. Split that into rescues and harmful interventions. The best action at this alarm gives a timing-specific ceiling for mandatory left/right overrides. It cannot tell us the best possible intervention time.

This tests how well the existing models transfer when we remove perfect timing. A shared alarm isolates direction choice. It does not show whether a JEPA learns to detect danger on its own.

## Findings

The [plan](https://github.com/mcrimi/doomed/blob/800c3c7/docs/override.md) was committed before running the test. The alarm fired in 231 of 256 idle runs and 232 of 256 moving runs. These are finite-horizon outcomes, including anyone who survived without an alarm.

| Direction rule | Idle survivors | Rescued / harmed | Moving survivors | Rescued / harmed |
|---|---:|---:|---:|---:|
| Do nothing | 79 | — | 93 | — |
| Single frame | 251 | 172 / 0 | 216 | 123 / 0 |
| Direct history | 251 | 172 / 0 | 211 | 118 / 0 |
| Pixels | 217 | 138 / 0 | 211 | 119 / 1 |
| Blind JEPA | 197.5 | 118.5 / 0 | 188.5 | 96.5 / 1 |
| Action JEPA | 245 | 166 / 0 | 212 | 119 / 0 |
| Paired JEPA | 218 | 139 / 0 | 211 | 118 / 0 |
| Best direction at alarm | 252 | — | 232 | — |

A rescue is a death without intervention that becomes survival. A harm is the reverse. Fractions are expectations for tied scores. Compared with no intervention, Action JEPA plus the alarm gained 64.8 percentage points at rest (95% paired interval 59.0–70.3) and 46.5 in motion (40.2–52.7). The single-frame rule plus the same alarm gained 67.2 points at rest and 48.0 in motion. In motion their difference was +1.6 points in favor of a single frame (−0.4 to +3.9). The room, alarm and short episode all contribute to these gains. They cannot be attributed to latent prediction alone.

The large decline for Paired JEPA relative to Action JEPA at rest (27 fewer survivors) deserves a replication. The lost advantage of a known timing cue and the changed action duration and endpoint all move together here. A clean follow-up would vary just the start time while keeping the same scoring endpoint and maneuver.

The [CSV](../override.csv) records the actual survival indicator for each tested strategy. A blank tic means no alarm, with both alternatives set to the original outcome. Directions are scored in a batch after capture using only frames up to the alarm. This is a causal replay evaluation, with no wall-clock inference or latency measurement. The [scoring code](../override.py) reports changes from doing nothing with seed-level bootstrap intervals.

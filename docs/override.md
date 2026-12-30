# Experiment 02 · One intervention

## Plan before running

The first comparison was timed by an oracle. A postmortem knows when you died. A controller has to notice danger while you are alive.

Freeze all direction models from experiment 01. Train one shared alarm on idle seeds 512–1023. Use frame-level ridge regression with an intercept and unit penalty. Show it two frames per episode, one seven tics before death (positive) and one 28 tics before (negative). Fire once, the first time its score reaches 0.5. Read every tic from tic 4 up to 174. The alarm has no access to future death time during testing. The models receive the same three-frame window as before.

Test seeds 1792–2047 under each previous policy. The horizon is five seconds (175 tics) from episode start. At the alarm, hold the chosen direction for 35 tics, then resume the original policy at its scheduled phase. If the alarm never fires, score the original run. Test both actions at every alarm so the comparison is paired. Record a no-intervention run as well. The primary measure is net survival gain over no intervention. Split that into rescues and harmful interventions. The best action at this alarm gives a timing-specific ceiling for mandatory left/right overrides. It cannot tell us the best possible intervention time.

This tests how well the existing models transfer when we remove perfect timing. A shared alarm isolates direction choice. It does not show whether a JEPA learns to detect danger on its own.

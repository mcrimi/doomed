# DOOMED

**If you can predict what a dodge will look like, do you know which way to move?**

A series of small, reproducible ViZDoom experiments following [Snakeformer](https://github.com/mcrimi/snakeformer). Every decision has two recorded outcomes. We replay the same inputs from the same seed, change one action and let the engine settle the argument.

Start with [Last Tic](PILOT.md). In one episode a left dodge ten tics before death worked. Nine tics before death it killed the player sooner. Eight tics before death it worked again.

## Research log

- [00 · Last Tic](PILOT.md) covers 17,920 alternate futures and the one-frame baseline.
- [01 · A test for the world model](docs/moonshot.md) explains why a difference loss needs a control, and how to check whether the predicted effect belongs to the right scene.

The pilot explorer runs offline. Download this repository and open `index.html`. No game assets or engine install are required to inspect the measurements.

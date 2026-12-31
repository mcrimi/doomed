# DOOMED · Playable research

[Download the standalone game](https://github.com/mcrimi/doomed/raw/refs/heads/main/play.html) and open it in a modern browser. The game runs offline. A static host can serve `play.html` directly. Append `#arcade` to open the live shooter first.

## Vs JEPA

Time stops seven engine ticks before a stationary player would be hit. Commit to one direction with A/D, the arrow keys or the on-screen buttons. The game reveals which move survived and what Action JEPA picked from three video frames. Press Enter to advance or replay a move. Select a column in the chart to test the same decision with different starting momentum. Each column runs your original choice first. Only your initial choice affects your score.

The first match opens with seed 2304 at shot speed 10, drifting right at four units per tick. After the reveal, flip momentum. The safe direction changes while the model keeps picking left. That example is the reason this game exists.

- [Experiment 04](../docs/velocity.md) recorded 160 seeds × 5 projectile speeds × 9 starting velocities. The packed data include both survival outcomes after 42 ticks and the frozen model's choice for every case. No inference runs in the browser.
- Matches draw from the 2,853 cases with exactly one surviving direction. After the fixed opener, draws are random with no repeated seed per match. Restart draws all eight afresh. Both-safe and neither-safe cases remain available for inspection.
- The nine columns share a seed, initial player position and reference projectile. Other events in the engine can differ. An arrow marks a direction, ↔ means both moves survive, and × means neither survives. JEPA's row is colored by survival.
- The artwork is an original illustration. The starting fireball position uses the recorded shot displacement projected onto the screen and clamped for visibility. The sentry, scenery and dodge animations are illustrative. They cannot reconstruct every threat or the exact moment of damage. The engine's stored survival labels determine each result.
- Players see explicit drift and shot speed, have unlimited thinking time and can inspect prior decisions. The scores do not measure human versus model ability under matched conditions.

## Arcade

Strafe into alignment using A/D or the arrow keys. Hold Space to shoot. Touch controls support strafing and firing together. The sentry aims at your current position on launch. Keep dodging shots already in flight after destroying it. You have three lives. P pauses or resumes, M toggles sound and R restarts. The simulation steps at 120 Hz and pauses on focus loss. It uses its own movement and collision rules. No archive results enter the simulation.

## Build and check

From the repository root, run the following with Python 3.12. The packer uses only the standard library.

```sh
python make_play.py
python -m unittest -v test_play
```

The optional browser test uses Node, Playwright and Chromium. Run `node play/check.cjs` with Playwright installed. Set the CHROMIUM environment variable to use a system browser. It checks the eight-round loop, replay scoring, chart, keyboard, simultaneous touch input, wave progression, game over and restart. It also checks for unexpected network requests.

[Renderer](art.js) · [Game logic](game.js) · [Page](template.html) · [Styles](style.css) · [Source data](../velocity/choices.csv)

All sprites and terrain are drawn procedurally on a 512 × 256 canvas. Short synthesized effects use Web Audio. The bundled Latin fonts are Barlow Condensed and IBM Plex Mono from Fontsource, distributed with their [Barlow](barlow-condensed-LICENSE) and [Plex](ibm-plex-mono-LICENSE) SIL Open Font Licenses. The generated HTML embeds both notices.

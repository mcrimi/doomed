// Optional offline UI smoke test. Requires Playwright and a Chromium binary.
const { chromium } = require("playwright");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const pageSource = fs.readFileSync(
  path.join(__dirname, "..", "play.html"),
  "utf8",
);
async function check(b) {
  const p = await b.newPage({ hasTouch: true, reducedMotion: "reduce" });
  const errors = [];
  p.setDefaultTimeout(4000);
  p.on("pageerror", (e) => errors.push(String(e)));
  p.on("request", (r) => {
    if (r.url().startsWith("http")) errors.push(r.url());
  });
  await p.setContent(pageSource);
  await p.evaluate(() => document.fonts.ready);
  async function resize(width, height) {
    await p.setViewportSize({ width, height });
    assert.equal(
      await p.evaluate(() => document.body.scrollWidth <= innerWidth),
      true,
    );
  }
  const press = (k) => p.keyboard.press(k);
  const tap = (id) => p.tap("#" + id);
  const visible = (id) => p.waitForSelector("#" + id);
  await resize(1366, 820);
  await tap("help");
  await visible("guide");
  await press("Escape");
  await tap("sound");
  await tap("sound");
  await press("d");
  await visible("flip");
  assert.deepEqual(await p.evaluate(() => [points, ai]), [1, 0]);
  await resize(390, 844);
  await tap("flip");
  await visible("flip");
  assert.deepEqual(
    await p.evaluate(() => [preview.v, preview.alive(selection), points, ai]),
    [-4, false, 1, 0],
  );
  await p.tap(".grid button:nth-of-type(5)");
  await visible("flip");
  assert.equal(await p.evaluate(() => preview.v), 0);
  await tap("flip");
  await visible("flip");
  await tap("lReplay");
  await visible("flip");
  assert.deepEqual(await p.evaluate(() => [preview.v, points, ai]), [4, 1, 0]);
  await press("Enter");
  for (let i = 1; i < 8; i++) {
    await visible("left");
    await tap(await p.evaluate(() => (trial.alive(-1) ? "left" : "right")));
    await tap("next");
  }
  await visible("again");
  assert.equal(await p.evaluate(() => points), 8);
  await tap("again");
  await visible("left");
  await resize(320, 640);
  await tap("right");
  await visible("next");
  await resize(740, 360);
  await tap("arcade");
  await tap("begin");
  await press("p");
  await visible("begin");
  await press("p");
  await visible("fire");
  // Deterministic fixed-step exercise for shots, wave transition and death.
  const result = await p.evaluate(() => {
    initArcade();
    begin();
    keys.add("fire");
    for (let i = 0; i < 1200 && sim.wave === 1; i++) update(1 / 120);
    const wave = sim.wave;
    keys.clear();
    for (let i = 0; i < 2400 && phase === "live"; i++) update(1 / 120);
    return [wave, phase, sim.life];
  });
  assert.deepEqual(result, [2, "dead", 0]);
  await tap("begin");
  await resize(390, 844);
  await p.keyboard.down("ArrowLeft");
  await p.waitForFunction(() => sim.player < -20);
  await p.keyboard.up("ArrowLeft");
  const touch = await p.context().newCDPSession(p);
  const targets = await p.evaluate(() =>
    ["fire", "strafeR"].map((id, i) => {
      const r = document.getElementById(id).getBoundingClientRect();
      return { x: r.x + r.width / 2, y: r.y + r.height / 2, id: i };
    }),
  );
  await touch.send("Input.dispatchTouchEvent", {
    type: "touchStart",
    touchPoints: targets,
  });
  await p.waitForFunction(
    () => touches.size === 2 && sim.player > 10 && sim.reload > 0,
  );
  await touch.send("Input.dispatchTouchEvent", {
    type: "touchEnd",
    touchPoints: [],
  });
  await p.waitForFunction(() => !touches.size);
  await tap("pause");
  await visible("begin");
  await tap("reset");
  await visible("begin");
  await tap("duel");
  await visible("left");
  assert.deepEqual(errors, []);
  console.log(
    "Offline duel, replay, chart, match scoring, arcade simulation, keyboard and touch passed",
  );
}
(async () => {
  const browser = await chromium.launch({
    executablePath: process.env.CHROMIUM,
  });
  try {
    await check(browser);
  } finally {
    await browser.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});

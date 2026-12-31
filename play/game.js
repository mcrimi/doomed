const $ = (id) => document.getElementById(id);
const draw = createArena(document.querySelector("canvas"));
const pad = (n) => String(n).padStart(2, "0");
const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
const dir = (d) => (d < 0 ? "Left" : "Right");
const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
const arrow = (d) =>
  '<svg viewBox="0 0 24 24" aria-hidden="true" style="transform:scaleX(' +
  d +
  ')"><path d="m2 3 8 9-8 9m10-18 8 9-8 9"/></svg>';
const human =
  '<svg viewBox="0 0 20 18" aria-hidden="true"><path fill="currentColor" fill-rule="evenodd" d="M5 0h10v2h3v3h2v9h-3v2h-3v2H6v-2H3v-2H0V5h2V2h3ZM3 6v5h4V9h6v2h4V6Zm5 7v3h4v-3Z"/></svg>';
const bot =
  '<svg viewBox="0 0 20 18" aria-hidden="true"><path fill="currentColor" fill-rule="evenodd" d="M9 0h2v4h5v2h2v3h2v5h-2v2h-3v2H5v-2H2v-2H0V9h2V6h2V4h5ZM5 8v5h10V8Zm2 1h2v3H7Zm4 0h2v3h-2Z"/></svg>';
const lab =
  '<a href="https://github.com/mcrimi/doomed/blob/main/docs/velocity.md" target="_blank" rel="noopener">Experiment 04 ↗</a>';
const narrow = matchMedia(
  "(max-width:720px) and (orientation:portrait), (max-width:720px) and (min-height:521px)",
);
let mode,
  phase,
  deck,
  index,
  points,
  ai,
  selection,
  trial,
  preview,
  animation,
  sim,
  keys = new Set(),
  touches = new Map();
let sound,
  clock = 0,
  last = performance.now(),
  carry = 0;
const out = $("console"),
  overlay = $("overlay");
function tone(freq, end, duration, volume = 0.06) {
  if (!sound || $("sound").ariaPressed !== "true") return;
  const wave = sound.createOscillator(),
    gain = sound.createGain(),
    at = sound.currentTime;
  wave.type = "triangle";
  wave.frequency.setValueAtTime(freq, at);
  wave.frequency.exponentialRampToValueAtTime(end, at + duration);
  gain.gain.setValueAtTime(volume, at);
  gain.gain.exponentialRampToValueAtTime(0.0001, at + duration);
  wave.connect(gain).connect(sound.destination);
  wave.start();
  wave.stop(at + duration);
}
$("sound").onclick = () => {
  if (!window.AudioContext) return;
  sound ??= new AudioContext();
  sound.resume();
  let on = $("sound").ariaPressed !== "true";
  $("sound").ariaPressed = String(on);
  $("muteIcon").setAttribute(
    "d",
    on ? "M16 8q4 4 0 8m3-11q7 7 0 14" : "m16 9 6 6m0-6-6 6",
  );
  tone(450, 900, 0.15);
};
function show(title, detail = "", status = "", note = "") {
  overlay.innerHTML =
    '<div class="title ' +
    status +
    '">' +
    title +
    '</div><div class="small">' +
    detail +
    "</div>" +
    (note ? "<p>" + note + "</p>" : "");
  overlay.hidden = false;
}
function btn(id, text, cls = "plain") {
  return '<button class="' + cls + '" id="' + id + '">' + text + "</button>";
}
function clearControls() {
  keys.clear();
  touches.clear();
  document.querySelectorAll(".held").forEach((b) => b.classList.remove("held"));
}
function start(next = mode, opening = false) {
  mode = next;
  clearControls();
  overlay.hidden = true;
  animation = null;
  for (const id of ["duel", "arcade"]) $(id).ariaPressed = String(id === mode);
  $("reticle").hidden = next === "arcade";
  if (mode === "arcade") {
    initArcade();
    return;
  }
  index = points = ai = 0;
  deck = deal(opening);
  round();
}
// Bits 0 and 1 are the left/right survival labels. Bit 2 is JEPA's recorded vote.
function fork(row, v) {
  const [seed, speed, z, x, vz, vx, states] = row;
  const bits = +states[v + 4];
  return {
    row,
    seed,
    speed,
    z,
    x,
    vz,
    vx,
    v,
    ai: bits & 4 ? 1 : -1,
    alive: (d) => Boolean(bits & (d === 1 ? 2 : 1)),
    decisive: [1, 2].includes(bits & 3),
  };
}
function deal(opening) {
  const list = [];
  for (const row of archive)
    for (let v = -4; v <= 4; v++) {
      let f = fork(row, v);
      if (f.decisive) list.push(f);
    }
  const picks = opening
    ? [list.find((f) => f.seed === 2304 && f.speed === 10 && f.v === 4)]
    : [];
  while (picks.length < 8) {
    const f = list[Math.floor(Math.random() * list.length)];
    if (!picks.some((g) => g.seed === f.seed)) picks.push(f);
  }
  return picks;
}
function reading(label, value, unit = "") {
  return (
    '<span class="label">' +
    label +
    '</span><span class="reading">' +
    value +
    ' <span class="unit">' +
    unit +
    "</span></span>"
  );
}
function duelHud() {
  const f = preview;
  $("round").innerHTML =
    "Round " +
    pad(index + 1) +
    ' <span>/ 08</span><div class="blocks">' +
    deck
      .map(
        (s, i) =>
          '<i class="' +
          (s.done ? (s.win ? "good" : "active") : "") +
          '" ' +
          (i === index && !s.done ? 'style="background:white"' : "") +
          "></i>",
      )
      .join("") +
    "</div>";
  $("scores").innerHTML =
    '<div class="pair">' +
    human +
    "You <b>" +
    pad(points) +
    '</b></div><div class="pair">' +
    bot +
    "JEPA <b>" +
    pad(ai) +
    "</b></div>";
  $("velocity").innerHTML = reading(
    "Momentum",
    f.v === 0
      ? "Still"
      : (f.v < 0 ? "← " : "") + Math.abs(f.v) + (f.v > 0 ? " →" : ""),
    "u/tic",
  );
  $("speed").innerHTML = reading("Shot speed", f.speed, "u/tic");
  $("info").innerHTML =
    lab +
    " <span>Seed " +
    f.seed +
    " &nbsp; / &nbsp; " +
    (preview === trial
      ? "ViZDoom replay"
      : "Test drift " + (f.v === 0 ? "0" : dir(f.v) + " " + Math.abs(f.v))) +
    "</span>";
}
function round() {
  phase = "choose";
  trial = preview = deck[index];
  overlay.hidden = true;
  animation = null;
  duelHud();
  out.innerHTML =
    '<div class="actions">' +
    btn("left", arrow(-1) + " Dodge left <kbd>A</kbd>", "move") +
    '<div class="prompt"><div class="title">Can you beat JEPA?</div><div class="small"><b>Ⅱ</b> Frozen 200 ms before impact</div></div>' +
    btn("right", "<kbd>D</kbd> Dodge right " + arrow(1), "move") +
    "</div>";
  $("left").onclick = () => choose(-1);
  $("right").onclick = () => choose(1);
}
function choose(d) {
  if (phase !== "choose") return;
  selection = d;
  trial.done = true;
  trial.win = trial.alive(d);
  points += Number(trial.win);
  ai += Number(trial.alive(trial.ai));
  replay(d, false);
}
function replay(d, again = true) {
  phase = "moving";
  overlay.hidden = true;
  animation = { d, elapsed: 0, again, win: preview.alive(d) };
  out.innerHTML =
    '<div class="title" style="text-align:center">Dodging ' +
    dir(d) +
    "…</div>";
  tone(390, 44, 0.35, 0.14);
}
function momentumChart() {
  const chart = document.createElement("div");
  chart.className = "chart";
  chart.innerHTML =
    '<div class="small">Try another starting velocity</div><div class="grid"><div class="rowHead"><span>Drift</span><span>Safe</span><span>JEPA</span></div></div>';
  for (let v = -4; v <= 4; v++) {
    const f = fork(trial.row, v);
    const target = f.decisive ? (f.alive(1) ? 1 : -1) : 0;
    const column = document.createElement("button");
    const symbol = (d) => (d < 0 ? "←" : "→");
    const safe = target ? dir(target) : f.alive(1) ? "Both" : "Neither";
    column.ariaPressed = String(f.v === preview.v);
    column.ariaLabel =
      (v === 0 ? "Still" : dir(v) + " " + Math.abs(v)) +
      ", safe direction " +
      safe +
      ", JEPA " +
      dir(f.ai);
    column.innerHTML =
      "<span>" +
      (v < 0 ? "←" : "") +
      Math.abs(v) +
      (v > 0 ? "→" : "") +
      "</span><b>" +
      (target ? symbol(target) : f.alive(1) ? "↔" : "×") +
      '</b><b class="' +
      (f.alive(f.ai) ? "" : "miss") +
      '">' +
      symbol(f.ai) +
      "</b>";
    column.onclick = () => {
      preview = v === trial.v ? trial : f;
      duelHud();
      replay(selection, preview !== trial);
    };
    chart.lastChild.append(column);
  }
  overlay.append(chart);
}
function result(d, again) {
  phase = "result";
  duelHud();
  const f = preview,
    win = f.alive(d),
    flipped = f !== trial;
  const verdict = win ? "Survived" : "Hit";
  let desc =
    (flipped ? "Test" : again ? "Replay" : "You") +
    " · " +
    dir(d) +
    " &nbsp; / &nbsp; JEPA · " +
    dir(f.ai) +
    " · " +
    (f.alive(f.ai) ? "Survived" : "Hit");
  let tip = "";
  if (flipped) {
    tip = f.decisive
      ? trial.alive(d) !== win
        ? "Same shot. Changing your momentum flips the safe side."
        : "Same shot. The safe side stays the same."
      : win
        ? "Both moves survive at this velocity."
        : "Neither move survives at this velocity.";
  } else if (f.v === 0)
    tip = "From rest, JEPA got all 206 one-way escapes right.";
  else if (Math.abs(f.v) === 4)
    tip = "At full drift, following momentum wins every one-way escape.";
  else tip = "Only your first pick counts. Try the other direction.";
  show(verdict, desc, win ? "won" : "lost", tip);
  momentumChart();
  const path = (d) =>
    "▶ " +
    dir(d) +
    ' <b class="' +
    (f.alive(d) ? "" : "lost") +
    '">' +
    (f.alive(d) ? "Safe" : "Hit") +
    "</b>";
  out.innerHTML =
    '<div class="paths">' +
    btn("lReplay", path(-1)) +
    btn("rReplay", path(1)) +
    (flipped || f.v
      ? btn("flip", flipped ? "↶ Original" : "⇄ Flip momentum")
      : btn("flip", "How it works")) +
    btn("next", index === 7 ? "Final score →" : "Next round →", "go") +
    "</div>";
  $("lReplay").onclick = () => replay(-1);
  $("rReplay").onclick = () => replay(1);
  $("flip").onclick = () => {
    if (!flipped && !f.v) {
      openGuide();
      return;
    }
    preview = flipped ? trial : fork(f.row, -f.v);
    duelHud();
    replay(selection, !flipped);
  };
  $("next").onclick = advance;
}
function advance() {
  if (phase !== "result") return;
  if (index < 7) {
    index++;
    round();
    return;
  }
  phase = "finished";
  show(
    points === ai ? "Draw" : points > ai ? "You win" : "JEPA wins",
    "You " + points + " / 8 &nbsp; · &nbsp; JEPA " + ai + " / 8",
    points >= ai ? "won" : "lost",
    "Eight recorded decisions. A new match draws fresh situations.",
  );
  out.innerHTML =
    '<div class="actions">' +
    btn("again", "Play again", "go") +
    '<div class="prompt"><div class="title">' +
    points +
    ' escapes</div><div class="small">Your score · ' +
    Math.round((100 * points) / 8) +
    "%</div></div>" +
    btn("switch", "Try arcade →", "move") +
    "</div>";
  $("again").onclick = () => start();
  $("switch").onclick = () => start("arcade");
}
function drawDuel(t, dt) {
  let f = preview,
    look = 0,
    pan = 0,
    flash = 0,
    d = 0;
  if (phase === "moving") {
    const a = animation;
    a.elapsed += dt;
    d = a.d;
    const q = Math.min(a.elapsed / (reduced ? 0.15 : 0.72), 1);
    look = 9 * q;
    pan = d * (1 - Math.cos((q * Math.PI) / 2)) * 73;
    if (!reduced && !a.win && q > 0.64) flash = Math.max(0, 1 - q) * 1.7;
    if (q >= 1) {
      tone(a.win ? 440 : 110, a.win ? 880 : 22, 0.4, 0.13);
      result(d, a.again);
    }
  }
  // Project the measured shot coordinates into an illustrative camera. The
  // archive, never the sprite collision, decides which branch survived.
  let z = Math.max(12, f.z + f.vz * look),
    x = f.x + f.vx * look;
  let offset = clamp((216 * x) / z, -129, 129);
  if (phase === "moving")
    offset =
      offset * (1 - look / 9) - (animation.win ? d * 330 * (look / 9) ** 2 : 0);
  let droneX = 256 + clamp((f.x - f.vx * 12) * 0.65, -90, 90) - pan * 0.48;
  const r = Math.round(clamp(1250 / z, 11, 70));
  draw(t, {
    camera: pan,
    sway: -pan * 0.14,
    flash,
    enemies: [{ x: droneX, y: 91, size: 1 }],
    balls: [
      {
        x: 256 + offset,
        y: 136 + look * 2,
        r,
        dx: clamp((droneX - 256 - offset) / 48, -1, 1),
        dy: -0.84,
      },
    ],
  });
}

// Arcade runs a separate 120 Hz simulation. Movement accelerates into a
// bounded strafe. Projectiles aim at the position sampled at launch.
function initArcade() {
  phase = "ready";
  sim = {
    player: 0,
    v: 0,
    enemy: 0,
    age: 0,
    wave: 1,
    life: 3,
    hp: 3,
    shots: [],
    reload: 0,
    next: 1.2,
    recoil: 0,
    flash: 0,
    wait: 0,
    sparks: [],
  };
  $("info").innerHTML = "<span>Arcade &nbsp; / &nbsp; Live simulation</span>";
  arcadeHud();
  arcadeMenu();
}
function arcadeHud() {
  const s = sim;
  $("round").innerHTML = "Wave " + pad(s.wave);
  $("scores").innerHTML =
    '<div class="pair">' + human + " Lives <b>" + s.life + "</b></div>";
  $("velocity").innerHTML = reading("Sentry", "▰".repeat(s.hp) || "Down");
  $("speed").innerHTML = btn("pause", "Ⅱ Pause");
  $("reticle").hidden = phase !== "live";
  $("pause").hidden = phase !== "live";
  $("pause").onclick = pause;
}
function arcadeMenu() {
  let dead = phase === "dead",
    paused = phase === "pause";
  show(
    dead ? "Game over" : paused ? "Paused" : "Survival",
    "Wave " + pad(sim.wave) + " · " + sim.life + " lives",
    dead ? "lost" : "",
    "Strafe to aim. Hold fire to shoot. Dodge the incoming shots.",
  );
  out.innerHTML =
    '<div class="actions">' +
    btn("return", "← Vs JEPA", "move") +
    '<div class="prompt"><div class="title">A / D to strafe</div><div class="small">Space to fire · P to pause</div></div>' +
    btn(
      "begin",
      dead ? "Retry →" : paused ? "Resume →" : "Start wave →",
      "go",
    ) +
    "</div>";
  $("begin").onclick = begin;
  $("return").onclick = () => start("duel");
}
function begin() {
  if (phase === "dead") initArcade();
  phase = "live";
  overlay.hidden = true;
  arcadeHud();
  out.innerHTML =
    '<div id="arcadeControls" class="actions">' +
    btn("strafeL", arrow(-1) + " Left <kbd>A</kbd>", "move") +
    btn("fire", "Fire <kbd>Space</kbd>", "move") +
    btn("strafeR", "<kbd>D</kbd> Right " + arrow(1), "move") +
    "</div>";
  for (const [id, action] of [
    ["strafeL", "left"],
    ["strafeR", "right"],
    ["fire", "fire"],
  ]) {
    const el = $(id);
    el.oncontextmenu = (e) => e.preventDefault();
    el.onpointerdown = (e) => {
      el.setPointerCapture(e.pointerId);
      touches.set(e.pointerId, action);
      el.classList.add("held");
    };
    el.onlostpointercapture =
      el.onpointerup =
      el.onpointercancel =
        (e) => {
          touches.delete(e.pointerId);
          el.classList.remove("held");
        };
    el.onclick = (e) => {
      if (e.detail === 0) {
        if (action === "fire") fire();
        else sim.v = action === "left" ? -175 : 175;
      }
    };
  }
}
function pause() {
  if (phase !== "live") return;
  clearControls();
  phase = "pause";
  arcadeHud();
  arcadeMenu();
}
function fire() {
  const s = sim;
  if (s.reload > 0) return;
  s.recoil = 1;
  s.reload = 0.185;
  tone(200, 26, 0.2, 0.16);
  if (s.hp && Math.abs(s.enemy - s.player) < 24) {
    s.hp--;
    s.hit = 0.12;
    arcadeHud();
    if (s.hp === 0) {
      s.wait = 1.15;
      tone(120, 18, 0.5, 0.25);
    }
    for (let i = 0; i < (s.hp ? 10 : 54); i++)
      s.sparks.push({
        x: s.enemy,
        y: 130,
        vx: (Math.random() - 0.5) * 235,
        vy: Math.random() * 190 - 130,
        life: Math.random() * 0.45,
      });
  }
}
function update(dt) {
  const s = sim;
  const held = (k) => keys.has(k) || [...touches.values()].includes(k);
  const input = Number(held("right")) - Number(held("left"));
  s.age += dt;
  s.v += (input * 172 - s.v) * dt * 10;
  s.player = clamp(s.player + s.v * dt, -115, 115);
  s.enemy = 94 * Math.sin(s.age * (0.88 + Math.min(s.wave, 12) * 0.097));
  s.reload -= dt;
  s.next -= dt;
  s.flash = Math.max(0, s.flash - dt * 2.6);
  s.recoil = Math.max(0, s.recoil - dt * 7);
  s.hit = Math.max(0, (s.hit || 0) - dt);
  if (held("fire")) fire();
  if (s.hp && s.next <= 0) {
    s.shots.push({
      from: s.enemy,
      to: s.player,
      t: 0,
      duration: Math.max(0.58, 1.26 - s.wave * 0.062),
    });
    s.next = Math.max(0.46, 1.24 - s.wave * 0.075);
    tone(440, 120, 0.28);
  }
  for (const b of s.shots) {
    b.t += dt / b.duration;
    if (b.t >= 1 && Math.abs(b.to - s.player) < 25) {
      s.life--;
      s.flash = 0.46;
      tone(96, 21, 0.4, 0.23);
      arcadeHud();
      if (!s.life) {
        phase = "dead";
        clearControls();
        arcadeHud();
        arcadeMenu();
        return;
      }
    }
  }
  s.shots = s.shots.filter((b) => b.t < 1);
  if (!s.hp && (s.wait -= dt) <= 0 && !s.shots.length) {
    s.wave++;
    s.hp = Math.min(7, 3 + Math.floor(s.wave / 3));
    s.next = 0.73;
    s.age = 0;
    arcadeHud();
  }
  for (let p of s.sparks) {
    p.x += p.vx * dt;
    p.vy += 300 * dt;
    p.y += p.vy * dt;
    p.life -= dt;
  }
  s.sparks = s.sparks.filter((p) => p.life > 0);
}
function drawArcade(t, dt) {
  const s = sim;
  carry += dt;
  while (carry >= 1 / 120) {
    if (phase === "live") update(1 / 120);
    carry -= 1 / 120;
  }
  const scale = narrow.matches ? 0.71 : 1;
  draw(t, {
    camera: s.player * scale,
    sway: -s.v / 21,
    recoil: s.recoil,
    flash: reduced ? 0 : s.flash,
    enemies: s.hp
      ? [
          {
            x: 256 + (s.enemy - s.player) * scale,
            y: 130,
            size: 0.92 * scale,
            hit: s.hit,
          },
        ]
      : [],
    balls: s.shots.map((b) => ({
      x:
        256 +
        (b.from * (1 - b.t) + b.to * b.t - s.player) *
          scale *
          (1 + 2 * b.t * b.t),
      y: 131 + 22 * b.t,
      r: Math.round(5 + 27 * b.t * b.t),
      dx: (b.from - b.to) / 95,
      dy: -0.35,
    })),
    sparks: s.sparks.map((p) => ({ ...p, x: (p.x - s.player) * scale + 256 })),
  });
}
function openGuide() {
  pause();
  $("guide").showModal();
}
$("help").onclick = openGuide;
$("close").onclick = () => $("guide").close();
$("reset").onclick = () => start();
for (const id of ["duel", "arcade"])
  $(id).onclick = () => {
    if (mode !== id) start(id);
  };
const map = {
  KeyA: "left",
  ArrowLeft: "left",
  KeyD: "right",
  ArrowRight: "right",
  Space: "fire",
};
window.addEventListener("keydown", (e) => {
  if ($("guide").open || e.metaKey || e.ctrlKey || e.altKey) return;
  const code = e.code,
    k = map[code];
  if (k || code === "Enter") {
    if (
      e.target.matches("a,button") &&
      (code === "Enter" || (k === "fire" && mode === "duel"))
    )
      return;
    e.preventDefault();
  }
  if (e.repeat) return;
  if (code === "KeyM") $("sound").click();
  if (code === "KeyR") start();
  if (mode === "duel") {
    if (k && k !== "fire" && phase === "choose") choose(k === "left" ? -1 : 1);
    if (code === "Enter" || code === "Space") {
      if (phase === "finished") start();
      else advance();
    }
  } else if (code === "KeyP" || code === "Escape") {
    if (phase === "pause") begin();
    else pause();
  } else if (phase === "live" && k) keys.add(k);
  else if ((k === "fire" || code === "Enter") && phase !== "live") begin();
});
window.addEventListener("keyup", (e) => keys.delete(map[e.code]));
window.addEventListener("blur", () => {
  clearControls();
  pause();
});
document.addEventListener("visibilitychange", () => {
  if (document.hidden) pause();
});
function frame(now) {
  let dt = Math.min(0.06, (now - last) / 1000);
  last = now;
  if (!$("guide").open) {
    if (!reduced && phase !== "pause") clock += dt;
    if (mode === "duel") drawDuel(clock, dt);
    else drawArcade(clock, dt);
  }
  requestAnimationFrame(frame);
}
start(location.hash === "#arcade" ? "arcade" : "duel", true);
requestAnimationFrame(frame);

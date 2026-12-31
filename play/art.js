// All artwork is drawn into a low-resolution framebuffer. The distant skyline,
// lava and bridge scroll at different depths when the player strafes.
function createArena(canvas) {
  const W = 512,
    H = 256,
    mid = 256;
  const screen = canvas.getContext("2d", { alpha: false });
  let c = screen,
    seed = 48;
  const rnd = () =>
    (seed = (Math.imul(1664525, seed) + 1013904223) >>> 0) / 4294967296;
  const int = (n) => Math.floor(rnd() * n);
  const rect = (x, y, w, h, color) => {
    c.fillStyle = color;
    c.fillRect(Math.round(x), Math.round(y), Math.round(w), Math.round(h));
  };
  function poly(color, ...v) {
    // Sample intersections at pixel centers to keep diagonals sharp.
    let ys = v.filter((_, i) => i % 2),
      xs = [];
    for (let y = Math.floor(Math.min(...ys)); y < Math.max(...ys); y++) {
      xs.length = 0;
      for (let i = 0, j = v.length - 2; i < v.length; j = i, i += 2) {
        if (v[i + 1] > y + 0.5 != v[j + 1] > y + 0.5)
          xs.push(
            Math.round(
              v[i] +
                ((v[j] - v[i]) * (y + 0.5 - v[i + 1])) / (v[j + 1] - v[i + 1]),
            ),
          );
      }
      xs.sort((a, b) => a - b);
      for (let i = 0; i < xs.length; i += 2)
        rect(xs[i], y, xs[i + 1] - xs[i], 1, color);
    }
  }
  function glow(x, y, r, col) {
    let g = c.createRadialGradient(x, y, 0, x, y, r);
    g.addColorStop(0, col);
    g.addColorStop(1, "transparent");
    c.save();
    c.globalCompositeOperation = "lighter";
    rect(x - r, y - r, r * 2, r * 2, g);
    c.restore();
  }
  function disc(x, y, r, col) {
    for (let i = -r; i <= r; i++) {
      const w = Math.round(Math.sqrt(r * r - i * i));
      rect(x - w, y + i, 2 * w + 1, 1, col);
    }
  }
  function mirror(draw) {
    c.save();
    draw();
    c.scale(-1, 1);
    draw();
    c.restore();
  }
  function layer(fn) {
    const el = document.createElement("canvas");
    el.width = 768;
    el.height = H;
    c = el.getContext("2d");
    c.translate(384, 0);
    fn();
    c = screen;
    return el;
  }
  const dark = "#100f16",
    black = "#070810",
    cyan = "#83ffff",
    hot = "#ff5421",
    gold = "#ffbe53";
  function wire(x, y, to, end, dip, col, width = 1) {
    for (let i = x; i < to; i++) {
      let t = (i - x) / (to - x);
      rect(i, y + (end - y) * t + 4 * t * (1 - t) * dip, 1, width, col);
    }
  }
  function noise(n) {
    for (let i = 0; i < n; i++)
      rect(
        int(768) - 384,
        int(H),
        1 + int(3),
        1,
        rnd() < 0.5 ? "#ffbc8012" : "#10051b20",
      );
  }
  const sky = layer(() => {
    let g = c.createLinearGradient(0, 0, 0, 149);
    ["#291426", "#782134", "#da3823", "#ff6d22", "#ffb038", "#ff4b13"].forEach(
      (color, i) => g.addColorStop(i / 5, color),
    );
    rect(-384, 0, 768, H, g);
    glow(4, 85, 100, "#ff731890");
    disc(0, 82, 44, "#ffdb73");
    for (let k = 0; k < 28; k++) {
      let x = int(768) - 384,
        y = int(80) - 12;
      for (let i = 0; i < 22; i++)
        rect(
          x + int(90) - 45,
          y + int(11),
          int(42) + 1,
          int(4) + 1,
          "#64142b2e",
        );
    }
    for (let i = 0; i < 16; i++)
      rect(int(120) - 60, int(65) + 46, 4 + int(40), 1, "#fa542845");
    for (let d = 0; d < 3; d++) {
      let col = ["#be3920", "#842327", "#4a1925"][d];
      for (let x = -384; x < 385; x += 2) {
        let h = 124 + d * 9 - Math.abs(Math.sin(x / 44 + d) * 26) - int(9);
        rect(x, h, 2, 190 - h, col);
      }
      for (let x = -384; x < 385; x += 10 + int(17)) {
        if (Math.abs(x) < 39) continue;
        let w = 4 + int(14),
          y = 75 + int(39) + d * 12;
        rect(x, y, w, 160 - y, col);
        poly(col, x, y, x + w / 2, y - 5 - int(39), x + w, y);
        rect(x - 2, y + 3, w + 4, 3, col);
        for (let i = 0; i < 5; i++)
          rect(x + int(w), y + int(36), 1, 1 + int(4), "#ff842575");
      }
    }
    noise(14000);
  });
  function keep(x, y, w) {
    c.save();
    c.translate(x, y);
    rect(-w, 0, 2 * w, 172 - y, "#281622");
    rect(-w, -1, w, 151 - y, "#391b26");
    poly("#261421", -w, 0, 0, -37, w, 0);
    poly("#46202a", -w, 0, 0, -37, -3, -2);
    for (let i = -1; i <= 1; i += 2) {
      rect(i * w - 2, -17, 4, 178 - y, dark);
      rect(i * w - 1, -27, 2, 11, dark);
      rect(i * w - 1, -25, 2, 2, hot);
    }
    for (let j = 0; j < 4; j++) {
      rect(-w - 3, j * 16, w * 2 + 6, 3, "#120f19");
      rect(-w - 3, j * 16, w * 2 + 6, 1, "#64282a");
      for (let i = -w + 3; i < w - 2; i += 5) {
        rect(i, j * 16 + 4, 3, 11, "#180d19");
        if (int(3)) rect(i, j * 16 + 6, 1, 7, hot);
      }
    }
    c.restore();
  }
  const city = layer(() => {
    mirror(() => {
      keep(97, 69, 11);
      keep(61, 111, 8);
      keep(155, 47, 20);
      wire(60, 95, 159, 35, 21, dark);
      wire(97, 62, 159, 30, 13, dark);
    });
    for (let x = -384; x < 384; x += 18) {
      let y = 137 + int(9);
      rect(x, y, 18, 30, "#24121a");
      rect(x, y, 18, 2, "#a93520");
      rect(x + 6, y - 6, 5, 14, dark);
      rect(x + 7, y - 6, 2, 3, gold);
    }
    rect(-384, 158, 768, 98, "#ec3714");
    for (let i = 0; i < 5400; i++) {
      const x = int(768) - 384,
        y = int(98) + 158;
      rect(
        x,
        y,
        2 + int(14),
        1 + int(2),
        ["#300f14", "#9b1915", "#ff7616", "#ffb41b", "#ff4d09"][int(5)],
      );
    }
    for (let i = 0; i < 25; i++) glow(32 * i - 384, 162, 30, "#ff43055f");
  });
  function pillar(x, y, w) {
    c.save();
    c.translate(x, y);
    let h = 176 - y;
    rect(0, -50, w, 50 + h, black);
    rect(1, -47, w - 6, h + 43, "#211a25");
    rect(3, -20, 3, h + 7, "#55232a");
    rect(0, 0, 1, h, hot);
    for (let i = 0; i < 5; i++) {
      let r = i * 40 - 15;
      if (r > h - 25) break;
      rect(5, r, w - 10, 38, "#352733");
      rect(7, r + 2, w - 14, 34, "#201e2a");
      rect(9, r + 3, w - 19, 32, "#191620");
      rect(10, r + 5, 2, 18, "#39202a");
      for (let j = 0; j < 4; j++)
        rect(13, r + j * 4 + 11, w - 32, 2, "#100e16");
      rect(-2, r - 4, w + 3, 4, black);
      rect(-2, r - 4, w + 3, 1, "#60333b");
    }
    for (let i of [w - 17, w - 10]) {
      rect(i, -45, 6, h + 35, dark);
      rect(i, -45, 2, h + 35, "#44343c");
      for (let j = 0; j < h - 20; j += 27) rect(i - 1, j, 8, 4, "#100e16");
    }
    rect(6, h - 77, 8, 54, black);
    rect(8, h - 75, 3, 49, hot);
    rect(8, h - 74, 1, 46, "#ffe077");
    for (let j = h - 72; j < h - 26; j += 12) rect(7, j, 6, 2, black);
    glow(8, h - 47, 32, "#ff330548");
    for (let i = 0; i < 3; i++) {
      rect(-6 * i, h - 26 + i * 9, w + 12 * i, 11, "#13111a");
      rect(-6 * i, h - 26 + i * 9, w + 12 * i, 2, "#59323a");
      rect(-6 * i, h - 26 + i * 9, 3, 9, "#c33e20");
    }
    c.restore();
  }
  const walls = layer(() => {
    mirror(() => {
      wire(86, 56, 234, -20, 34, black, 2);
      wire(87, 63, 234, -5, 39, black, 1);
      wire(89, 73, 236, -8, 39, black, 1);
      pillar(138, 41, 44);
      poly("#17151f", 139, 36, 117, 25, 117, 13, 179, -35, 183, 30);
      poly("#332732", 124, 24, 124, 15, 176, -25, 176, 21, 139, 32);
      rect(124, 25, 32, 2, "#883732");
      pillar(198, 0, 65);
      rect(232, -1, 154, 212, "#110f16");
      for (let i = 0; i < 3; i++) {
        let x = 175 + i * 3;
        wire(149, 3 + i * 7, 289, 5, 48 + i * 9, black, 2);
        rect(x, 85, 2, 59, "#100e14");
      }
      for (let i = 0; i < 5; i++) {
        let x = 187 + i * 15,
          y = 119 + i * 5;
        rect(x, y, 20, 42, black);
        rect(x + 1, y, 19, 1, "#b03625");
        for (let j = 0; j < 3; j++) rect(x + 4, y + j * 4 + 6, 8, 2, "#69212a");
        rect(x + 5, y + 6, 4, 2, hot);
      }
      // Torn signal flags and steel outriggers.
      rect(109, 56, 35, 2, black);
      poly(
        "#97162a",
        112,
        58,
        129,
        58,
        129,
        98,
        124,
        93,
        122,
        106,
        117,
        92,
        115,
        98,
      );
      poly("#e74329", 112, 58, 116, 58, 117, 86, 114, 88);
      poly("#5b1524", 126, 58, 129, 58, 129, 98, 125, 89);
      poly("#ffad5c", 116, 70, 121, 75, 125, 70, 121, 83);
      glow(142, 160, 60, "#ff380642");
    });
    for (let i = 0; i < 16000; i++) {
      let x = int(209) + 131,
        y = int(178);
      if (x >= 139 || y < 32)
        rect(
          x * (int(2) * 2 - 1),
          y,
          1,
          1,
          rnd() < 0.5 ? "#ff875016" : "#09041240",
        );
    }
  });
  const floor = layer(() => {
    // Receding steel plates and the glowing edges of the bridge.
    for (let y = 154; y < 256; y++) {
      let t = (y - 136) / 120,
        b = 362 * t;
      rect(-b, y, 2 * b + 1, 1, "#25212a");
      for (let j = 0; j < 42; j++)
        rect(
          (int(700) - 350) * t,
          y,
          1 + int(8 * t),
          1,
          ["#302730", "#191822", "#45292d"][int(3)],
        );
      for (let side of [-1, 1]) {
        function strip(x, w, col) {
          rect((side < 0 ? -x - w : x) * t, y, Math.ceil(w * t), 1, col);
        }
        strip(10, 2, "#51313a");
        strip(100, 6, black);
        strip(106, 2, "#6f4342");
        strip(182, 4, dark);
        strip(206, 38, dark);
        strip(211, 28, "#702b26");
        strip(218, 12, hot);
        strip(221, 5, "#ffd275");
        strip(265, 62, dark);
        strip(348, 12, hot);
      }
    }
    for (let d = 0; d < 13; d++) {
      let p = 20 / (1 - d * 0.072),
        t = p / 120,
        y = 136 + p;
      rect(-t * 354, y, 708 * t, Math.ceil(3 * t), black);
      rect(-t * 350, y + Math.ceil(3 * t), 700 * t, 1, "#614046");
      mirror(() => {
        for (let i = 0; i < 4; i++)
          rect(269 * t, y + (p * t * i) / 48, 53 * t, 1, "#53333a");
        for (let x of [24, 89, 169, 251])
          rect(x * t, y + 5 * t, 4 * t, 4 * t, black);
        rect(230 * t, y, 12 * t, 1, hot);
      });
    }
    mirror(() => {
      for (let i = 0; i < 4; i++) {
        let x = [75, 108, 162, 248][i],
          y = 137 + x * 0.28,
          s = x / 60;
        rect(x, y - 12 * s, 6 * s, 13 * s, black);
        rect(x + 1, y - 11 * s, 2 * s, 9 * s, hot);
        rect(x + 1, y - 11 * s, 2 * s, 3 * s, gold);
        glow(x, y - 10 * s, 9 * s, "#ff4e1866");
      }
      glow(148, 217, 55, "#f827082e");
    });
  });
  function sprite(fn) {
    const s = document.createElement("canvas");
    s.width = 160;
    s.height = 128;
    c = s.getContext("2d");
    c.translate(80, 64);
    fn();
    c = screen;
    return s;
  }
  const metal = "#494755",
    edge = "#989093",
    lip = "#ffe4af";
  const drone = sprite(() => {
    // A twin-engine sentry with articulated pincers.
    mirror(() => {
      poly(
        black,
        10,
        6,
        16,
        -14,
        32,
        -18,
        55,
        -34,
        50,
        -9,
        37,
        6,
        44,
        16,
        24,
        32,
        26,
        14,
        13,
        16,
      );
      poly("#5a3035", 19, -12, 32, -15, 52, -30, 47, -10, 33, 4, 26, 3);
      poly("#b35e42", 21, -12, 34, -15, 52, -30, 48, -22, 32, -11);
      poly("#342430", 29, -6, 47, -17, 42, -8, 36, -2);
      poly(hot, 37, -9, 47, -18, 43, -11);
      poly("#e4aa6f", 32, -17, 54, -33, 51, -28);
      poly("#292431", 14, 3, 31, -6, 41, 15, 26, 28, 30, 11);
      poly("#744043", 28, 2, 33, 1, 39, 14, 30, 23, 34, 13);
      poly("#e7693a", 33, 5, 40, 14, 29, 25, 37, 14);
      for (let i = 0; i < 3; i++) rect(21 + i * 4, -6 - i, 2, 6, hot);
      poly(
        black,
        1,
        26,
        17,
        19,
        25,
        -6,
        15,
        -22,
        12,
        -34,
        5,
        -18,
        0,
        -18,
        0,
        18,
      );
      poly("#493744", 1, 23, 15, 18, 22, -4, 10, -15, 0, -16, 0, 12);
      poly("#98503d", 9, -16, 12, -28, 16, -15, 21, -7);
      poly("#38222c", 3, 20, 8, 21, 5, 29);
      rect(12, 12, 3, 5, "#f63514");
    });
    disc(0, 0, 19, black);
    disc(0, -1, 17, metal);
    disc(0, 1, 16, "#25202c");
    mirror(() => {
      poly("#7e4844", 0, -19, 14, -15, 22, -3, 9, 0, 0, -6);
      poly("#de8056", 0, -19, 14, -15, 18, -8, 12, -13, 0, -15);
      poly("#382435", 0, -12, 14, -9, 19, -4, 10, -2, 0, -6);
      poly("#8d3e33", 8, 13, 21, 2, 17, 12, 6, 18);
    });
    disc(0, 2, 12, black);
    disc(0, 2, 10, "#a52223");
    disc(0, 2, 8, "#ff4020");
    disc(0, 2, 5, "#ffa336");
    disc(0, 2, 3, "#ffffd9");
    glow(0, 2, 25, "#ff320a99");
  });
  const gun = sprite(() => {
    mirror(() => {
      // Armoured gloves, housing, cooling fins, barrel and illuminated sights.
      poly(black, 14, 61, 17, 33, 37, 15, 53, 17, 75, 57, 78, 64);
      poly("#67382b", 36, 22, 52, 21, 72, 61, 40, 61);
      poly("#975132", 41, 24, 50, 24, 63, 47, 43, 34);
      for (let i = 0; i < 4; i++)
        poly(
          "#231721",
          43 + i * 5,
          25 + i * 8,
          50 + i * 5,
          26 + i * 8,
          52 + i * 5,
          31 + i * 8,
          45 + i * 5,
          29 + i * 8,
        );
      poly(black, 2, -6, 13, -7, 24, 8, 31, 9, 44, 30, 49, 62, 0, 64);
      poly(metal, 16, 3, 27, 11, 39, 28, 43, 61, 18, 62);
      poly("#766168", 22, 12, 28, 13, 39, 31, 34, 29);
      poly(dark, 26, 19, 41, 34, 45, 63, 34, 63);
      for (let i = 0; i < 4; i++) {
        rect(29 + i * 2, 27 + i * 6, 6, 3, black);
        rect(30 + i * 2, 27 + i * 6, 4, 1, hot);
      }
      poly(black, 0, -3, 12, -3, 22, 21, 31, 34, 32, 64, 0, 64);
      poly("#4a4957", 0, 1, 12, 0, 21, 21, 17, 34, 0, 36);
      poly("#292932", 0, 3, 9, 3, 16, 21, 11, 24, 0, 24);
      poly(edge, 11, 2, 13, 2, 20, 22, 17, 21);
      rect(10, -9, 4, 11, black);
      rect(11, -8, 2, 4, cyan);
      for (let i = 0; i < 5; i++) {
        rect(3, 4 + 3 * i, 6 + i, 2, black);
        rect(3, 4 + 3 * i, 5 + i, 1, "#8e7976");
      }
      poly("#746673", 0, 23, 18, 23, 29, 37, 28, 62, 0, 63);
      poly("#30323d", 0, 25, 16, 25, 26, 37, 25, 64, 0, 63);
      poly("#14151e", 10, 29, 19, 32, 23, 39, 20, 58, 9, 54);
      poly("#347680", 16, 33, 19, 34, 21, 38, 20, 50, 16, 48);
      rect(17, 36, 2, 9, cyan);
      glow(18, 41, 11, "#15dfed50");
      rect(0, 54, 27, 8, black);
    });
    rect(-2, -5, 4, 8, black);
    rect(-1, -4, 2, 4, hot);
    rect(-13, 28, 26, 21, black);
    rect(-11, 30, 22, 15, "#133743");
    rect(-8, 34, 16, 2, cyan);
    rect(-6, 38, 12, 2, cyan);
    rect(-4, 42, 8, 1, cyan);
    glow(0, 36, 14, "#15cfdf44");
  });
  function stamp(img, x, y, s) {
    c.drawImage(
      img,
      Math.round(x - 80 * s),
      Math.round(y - 64 * s),
      Math.round(160 * s),
      Math.round(128 * s),
    );
  }
  function enemy(x, y, s, t, hit) {
    let cy = y + Math.sin(t * 3 + x) * 2;
    for (let side of [-1, 1]) {
      const a = x + side * 24 * s,
        b = cy + 11 * s;
      glow(a, b, 19 * s, "#ff34177a");
      rect(a - s, b, 2 * s, (7 + Math.sin(t * 29) * 4) * s, gold);
    }
    stamp(drone, x, cy, s);
    if (hit > 0) glow(x, cy, 42 * s, "#fff6dd");
  }
  function ball(x, y, r, t, dx = 0, dy = -1) {
    c.save();
    c.translate(Math.round(x), Math.round(y));
    let phase = Math.floor(t * 20);
    seed = 98;
    glow(0, 0, r * 3.1, "#ff3006bd");
    for (let i = 0; i < 73; i++) {
      let a = rnd() * 6.28,
        k = (rnd() + phase * 0.034) % 1;
      let px = Math.cos(a) * r * k * 1.5 + dx * r * k * 1.65,
        py = Math.sin(a) * r * k * 1.5 + dy * r * k * 1.65;
      rect(
        px,
        py,
        Math.max(1, (1 - k) * r * 0.46),
        Math.max(1, (1 - k) * r * 0.3),
        [hot, gold, "#db2412", "#ffff96"][int(4)],
      );
    }
    disc(0, 0, r, "#fa2d0d");
    disc(0, 0, Math.round(r * 0.86), "#ff7412");
    disc(0, 0, Math.round(r * 0.7), "#ffdc21");
    disc(0, 0, Math.round(r * 0.51), "#ffffbe");
    glow(0, 0, r * 1.6, "#ffb9189f");
    c.restore();
  }
  const shade = c.createRadialGradient(256, 132, 95, 256, 130, 290);
  shade.addColorStop(0, "#04020c00");
  shade.addColorStop(1, "#03020aa0");
  function draw(t, view) {
    c.imageSmoothingEnabled = false;
    const cam = view.camera;
    const paint = (layer, depth) =>
      c.drawImage(layer, Math.round(-128 - cam * depth), 0);
    paint(sky, 0.07);
    paint(city, 0.32);
    paint(walls, 0.73);
    paint(floor, 1);
    seed = 301;
    for (let i = 0; i < 143; i++) {
      let z = rnd(),
        x = (rnd() * W + t * 8 * z) % W,
        y = H - ((rnd() * H + t * (5 + z * 24)) % H);
      if (y < 185)
        rect(x, y, 1, 1 + z, [hot, gold, "#ff4138", "#fe804a80"][int(4)]);
    }
    rect(0, 0, W, H, shade);
    view.enemies.forEach((e) => enemy(e.x, e.y, e.size, t, e.hit));
    view.balls.forEach((b) => ball(b.x, b.y, b.r, t, b.dx, b.dy));
    for (const p of view.sparks || [])
      rect(p.x, p.y, 2, p.life * 8, p.life > 0.15 ? gold : hot);
    let recoil = view.recoil || 0;
    let gunX = mid + (view.sway || 0),
      gunY = 201 + Math.sin(t * 2.5) * 1.5 + recoil * 9;
    if (recoil > 0.6) {
      glow(mid, 173, 59, "#ffa127bf");
      poly(
        "#fff7a5",
        mid,
        198,
        mid - 15,
        156,
        mid - 4,
        162,
        mid,
        139,
        mid + 5,
        167,
        mid + 14,
        159,
      );
    }
    stamp(gun, gunX, gunY, 1);
    if (view.flash) rect(0, 0, W, H, "rgba(255,43,9," + view.flash + ")");
  }
  return draw;
}

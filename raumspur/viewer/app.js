"use strict";
const by = (id) => document.getElementById(id);
const D = JSON.parse(by("payload").textContent),
  S = D.stats,
  many = !!D.xyz;
const fmt = (n, d = 0) =>
  n.toLocaleString("de-DE", {
    minimumFractionDigits: d,
    maximumFractionDigits: d,
  });
const bytes = (s) => Uint8Array.from(atob(s), (x) => x.charCodeAt(0));
const mask = bytes(D.mask),
  support = bytes(D.support),
  z = new Uint16Array(bytes(D.depth).buffer);
const points = many ? new Float32Array(bytes(D.xyz).buffer) : [],
  groups = many ? bytes(D.groups) : [],
  rgb = many ? bytes(D.rgb) : [];
const canvas = by("canvas"),
  ctx = canvas.getContext("2d", { alpha: false });
const colors = D.colors.map((v) => "rgb(" + v.join(",") + ")"),
  enabled = D.labels.map(() => true);
if (many) enabled[2] = false;
const press = (el, on) => el.setAttribute("aria-pressed", String(on));
let mode = many ? "scene" : "rgb",
  idx = Math.floor(S.views / 2),
  natural = false,
  cams = true,
  measure = false;
let yaw = -0.32,
  pitch = 0.47,
  zoom = 1,
  W = 0,
  H = 0,
  active = null,
  picks = [],
  targets = [],
  area = null;
const photos = D.photos.map((src) => {
  let im = new Image();
  im.onload = queue;
  im.src = src;
  return im;
});
const w = D.width,
  h = D.height,
  n = w * h;
const meters = Math.max(
  2,
  Math.ceil(
    Array.from(z).sort((a, b) => a - b)[Math.floor(0.992 * z.length)] / 1000,
  ),
);
by("high").textContent = meters + " m";
const palette = [
  [40, 19, 76],
  [57, 88, 152],
  [21, 155, 152],
  [169, 202, 92],
  [255, 219, 112],
];
function tint(v) {
  const u = Math.min(3.999, (v * 4) / meters),
    k = Math.floor(u);
  return palette[k].map((x, i) =>
    Math.round(x + (palette[k + 1][i] - x) * (u - k)),
  );
}
const layer = document.createElement("canvas");
layer.width = w;
layer.height = h;
const brush = layer.getContext("2d");
const viewName = {
  scene: "Raummodell",
  rgb: "Aufnahme",
  mask: "Segmentierung",
  depth: "Tiefenkarte",
};
function updateLayer() {
  const image = brush.createImageData(w, h);
  for (let i = 0; i < n; i++) {
    const j = i + n * idx,
      c = mask[j],
      color = mode === "depth" ? tint(z[j] / 1000) : D.colors[c];
    image.data.set(
      [...color, mode === "depth" ? 255 : enabled[c] ? 206 : 0],
      4 * i,
    );
  }
  brush.putImageData(image, 0, 0);
}
function ui() {
  by("series").textContent = many
    ? (S.synthetic
        ? "SYNTHETISCHER TESTRAUM  /  "
        : "MEHRBILDREKONSTRUKTION  /  ") +
      S.views +
      " ANSICHTEN"
    : "EINZELBILD  /  GESCHÄTZTE TIEFE";
  by("heading").textContent = viewName[mode];
  by("cap").textContent =
    mode === "scene"
      ? natural
        ? "RGB · Punktwolke"
        : "Semantische Punktwolke"
      : "Ansicht " + String(idx + 1).padStart(2, "0");
  by("actions").hidden = mode !== "scene";
  by("ply").hidden = !many;
  by("all").hidden = mode !== "scene" && mode !== "mask";
  by("scale").hidden = mode !== "depth";
  by("thumb").src = D.photos[idx];
  by("peek").textContent =
    mode === "rgb" ? "Klassen öffnen ↗" : "Foto öffnen ↗";
  document.querySelectorAll("[data-mode]").forEach((b) => {
    press(b, b.dataset.mode === mode);
    b.hidden = b.dataset.mode === "scene" && !many;
  });
  document
    .querySelectorAll("#strip button")
    .forEach((b, i) => press(b, idx === i));
  press(by("palette"), natural);
  press(by("cams"), cams);
  press(by("measure"), measure);
  by("measure").textContent = measure ? "Messung beenden" : "Abstand schätzen";
  canvas.classList.toggle("read", measure || mode !== "scene");
  by("hint").textContent = measure
    ? "Zwei Punkte wählen · Esc beendet die Messung"
    : mode === "scene"
      ? "Ziehen zum Drehen · Scrollen zum Zoomen"
      : "Punkt anklicken, um Klasse und Tiefe zu prüfen";
  const tally = D.labels.map(() => 0);
  (mode === "scene" ? groups : mask.subarray(idx * n, (idx + 1) * n)).forEach(
    (c) => tally[c]++,
  );
  document.querySelectorAll(".class").forEach((b, i) => {
    const interactive = mode === "scene" || mode === "mask";
    b.disabled = !interactive;
    press(b, !interactive || enabled[i]);
    b.lastElementChild.textContent =
      mode === "scene" ? fmt(tally[i]) : fmt((100 * tally[i]) / n, 1) + " %";
  });
  by("legend").textContent =
    mode === "scene"
      ? "Punkte der Vorschau je Klasse. Klassen anklicken, um sie ein- und auszublenden."
      : "Anteil der Bildfläche je Klasse. Die Farben zeigen die Modellvorhersage.";
  by("reading").textContent = measure
    ? "Ersten Punkt im Bild wählen."
    : many
      ? "Maßstab aus der Distanz zwischen erster und letzter Kamera."
      : "Ohne Referenzmaß. Die Tiefe beruht ausschließlich auf dem Training.";
  updateLayer();
  queue();
}
function select(m, i = idx) {
  mode = m;
  idx = i;
  picks = [];
  ui();
}
D.labels.forEach((name, i) => {
  const b = document.createElement("button");
  b.className = "class";
  b.innerHTML = '<span class="sw"></span><span></span><span></span>';
  b.firstChild.style.background = colors[i];
  b.children[1].textContent = name;
  b.onclick = () => {
    enabled[i] = !enabled[i];
    picks = [];
    ui();
  };
  by("classes").append(b);
});
photos.forEach((im, i) => {
  const b = document.createElement("button");
  b.title = "Aufnahme " + (i + 1);
  b.innerHTML =
    '<img alt=""><span>' + String(i + 1).padStart(2, "0") + "</span>";
  b.firstChild.src = im.src;
  b.onclick = () => select(mode === "scene" ? "rgb" : mode, i);
  by("strip").append(b);
});
document
  .querySelectorAll("[data-mode]")
  .forEach((b) => (b.onclick = () => select(b.dataset.mode)));
by("peek").onclick = () => select(mode === "rgb" ? "mask" : "rgb");
by("measure").onclick = () => {
  measure = !measure;
  picks = [];
  ui();
};
by("cams").onclick = () => {
  cams = !cams;
  ui();
};
by("palette").onclick = () => {
  natural = !natural;
  ui();
};
by("all").onclick = () => {
  enabled.fill(true);
  ui();
};
by("reset").onclick = () => {
  yaw = -0.32;
  pitch = 0.47;
  zoom = 1;
  enabled.fill(true);
  enabled[2] = false;
  natural = false;
  cams = true;
  picks = [];
  ui();
};
const facts = many
  ? [
      ["Modellpunkte", fmt(S.cloud.points)],
      ["Referenzabstand", fmt(S.geometry.baseline_m, 2) + " m"],
      ["3D-Merkmale", fmt(S.geometry.landmarks)],
      ["Reprojektionsfehler", fmt(S.geometry.rmse_px, 2) + " px"],
    ]
  : [
      ["Bildbreite", S.sfm_size[0] + " px"],
      ["Bildhöhe", S.sfm_size[1] + " px"],
      ["Raumklassen", "6"],
      ["Maßstab", "geschätzt"],
    ];
for (const [term, val] of facts) {
  const row = document.createElement("dl");
  row.innerHTML = "<dt></dt><dd></dd>";
  row.firstChild.textContent = term;
  row.lastChild.textContent = val;
  by("facts").append(row);
}
by("explain").textContent =
  (many
    ? "Der Reprojektionsfehler beschreibt, wie gut die berechneten Merkmale zu den Bildpunkten passen. Er sagt nichts über die absolute Genauigkeit in Metern. Die dichte Punktwolke kombiniert geschätzte Tiefen mit Bildvergleichen und prüft die Sichtbarkeit aus anderen Ansichten. Der PLY-Download enthält die sichtbare Auswahl der verkleinerten Vorschau. Die Ausgabe room.ply enthält die volle Auflösung. "
    : "Die Tiefenkarte ist eine Vorhersage aus einem einzelnen Bild. ") +
  "Das mitgelieferte U-Net wurde auf synthetischen Innenräumen trainiert. Reale Oberflächen, Spiegelungen und schwaches Licht können erhebliche Fehler auslösen. Keine Grundlage für ein verbindliches Aufmaß. Die Datei enthält die importierten Aufnahmen.";
let bound = [0, 0, 0],
  span = 1,
  floor = 0;
if (many) {
  const low = [],
    high = [];
  for (let k = 0; k < 3; k++) {
    const ax = [];
    for (let i = k; i < points.length; i += 3) ax.push(points[i]);
    ax.sort((a, b) => a - b);
    low[k] = ax[Math.floor(0.01 * ax.length)];
    high[k] = ax[Math.floor(0.99 * ax.length)];
    bound[k] = (low[k] + high[k]) / 2;
  }
  floor = high[1];
  span = Math.max(high[0] - low[0], high[2] - low[2], 0.1);
}
let scale = 1;
function project(p) {
  const x = p[0] - bound[0],
    y = p[1] - bound[1],
    zz = p[2] - bound[2];
  const a = Math.cos(yaw) * x + Math.sin(yaw) * zz,
    b = -Math.sin(yaw) * x + Math.cos(yaw) * zz;
  return [
    W / 2 + a * scale,
    H * 0.51 + (Math.cos(pitch) * y - Math.sin(pitch) * b) * scale,
    Math.sin(pitch) * y + Math.cos(pitch) * b,
  ];
}
function line(p, q, stroke, width = 1) {
  ctx.strokeStyle = stroke;
  ctx.lineWidth = width;
  ctx.beginPath();
  ctx.moveTo(p[0], p[1]);
  ctx.lineTo(q[0], q[1]);
  ctx.stroke();
}
function dot(p, r, color) {
  ctx.fillStyle = color;
  ctx.beginPath();
  ctx.arc(p[0], p[1], r, 0, 2 * Math.PI);
  ctx.fill();
}
function scene() {
  scale = Math.min((W * 0.71) / span, (H * 0.86) / span) * zoom;
  const step = Math.max(0.5, Math.round((span / 14) * 2) / 2);
  const corners = [-11 * step, 11 * step];
  for (let i = -11; i <= 11; i++) {
    const coords = corners.map((v) =>
      project([bound[0] + v, floor, bound[2] + step * i]),
    );
    line(...coords, "#304047");
    line(
      ...corners.map((v) =>
        project([bound[0] + step * i, floor, bound[2] + v]),
      ),
      "#304047",
    );
  }
  targets = [];
  const bins = Array.from({ length: 160 }, () => []);
  for (let i = 0; i < groups.length; i++) {
    if (!enabled[groups[i]]) continue;
    const pos = [points[3 * i], points[3 * i + 1], points[3 * i + 2]],
      q = project(pos);
    if (q[0] < 0 || q[0] > W || q[1] < 0 || q[1] > H) continue;
    const o = { pos, q, c: groups[i], i };
    bins[Math.min(159, Math.max(0, Math.floor(80 + (q[2] * 110) / span)))].push(
      o,
    );
    targets.push(o);
  }
  const r = Math.min(8, Math.max(1.7, scale * S.voxel_m * 1.16));
  for (let j = bins.length - 1; j >= 0; j--) {
    for (const o of bins[j]) {
      const { pos, q, c, i } = o;
      if (natural)
        ctx.fillStyle =
          "rgb(" +
          rgb[3 * i] +
          "," +
          rgb[3 * i + 1] +
          "," +
          rgb[3 * i + 2] +
          ")";
      else {
        const shade = Math.max(
          0.55,
          Math.min(
            1.08,
            1.02 -
              j * 0.00135 -
              (pos[1] - bound[1]) * 0.075 +
              ((i % 5) - 2) * 0.022,
          ),
        );
        ctx.fillStyle =
          "rgb(" +
          D.colors[c].map((k) => Math.round(k * shade)).join(",") +
          ")";
      }
      ctx.fillRect(q[0] - r / 2, q[1] - r / 2, r, r);
    }
  }
  if (cams) {
    let prev = null;
    S.cameras.forEach((cam, j) => {
      const p = project(cam.center),
        color = "#ffb568";
      if (prev) line(prev, p, "#d58d52", 1.8);
      const side = [-0.11, 0.11].map((v) =>
        project(
          cam.center.map(
            (x, k) => x + span * (cam.R[0][k] * v * 0.45 + cam.R[2][k] * 0.085),
          ),
        ),
      );
      for (const q of side) line(p, q, color, 1.3);
      line(...side, color, 1.3);
      dot(p, 3, color);
      prev = p;
      ctx.fillStyle = "#ffcb9c";
      ctx.font = "11px monospace";
      ctx.fillText(String(j + 1), p[0] - 3, p[1] + 16);
    });
  }
}
function picture() {
  const aspect = w / h,
    dw = Math.min(W, H * aspect),
    dh = dw / aspect;
  area = [(W - dw) / 2, (H - dh) / 2, dw, dh];
  if (photos[idx].naturalWidth) ctx.drawImage(photos[idx], ...area);
  if (mode !== "rgb") {
    ctx.imageSmoothingEnabled = mode !== "mask";
    ctx.drawImage(layer, ...area);
    ctx.imageSmoothingEnabled = true;
  }
}
function draw() {
  const factor = Math.min(2, window.devicePixelRatio || 1);
  W = canvas.clientWidth;
  H = canvas.clientHeight;
  if (!W || !H) return;
  canvas.width = W * factor;
  canvas.height = H * factor;
  ctx.scale(factor, factor);
  ctx.fillStyle = "#182228";
  ctx.fillRect(0, 0, W, H);
  if (mode === "scene") scene();
  else picture();
  const pp = picks.map((el) =>
    mode === "scene"
      ? project(el.pos)
      : [area[0] + el.x * area[2], area[1] + el.y * area[3]],
  );
  if (pp.length === 2) line(pp[0], pp[1], "white", 2.5);
  pp.forEach((p, i) => {
    dot(p, 7, "#192d37");
    dot(p, 4, "#ffb255");
    ctx.fillStyle = "#fff";
    ctx.font = "bold 14px sans-serif";
    ctx.fillText(i ? "B" : "A", p[0] + 9, p[1] - 8);
  });
}
let pending = false;
function queue() {
  if (pending) return;
  pending = true;
  requestAnimationFrame(() => {
    pending = false;
    draw();
  });
}
function pick(px, py) {
  let p;
  if (mode === "scene") {
    let best = 125;
    for (const v of targets) {
      const score = (v.q[0] - px) ** 2 + (v.q[1] - py) ** 2;
      if (score < best) {
        best = score;
        p = v;
      }
    }
    if (!p) {
      by("hint").textContent = "Kein sichtbarer Punkt an dieser Stelle";
      return;
    }
  } else {
    const x = (px - area[0]) / area[2],
      y = (py - area[1]) / area[3];
    if (x < 0 || y < 0 || x >= 1 || y >= 1) return;
    const ix = Math.floor(x * w),
      iy = Math.floor(y * h),
      i = idx * n + iy * w + ix,
      Z = z[i] / 1000,
      K = S.K_preview;
    p = {
      x,
      y,
      pos: [((ix - K[0][2]) * Z) / K[0][0], ((iy - K[1][2]) * Z) / K[1][1], Z],
      c: mask[i],
      i,
    };
  }
  if (!measure || picks.length === 2) picks = [];
  picks.push(p);
  let text =
    D.labels[p.c] +
    (mode === "scene" ? " · Z in Kamera 1 " : " · Tiefe ") +
    fmt(p.pos[2], 2) +
    " m";
  if (mode !== "scene" && many)
    text += " · " + support[p.i] + " weitere Ansichten";
  if (picks.length === 2) {
    const dist = Math.hypot(...picks[0].pos.map((v, k) => v - p.pos[k]));
    text =
      "Abstand A–B ≈ " +
      fmt(dist, 2) +
      " m · " +
      D.labels[picks[0].c] +
      " / " +
      D.labels[p.c];
  } else if (measure) text += " · Punkt B wählen";
  by("hint").textContent = text;
  by("reading").textContent = text;
  queue();
}
canvas.onpointerdown = (e) => {
  active = { x: e.clientX, y: e.clientY, a: yaw, b: pitch };
  canvas.setPointerCapture(e.pointerId);
};
canvas.onpointermove = (e) => {
  if (active && mode === "scene" && !measure) {
    yaw = active.a + (e.clientX - active.x) * 0.008;
    pitch = Math.max(
      -1.48,
      Math.min(1.48, active.b + (e.clientY - active.y) * 0.006),
    );
    queue();
  }
};
canvas.onpointerup = (e) => {
  if (
    active &&
    Math.hypot(active.x - e.clientX, active.y - e.clientY) < 5 &&
    (measure || mode !== "scene")
  )
    pick(e.offsetX, e.offsetY);
  active = null;
};
canvas.onpointercancel = () => {
  active = null;
};
function magnify(factor) {
  zoom = Math.min(4, Math.max(0.4, zoom * factor));
  queue();
}
canvas.onwheel = (e) => {
  if (mode === "scene") {
    e.preventDefault();
    magnify(Math.exp(-e.deltaY * 0.0011));
  }
};
canvas.onkeydown = (e) => {
  if (mode === "scene" && e.key.startsWith("Arrow")) {
    e.preventDefault();
    yaw += e.key === "ArrowRight" ? 0.09 : e.key === "ArrowLeft" ? -0.09 : 0;
    pitch += e.key === "ArrowUp" ? 0.07 : e.key === "ArrowDown" ? -0.07 : 0;
    queue();
  }
  if (e.key === "+" || e.key === "-") magnify(e.key === "+" ? 1.12 : 0.9);
};
window.onkeydown = (e) => {
  if (e.key === "Escape") {
    measure = false;
    picks = [];
    ui();
  }
};
function save(name, bytes, type) {
  const url = URL.createObjectURL(new Blob([bytes], { type })),
    a = document.createElement("a");
  a.href = url;
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 2000);
}
by("json").onclick = () =>
  save("raumspur.json", JSON.stringify(S, null, 2), "application/json");
by("ply").onclick = () => {
  const content = [];
  for (let i = 0; i < groups.length; i++) {
    const g = groups[i];
    if (!enabled[g]) continue;
    const col = natural
      ? Array.from(rgb.subarray(3 * i, 3 * i + 3))
      : D.colors[g];
    content.push([...points.subarray(3 * i, 3 * i + 3), ...col, g].join(" "));
  }
  const hdr = [
    "ply",
    "format ascii 1.0",
    "comment preview in metres",
    "element vertex " + content.length,
    "property float x",
    "property float y",
    "property float z",
    "property uchar red",
    "property uchar green",
    "property uchar blue",
    "property uchar class_id",
    "end_header",
  ];
  save(
    "vorschau.ply",
    hdr.concat(content).join("\n") + "\n",
    "application/octet-stream",
  );
};
new ResizeObserver(queue).observe(canvas);
ui();

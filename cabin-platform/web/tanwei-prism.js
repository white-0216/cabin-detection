/**
 * 探微 Tanwei v0.2.0 — 原生无依赖几何锚点与轻提示运行时（固定星夜深色主题）
 * 1:1 移植自 @tanwei/react Prism/meissnerCage.ts
 */
(() => {
  "use strict";

  const PI = Math.PI;
  const TAU = Math.PI * 2;
  const SVG_NS = "http://www.w3.org/2000/svg";

  function clamp(v, lo, hi) {
    return v < lo ? lo : v > hi ? hi : v;
  }

  function rot3(p, rx, ry) {
    const [x, y, z] = p;
    const cx = Math.cos(rx), sx = Math.sin(rx);
    const y1 = y * cx - z * sx;
    const z1 = y * sx + z * cx;
    const cy = Math.cos(ry), sy = Math.sin(ry);
    const x2 = x * cy + z1 * sy;
    const z2 = -x * sy + z1 * cy;
    const zClamp = clamp(z2 * 0.0042, -0.4, 0.4);
    const s = 1 / (1 - zClamp);
    return { x: x2, y: y1, z: z2, px: x2 * s, py: y1 * s, s };
  }

  function quadPath2D(pts) {
    const n = pts.length;
    if (n < 2) return "";
    let d = `M${pts[0].x.toFixed(2)} ${pts[0].y.toFixed(2)}`;
    if (n === 2) return `${d}L${pts[1].x.toFixed(2)} ${pts[1].y.toFixed(2)}`;
    for (let i = 1; i < n - 1; i++) {
      const cur = pts[i], nxt = pts[i + 1];
      const mx = (cur.x + nxt.x) * 0.5;
      const my = (cur.y + nxt.y) * 0.5;
      d += `Q${cur.x.toFixed(2)} ${cur.y.toFixed(2)} ${mx.toFixed(2)} ${my.toFixed(2)}`;
    }
    const last = pts[n - 1];
    return `${d}L${last.x.toFixed(2)} ${last.y.toFixed(2)}`;
  }

  function slerpArc3D(A, B, C, targetRadius, steps) {
    const uax = A[0] - C[0], uay = A[1] - C[1], uaz = A[2] - C[2];
    const ubx = B[0] - C[0], uby = B[1] - C[1], ubz = B[2] - C[2];
    const la = Math.hypot(uax, uay, uaz) || 1;
    const lb = Math.hypot(ubx, uby, ubz) || 1;
    const ax = uax / la, ay = uay / la, az = uaz / la;
    const bx = ubx / lb, by = uby / lb, bz = ubz / lb;
    const dot = clamp(ax * bx + ay * by + az * bz, -0.999999, 0.999999);
    const omega = Math.acos(dot);
    const sinOm = Math.sin(omega) || 1;
    const out = [];
    for (let i = 0; i <= steps; i++) {
      const s = i / steps;
      const w1 = omega < 1e-5 ? 1 - s : Math.sin((1 - s) * omega) / sinOm;
      const w2 = omega < 1e-5 ? s : Math.sin(s * omega) / sinOm;
      const r = typeof targetRadius === "function" ? targetRadius(s) : targetRadius;
      out.push([
        C[0] + (ax * w1 + bx * w2) * r,
        C[1] + (ay * w1 + by * w2) * r,
        C[2] + (az * w1 + bz * w2) * r,
      ]);
    }
    return out;
  }

  const CAGE_D = 67;
  const CAGE_RT = CAGE_D * Math.sqrt(3 / 8);
  const CAGE_RB = (CAGE_RT * 2 * Math.sqrt(2)) / 3;
  const CAGE_VERTS = [
    [0, 0, CAGE_RT],
    [CAGE_RB * Math.cos(-PI / 2), CAGE_RB * Math.sin(-PI / 2), -CAGE_RT / 3],
    [CAGE_RB * Math.cos(PI / 6), CAGE_RB * Math.sin(PI / 6), -CAGE_RT / 3],
    [CAGE_RB * Math.cos((5 * PI) / 6), CAGE_RB * Math.sin((5 * PI) / 6), -CAGE_RT / 3],
  ];

  const R_SHARP = Math.sqrt(3) * 0.5 * CAGE_D;
  const CAGE_RIBS = [];
  const SHARP_ANCHORS = [];
  const SPINDLE_ANCHORS = [];

  for (let k = 0; k < 3; k++) {
    const vIdx = k + 1;
    const aIdx = ((k + 1) % 3) + 1;
    const bIdx = ((k + 2) % 3) + 1;
    const V0 = CAGE_VERTS[0], Vk = CAGE_VERTS[vIdx], Va = CAGE_VERTS[aIdx], Vb = CAGE_VERTS[bIdx];
    const mBase = [(Va[0] + Vb[0]) * 0.5, (Va[1] + Vb[1]) * 0.5, (Va[2] + Vb[2]) * 0.5];
    const sharpPts = slerpArc3D(V0, Vk, mBase, R_SHARP, 28);
    CAGE_RIBS.push({ pts: sharpPts, width: 1.12 });
    SHARP_ANCHORS.push(sharpPts[16]);
  }

  for (let k = 0; k < 3; k++) {
    const aIdx = k + 1;
    const bIdx = ((k + 1) % 3) + 1;
    const oppK = (k + 2) % 3;
    const Va = CAGE_VERTS[aIdx], Vb = CAGE_VERTS[bIdx];
    const sharpMid = CAGE_RIBS[oppK].pts[14];
    const dEnd = Math.hypot(Va[0] - sharpMid[0], Va[1] - sharpMid[1], Va[2] - sharpMid[2]);
    const spindlePts = slerpArc3D(
      Va, Vb, sharpMid,
      (s) => {
        const w = Math.sin(PI * s);
        return dEnd + (CAGE_D - dEnd) * (w * w);
      },
      28
    );
    CAGE_RIBS.push({ pts: spindlePts, width: 0.94 });
    SPINDLE_ANCHORS.push(spindlePts[14]);
  }

  function buildHyperbolicBridge3D(P, Q, waist, steps = 28) {
    const w = Math.max(0.002, waist);
    const edgeOff = Math.sqrt(1 + w * w) - 1;
    const pts = [];
    for (let i = 0; i <= steps; i++) {
      const s = -1 + (2 * i) / steps;
      const hyp = Math.sqrt(s * s + w * w);
      const u = (hyp - s - edgeOff) * 0.5;
      const v = (hyp + s - edgeOff) * 0.5;
      pts.push([P[0] * u + Q[0] * v, P[1] * u + Q[1] * v, P[2] * u + Q[2] * v]);
    }
    return pts;
  }

  const LAYER_OPACITIES = [0.64, 0.74, 0.84, 0.93, 1.0];
  const LAYER_WIDTH_MULS = [0.78, 0.88, 1.0, 1.12, 1.24];

  function buildDepthLayeredRibs(ribs, rx, ry, baseWidth = 1.92) {
    const segs = [];
    let zMin = Infinity, zMax = -Infinity;
    for (let li = 0; li < ribs.length; li++) {
      const rawPts = ribs[li].pts;
      const pr = [];
      for (let i = 0; i < rawPts.length; i++) {
        const p = rot3(rawPts[i], rx, ry);
        if (p.z < zMin) zMin = p.z;
        if (p.z > zMax) zMax = p.z;
        pr.push(p);
      }
      for (let i = 0; i < pr.length - 1; i++) {
        const a = pr[i], b = pr[i + 1];
        segs.push({ ax: a.px, ay: a.py, bx: b.px, by: b.py, zm: (a.z + b.z) * 0.5 });
      }
    }
    if (!segs.length) return [];
    const zSpan = Math.max(8, zMax - zMin);
    const buckets = [[], [], [], [], []];
    for (let i = 0; i < segs.length; i++) {
      const s = segs[i];
      const tz = (s.zm - zMin) / zSpan;
      buckets[clamp(Math.floor(tz * 4.999), 0, 4)].push(s);
    }
    const layers = [];
    for (let l = 0; l < 5; l++) {
      const b = buckets[l];
      if (!b.length) continue;
      let d = "";
      let chain = [{ x: b[0].ax, y: b[0].ay }, { x: b[0].bx, y: b[0].by }];
      for (let i = 1; i < b.length; i++) {
        const s = b[i], last = chain[chain.length - 1];
        if (Math.abs(s.ax - last.x) < 1e-3 && Math.abs(s.ay - last.y) < 1e-3) {
          chain.push({ x: s.bx, y: s.by });
        } else {
          d += quadPath2D(chain);
          chain = [{ x: s.ax, y: s.ay }, { x: s.bx, y: s.by }];
        }
      }
      d += quadPath2D(chain);
      if (d) {
        layers.push({
          d,
          opacity: LAYER_OPACITIES[l].toFixed(2),
          width: (baseWidth * LAYER_WIDTH_MULS[l]).toFixed(2),
        });
      }
    }
    return layers;
  }

  function computeMeissnerCage3D(state = {}) {
    const phase = state.phase ?? 0;
    const mu = clamp(state.coupling ?? 0, -1, 1);
    const vRx = 0.36 + (state.rx ?? 0);
    const vRy = -0.42 + (state.ry ?? 0) + 0.36 * phase;

    let minPx = Infinity, maxPx = -Infinity, minPy = Infinity, maxPy = -Infinity;
    for (let r = 0; r < CAGE_RIBS.length; r++) {
      const pts = CAGE_RIBS[r].pts;
      for (let i = 0; i < pts.length; i += 2) {
        const pr = rot3(pts[i], vRx, vRy);
        if (pr.px < minPx) minPx = pr.px;
        if (pr.px > maxPx) maxPx = pr.px;
        if (pr.py < minPy) minPy = pr.py;
        if (pr.py > maxPy) maxPy = pr.py;
      }
    }
    const dx2D = -0.5 * (minPx + maxPx);
    const dy2D = -0.5 * (minPy + maxPy);
    const cxR = Math.cos(vRx), sxR = Math.sin(vRx);
    const cyR = Math.cos(vRy), syR = Math.sin(vRy);
    const shX = dx2D * cyR;
    const shY = dx2D * sxR * syR + dy2D * cxR;
    const shZ = dx2D * cxR * syR - dy2D * sxR;
    const shiftPt = (p) => [p[0] + shX, p[1] + shY, p[2] + shZ];

    const sigma = 0.24 + 0.92 * mu;
    const waist = clamp(Math.abs(sigma) * 1.15, 0.004, 0.68);
    const shiftedRibs = CAGE_RIBS.map((r) => ({ pts: r.pts.map(shiftPt), width: r.width }));
    const ribLayers = buildDepthLayeredRibs(shiftedRibs, vRx, vRy, 1.92);

    const rawBridges = [];
    for (let k = 0; k < 3; k++) {
      const P = SHARP_ANCHORS[k];
      const Q = sigma >= 0 ? SPINDLE_ANCHORS[k] : SPINDLE_ANCHORS[(k + 2) % 3];
      const pr = buildHyperbolicBridge3D(P, Q, waist, 28).map(shiftPt).map((p) => rot3(p, vRx, vRy));
      const zm = pr.reduce((acc, p) => acc + p.z, 0) / pr.length;
      const d = quadPath2D(pr.map((p) => ({ x: p.px, y: p.py })));
      const opacity = clamp(0.95 + zm * 0.003, 0.92, 1.0).toFixed(2);
      rawBridges.push({ d, opacity, zm });
    }
    rawBridges.sort((a, b) => a.zm - b.zm);
    return { ribLayers, bridges: rawBridges };
  }

  function computeMeissnerCage2D(state = {}) {
    const phase = state.phase ?? 0;
    const mu = clamp(state.coupling ?? 0, -1, 1);
    const rotCage = PI * 0.5 + 0.16 + 0.55 * phase + (state.ry ?? 0) * 0.45;
    const rotDeltoid = rotCage - PI;

    const R = 33.4;
    const rArc = R * Math.sqrt(3);
    const V = [0, 1, 2].map((k) => {
      const a = rotCage + (k * TAU) / 3;
      return { x: R * Math.cos(a), y: R * Math.sin(a) };
    });
    const cageD =
      `M${V[0].x.toFixed(1)} ${V[0].y.toFixed(1)}A${rArc.toFixed(1)} ${rArc.toFixed(1)} 0 0 1 ${V[1].x.toFixed(1)} ${V[1].y.toFixed(1)}` +
      `A${rArc.toFixed(1)} ${rArc.toFixed(1)} 0 0 1 ${V[2].x.toFixed(1)} ${V[2].y.toFixed(1)}` +
      `A${rArc.toFixed(1)} ${rArc.toFixed(1)} 0 0 1 ${V[0].x.toFixed(1)} ${V[0].y.toFixed(1)}Z`;

    const rm = 41.2;
    const M = [0, 1, 2].map((k) => {
      const a = rotDeltoid + (k * TAU) / 3;
      return { x: rm * Math.cos(a), y: rm * Math.sin(a) };
    });
    const cFactor = 0.14 + 0.09 * Math.tanh(1.6 * mu);
    let nodeD = `M${M[0].x.toFixed(1)} ${M[0].y.toFixed(1)}`;
    for (let k = 0; k < 3; k++) {
      const nxt = (k + 1) % 3;
      const cx = (M[k].x + M[nxt].x) * cFactor;
      const cy = (M[k].y + M[nxt].y) * cFactor;
      nodeD += `Q${cx.toFixed(1)} ${cy.toFixed(1)} ${M[nxt].x.toFixed(1)} ${M[nxt].y.toFixed(1)}`;
    }
    nodeD += "Z";
    return { cageD, nodeD };
  }

  function svgEl(tag, attrs) {
    const node = document.createElementNS(SVG_NS, tag);
    for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
    return node;
  }

  function mountPrism(el) {
    if (!el) return null;
    if (el.__twPrismMounted) return el.__twPrismMounted;
    const size = el.dataset.size || "sm";
    const isSmall = size === "xxs" || size === "xs" || size === "sm" || size === "md";
    const dim = el.dataset.dimension || (isSmall ? "2d" : "3d");
    el.dataset.dimension = dim;
    if (!el.dataset.sand) el.dataset.sand = "off";

    const svg = svgEl("svg", { viewBox: "-50 -50 100 100", focusable: "false" });
    el.replaceChildren(svg);

    const state = { rx: 0, ry: 0, mu: Number(el.dataset.coupling || 0) };

    function draw(animTime = 0) {
      const motion = el.dataset.motion || "still";
      const isPureRotate = motion === "rotate";
      const isKinetic = motion === "breathe" || isPureRotate;
      const phase = isKinetic ? animTime * 0.72 : 0;
      const coupling = clamp(
        state.mu + (isKinetic && !isPureRotate ? Math.sin(animTime * 1.15) * 0.44 : 0),
        -1, 1
      );

      if (dim === "2d") {
        const frame = computeMeissnerCage2D({ ry: state.ry, coupling, phase });
        if (svg.childNodes.length !== 3) {
          svg.replaceChildren(
            svgEl("path", { class: "tw-prism-2d-veil" }),
            svgEl("path", { class: "tw-prism-2d-cage" }),
            svgEl("path", { class: "tw-prism-2d-deltoid" })
          );
        }
        svg.childNodes[0].setAttribute("d", frame.cageD);
        svg.childNodes[1].setAttribute("d", frame.cageD);
        svg.childNodes[2].setAttribute("d", frame.nodeD);
      } else {
        const frame = computeMeissnerCage3D({ rx: state.rx, ry: state.ry, coupling, phase });
        const children = [];
        for (const layer of frame.ribLayers) {
          children.push(svgEl("path", {
            class: "tw-prism-cage",
            d: layer.d,
            "stroke-opacity": layer.opacity,
            "stroke-width": layer.width,
          }));
        }
        for (const b of frame.bridges) {
          children.push(svgEl("path", {
            class: "tw-prism-node",
            d: b.d,
            "stroke-opacity": b.opacity,
          }));
        }
        svg.replaceChildren(...children);
      }
    }

    draw(0);

    let drag = null;
    if (el.dataset.interactive === "true") {
      el.addEventListener("pointerdown", (e) => {
        el.setPointerCapture?.(e.pointerId);
        drag = { x: e.clientX, y: e.clientY, rx: state.rx, ry: state.ry, mu: state.mu, id: e.pointerId };
        el.dataset.dragging = "true";
      });
      el.addEventListener("pointermove", (e) => {
        if (!drag || drag.id !== e.pointerId) return;
        const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
        if (dim === "3d") {
          state.rx = drag.rx + dy * 0.013;
          state.ry = drag.ry + dx * 0.013;
        } else {
          state.ry = drag.ry + dy * 0.008;
          state.mu = clamp(drag.mu + dx * 0.009, -1, 1);
        }
        draw(tAcc);
      });
      const end = (e) => {
        if (!drag) return;
        el.releasePointerCapture?.(e.pointerId);
        drag = null;
        delete el.dataset.dragging;
      };
      el.addEventListener("pointerup", end);
      el.addEventListener("pointercancel", end);
      el.addEventListener("dblclick", () => {
        state.rx = 0; state.ry = 0; state.mu = Number(el.dataset.coupling || 0);
        draw(tAcc);
      });
    }

    let tAcc = 0;
    const motion = el.dataset.motion || "still";
    if ((motion === "breathe" || motion === "rotate") &&
        !window.matchMedia?.("(prefers-reduced-motion: reduce)").matches &&
        !el.closest('[data-perf="lite"]')) {
      let visible = true;
      if (typeof IntersectionObserver !== "undefined") {
        const io = new IntersectionObserver(([entry]) => { visible = Boolean(entry?.isIntersecting); });
        io.observe(el);
      }
      let last = performance.now(), accum = 0;
      const tick = (now) => {
        const dt = Math.min(0.05, (now - last) / 1000);
        last = now;
        if (visible && !drag) {
          tAcc += dt;
          accum += dt;
          if (accum >= 0.036) {
            accum = 0;
            draw(tAcc);
          }
        }
        requestAnimationFrame(tick);
      };
      requestAnimationFrame(tick);
    }

    const api = {
      setTone(tone) { el.dataset.tone = tone; },
      redraw() { draw(tAcc); },
    };
    el.__twPrismMounted = api;
    return api;
  }

  function mountAllPrisms(root = document) {
    root.querySelectorAll(".tw-prism").forEach(mountPrism);
  }

  function toast(title, desc = "", tone = "accent") {
    let region = document.querySelector(".tw-toast-region");
    if (!region) {
      region = document.createElement("div");
      region.className = "tw-toast-region";
      region.setAttribute("aria-live", "polite");
      document.body.appendChild(region);
    }
    const item = document.createElement("div");
    item.className = "tw-toast";
    item.dataset.tone = tone;
    const body = document.createElement("div");
    body.className = "tw-toast-body";
    const h = document.createElement("p");
    h.className = "tw-toast-title";
    h.textContent = title;
    body.appendChild(h);
    if (desc) {
      const p = document.createElement("p");
      p.className = "tw-toast-desc";
      p.textContent = desc;
      body.appendChild(p);
    }
    item.appendChild(body);
    region.appendChild(item);
    setTimeout(() => {
      item.style.opacity = "0";
      item.style.transition = "opacity 180ms ease";
      setTimeout(() => item.remove(), 200);
    }, 2800);
  }

  // 固定使用星夜深色主题，清理旧本地存储偏好
  document.documentElement.dataset.theme = "dark";
  try {
    localStorage.removeItem("tw-quota-theme");
    localStorage.removeItem("tw-quota-density");
  } catch {}

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", () => mountAllPrisms());
  } else {
    mountAllPrisms();
  }

  window.TanweiUI = { mountPrism, mountAllPrisms, toast };
})();

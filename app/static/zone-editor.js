"use strict";

/**
 * Zone overlay and editor.
 *
 * Draws the saved zone over the live feed and, in edit mode, lets the user
 * draw a rectangle (drag) or polygon (click points), adjust vertices, move
 * the whole shape, and save it with POST /zone. Points are stored normalized
 * (0-1) relative to the video frame, accounting for `object-fit: contain`
 * letterboxing of the <img>.
 *
 * Exposes `window.zoneEditor.setSaved(points)` so app.js can apply zone
 * updates broadcast over SSE.
 */
(() => {
  const VERTEX_HIT_PX = 10;
  const MIN_RECT_NORM = 0.01;
  const FALLBACK_W = 1280;
  const FALLBACK_H = 720;
  const COLOR_SAVED = "rgb(40, 160, 230)"; // matches the server-drawn zone colour
  const COLOR_DRAFT = "#4c8dff";
  const HINTS = {
    rect: "Drag to draw a rectangle · drag a corner to resize · drag inside to move",
    polyOpen: "Click to add points · Enter, double-click or click the first point to close · Backspace undoes",
    polyClosed: "Drag points to adjust · right-click a point to delete · drag inside to move · click outside to start over",
  };

  const $ = (id) => document.getElementById(id);
  const wrap = $("feed-wrap");
  const img = $("feed");
  const canvas = $("zone-canvas");
  const ctx = canvas.getContext("2d");
  const bar = $("editor-bar");
  const hintEl = $("editor-hint");
  const errorEl = $("editor-error");
  const editBtn = $("btn-edit-zone");
  const saveBtn = $("btn-zone-save");
  const toolBtns = [...bar.querySelectorAll("[data-tool]")];

  let saved = [];        // normalized points of the persisted zone
  let editing = false;
  let tool = "rect";
  let draft = null;      // normalized points being edited
  let closed = false;    // whether the draft polygon is closed
  let isRect = false;    // draft is an axis-aligned rectangle (keeps corners aligned)
  let drag = null;       // {type: "vertex"|"move"|"rect", ...}
  let cursor = null;     // last pointer position in canvas px, for the open-polygon preview

  // ------------------------------------------------------------ geometry

  /**
   * Compute where the video content sits inside the canvas (letterboxing).
   * @returns {{ox:number, oy:number, w:number, h:number}} Content rect in CSS px.
   */
  function contentRect() {
    const W = canvas.clientWidth;
    const H = canvas.clientHeight;
    const nw = img.naturalWidth || FALLBACK_W;
    const nh = img.naturalHeight || FALLBACK_H;
    const s = Math.min(W / nw, H / nh);
    const w = nw * s;
    const h = nh * s;
    return { ox: (W - w) / 2, oy: (H - h) / 2, w, h };
  }

  const clamp01 = (v) => Math.min(1, Math.max(0, v));

  /**
   * Convert a normalized point to canvas CSS px.
   * @param {number[]} p - [x, y] in 0-1.
   * @returns {number[]} [x, y] in px.
   */
  function toPx(p) {
    const r = contentRect();
    return [r.ox + p[0] * r.w, r.oy + p[1] * r.h];
  }

  /**
   * Convert canvas CSS px to a normalized point, clamped to the frame.
   * @param {number[]} px - [x, y] in px.
   * @returns {number[]} [x, y] in 0-1.
   */
  function toNorm(px) {
    const r = contentRect();
    return [clamp01((px[0] - r.ox) / r.w), clamp01((px[1] - r.oy) / r.h)];
  }

  /**
   * Pointer position relative to the canvas.
   * @param {MouseEvent} ev
   * @returns {number[]} [x, y] in CSS px.
   */
  function pointerPx(ev) {
    const b = canvas.getBoundingClientRect();
    return [ev.clientX - b.left, ev.clientY - b.top];
  }

  /**
   * Index of the draft vertex under a canvas position, or -1.
   * @param {number[]} px
   * @returns {number}
   */
  function hitVertex(px) {
    if (!draft) return -1;
    for (let i = draft.length - 1; i >= 0; i--) {
      const [x, y] = toPx(draft[i]);
      if (Math.hypot(x - px[0], y - px[1]) <= VERTEX_HIT_PX) return i;
    }
    return -1;
  }

  /**
   * Ray-casting point-in-polygon test.
   * @param {number[]} p - Normalized point.
   * @param {number[][]} poly - Normalized polygon.
   * @returns {boolean}
   */
  function inside(p, poly) {
    let hit = false;
    for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
      const [xi, yi] = poly[i];
      const [xj, yj] = poly[j];
      if ((yi > p[1]) !== (yj > p[1]) && p[0] < ((xj - xi) * (p[1] - yi)) / (yj - yi) + xi) hit = !hit;
    }
    return hit;
  }

  /**
   * Axis-aligned rectangle from two opposite corners, starting at corner `a`.
   * @param {number[]} a
   * @param {number[]} b
   * @returns {number[][]} Four corners; index 2 is `b`.
   */
  const rectFrom = (a, b) => [[a[0], a[1]], [b[0], a[1]], [b[0], b[1]], [a[0], b[1]]];

  /**
   * Whether four points form an axis-aligned rectangle in rectFrom order.
   * @param {number[][]} pts
   * @returns {boolean}
   */
  function looksLikeRect(pts) {
    if (pts.length !== 4) return false;
    const [a, b, c, d] = pts;
    return a[1] === b[1] && b[0] === c[0] && c[1] === d[1] && d[0] === a[0];
  }

  const copy = (pts) => pts.map((p) => [p[0], p[1]]);

  // ------------------------------------------------------------ drawing

  /** Resize the canvas backing store to its CSS size × devicePixelRatio. */
  function resize() {
    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.round(canvas.clientWidth * dpr);
    canvas.height = Math.round(canvas.clientHeight * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    draw();
  }

  /**
   * Trace a polygon path in px.
   * @param {number[][]} pts - Normalized points.
   * @param {boolean} close - Whether to close the path.
   */
  function tracePath(pts, close) {
    ctx.beginPath();
    pts.forEach((p, i) => {
      const [x, y] = toPx(p);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    if (close) ctx.closePath();
  }

  /** Redraw the overlay for the current state. */
  function draw() {
    ctx.clearRect(0, 0, canvas.clientWidth, canvas.clientHeight);

    if (!editing) {
      if (saved.length >= 3) {
        tracePath(saved, true);
        ctx.strokeStyle = COLOR_SAVED;
        ctx.lineWidth = 2;
        ctx.stroke();
      }
      return;
    }

    if (!draft || draft.length === 0) return;

    tracePath(draft, closed);
    if (closed) {
      ctx.fillStyle = "rgba(76, 141, 255, 0.22)";
      ctx.fill();
    }
    ctx.strokeStyle = COLOR_DRAFT;
    ctx.lineWidth = 2;
    ctx.setLineDash([]);
    ctx.stroke();

    if (!closed && cursor && !drag) {
      const [lx, ly] = toPx(draft[draft.length - 1]);
      ctx.beginPath();
      ctx.moveTo(lx, ly);
      ctx.lineTo(cursor[0], cursor[1]);
      ctx.setLineDash([6, 6]);
      ctx.stroke();
      ctx.setLineDash([]);
    }

    draft.forEach((p, i) => {
      const [x, y] = toPx(p);
      const isCloseTarget = !closed && i === 0 && draft.length >= 3;
      ctx.beginPath();
      ctx.arc(x, y, isCloseTarget ? 8 : 6, 0, Math.PI * 2);
      ctx.fillStyle = isCloseTarget ? "#fff" : COLOR_DRAFT;
      ctx.fill();
      ctx.lineWidth = 2;
      ctx.strokeStyle = isCloseTarget ? COLOR_DRAFT : "#fff";
      ctx.stroke();
    });
  }

  // ------------------------------------------------------------ UI state

  /** Sync toolbar, hint and Save button with the current state. */
  function renderBar() {
    toolBtns.forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.tool === tool)));
    if (tool === "rect") hintEl.textContent = HINTS.rect;
    else hintEl.textContent = closed ? HINTS.polyClosed : HINTS.polyOpen;
    saveBtn.disabled = !(closed && draft && draft.length >= 3);
  }

  /**
   * Show an error message in the editor bar.
   * @param {string} msg - Empty string clears it.
   */
  const setError = (msg) => { errorEl.textContent = msg; };

  /** Enter edit mode, starting from the saved zone. */
  function startEditing() {
    editing = true;
    draft = saved.length >= 3 ? copy(saved) : null;
    closed = !!draft;
    isRect = !!draft && looksLikeRect(draft);
    tool = draft && !isRect ? "poly" : "rect";
    setError("");
    wrap.classList.add("editing");
    bar.hidden = false;
    editBtn.setAttribute("aria-pressed", "true");
    renderBar();
    draw();
  }

  /** Leave edit mode, discarding the draft. */
  function stopEditing() {
    editing = false;
    draft = null;
    drag = null;
    wrap.classList.remove("editing");
    bar.hidden = true;
    editBtn.setAttribute("aria-pressed", "false");
    canvas.style.cursor = "";
    draw();
  }

  /**
   * Persist a zone via POST /zone.
   * @param {number[][]} points - Normalized points; [] clears.
   * @returns {Promise<boolean>} Whether the save succeeded.
   */
  async function postZone(points) {
    setError("");
    try {
      const r = await fetch("/zone", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ points: points.map((p) => p.map((v) => Math.round(v * 1e4) / 1e4)) }),
      });
      const body = await r.json().catch(() => ({}));
      if (!r.ok) {
        const d = body.detail;
        setError(typeof d === "string" ? d : `Save failed (${r.status})`);
        return false;
      }
      saved = body.points;
      return true;
    } catch {
      setError("Server unreachable.");
      return false;
    }
  }

  // ------------------------------------------------------------ pointer input

  canvas.addEventListener("pointerdown", (ev) => {
    if (!editing || ev.button !== 0) return;
    const px = pointerPx(ev);
    const p = toNorm(px);
    try { canvas.setPointerCapture(ev.pointerId); } catch { /* inactive pointer id */ }
    setError("");

    const vi = hitVertex(px);
    if (vi >= 0) {
      if (tool === "poly" && !closed && vi === 0 && draft.length >= 3) {
        closed = true;
      } else {
        drag = { type: "vertex", i: vi };
      }
    } else if (closed && draft && inside(p, draft)) {
      drag = { type: "move", start: p, orig: copy(draft) };
    } else if (tool === "rect") {
      drag = { type: "rect", start: p, prev: draft && copy(draft), prevClosed: closed, prevRect: isRect };
      draft = rectFrom(p, p);
      closed = false;
      isRect = true;
    } else if (!draft || closed) {
      draft = [p];
      closed = false;
      isRect = false;
    } else {
      const [lx, ly] = toPx(draft[draft.length - 1]);
      if (Math.hypot(lx - px[0], ly - px[1]) > VERTEX_HIT_PX) draft.push(p);
    }
    renderBar();
    draw();
  });

  canvas.addEventListener("pointermove", (ev) => {
    if (!editing) return;
    const px = pointerPx(ev);
    const p = toNorm(px);
    cursor = px;

    if (!drag) {
      const overVertex = hitVertex(px) >= 0;
      const overShape = closed && draft && inside(p, draft);
      canvas.style.cursor = overVertex ? "grab" : overShape ? "move" : "crosshair";
      if (!closed) draw();
      return;
    }

    if (drag.type === "rect") {
      draft = rectFrom(drag.start, p);
    } else if (drag.type === "vertex") {
      canvas.style.cursor = "grabbing";
      if (tool === "rect" && isRect) {
        draft = rectFrom(draft[(drag.i + 2) % 4], p);
        drag.i = 2;
      } else {
        draft[drag.i] = p;
        isRect = false;
      }
    } else if (drag.type === "move") {
      const xs = drag.orig.map((q) => q[0]);
      const ys = drag.orig.map((q) => q[1]);
      const dx = Math.min(1 - Math.max(...xs), Math.max(-Math.min(...xs), p[0] - drag.start[0]));
      const dy = Math.min(1 - Math.max(...ys), Math.max(-Math.min(...ys), p[1] - drag.start[1]));
      draft = drag.orig.map((q) => [q[0] + dx, q[1] + dy]);
    }
    draw();
  });

  canvas.addEventListener("pointerup", () => {
    if (!drag) return;
    if (drag.type === "rect") {
      const [a, , c] = draft;
      if (Math.abs(c[0] - a[0]) < MIN_RECT_NORM || Math.abs(c[1] - a[1]) < MIN_RECT_NORM) {
        draft = drag.prev;
        closed = drag.prevClosed;
        isRect = drag.prevRect;
      } else {
        closed = true;
      }
    }
    drag = null;
    renderBar();
    draw();
  });

  canvas.addEventListener("dblclick", (ev) => {
    if (!editing || tool !== "poly" || closed || !draft) return;
    ev.preventDefault();
    if (draft.length >= 3) {
      closed = true;
      renderBar();
      draw();
    }
  });

  canvas.addEventListener("contextmenu", (ev) => {
    if (!editing) return;
    ev.preventDefault();
    const vi = hitVertex(pointerPx(ev));
    if (vi < 0) return;
    draft.splice(vi, 1);
    isRect = false;
    if (draft.length < 3) closed = false;
    if (draft.length === 0) draft = null;
    if (tool === "rect") tool = "poly";
    renderBar();
    draw();
  });

  window.addEventListener("keydown", (ev) => {
    if (!editing || ev.target.tagName === "BUTTON" || ev.target.tagName === "INPUT") return;
    if (ev.key === "Escape") {
      stopEditing();
    } else if (ev.key === "Enter" && draft && draft.length >= 3 && !closed) {
      closed = true;
    } else if ((ev.key === "Backspace" || ev.key === "Delete") && draft && !closed) {
      draft.pop();
      if (draft.length === 0) draft = null;
    } else {
      return;
    }
    ev.preventDefault();
    if (editing) { renderBar(); draw(); }
  });

  // ------------------------------------------------------------ buttons

  editBtn.addEventListener("click", () => (editing ? stopEditing() : startEditing()));

  toolBtns.forEach((b) =>
    b.addEventListener("click", () => {
      tool = b.dataset.tool;
      if (tool === "rect" && draft && !looksLikeRect(draft)) isRect = false;
      renderBar();
    })
  );

  saveBtn.addEventListener("click", async () => {
    if (!(closed && draft && draft.length >= 3)) return;
    if (await postZone(draft)) stopEditing();
  });

  $("btn-zone-cancel").addEventListener("click", stopEditing);

  $("btn-zone-clear").addEventListener("click", async () => {
    if (!confirm("Remove the zone? No events will fire until a new zone is saved.")) return;
    if (await postZone([])) stopEditing();
  });

  // ------------------------------------------------------------ lifecycle

  new ResizeObserver(resize).observe(wrap);

  // The MJPEG <img> doesn't reliably fire `load` per frame; redraw when its size becomes known or changes.
  let lastNatural = "";
  setInterval(() => {
    const key = `${img.naturalWidth}x${img.naturalHeight}`;
    if (key !== lastNatural) { lastNatural = key; draw(); }
  }, 500);

  fetch("/zone")
    .then((r) => (r.ok ? r.json() : { points: [] }))
    .then((z) => { if (!editing) { saved = z.points; draw(); } })
    .catch(() => {});

  window.zoneEditor = {
    /**
     * Apply a zone broadcast by the server (e.g. saved from another tab).
     * @param {number[][]} points - Normalized points.
     */
    setSaved(points) {
      saved = points;
      if (!editing) draw();
    },
  };
})();

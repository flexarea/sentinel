"use strict";

/**
 * Zone Watch monitor page: live feed, status bar, event log and alerts.
 */

const MAX_LOG_ITEMS = 200;
const STATUS_STALE_MS = 3000;
const FEED_RETRY_MS = 2000;
const KIND_LABEL = { zone_enter: "Enter", zone_exit: "Exit", dwell_exceeded: "Dwell" };

const $ = (id) => document.getElementById(id);
const el = {
  feedWrap: $("feed-wrap"),
  feed: $("feed"),
  feedOffline: $("feed-offline"),
  feedCounts: $("feed-counts"),
  server: $("st-server"),
  camera: $("st-camera"),
  fps: $("st-fps"),
  infer: $("st-infer"),
  cap: $("st-cap"),
  mute: $("btn-mute"),
  notify: $("btn-notify"),
  logList: $("log-list"),
  logEmpty: $("log-empty"),
  logCount: $("log-count"),
  lightbox: $("lightbox"),
  lightboxImg: $("lightbox-img"),
  lightboxCaption: $("lightbox-caption"),
};

const seenEvents = new Set();
let lastStatusAt = 0;

// ---------------------------------------------------------------- feed

/**
 * (Re)connect the MJPEG <img>. A cache-busting query forces a new request.
 */
function connectFeed() {
  el.feed.src = `/stream?t=${Date.now()}`;
}

el.feed.addEventListener("error", () => setTimeout(connectFeed, FEED_RETRY_MS));

// ---------------------------------------------------------------- status

/**
 * Set a status pill's state and label.
 * @param {HTMLElement} pill - The .pill element.
 * @param {"ok"|"bad"|null} state - Visual state.
 * @param {string} text - Label text.
 */
function setPill(pill, state, text) {
  pill.classList.toggle("ok", state === "ok");
  pill.classList.toggle("bad", state === "bad");
  pill.querySelector(".label").textContent = text;
}

/**
 * Apply an SSE `status` payload to the status bar.
 * @param {object} s - {cameraConnected, device, captureFps, processFps, inferMs, viewers}.
 */
function renderStatus(s) {
  lastStatusAt = Date.now();
  setPill(el.server, "ok", "Server");
  setPill(el.camera, s.cameraConnected ? "ok" : "bad", s.cameraConnected ? (s.device || "Camera") : "Camera disconnected");
  el.fps.textContent = s.processFps.toFixed(1);
  el.infer.textContent = Math.round(s.inferMs);
  el.cap.textContent = Math.round(s.captureFps);
  el.feedOffline.hidden = s.cameraConnected;
}

setInterval(() => {
  if (Date.now() - lastStatusAt > STATUS_STALE_MS) {
    setPill(el.server, "bad", "Server offline");
    setPill(el.camera, null, "Camera");
    el.fps.textContent = el.infer.textContent = el.cap.textContent = "–";
  }
}, 1000);

/**
 * Update the people / in-zone counter from an SSE `detections` payload.
 * @param {object} d - {ts, tracks:[{id, box, inZone, dwell}]}.
 */
function renderDetections(d) {
  const inZone = d.tracks.filter((t) => t.inZone).length;
  el.feedCounts.textContent = `People: ${d.tracks.length} · In zone: ${inZone}`;
}

// ---------------------------------------------------------------- event log

/**
 * Stable identity for an event, used to de-duplicate history vs. live.
 * @param {object} e - Event payload.
 * @returns {string}
 */
const eventKey = (e) => `${e.kind}|${e.trackId}|${e.ts}`;

/**
 * Format a unix timestamp (seconds) as local HH:MM:SS.
 * @param {number} ts
 * @returns {string}
 */
const fmtTime = (ts) =>
  new Date(ts * 1000).toLocaleTimeString([], { hour12: false });

/**
 * Format a dwell duration for display.
 * @param {number} s - Seconds.
 * @returns {string}
 */
function fmtDwell(s) {
  if (!s) return "";
  if (s < 60) return `${s.toFixed(1)}s`;
  const m = Math.floor(s / 60);
  return `${m}m ${Math.round(s - m * 60)}s`;
}

/**
 * Build the DOM node for one event.
 * @param {object} e - {kind, trackId, ts, dwell, snapshotUrl}.
 * @param {boolean} isNew - Whether to play the highlight animation.
 * @returns {HTMLLIElement}
 */
function eventNode(e, isNew) {
  const li = document.createElement("li");
  li.className = "event" + (isNew ? " new" : "");

  const thumb = document.createElement(e.snapshotUrl ? "img" : "div");
  thumb.className = "thumb";
  if (e.snapshotUrl) {
    thumb.src = e.snapshotUrl;
    thumb.alt = `Snapshot of track ${e.trackId}`;
    thumb.loading = "lazy";
    thumb.classList.add("clickable");
    thumb.addEventListener("click", () => openLightbox(e));
  }

  const meta = document.createElement("div");
  meta.className = "meta";
  const row = document.createElement("div");
  row.className = "row";
  const badge = document.createElement("span");
  badge.className = `badge ${e.kind}`;
  badge.textContent = KIND_LABEL[e.kind] || e.kind;
  const time = document.createElement("time");
  time.dateTime = new Date(e.ts * 1000).toISOString();
  time.textContent = fmtTime(e.ts);
  row.append(badge, time);

  const detail = document.createElement("div");
  detail.className = "detail";
  const dwell = fmtDwell(e.dwell);
  detail.textContent = `Track #${e.trackId}` + (dwell ? ` · dwell ${dwell}` : "");

  meta.append(row, detail);
  li.append(thumb, meta);
  return li;
}

/**
 * Add an event to the top of the log unless it was already shown.
 * @param {object} e - Event payload.
 * @param {boolean} isNew - True for live events (animates and may alert).
 * @returns {boolean} Whether the event was added.
 */
function addEvent(e, isNew) {
  const key = eventKey(e);
  if (seenEvents.has(key)) return false;
  seenEvents.add(key);
  el.logList.prepend(eventNode(e, isNew));
  while (el.logList.children.length > MAX_LOG_ITEMS) el.logList.lastElementChild.remove();
  el.logEmpty.hidden = true;
  el.logCount.textContent = String(el.logList.children.length);
  return true;
}

/**
 * Show a snapshot enlarged.
 * @param {object} e - Event with snapshotUrl.
 */
function openLightbox(e) {
  el.lightboxImg.src = e.snapshotUrl;
  el.lightboxCaption.textContent = `${KIND_LABEL[e.kind] || e.kind} · Track #${e.trackId} · ${fmtTime(e.ts)}`;
  el.lightbox.showModal();
}

el.lightbox.addEventListener("click", (ev) => {
  if (ev.target === el.lightbox) el.lightbox.close();
});

// ---------------------------------------------------------------- alerts

let muted = localStorage.getItem("zw-muted") === "1";
let audioCtx = null;

/** Render the mute button for the current state. */
function renderMute() {
  el.mute.textContent = muted ? "🔕 Muted" : "🔔 Sound on";
  el.mute.setAttribute("aria-pressed", String(muted));
}

el.mute.addEventListener("click", () => {
  muted = !muted;
  localStorage.setItem("zw-muted", muted ? "1" : "0");
  renderMute();
});

/**
 * Create or resume the AudioContext. Browsers only allow this after a user
 * gesture, so it is called from the first click/keypress on the page.
 */
function unlockAudio() {
  if (!audioCtx) audioCtx = new (window.AudioContext || window.webkitAudioContext)();
  if (audioCtx.state === "suspended") audioCtx.resume();
}
["pointerdown", "keydown"].forEach((t) => window.addEventListener(t, unlockAudio, { once: true }));

/** Play a short two-tone beep with Web Audio. */
function beep() {
  if (muted || !audioCtx || audioCtx.state !== "running") return;
  const t0 = audioCtx.currentTime;
  [880, 1175].forEach((freq, i) => {
    const osc = audioCtx.createOscillator();
    const gain = audioCtx.createGain();
    const start = t0 + i * 0.16;
    osc.type = "sine";
    osc.frequency.value = freq;
    gain.gain.setValueAtTime(0.0001, start);
    gain.gain.exponentialRampToValueAtTime(0.3, start + 0.01);
    gain.gain.exponentialRampToValueAtTime(0.0001, start + 0.14);
    osc.connect(gain).connect(audioCtx.destination);
    osc.start(start);
    osc.stop(start + 0.15);
  });
}

/** Restart the feed border flash animation. */
function flashFeed() {
  el.feedWrap.classList.remove("alert");
  void el.feedWrap.offsetWidth; // reflow so the animation restarts
  el.feedWrap.classList.add("alert");
}

/** Show or hide the notification button based on current permission. */
function renderNotifyButton() {
  el.notify.hidden = !("Notification" in window) || Notification.permission !== "default";
}

el.notify.addEventListener("click", async () => {
  await Notification.requestPermission();
  renderNotifyButton();
});

/**
 * Raise all alerts for a live zone_enter event.
 * @param {object} e - Event payload.
 */
function alertEnter(e) {
  flashFeed();
  beep();
  if ("Notification" in window && Notification.permission === "granted") {
    const n = new Notification("Zone Watch: person entered zone", {
      body: `Track #${e.trackId} at ${fmtTime(e.ts)}`,
      icon: e.snapshotUrl || undefined,
      tag: "zone-watch-enter",
      renotify: true,
    });
    n.onclick = () => { window.focus(); n.close(); };
  }
}

// ---------------------------------------------------------------- data

/**
 * Open the SSE stream. Live events received before history loads are
 * buffered, then merged so nothing is lost or duplicated.
 */
function connectEvents() {
  let historyLoaded = false;
  const pending = [];
  const source = new EventSource("/events/stream");

  source.addEventListener("status", (m) => renderStatus(JSON.parse(m.data)));
  source.addEventListener("detections", (m) => renderDetections(JSON.parse(m.data)));
  source.addEventListener("zone", (m) => window.zoneEditor?.setSaved(JSON.parse(m.data).points));
  source.addEventListener("event", (m) => {
    const e = JSON.parse(m.data);
    if (!historyLoaded) { pending.push(e); return; }
    if (addEvent(e, true) && e.kind === "zone_enter") alertEnter(e);
  });

  // After a server restart the MJPEG <img> may be stuck; reconnect it with the SSE stream.
  let wasDown = false;
  source.addEventListener("error", () => { wasDown = true; });
  source.addEventListener("open", () => {
    if (wasDown) { wasDown = false; connectFeed(); }
  });

  fetch("/events?limit=50")
    .then((r) => (r.ok ? r.json() : []))
    .catch(() => [])
    .then((history) => {
      history.forEach((e) => addEvent(e, false));
      historyLoaded = true;
      pending.forEach((e) => {
        if (addEvent(e, true) && e.kind === "zone_enter") alertEnter(e);
      });
    });
}

renderMute();
renderNotifyButton();
connectFeed();
connectEvents();

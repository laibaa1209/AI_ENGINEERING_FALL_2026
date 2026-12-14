import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

const COLOR = { U: 0xfafafa, D: 0xffd500, F: 0x009e60, B: 0x0051ba, R: 0xc41e3a, L: 0xff5800, x: 0x1c1d21 };
const PIXEL_RATIO = Math.min(window.devicePixelRatio || 1, 2); // sharp on HiDPI, capped for speed
// BoxGeometry material order: +x, -x, +y, -y, +z, -z
const NORMALS = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]];
const FACE_VEC = {
  U: new THREE.Vector3(0, 1, 0), R: new THREE.Vector3(1, 0, 0), F: new THREE.Vector3(0, 0, 1),
  D: new THREE.Vector3(0, -1, 0), L: new THREE.Vector3(-1, 0, 0), B: new THREE.Vector3(0, 0, -1),
};
const BASE_MS = 420;
const MEDALS = ['\u{1F947}', '\u{1F948}', '\u{1F949}'];
const $ = (s) => document.querySelector(s);
const keyOf = (pos, n) => `${pos.join(',')}|${n.join(',')}`;
const r3 = (v) => [Math.round(v.x), Math.round(v.y), Math.round(v.z)];

// Every sticker face shares one texture: a black frame around a white square. The material
// colour multiplies it, so the frame stays black and the square takes the sticker colour.
// That gives bold, uniform black lines at any angle, instead of thin gaps that alias.
function makeStickerTexture() {
  const size = 128, frame = 9;
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = size;
  const g = canvas.getContext('2d');
  g.fillStyle = '#000';
  g.fillRect(0, 0, size, size);
  g.fillStyle = '#fff';
  g.beginPath();
  g.roundRect(frame, frame, size - 2 * frame, size - 2 * frame, 14);
  g.fill();
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 4;
  return tex;
}
const STICKER_TEXTURE = makeStickerTexture();

let geometry = null; // { stickers, keyToIdx }
let config = null;
let racing = false;
const cards = new Map();

// Stickers already in their solved position (54 = solved). Same measure as the backend.
function stickerScore(state) {
  let n = 0;
  for (let i = 0; i < 54; i++) if (state[i] === geometry.solved[i]) n++;
  return n;
}

function setStatus(card, text, state) {
  card.statusEl.textContent = text;
  card.statusEl.dataset.state = state;
}

class CubeView {
  constructor(el, state) {
    this.el = el;
    this.disposed = false;
    this.chain = Promise.resolve();
    this.mismatches = 0;
    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(30, 1, 0.1, 100);
    this.camera.position.set(5.9, 4.4, 6.9); // slightly rotated isometric pose
    this.camera.lookAt(0, 0, 0);
    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    this.renderer.setPixelRatio(PIXEL_RATIO);
    el.appendChild(this.renderer.domElement);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.enablePan = false;
    this.scene.add(new THREE.AmbientLight(0xffffff, 1.5));
    const light = new THREE.DirectionalLight(0xffffff, 1.0);
    light.position.set(3, 5, 4);
    this.scene.add(light);
    this.root = new THREE.Group();
    this.scene.add(this.root);
    this.cubies = [];
    for (let x = -1; x <= 1; x++) for (let y = -1; y <= 1; y++) for (let z = -1; z <= 1; z++) {
      const mats = NORMALS.map(() => {
        const m = new THREE.MeshStandardMaterial({ color: COLOR.x, map: STICKER_TEXTURE, roughness: 0.55, metalness: 0 });
        m.userData.letter = 'x';
        return m;
      });
      const cubie = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1), mats);
      cubie.position.set(x, y, z);
      this.root.add(cubie);
      this.cubies.push(cubie);
    }
    this.paint(state);
    this.resize();
    this.ro = new ResizeObserver(() => this.resize());
    this.ro.observe(el);
    // Render only when something changed (orbit, animation, repaint, resize), not at 60 fps forever.
    this.dirty = true;
    const loop = () => {
      if (this.disposed) return;
      const orbiting = this.controls.update(); // true while the user drags or damping coasts
      if (orbiting || this.dirty) {
        this.renderer.render(this.scene, this.camera);
        this.dirty = false;
      }
      requestAnimationFrame(loop);
    };
    loop();
  }

  resize() {
    const w = this.el.clientWidth || 300, h = this.el.clientHeight || 300;
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.dirty = true;
  }

  // Render directly from a 54-facelet state. Cubies must be on the grid, unrotated.
  paint(state) {
    const byPos = new Map();
    for (const c of this.cubies) {
      byPos.set(r3(c.position).join(','), c);
      c.material.forEach((m) => { m.color.setHex(COLOR.x); m.userData.letter = 'x'; });
    }
    geometry.stickers.forEach((s, i) => {
      const cubie = byPos.get(s.pos.join(','));
      const mi = NORMALS.findIndex((n) => n[0] === s.normal[0] && n[1] === s.normal[1] && n[2] === s.normal[2]);
      cubie.material[mi].color.setHex(COLOR[state[i]]);
      cubie.material[mi].userData.letter = state[i];
    });
    this.dirty = true;
  }

  // Read the facelet string back from the cubies' current transforms.
  derive() {
    const out = new Array(54).fill('?');
    const n = new THREE.Vector3();
    for (const c of this.cubies) {
      const wp = r3(c.position);
      c.material.forEach((m, mi) => {
        n.set(...NORMALS[mi]).applyQuaternion(c.quaternion);
        const idx = geometry.keyToIdx.get(keyOf(wp, r3(n)));
        if (idx !== undefined) out[idx] = m.userData.letter;
      });
    }
    return out.join('');
  }

  // Moves are queued per cube so animations never overlap.
  enqueue(move, expected, durMs, onStart) {
    this.chain = this.chain
      .then(() => { if (onStart) onStart(); return this.animate(move, durMs); })
      .then(() => this.snap(expected));
  }

  animate(move, durMs) {
    if (this.disposed) return Promise.resolve();
    const normal = FACE_VEC[move[0]];
    const suffix = move.slice(1);
    // Clockwise seen from outside the face = -90 deg about its outward normal.
    const target = suffix === "'" ? Math.PI / 2 : suffix === '2' ? Math.PI : -Math.PI / 2;
    const layer = this.cubies.filter((c) => Math.round(c.position.dot(normal)) === 1);
    const pivot = new THREE.Group();
    this.root.add(pivot);
    layer.forEach((c) => pivot.attach(c));
    const t0 = performance.now();
    return new Promise((resolve) => {
      const step = (now) => {
        if (this.disposed) { resolve(); return; }
        const t = Math.min(1, (now - t0) / durMs);
        const e = t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
        pivot.quaternion.setFromAxisAngle(normal, target * e);
        this.dirty = true;
        if (t < 1) { requestAnimationFrame(step); return; }
        layer.forEach((c) => {
          this.root.attach(c);
          c.position.set(...r3(c.position));
        });
        this.root.remove(pivot);
        resolve();
      };
      requestAnimationFrame(step);
    });
  }

  // The engine is the source of truth: check the animation, then re-render from it.
  snap(expected) {
    if (this.disposed) return;
    const got = this.derive();
    if (got !== expected) {
      this.mismatches++;
      console.warn('render/engine mismatch, re-rendering from backend state', { got, expected });
    }
    this.cubies.forEach((c) => { c.position.set(...r3(c.position)); c.quaternion.identity(); });
    this.paint(expected);
  }

  flash(kind) {
    this.chain = this.chain.then(() => {
      this.el.classList.add(`flash-${kind}`);
      setTimeout(() => this.el.classList.remove(`flash-${kind}`), 1500);
    });
  }

  dispose() {
    this.disposed = true;
    this.ro.disconnect();
    this.controls.dispose();
    this.renderer.dispose();
    this.renderer.forceContextLoss(); // free the GPU context; browsers cap how many can be alive
    this.el.innerHTML = '';
  }
}

function buildCards(contestants, start) {
  const grid = $('#grid');
  cards.forEach((c) => { clearInterval(c.timer); c.view.dispose(); });
  cards.clear();
  grid.innerHTML = '';
  for (const c of contestants) {
    const el = document.createElement('section');
    el.className = 'card';
    el.innerHTML = `
      <header><h2></h2><span class="badge"></span><span class="medal"></span></header>
      <div class="cube-wrap"><div class="move-label">&mdash;</div><div class="cube"></div></div>
      <div class="stats">
        <span>Time <b class="timer">0.0 s</b></span>
        <span>Moves <b class="moves"></b></span>
        <span>Stickers <b class="score"></b></span>
        <span class="status" data-state="waiting">ready</span>
      </div>
      <div class="progress" title="Stickers in their solved position"><i></i></div>
      <ol class="history"></ol>`;
    el.querySelector('h2').textContent = c.model;
    const badge = el.querySelector('.badge');
    badge.textContent = c.kind;
    badge.dataset.kind = c.kind;
    grid.appendChild(el);
    const card = {
      el, limit: c.move_limit, moves: 0, done: false, startedAt: null,
      view: new CubeView(el.querySelector('.cube'), start),
      timerEl: el.querySelector('.timer'), movesEl: el.querySelector('.moves'),
      scoreEl: el.querySelector('.score'), barEl: el.querySelector('.progress > i'),
      statusEl: el.querySelector('.status'), labelEl: el.querySelector('.move-label'),
      historyEl: el.querySelector('.history'), medalEl: el.querySelector('.medal'),
    };
    card.movesEl.textContent = `0/${c.move_limit}`;
    setScore(card, start);
    card.timer = setInterval(() => {
      if (!card.done && card.startedAt) card.timerEl.textContent = `${((Date.now() - card.startedAt) / 1000).toFixed(1)} s`;
    }, 100);
    cards.set(c.model, card);
  }
}

function setScore(card, state) {
  const n = stickerScore(state);
  card.scoreEl.textContent = `${n}/54`;
  card.barEl.style.width = `${(n / 54) * 100}%`;
}

function addHistory(card, text, bad) {
  const li = document.createElement('li');
  li.textContent = text;
  if (bad) li.className = 'bad';
  card.historyEl.appendChild(li);
  card.historyEl.scrollTop = card.historyEl.scrollHeight;
}

function onEvent(ev) {
  const card = ev.model ? cards.get(ev.model) : null;
  switch (ev.type) {
    case 'warmup':
      ev.models.forEach((m) => { const c = cards.get(m); if (c) setStatus(c, 'warming up', 'thinking'); });
      break;
    case 'race_start':
      buildCards(ev.contestants, ev.start);
      cards.forEach((c) => { c.startedAt = Date.now(); });
      setPuzzleInfo(ev.scramble, ev.shortest_distance, ev.seed);
      break;
    case 'status':
      if (card && !card.done) setStatus(card, ev.status, ev.status);
      break;
    case 'move': {
      if (!card) break;
      card.moves++;
      card.movesEl.textContent = `${card.moves}/${card.limit}`;
      setScore(card, ev.state);
      addHistory(card, ev.move, false);
      const speed = Number($('#speed').value) || 1;
      card.view.enqueue(ev.move, ev.state, BASE_MS / speed, () => { card.labelEl.textContent = ev.move; });
      break;
    }
    case 'invalid':
      if (card) { addHistory(card, `invalid: ${ev.error}`, true); setStatus(card, 'invalid output', 'invalid'); }
      break;
    case 'trial_done': {
      if (!card) break;
      card.done = true;
      clearInterval(card.timer);
      card.timerEl.textContent = `${(ev.result.wall_time_ms / 1000).toFixed(1)} s`;
      setStatus(card, ev.result.status === 'RAN OUT OF MOVES' ? 'out of moves (unsolved)'
        : ev.result.status.toLowerCase(), ev.result.solved ? 'solved' : 'failed');
      card.view.flash(ev.result.solved ? 'green' : 'red');
      break;
    }
    case 'race_done':
      ev.ranking.slice(0, 3).forEach((m, i) => { const c = cards.get(m); if (c) c.medalEl.textContent = MEDALS[i]; });
      setBusy(false);
      loadConfig();
      break;
    case 'race_error':
      setBusy(false);
      alert(`Race failed: ${ev.error}`);
      break;
  }
}

// Which puzzle this is, kept out of the way: hover the page title to see it.
function setPuzzleInfo(scramble, shortest, seed) {
  $('h1').title = `Scramble: ${scramble.join(' ')} · shortest solution ${shortest} moves · seed ${seed}`;
}

function setBusy(busy) {
  racing = busy;
  $('#run').disabled = busy;
  $('#reset').disabled = busy;
  $('#run').textContent = busy ? 'Racing…' : 'Start race';
}

// 3-2-1-GO before the race, purely a UI flourish.
async function countdown() {
  const el = $('#countdown');
  for (const t of ['3', '2', '1', 'Go']) {
    el.textContent = t;
    el.hidden = false;
    el.classList.remove('pop');
    void el.offsetWidth; // restart the CSS animation
    await new Promise((r) => setTimeout(r, t === 'Go' ? 450 : 650));
  }
  el.hidden = true;
}

// Show the scrambled cubes for the chosen mode and seed before any race starts.
async function preview() {
  if (racing || !config) return;
  const mode = $('#mode').value;
  const seed = Number($('#seed').value) || 0;
  const s = await (await fetch(`/api/start?seed=${seed}`)).json();
  if (racing) return;
  buildCards(config.lineups[mode], s.start);
  setPuzzleInfo(s.scramble, s.shortest_distance, seed);
}

async function loadConfig() {
  const cfg = await (await fetch('/api/config')).json();
  config = cfg;
  $('#overlay').textContent = `${cfg.student.name} · Roll No. ${cfg.student.roll_no}`;
  return cfg;
}

async function runRace() {
  const mode = $('#mode').value;
  setBusy(true);
  await countdown();
  const res = await fetch('/api/race', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      mode, seed: Number($('#seed').value) || 0,
      concurrent: $('#concurrent').checked, confirm: mode === 'openrouter',
    }),
  });
  if (!res.ok) {
    setBusy(false);
    const body = await res.json().catch(() => ({}));
    alert(body.detail || `Request failed (${res.status})`);
  }
}

function connect() {
  const ws = new WebSocket(`${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/ws`);
  ws.onmessage = (e) => onEvent(JSON.parse(e.data));
  ws.onclose = () => setTimeout(connect, 1500);
}

async function init() {
  const data = await (await fetch('/api/geometry')).json();
  geometry = { stickers: data.stickers, keyToIdx: new Map(), solved: data.solved };
  data.stickers.forEach((s, i) => geometry.keyToIdx.set(keyOf(s.pos, s.normal), i));
  await loadConfig();
  $('#run').addEventListener('click', runRace);
  $('#reset').addEventListener('click', preview);
  $('#mode').addEventListener('change', () => {
    // Ollama Cloud's free plan runs one model at a time, and concurrent runs distort latency.
    $('#concurrent').checked = $('#mode').value !== 'ollama';
    preview();
  });
  $('#seed').addEventListener('change', preview);
  await preview();
  connect();
  if (new URLSearchParams(location.search).get('demo') === '1') {
    $('#mode').value = 'mock';
    setTimeout(runRace, 600); // rehearsal: MOCK mode, no API calls
  }
}

init();

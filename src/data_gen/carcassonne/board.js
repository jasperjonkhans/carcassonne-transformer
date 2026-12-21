'use strict';
const $ = id => document.getElementById(id);
const colors = ['#68caff', '#ff859a'];

let state, current, selected, running = false, busy = false, timer;
const edge = (tile, rotation, area) => state.types[tile].edges[(Math.floor(area / 3) + rotation) % 4];
function feature(rotation, area) {
  if (area === -1) return 'None';
  if (area === 12) return 'Monastery';
  if (area < 0 || area > 12) return 'Area';
  const type = edge(state.tile, rotation, area);
  if (type === 'C') return 'City';
  return type === 'R' && area % 3 === 1 ? 'Road' : 'Field';
}

function picture(tile, rotation, owner = -1, area = -1) {
  // Six columns in SGE ID order, already aligned to rotation zero.
  const col = tile % 6, row = Math.floor(tile / 6);
  let drawing = `<use href="#tiles" x="${-100 * col}" y="${-100 * row}"
    transform="rotate(${-90 * rotation} 50 50)"/>`;
  if (owner >= 0 && area >= 0 && area <= 12) {
    const slot = edge(tile, rotation, area) === 'R' ? area % 3 : 1;
    const [x, y] = area === 12 ? [50, 50] : [
      [[13, 69], [14, 50], [13, 31]], [[31, 13], [50, 14], [69, 13]],
      [[87, 31], [86, 50], [87, 69]], [[69, 87], [50, 86], [31, 87]],
    ][Math.floor(area / 3)][slot];
    drawing += `<g transform="translate(${x} ${y})" fill="#12171a">
      <circle r="12" stroke="#12171a" stroke-width="2.5" fill="${colors[owner]}"/>
      <text text-anchor="middle" y="6" font-family="sans-serif" font-size="17" font-weight="bold">${owner+1}</text></g>`;
  }
  return `<svg viewBox="0 0 100 100" aria-hidden="true">${drawing}</svg>`;
}

const coords = a => `(${a.x}, ${a.y})`;
const same = (a, b) => a.x === b.x && a.y === b.y;
const board = $('board'), map = $('map');
let zoom = 1, panX = 0, panY = 0, drag;
function layout() {
  if (!state) return;
  const tiles = state.pick === null && state.proposal ? [...state.board, state.proposal] : state.board;
  const xs = tiles.map(t => t.x), ys = tiles.map(t => t.y);
  const x = Math.min(...xs), y = Math.max(...ys);
  const w = Math.max(...xs) - x + 1, h = y - Math.min(...ys) + 1;
  const size = Math.max(4, Math.floor(zoom * Math.min(140, (board.clientWidth - 32)/(w+2), (board.clientHeight - 48)/(h+2))));
  const left = Math.round(board.clientWidth / 2 - (x + w/2)*size + panX);
  const top = Math.round(board.clientHeight / 2 + (y - h/2)*size + panY);
  board.style.setProperty('--unit', `${size}px`);
  board.style.backgroundPosition = `${left}px ${top}px`;
  map.style.left = `${left}px`;
  map.style.top = `${top}px`;
}
function fit() { zoom = 1; panX = panY = 0; layout(); }
$('fit').onclick = fit;
$('minus').onclick = () => { zoom = Math.max(.5, zoom/1.3); layout(); };
$('plus').onclick = () => { zoom = Math.min(6, zoom*1.3); layout(); };
new ResizeObserver(layout).observe(board);
board.onpointerdown = e => {
  if (e.button !== 0 || e.target.closest('button')) return;
  board.setPointerCapture(e.pointerId);
  drag = {x: e.clientX, y: e.clientY, panX, panY};
};
board.onpointermove = e => {
  if (!drag) return;
  const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
  if (!drag.moved && Math.hypot(dx, dy) < 4) return;
  drag.moved = true;
  panX = drag.panX + dx;
  panY = drag.panY + dy;
  layout();
};
board.onpointerup = e => {
  if (!drag || drag.moved || !current) return;
  const rect = map.getBoundingClientRect();
  choose(Math.floor((e.clientX - rect.left) / rect.width), -Math.floor((e.clientY - rect.top) / rect.height), current.rotation);
};
board.onlostpointercapture = () => { drag = null; };

function drawBoard() {
  const style = t => `left:${t.x*100}%;top:${-t.y*100}%`;
  map.innerHTML = state.board.map(t => `<div class="square" style="${style(t)}"
    title="${coords(t)} · Tile ${t.tile} · ${90*t.rotation}°${t.owner < 0 ? '' : ` · P${t.owner+1}, area ${t.area}`}">
    ${picture(t.tile, t.rotation, t.owner, t.area)}</div>`).join('');
  const positions = new Map(state.actions.map(a => [coords(a), a]));
  $('legal').textContent = `${positions.size} ${positions.size === 1 ? 'position' : 'positions'}`;
  $('actions').textContent = `${state.actions.length} actions`;
  if (current) positions.set(coords(current), current);
  for (const a of positions.values()) {
    const button = document.createElement('button');
    button.className = 'square';
    button.style.cssText = style(a);
    if (a === current) {
      button.classList.add('preview');
      button.setAttribute('aria-invalid', selected < 0);
      button.title = `Rotate at ${coords(a)} (R)`;
      button.innerHTML = picture(state.tile, a.rotation, state.player, a.area);
      button.onclick = rotatePreview;
    } else {
      button.title = `Preview at ${coords(a)}`;
      button.onclick = () => choose(a.x, a.y, current.rotation);
    }
    button.setAttribute('aria-label', button.title);
    map.append(button);
  }
  layout();
}

function choose(x, y, rotation, area = -1) {
  if (busy) return;
  stop();
  preview({x, y, rotation, area});
}
function rotatePreview() { choose(current.x, current.y, (current.rotation + 1) % 4); }
$('rotation').onchange = e => choose(current.x, current.y, +e.target.value);
$('area').onchange = e => choose(current.x, current.y, current.rotation, +e.target.value);
$('suggestion').onclick = () => { stop(); preview(state.proposal); };

function preview(a) {
  current = a;
  selected = -1;
  $('selection').hidden = !a;
  $('suggestion').hidden = !state.proposal;
  if (a) {
    // SGE lists only distinct rotations. Symmetric tiles may still be turned four ways.
    const edges = state.types[state.tile].edges;
    const period = (edges + edges).indexOf(edges, 1);
    const here = state.actions.filter(b => same(a, b));
    const choices = r => here.filter(b => b.rotation === r % period);
    const moves = a.rotation >= 0 && a.rotation < 4 ? choices(a.rotation) : [];
    const proposed = a === state.proposal;
    selected = proposed ? (state.pick ?? -1) : state.actions.indexOf(moves.find(b => b.area === a.area));
    $('tile').textContent = `Tile ${state.tile}`;
    $('draw').innerHTML = picture(state.tile, a.rotation);
    $('position').textContent = coords(a);
    const rotations = new Set([0, 1, 2, 3, a.rotation]);
    $('rotation').replaceChildren(...Array.from(rotations, r => {
      const option = new Option(`${r*90}°`, r);
      option.disabled = r < 0 || r > 3;
      option.classList.toggle('invalid', !choices(r).length);
      return option;
    }));
    $('rotation').value = a.rotation;
    const areas = new Set([-1, ...moves.map(b => b.area), a.area]);
    $('area').replaceChildren(...Array.from(areas, id =>
      new Option(id === -1 ? 'None' : `${feature(a.rotation, id)} · ${id}`, id)));
    $('area').value = a.area;
    $('area').disabled = areas.size === 1;
    $('position').classList.toggle('invalid', !here.length);
    $('rotation').classList.toggle('invalid', here.length > 0 && !moves.length);
    $('area').classList.toggle('invalid', moves.length > 0 && selected < 0);
    $('suggestion').disabled = proposed;
    const index = state.pick === null ? '' : ` #${state.pick}`;
    $('suggestion').textContent = (proposed ? 'Pick' : 'Restore') + index;
    $('suggestion').classList.toggle('invalid', state.pick === null);
  }
  $('step').disabled = selected < 0;
  $('run').disabled = selected < 0 || state.pick === null;
  if ($('run').disabled) stop();
  drawBoard();
}

function render() {
  const done = state.player === null, team = state.mode === 'collaborative';
  $('turn').textContent = done ? 'Game over' : `Turn ${state.board.length}`;
  $('deck').textContent = `Deck ${state.remaining}`;
  $('players').innerHTML = state.scores.map((score, i) => `<tr aria-current="${i === state.player}">
    <td style="--player:${colors[i]}">P${i+1}</td><td>${score}</td><td>${state.meeples[i]} / 7</td></tr>`).join('');
  $('total').hidden = !team || done;
  $('total').textContent = `Team score: ${state.utility[0]}`;
  $('result').hidden = !done;
  if (done) $('result').textContent = team ? `Final team score: ${state.utility[0]}` :
    state.winners.length > 1 ? 'Draw' : `Player ${state.winners[0] + 1} wins`;
  $('policy').textContent = state.policy;
  $('policy').title = state.policy;
  $('undo').disabled = state.board.length === 1;
  $('error').hidden = !state.error;
  $('error').textContent = state.error;
  preview(state.proposal ?? state.actions[0]);
}

function playback(on) {
  clearTimeout(timer);
  running = on;
  $('run').setAttribute('aria-pressed', on);
  $('run').querySelector('span').textContent = on ? 'Pause' : 'Run';
}
function stop() { playback(false); }
async function request(path, data) {
  if (busy) return;
  busy = true;
  try {
    const response = await fetch(path, data && { method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({...data, version: state.version}) });
    if (response.headers.get('Content-Type')?.split(';')[0] !== 'application/json') {
      throw Error(`${path}: HTTP ${response.status} ${response.statusText} — expected a JSON response`);
    }
    const next = await response.json();
    if (!response.ok) throw Error(next.error);
    state = next;
    if (path === '/reset' || path === '/state') {
      $('seed').value = state.seed;
      $('mode').value = state.mode;
      fit();
    }
    render();
    if (running) timer = setTimeout(() => request('/step', {index: state.pick}), 550);
  } catch (error) {
    stop();
    $('error').hidden = false;
    $('error').textContent = error.message;
  } finally { busy = false; }
}
$('settings').onsubmit = e => {
  e.preventDefault(); stop(); request('/reset', {seed: +$('seed').value, mode: $('mode').value});
};
$('undo').onclick = () => { stop(); request('/undo', {}); };
$('step').onclick = () => { stop(); request('/step', {index: selected}); };
$('run').onclick = () => {
  if (running) return stop();
  if (busy) return;
  playback(true);
  request('/step', {index: state.pick});
};
document.onkeydown = e => {
  if (!state || e.target.matches('input,select') || e.altKey || e.ctrlKey || e.metaKey) return;
  if (e.key === 'ArrowRight') $('step').click();
  if (e.key === 'ArrowLeft') $('undo').click();
  if (e.code === 'KeyR' && current) rotatePreview();
  if (e.code === 'Space' && !e.target.closest('button')) { e.preventDefault(); $('run').click(); }
};
request('/state');

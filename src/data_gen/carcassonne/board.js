'use strict';
const $ = id => document.getElementById(id);
const colors = ['#2058cc', '#c3442b'];
const svg = body => `<svg viewBox="0 0 100 100" aria-hidden="true">${body}</svg>`;
const rotate = (n, body) => `<g transform="rotate(${90 * n} 50 50)">${body}</g>`;
const meeple = p => `<path fill="${colors[p]}" stroke="white" stroke-width="6" stroke-linejoin="round"
  d="M37 33a16 16 0 1 1 26 0l24 8q12 7 0 17l-15-2 12 30q2 8-7 8H61L50 76 39 94H23q-9 0-7-8l12-30-15 2Q1 48 13 41Z"/>`;

// Draw the unrotated tile once. Each path starts from a north-facing feature.
function terrain(t) {
  const sides = type => [0, 1, 2, 3].filter(i => t.edges[(i + 1) % 4] === type);
  const roads = sides('R'), cities = sides('C');
  let art = `<rect width="100" height="100" fill="#bfda94"/>
    <path d="m14 24 3 4 2-6m56 55 3 4 2-6m-61-4 3 4 2-6m50-38 3 4 2-6" fill="none" stroke="#92b973" stroke-width="2"/>`;
  if (roads.length) {
    let road = roads.map(i => rotate(i, '<path d="M50 -2V50"/>')).join('');
    if (roads.length === 2 && roads[1] - roads[0] !== 2) {
      road = rotate(roads[1] - roads[0] === 3 ? 3 : roads[0], '<path d="M50 -2Q50 50 102 50"/>');
    }
    art += `<g fill="none"><g stroke="#8f805f" stroke-width="17">${road}</g><g stroke="#fff5d6" stroke-width="12">${road}</g></g>`;
    if (roads.length > 2) art += '<circle cx="50" cy="50" r="11" fill="#9c6652" stroke="#734d42" stroke-width="2"/>';
  }
  if (cities.length) {
    const wall = d => `<path d="${d}" fill="#dd9564" stroke="#774b3d" stroke-width="4" stroke-linejoin="round"/>
      <path d="${d}" fill="none" stroke="#ffdda0" stroke-width="2" stroke-dasharray="4 4"/>`;
    if (!t.connected_cities) {
      for (const i of cities) art += rotate(i, wall('M-3 -3 21 18 39 24H61L79 18 103 -3'));
    } else if (cities.length === 4) {
      art += '<rect width="100" height="100" fill="#dd9564"/>';
    } else if (cities.length === 3) {
      art += rotate(sides('F')[0] ?? roads[0], wall('M-3 -3 23 25 36 42H64L77 25 103 -3V104H-3Z'));
    } else if (cities[1] - cities[0] === 2) {
      art += rotate(cities[0], wall('M-3 -3 20 24V76L-3 103H103L80 76V24L103 -3Z'));
    } else {
      art += rotate(cities[1] - cities[0] === 3 ? 3 : cities[0], wall('M-3 -3 26 36 64 74 103 103V-3Z'));
    }
    for (const i of cities) art += rotate(i, '<path d="M30 7h8v6h-8zm26-2h10v7H56z" fill="#b36b4d"/>');
    if (t.shield) {
      const shift = cities.length === 2 && cities[1] - cities[0] !== 2 ? '-16 -12' : '0 -6';
      art += `<g transform="translate(${shift})"><path d="M38 31H62V44Q62 54 50 60 38 54 38 44Z" fill="#426893" stroke="#fff3c7" stroke-width="3"/><path d="M50 32V57M39 42H61" stroke="#fff3c7" stroke-width="3"/></g>`;
    }
  }
  if (t.monastery) art += `<g stroke="#694536" stroke-width="2.5" stroke-linejoin="round">
    <path d="M32 43H68V69H32Z" fill="#fff2bd"/><path d="M25 46 50 24 75 46Z" fill="#c25840"/>
    <path d="M50 25V12M44 17H56M44 69V59a6 6 0 0 1 12 0V69" fill="#694536"/></g>`;
  return art;
}

let state, art, selected, running = false, busy = false, timer;
const edge = (tile, rotation, area) => state.types[tile].edges[(Math.floor(area / 3) + rotation) % 4];
function feature(a) {
  if (a.area === -1) return 'None';
  if (a.area === 12) return 'Monastery';
  const type = edge(state.tile, a.rotation, a.area);
  if (type === 'C') return 'City';
  return type === 'R' && a.area % 3 === 1 ? 'Road' : 'Field';
}

function picture(tile, rotation, owner = -1, area = -1) {
  let drawing = rotate(-rotation, art[tile]);
  if (owner >= 0) {
    const slot = edge(tile, rotation, area) === 'R' ? area % 3 : 1;
    const [x, y] = area === 12 ? [50, 50] : [
      [[13, 69], [15, 50], [13, 31]], [[31, 13], [50, 15], [69, 13]],
      [[87, 31], [85, 50], [87, 69]], [[69, 87], [50, 85], [31, 87]],
    ][Math.floor(area / 3)][slot];
    drawing += `<g transform="translate(${x-14} ${y-14}) scale(.28)">${meeple(owner)}</g>`;
  }
  return svg(drawing);
}

const coords = a => `(${a.x}, ${a.y})`;
const same = (a, b) => a.x === b.x && a.y === b.y;
let zoom = 1, panX = 0, panY = 0, drag;
function layout() {
  if (!state) return;
  const board = $('board'), tiles = state.board;
  const xs = tiles.map(t => t.x), ys = tiles.map(t => t.y);
  const x = Math.min(...xs), y = Math.max(...ys);
  const w = Math.max(...xs) - x + 1, h = y - Math.min(...ys) + 1;
  const size = Math.max(4, Math.floor(zoom * Math.min(148, (board.clientWidth - 24)/(w+2), (board.clientHeight - 124)/(h+2))));
  const left = Math.round(board.clientWidth / 2 - (x + w/2)*size + panX);
  const top = Math.round(board.clientHeight / 2 + (y - h/2)*size + panY);
  board.style.setProperty('--unit', `${size}px`);
  board.style.backgroundPosition = `${left}px ${top}px`;
  $('map').style.left = `${left}px`;
  $('map').style.top = `${top}px`;
}
function fit() { zoom = 1; panX = panY = 0; layout(); }
$('fit').onclick = fit;
$('minus').onclick = () => { zoom = Math.max(.5, zoom/1.3); layout(); };
$('plus').onclick = () => { zoom = Math.min(6, zoom*1.3); layout(); };
new ResizeObserver(layout).observe($('board'));
$('board').onpointerdown = e => {
  if (e.target.closest('button')) return;
  $('board').setPointerCapture(e.pointerId);
  drag = [e.clientX - panX, e.clientY - panY];
};
$('board').onpointermove = e => {
  if (drag) { panX = e.clientX - drag[0]; panY = e.clientY - drag[1]; layout(); }
};
$('board').onlostpointercapture = () => { drag = null; };

function drawBoard() {
  const current = state.actions[selected];
  const style = t => `left:${t.x*100}%;top:${-t.y*100}%`;
  $('map').innerHTML = state.board.map(t => `<div class="square" style="${style(t)}"
    title="${coords(t)} · Tile ${t.tile} · ${90*t.rotation}°${t.owner < 0 ? '' : ` · P${t.owner+1}, area ${t.area}`}">
    ${picture(t.tile, t.rotation, t.owner, t.area)}</div>`).join('');
  const seen = new Set();
  for (const a of state.actions) {
    if (seen.has(coords(a))) continue;
    seen.add(coords(a));
    const button = document.createElement('button');
    button.className = 'square';
    button.style.cssText = style(a);
    button.title = `Place at ${coords(a)}`;
    button.setAttribute('aria-label', button.title);
    if (same(a, current)) {
      button.classList.add('preview');
      button.innerHTML = picture(state.tile, current.rotation, current.area < 0 ? -1 : state.player, current.area);
    } else {
      button.onclick = () => choose(a, current.rotation);
    }
    $('map').append(button);
  }
  $('legend').hidden = !current;
  $('legal').textContent = `${seen.size} ${seen.size === 1 ? 'position' : 'positions'}`;
  layout();
}

function choose(pos, rotation, area = -1) {
  if (busy) return;
  stop();
  const matches = state.actions.filter(a => same(a, pos) && a.rotation === rotation);
  const next = matches.find(a => a.area === area) ?? matches[0] ?? pos;
  selected = state.actions.indexOf(next);
  preview();
}
$('rotation').onchange = e => choose(state.actions[selected], +e.target.value);
$('area').onchange = e => {
  const a = state.actions[selected];
  choose(a, a.rotation, +e.target.value);
};
$('suggestion').onclick = () => { stop(); selected = state.pick; preview(); };
function preview() {
  drawBoard();
  const a = state.actions[selected], pick = state.actions[state.pick];
  $('selection').hidden = !a;
  $('suggestion').hidden = !pick;
  if (a) {
    $('tile').textContent = `#${state.tile}`;
    $('draw').innerHTML = picture(state.tile, a.rotation);
    $('position').textContent = coords(a);
    const here = state.actions.filter(b => same(a, b));
    const rotations = [...new Set(here.map(b => b.rotation))];
    $('rotation').replaceChildren(...rotations.map(r => new Option(`↺ ${r*90}°`, r)));
    $('rotation').value = a.rotation;
    $('rotation').disabled = rotations.length === 1;
    $('area').replaceChildren(...here.filter(b => b.rotation === a.rotation)
      .map(b => new Option(b.area === -1 ? 'None' : `${feature(b)} · ${b.area}`, b.area)));
    $('area').value = a.area;
    $('area').disabled = $('area').length === 1;
    if (pick) {
      const chosen = selected === state.pick;
      $('suggestion').disabled = chosen;
      $('suggestion').textContent = chosen ? `Pick #${selected} · ${state.actions.length} legal actions` : `Restore pick #${state.pick} · Preview #${selected}`;
    }
  }
}

function render() {
  selected = state.pick ?? 0;
  art ??= state.types.map(terrain);
  const done = state.player === null, team = state.mode === 'collaborative';
  $('turn').textContent = done ? 'Game over' : `Turn ${state.board.length}`;
  $('deck').textContent = `${state.remaining} in deck`;
  $('players').innerHTML = state.scores.map((score, i) => `<tr aria-current="${i === state.player}">
    <td style="color:${colors[i]}">${svg(meeple(i))}Player ${i+1}</td><td>${state.meeples[i]} / 7</td><td>${score}</td></tr>`).join('');
  $('total').hidden = !team;
  $('total').textContent = `Team score: ${state.utility[0]}`;
  $('result').hidden = !done;
  if (done) $('result').textContent = team ? `Final team score: ${state.utility[0]}` :
    state.winners.length > 1 ? 'Draw' : `Player ${state.winners[0] + 1} wins`;
  $('policy').textContent = state.policy;
  $('undo').disabled = state.board.length === 1;
  $('step').disabled = done;
  $('run').disabled = done || !!state.error;
  $('hint').hidden = done;
  $('error').hidden = !state.error;
  $('error').textContent = state.error;
  if (done || state.error) stop();
  preview();
}

function stop() { clearTimeout(timer); running = false; $('run').textContent = 'Run'; }
async function request(path, data) {
  if (busy) return;
  busy = true;
  try {
    const response = await fetch(path, data && { method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({...data, version: state.version}) });
    const next = await response.json();
    if (!response.ok) throw Error(next.error);
    state = next;
    $('seed').value = state.seed;
    $('mode').value = state.mode;
    if (path === '/reset') fit();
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
  running = true;
  $('run').textContent = 'Pause';
  request('/step', {index: state.pick});
};
document.onkeydown = e => {
  if (!state || e.target.matches('input,select') || e.altKey || e.ctrlKey || e.metaKey) return;
  if (e.key === 'ArrowRight') $('step').click();
  if (e.key === 'ArrowLeft') $('undo').click();
  if (e.code === 'Space' && !e.target.closest('button')) { e.preventDefault(); $('run').click(); }
};
request('/state');

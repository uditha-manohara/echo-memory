// Echo Memory Lab — browser demo.
// Imports the same engine that the Node experiments and tests use.

import {
  EchoMemory, DeltaMemory, mulberry32, randomUnit, oneHot, argmax, shuffled,
} from '/src/memory.js';

const FACTS = [
  { country: 'Sri Lanka', code: 'LKA', answer: 'Colombo' },
  { country: 'Japan', code: 'JPN', answer: 'Tokyo' },
  { country: 'France', code: 'FRA', answer: 'Paris' },
  { country: 'Australia', code: 'AUS', answer: 'Canberra' },
  { country: 'Nepal', code: 'NPL', answer: 'Kathmandu' },
  { country: 'Brazil', code: 'BRA', answer: 'Brasília' },
  { country: 'Kenya', code: 'KEN', answer: 'Nairobi' },
  { country: 'Canada', code: 'CAN', answer: 'Ottawa' },
  { country: 'India', code: 'IND', answer: 'New Delhi' },
  { country: 'Bhutan', code: 'BTN', answer: 'Thimphu' },
  { country: 'Egypt', code: 'EGY', answer: 'Cairo' },
  { country: 'Norway', code: 'NOR', answer: 'Oslo' },
];

const KEY_DIM = 48;
const VALUE_DIM = FACTS.length;
const K = 3;
const SERIES_ORDER = ['Echo', 'Delta', 'ModernHopfield', 'Hebbian', 'SurpriseDelta'];
const COLORS = {
  Echo: '#d94f2b',
  Delta: '#1f6f78',
  ModernHopfield: '#4c8438',
  Hebbian: '#9a8b74',
  SurpriseDelta: '#7757a3',
};
const SVG_NS = 'http://www.w3.org/2000/svg';

const keys = FACTS.map((_, index) => randomUnit(mulberry32(8100 + index * 17), KEY_DIM));
const values = FACTS.map((_, index) => oneHot(index, VALUE_DIM));

const byId = (id) => document.getElementById(id);

// ---------------------------------------------------------------------------
// Shared engine helpers
// ---------------------------------------------------------------------------

function makePair() {
  return {
    echo: new EchoMemory({ keyDim: KEY_DIM, valueDim: VALUE_DIM }),
    delta: new DeltaMemory({ keyDim: KEY_DIM, valueDim: VALUE_DIM }),
  };
}

function learnFacts(pair, passes, seed) {
  const rng = mulberry32(seed);
  for (let pass = 0; pass < passes; pass++) {
    for (const index of shuffled(VALUE_DIM, rng)) {
      pair.echo.observe(keys[index], values[index]);
      pair.delta.observe(keys[index], values[index]);
    }
  }
}

function accuracy(engine) {
  let hits = 0;
  for (let i = 0; i < VALUE_DIM; i++) {
    if (argmax(engine.retrieve(keys[i])) === i) hits++;
  }
  return hits;
}

function prediction(engine, factIndex) {
  return argmax(engine.retrieve(keys[factIndex]));
}

function renderLog(container, entries) {
  container.replaceChildren();
  for (const entry of entries) {
    const row = document.createElement('div');
    row.className = 'log-entry';

    const step = document.createElement('span');
    step.className = 'log-step';
    step.textContent = entry.step;

    const body = document.createElement('div');
    if (entry.text) {
      const text = document.createElement('p');
      text.className = 'log-text';
      text.textContent = entry.text;
      body.append(text);
    }
    if (entry.tags && entry.tags.length > 0) {
      const tags = document.createElement('div');
      tags.className = 'log-tags';
      for (const tag of entry.tags) {
        const chip = document.createElement('span');
        chip.className = `tag ${tag.kind || 'neutral'}`;
        chip.textContent = tag.text;
        tags.append(chip);
      }
      body.append(tags);
    }

    row.append(step, body);
    container.append(row);
  }
}

// ---------------------------------------------------------------------------
// Experiment A: noisy stream
// ---------------------------------------------------------------------------

const stream = { pair: null, round: 0, log: [] };

// A different wrong answer for each fact and round. Cycles through the 11 wrong
// answers so no wrong candidate can collect K votes across noise rounds.
function streamWrongAnswer(factIndex, round) {
  const offset = 1 + ((round - 1 + factIndex) % (VALUE_DIM - 1));
  return (factIndex + offset) % VALUE_DIM;
}

function resetStream() {
  stream.pair = makePair();
  learnFacts(stream.pair, 4, 73);
  stream.round = 0;
  stream.log = [{
    step: '00',
    text: 'Clean stream. Both memories learned 12 country→capital facts in 4 shuffled passes.',
    tags: [
      { kind: 'neutral', text: 'Echo · 12/12 correct' },
      { kind: 'neutral', text: 'Delta · 12/12 correct' },
    ],
  }];
  updateStreamUI();
  drawMatrices();
}

function injectStreamNoise() {
  if (!stream.pair) return;
  stream.round++;
  const round = stream.round;
  const order = shuffled(VALUE_DIM, mulberry32(5100 + round));
  let echoRejected = 0;
  let echoOverrides = 0;
  let deltaWrites = 0;

  for (const index of order) {
    const wrong = streamWrongAnswer(index, round);
    const echoResult = stream.pair.echo.observe(keys[index], values[wrong]);
    if (echoResult.action === 'reject') echoRejected++;
    if (echoResult.action === 'override') echoOverrides++;
    const deltaResult = stream.pair.delta.observe(keys[index], values[wrong]);
    if (deltaResult.action === 'write') deltaWrites++;
  }

  const echoAcc = accuracy(stream.pair.echo);
  const deltaAcc = accuracy(stream.pair.delta);
  const echoTag = echoOverrides > 0
    ? `Echo · ${echoRejected}/12 rejected · ${echoOverrides} overridden · ${echoAcc}/12 correct`
    : `Echo · ${echoRejected}/12 rejected · ${echoAcc}/12 correct`;
  stream.log.unshift({
    step: `R${round}`,
    text: `Transient noise round ${round}: every fact receives one fresh wrong answer, in the same order for both memories.`,
    tags: [
      { kind: echoAcc === VALUE_DIM ? 'good' : 'warn', text: echoTag },
      { kind: deltaAcc === VALUE_DIM ? 'good' : 'warn', text: `Delta · ${deltaWrites}/12 overwritten · ${deltaAcc}/12 left` },
    ],
  });
  updateStreamUI();
  drawMatrices();
}

function updateStreamUI() {
  if (!stream.pair) return;
  const echoAcc = accuracy(stream.pair.echo);
  const deltaAcc = accuracy(stream.pair.delta);
  byId('stream-echo-acc').textContent = `${echoAcc}/${VALUE_DIM}`;
  byId('stream-delta-acc').textContent = `${deltaAcc}/${VALUE_DIM}`;
  byId('stream-echo-bar').style.width = `${(echoAcc / VALUE_DIM) * 100}%`;
  byId('stream-delta-bar').style.width = `${(deltaAcc / VALUE_DIM) * 100}%`;
  byId('stream-echo-state').textContent = echoAcc === VALUE_DIM ? 'intact' : 'changed';
  byId('stream-delta-state').textContent = deltaAcc === VALUE_DIM ? 'intact' : 'overwritten';
  renderLog(byId('stream-log'), stream.log.slice(0, 8));
}

// Diverging colour map: teal for negative weights, warm paper for zero, vermilion for positive.
const NEG = [37, 105, 121];
const MID = [246, 240, 229];
const POS = [217, 79, 43];

function weightColor(normalized) {
  const clamped = Math.max(-1, Math.min(1, normalized));
  const strength = Math.pow(Math.abs(clamped), 0.72);
  const from = clamped >= 0 ? MID : NEG;
  const to = clamped >= 0 ? POS : MID;
  const rgb = from.map((channel, index) => Math.round(channel + (to[index] - channel) * strength));
  return `rgb(${rgb[0]},${rgb[1]},${rgb[2]})`;
}

function drawMatrix(canvas, matrix, rows, cols, maxAbs, labels) {
  const rect = canvas.getBoundingClientRect();
  const cssWidth = Math.max(220, Math.round(rect.width || 300));
  const padLeft = 31;
  const padTop = 5;
  const padRight = 4;
  const padBottom = 4;
  const gridWidth = cssWidth - padLeft - padRight;
  const cellWidth = gridWidth / cols;
  const cellHeight = Math.max(8, Math.min(16, Math.round(cellWidth * 1.75)));
  const cssHeight = padTop + rows * cellHeight + padBottom;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);

  canvas.width = Math.round(cssWidth * dpr);
  canvas.height = Math.round(cssHeight * dpr);
  canvas.style.height = `${cssHeight}px`;

  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, cssWidth, cssHeight);

  ctx.font = '600 9px ui-monospace, Menlo, Consolas, monospace';
  ctx.fillStyle = '#766c5c';
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';
  for (let row = 0; row < rows; row++) {
    ctx.fillText(labels[row] || String(row), padLeft - 5, padTop + row * cellHeight + cellHeight / 2);
  }

  for (let row = 0; row < rows; row++) {
    for (let col = 0; col < cols; col++) {
      const weight = matrix[row * cols + col];
      const x = padLeft + col * cellWidth;
      const y = padTop + row * cellHeight;
      ctx.fillStyle = weightColor(maxAbs === 0 ? 0 : weight / maxAbs);
      ctx.fillRect(x, y, Math.ceil(cellWidth) + 0.5, cellHeight + 0.5);
    }
  }

  ctx.strokeStyle = 'rgba(24,21,16,0.22)';
  ctx.lineWidth = 1;
  ctx.strokeRect(padLeft + 0.5, padTop + 0.5, gridWidth - 1, rows * cellHeight - 1);
}

function drawMatrices() {
  if (!stream.pair) return;
  const { echo, delta } = stream.pair;
  const rows = VALUE_DIM;
  const cols = KEY_DIM;
  let maxAbs = 0;
  for (let i = 0; i < echo.M.length; i++) {
    const a = Math.abs(echo.M[i]);
    const b = Math.abs(delta.M[i]);
    if (a > maxAbs) maxAbs = a;
    if (b > maxAbs) maxAbs = b;
  }
  const labels = FACTS.map((fact) => fact.code);
  const echoCanvas = byId('stream-echo-canvas');
  const deltaCanvas = byId('stream-delta-canvas');
  drawMatrix(echoCanvas, echo.M, rows, cols, maxAbs, labels);
  drawMatrix(deltaCanvas, delta.M, rows, cols, maxAbs, labels);
  echoCanvas.setAttribute('aria-label', `Echo memory matrix heatmap with ${rows} answer rows and ${cols} key columns`);
  deltaCanvas.setAttribute('aria-label', `Delta memory matrix heatmap with ${rows} answer rows and ${cols} key columns`);
}

// ---------------------------------------------------------------------------
// Experiment B: change a belief
// ---------------------------------------------------------------------------

const drill = { pair: null, fact: 0, newAnswer: 0, count: 0, accepted: false, log: [] };

function populateDrillFacts() {
  const select = byId('drill-fact');
  select.replaceChildren();
  FACTS.forEach((fact, index) => {
    const option = document.createElement('option');
    option.value = String(index);
    option.textContent = `${fact.country} → ${fact.answer}`;
    select.append(option);
  });
}

function populateDrillAnswers() {
  const select = byId('drill-answer');
  const previous = Number(select.value);
  select.replaceChildren();
  const choices = [];
  for (let i = 0; i < VALUE_DIM; i++) {
    if (i !== drill.fact) choices.push(i);
  }
  for (const index of choices) {
    const option = document.createElement('option');
    option.value = String(index);
    option.textContent = FACTS[index].answer;
    select.append(option);
  }
  select.value = String(choices.includes(previous) ? previous : choices[0]);
  drill.newAnswer = Number(select.value);
}

function resetDrill() {
  const factSelect = byId('drill-fact');
  drill.fact = Number.isInteger(Number(factSelect.value)) ? Number(factSelect.value) : 0;
  drill.pair = makePair();
  learnFacts(drill.pair, 4, 91);
  drill.count = 0;
  drill.accepted = false;
  populateDrillAnswers();
  drill.log = [{
    step: '00',
    text: `Both memories learned 12 facts. Echo holds conflicting updates until ${K} consistent votes. Delta overwrites on the first.`,
    tags: [
      { kind: 'neutral', text: `Echo K = ${K}` },
      { kind: 'neutral', text: 'Delta K = 1' },
    ],
  }];
  updateDrillUI();
}

function sendDrillUpdate() {
  if (!drill.pair) return;
  const newIndex = Number(byId('drill-answer').value);
  if (!Number.isInteger(newIndex) || newIndex === drill.fact) return;

  drill.newAnswer = newIndex;
  const echoResult = drill.pair.echo.observe(keys[drill.fact], values[newIndex]);
  const deltaResult = drill.pair.delta.observe(keys[drill.fact], values[newIndex]);
  drill.count++;
  if (echoResult.action === 'override') drill.accepted = true;

  let echoTag;
  if (echoResult.action === 'reject') {
    echoTag = { kind: 'good', text: `Echo · held · vote ${echoResult.votes}/${K}` };
  } else if (echoResult.action === 'override') {
    echoTag = { kind: 'ink', text: `Echo · accepted after ${K} consistent votes` };
  } else if (echoResult.action === 'write') {
    echoTag = { kind: 'ink', text: 'Echo · first write' };
  } else {
    echoTag = { kind: 'good', text: 'Echo · consistent refinement' };
  }

  let deltaTag;
  if (deltaResult.action === 'write') {
    deltaTag = { kind: 'warn', text: drill.count === 1 ? 'Delta · overwrote on the first update' : 'Delta · wrote again' };
  } else {
    deltaTag = { kind: 'neutral', text: 'Delta · wrote' };
  }

  drill.log.unshift({
    step: String(drill.count).padStart(2, '0'),
    text: `Conflicting update ${drill.count} for ${FACTS[drill.fact].country}: “${FACTS[newIndex].answer}” (truth was “${FACTS[drill.fact].answer}”).`,
    tags: [echoTag, deltaTag],
  });
  updateDrillUI(echoResult);
}

function updateDrillUI(lastResult = null) {
  if (!drill.pair) return;
  const echoPred = prediction(drill.pair.echo, drill.fact);
  const deltaPred = prediction(drill.pair.delta, drill.fact);
  const echoAnswer = FACTS[echoPred].answer;
  const deltaAnswer = FACTS[deltaPred].answer;

  byId('drill-echo-answer').textContent = echoAnswer;
  byId('drill-delta-answer').textContent = deltaAnswer;

  const echoNote = byId('drill-echo-note');
  if (!lastResult) {
    echoNote.textContent = 'Clean memory · matches the original fact';
  } else if (lastResult.action === 'reject') {
    echoNote.textContent = `Held. Conflicting candidate has ${lastResult.votes} of ${K} votes. Memory still says ${echoAnswer}.`;
  } else if (lastResult.action === 'override') {
    echoNote.textContent = `Accepted after ${K} consistent votes. Memory now says ${echoAnswer}.`;
  } else {
    echoNote.textContent = `Consistent update; no conflict. Memory says ${echoAnswer}.`;
  }

  const deltaNote = byId('drill-delta-note');
  if (drill.count === 0) {
    deltaNote.textContent = 'Clean memory · matches the original fact';
  } else {
    deltaNote.textContent = `Rewritten by conflicting updates. Memory says ${deltaAnswer}.`;
  }

  const dots = byId('drill-votes');
  dots.classList.toggle('accepted', drill.accepted);
  const cells = Array.from(dots.children);
  cells.forEach((cell, index) => {
    const on = drill.accepted || (lastResult && lastResult.action === 'reject' && index < lastResult.votes);
    cell.classList.toggle('on', Boolean(on) && !drill.accepted);
  });

  byId('drill-count').textContent = `${drill.count} update${drill.count === 1 ? '' : 's'} sent`;
  renderLog(byId('drill-log'), drill.log.slice(0, 8));
}

// ---------------------------------------------------------------------------
// Charts from results/results.json
// ---------------------------------------------------------------------------

function svgNode(tag, attributes = {}, text = null) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [name, value] of Object.entries(attributes)) {
    if (value !== null && value !== undefined) node.setAttribute(name, String(value));
  }
  if (text !== null) node.textContent = text;
  return node;
}

function renderLegend(container, series) {
  container.replaceChildren();
  for (const item of series) {
    const wrap = document.createElement('span');
    wrap.className = 'legend-item';
    const swatch = document.createElement('span');
    swatch.className = 'legend-swatch';
    swatch.style.background = item.color;
    wrap.append(swatch, document.createTextNode(item.name));
    container.append(wrap);
  }
}

function renderLineChart(container, {
  xs, xLabels, series, yMax = 1.05, yTicks = [0, 0.25, 0.5, 0.75, 1],
  xAxisLabel, yAxisLabel, width = 560, height = 292, ariaLabel,
}) {
  container.replaceChildren();
  const svg = svgNode('svg', { viewBox: `0 0 ${width} ${height}`, role: 'img', 'aria-label': ariaLabel });
  const margin = { top: 24, right: 18, bottom: 44, left: 48 };
  const plotWidth = width - margin.left - margin.right;
  const plotHeight = height - margin.top - margin.bottom;
  const xMin = Math.min(...xs);
  const xMax = Math.max(...xs);
  const xAt = (x) => margin.left + ((x - xMin) / (xMax - xMin || 1)) * plotWidth;
  const yAt = (y) => margin.top + plotHeight - (Math.max(0, Math.min(yMax, y)) / yMax) * plotHeight;

  // Horizontal grid and y tick labels.
  for (const tick of yTicks) {
    const y = yAt(tick);
    svg.append(svgNode('line', {
      x1: margin.left, x2: width - margin.right, y1: y, y2: y,
      stroke: tick === 0 ? 'rgba(24,21,16,0.38)' : 'rgba(24,21,16,0.1)',
      'stroke-width': tick === 0 ? 1.2 : 1,
    }));
    svg.append(svgNode('text', {
      x: margin.left - 9, y: y + 3.5, 'text-anchor': 'end',
      'font-family': 'ui-monospace, Menlo, Consolas, monospace', 'font-size': 10, fill: '#766c5c',
    }, tick.toFixed(2)));
  }

  // X tick marks and labels.
  xs.forEach((x, index) => {
    const px = xAt(x);
    svg.append(svgNode('line', {
      x1: px, x2: px, y1: margin.top + plotHeight, y2: margin.top + plotHeight + 4,
      stroke: 'rgba(24,21,16,0.35)', 'stroke-width': 1,
    }));
    svg.append(svgNode('text', {
      x: px, y: margin.top + plotHeight + 20, 'text-anchor': 'middle',
      'font-family': 'ui-monospace, Menlo, Consolas, monospace', 'font-size': 10, fill: '#766c5c',
    }, xLabels[index]));
  });

  svg.append(svgNode('text', {
    x: margin.left, y: 12,
    'font-family': 'ui-monospace, Menlo, Consolas, monospace', 'font-size': 9.5, fill: '#766c5c', 'letter-spacing': '0.06em',
  }, yAxisLabel.toUpperCase()));
  svg.append(svgNode('text', {
    x: margin.left + plotWidth / 2, y: height - 6, 'text-anchor': 'middle',
    'font-family': 'ui-monospace, Menlo, Consolas, monospace', 'font-size': 9.5, fill: '#766c5c', 'letter-spacing': '0.06em',
  }, xAxisLabel.toUpperCase()));

  // Draw Echo last so its line stays visible.
  const ordered = [...series].sort((a, b) => (a.name === 'Echo' ? 1 : 0) - (b.name === 'Echo' ? 1 : 0));
  for (const item of ordered) {
    const isEcho = item.name === 'Echo';
    const points = item.values.map((value, index) => [xAt(xs[index]), yAt(value), value]);
    const path = points.map(([x, y], index) => `${index === 0 ? 'M' : 'L'}${x.toFixed(2)},${y.toFixed(2)}`).join(' ');
    svg.append(svgNode('path', {
      d: path, fill: 'none', stroke: item.color,
      'stroke-width': isEcho ? 3 : 1.8, 'stroke-linejoin': 'round', 'stroke-linecap': 'round',
      opacity: isEcho ? 1 : 0.92,
    }));
    for (const [x, y, value] of points) {
      const circle = svgNode('circle', {
        cx: x.toFixed(2), cy: y.toFixed(2), r: isEcho ? 4 : 2.8,
        fill: '#faf6ee', stroke: item.color, 'stroke-width': isEcho ? 2.4 : 1.8,
      });
      circle.append(svgNode('title', {}, `${item.name} · ${value.toFixed(3)}`));
      svg.append(circle);
    }
  }
  container.append(svg);
}

function renderBarChart(container, { items, max = 1.05, width = 560, labelWidth = 132, ariaLabel }) {
  container.replaceChildren();
  const rowHeight = 34;
  const top = 8;
  const bottom = 6;
  const height = top + items.length * rowHeight + bottom;
  const svg = svgNode('svg', { viewBox: `0 0 ${width} ${height}`, role: 'img', 'aria-label': ariaLabel });
  const x0 = labelWidth + 10;
  const valueWidth = 48;
  const plotWidth = width - x0 - valueWidth;

  items.forEach((item, index) => {
    const y = top + index * rowHeight;
    const cy = y + rowHeight / 2;
    svg.append(svgNode('text', {
      x: labelWidth, y: cy + 3.5, 'text-anchor': 'end',
      'font-family': 'ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif',
      'font-size': 11.5, 'font-weight': item.strong ? 700 : 500, fill: item.strong ? '#181510' : '#3b352d',
    }, item.label));
    svg.append(svgNode('rect', {
      x: x0, y: cy - 8, width: plotWidth, height: 16, rx: 4, fill: 'rgba(24,21,16,0.075)',
    }));
    const barWidth = Math.max(1.5, Math.min(1, item.value / max) * plotWidth);
    const bar = svgNode('rect', {
      x: x0, y: cy - 8, width: barWidth.toFixed(2), height: 16, rx: 4, fill: item.color,
    });
    bar.append(svgNode('title', {}, `${item.label} · ${item.value.toFixed(3)}`));
    svg.append(bar);
    svg.append(svgNode('text', {
      x: x0 + plotWidth + 8, y: cy + 3.5,
      'font-family': 'ui-monospace, Menlo, Consolas, monospace', 'font-size': 11,
      fill: item.strong ? '#181510' : '#3b352d',
    }, item.value.toFixed(3)));
  });
  container.append(svg);
}

function renderHeroStats(data) {
  const noiseIndex = data.noise.rates.indexOf(0.5);
  const echoNoise = data.noise.series.Echo.cosine[noiseIndex].mean;
  const deltaNoise = data.noise.series.Delta.cosine[noiseIndex].mean;
  const echoProtect = data.protection.series.Echo.afterError.cosine.mean;
  const deltaProtect = data.protection.series.Delta.afterError.cosine.mean;
  const stats = [
    { num: echoNoise.toFixed(3), label: 'Echo fidelity at 50% corruption', note: `Delta ${deltaNoise.toFixed(3)}` },
    { num: echoProtect.toFixed(3), label: 'Echo after one error per fact', note: `Delta ${deltaProtect.toFixed(3)}` },
    { num: '3', label: 'consistent updates to change a belief', note: 'Echo K = 3 · Delta K = 1' },
  ];
  const host = byId('hero-stats');
  host.replaceChildren();
  for (const stat of stats) {
    const wrap = document.createElement('div');
    wrap.className = 'stat';
    const num = document.createElement('span');
    num.className = 'stat-num';
    num.textContent = stat.num;
    const label = document.createElement('span');
    label.className = 'stat-label';
    label.textContent = stat.label;
    const note = document.createElement('span');
    note.className = 'stat-note';
    note.textContent = stat.note;
    wrap.append(num, label, note);
    host.append(wrap);
  }
}

function renderCharts(data) {
  const noiseSeries = SERIES_ORDER.map((name) => ({
    name,
    color: COLORS[name],
    values: data.noise.series[name].cosine.map((stat) => stat.mean),
  }));
  renderLegend(byId('legend-noise'), noiseSeries);
  renderLineChart(byId('chart-noise'), {
    xs: data.noise.rates,
    xLabels: data.noise.rates.map((rate) => `${Math.round(rate * 100)}%`),
    series: noiseSeries,
    yMax: 1.05,
    xAxisLabel: 'corruption rate p',
    yAxisLabel: 'cosine fidelity',
    width: 760,
    height: 320,
    ariaLabel: 'Line chart of cosine fidelity against random corruption rate for Echo, Delta, Modern Hopfield, Hebbian and Surprise Delta.',
  });

  const driftSeries = SERIES_ORDER.map((name) => ({
    name,
    color: COLORS[name],
    values: data.drift.series[name].cosine.map((stat) => stat.mean),
  }));
  renderLegend(byId('legend-drift'), driftSeries);
  renderLineChart(byId('chart-drift'), {
    xs: data.drift.checkpoints,
    xLabels: data.drift.checkpoints.map((round) => String(round)),
    series: driftSeries,
    yMax: 1.05,
    xAxisLabel: 'consistent updates r',
    yAxisLabel: 'new-value cosine',
    width: 560,
    height: 292,
    ariaLabel: 'Line chart of new-value cosine similarity after repeated consistent updates for five memory models.',
  });

  const protectionOrder = ['Echo', 'Delta', 'SurpriseDelta', 'Hebbian', 'ModernHopfield'];
  renderBarChart(byId('chart-protection'), {
    items: protectionOrder.map((name) => ({
      label: name,
      value: data.protection.series[name].afterError.cosine.mean,
      color: COLORS[name],
      strong: name === 'Echo',
    })),
    max: 1.05,
    width: 560,
    labelWidth: 112,
    ariaLabel: 'Bar chart of cosine fidelity after one transient error per fact for five memory models.',
  });

  renderBarChart(byId('chart-ablation'), {
    items: data.ablation.variants.map((variant) => ({
      label: variant.label,
      value: data.ablation.series[variant.id].cosine.mean,
      color: variant.id === 'echo-full' ? COLORS.Echo : '#8a7c66',
      strong: variant.id === 'echo-full',
    })),
    max: 1.05,
    width: 590,
    labelWidth: 206,
    ariaLabel: 'Bar chart of cosine fidelity for seven Echo ablation variants at 50 percent corruption.',
  });
}

async function loadResults() {
  try {
    const response = await fetch('/results/results.json', { cache: 'no-store' });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const data = await response.json();
    renderCharts(data);
    renderHeroStats(data);
  } catch (error) {
    for (const id of ['chart-noise', 'chart-drift', 'chart-protection', 'chart-ablation']) {
      const host = byId(id);
      host.replaceChildren();
      const note = document.createElement('p');
      note.className = 'chart-error';
      note.textContent = 'Could not load results/results.json. Run npm run experiments and reload.';
      host.append(note);
    }
    console.error('Echo results failed to load', error);
  }
}

// ---------------------------------------------------------------------------
// Init
// ---------------------------------------------------------------------------

function init() {
  byId('stream-noise').addEventListener('click', injectStreamNoise);
  byId('stream-reset').addEventListener('click', resetStream);

  populateDrillFacts();
  byId('drill-fact').addEventListener('change', () => {
    drill.fact = Number(byId('drill-fact').value);
    resetDrill();
  });
  byId('drill-answer').addEventListener('change', () => {
    drill.newAnswer = Number(byId('drill-answer').value);
    resetDrill();
  });
  byId('drill-send').addEventListener('click', sendDrillUpdate);
  byId('drill-reset').addEventListener('click', resetDrill);

  resetStream();
  resetDrill();
  loadResults();

  let resizeTimer = null;
  window.addEventListener('resize', () => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(drawMatrices, 120);
  });
}

init();

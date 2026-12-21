import test from 'node:test';
import assert from 'node:assert/strict';
import {
  METHODS, makeQueries, evaluateMemory, stats,
  runCapacityExperiment, runNoiseExperiment, runProtectionExperiment,
  runDriftExperiment, runQueryNoiseExperiment, runAblationExperiment,
} from '../src/experiments.js';
import { DeltaMemory, mulberry32, randomUnit } from '../src/memory.js';

test('stats returns mean and population standard deviation', () => {
  const s = stats([1, 2, 3, 4]);
  assert.equal(s.mean, 2.5);
  assert.ok(Math.abs(s.std - Math.sqrt(1.25)) < 1e-12);
  assert.equal(stats([5]).std, 0);
});

test('makeQueries returns original keys at zero noise and unit cues otherwise', () => {
  const rng = mulberry32(4);
  const keys = [randomUnit(rng, 16), randomUnit(rng, 16)];
  assert.equal(makeQueries(keys, 0, mulberry32(5)), keys);
  const noisy = makeQueries(keys, 0.5, mulberry32(5));
  assert.equal(noisy.length, 2);
  for (const q of noisy) {
    let norm = 0;
    for (const x of q) norm += x * x;
    assert.ok(Math.abs(Math.sqrt(norm) - 1) < 1e-12);
  }
});

test('evaluateMemory scores exact and wrong recalls correctly', () => {
  const rng = mulberry32(6);
  const values = [randomUnit(rng, 16), randomUnit(rng, 16), randomUnit(rng, 16)];
  const exact = { retrieve: (q) => values[1] };
  const result = evaluateMemory(exact, [randomUnit(rng, 16)], [values[1]]);
  assert.equal(result.top1, 1);
  assert.ok(result.cosine > 0.999);

  // Empty output: cosine 0; top-1 falls to index 0, so fact 0 counts as a hit.
  const empty = { retrieve: () => new Float64Array(16) };
  const emptyQueries = [randomUnit(rng, 16), randomUnit(rng, 16), randomUnit(rng, 16)];
  const emptyResult = evaluateMemory(empty, emptyQueries, values);
  assert.equal(emptyResult.cosine, 0);
  assert.equal(emptyResult.top1, 1 / 3);
});

test('noisy stream: Echo stays faithful where Delta fails', () => {
  const result = runNoiseExperiment({ seeds: [1, 2], rates: [0, 0.4, 0.6], reps: 16 });
  assert.deepEqual(METHODS, ['Hebbian', 'Delta', 'SurpriseDelta', 'Echo', 'ModernHopfield']);
  assert.equal(result.rates.length, 3);
  for (const method of METHODS) {
    assert.equal(result.series[method].cosine.length, 3);
    assert.equal(result.series[method].top1.length, 3);
    assert.equal(result.storageFloats[method].length, 3);
  }
  const i04 = result.rates.indexOf(0.4);
  const i06 = result.rates.indexOf(0.6);
  assert.ok(result.series.Echo.cosine[i04].mean > 0.99);
  assert.ok(result.series.Echo.cosine[i06].mean > 0.9);
  assert.ok(result.series.Delta.cosine[i04].mean < 0.8);
  assert.ok(result.series.Echo.cosine[i06].mean > result.series.Delta.cosine[i06].mean + 0.3);
  assert.ok(result.series.Echo.cosine[i06].mean > result.series.Hebbian.cosine[i06].mean + 0.1);
  assert.ok(result.storageFloats.Echo[0].mean > 4096);
  assert.ok(result.storageFloats.ModernHopfield[0].mean > result.storageFloats.Echo[0].mean * 2);
});

test('protection: Echo keeps every fact after one transient error', () => {
  const result = runProtectionExperiment({ seeds: [1], reps: 6 });
  assert.equal(result.series.Echo.clean.top1.mean, 1);
  assert.equal(result.series.Echo.afterError.top1.mean, 1);
  assert.ok(result.series.Echo.afterError.cosine.mean > 0.99);
  assert.ok(result.series.Delta.afterError.cosine.mean < 0.5);
});

test('drift: Echo switches at round 3 without moving at round 2', () => {
  const result = runDriftExperiment({ seeds: [1], checkpoints: [2, 3, 6] });
  assert.deepEqual(result.checkpoints, [2, 3, 6]);
  const echo = result.series.Echo;
  assert.ok(echo.cosine[0].mean < 0.2, 'Echo should still hold the old value at r=2');
  assert.ok(echo.top1[0].mean < 0.5, 'Echo should not have adopted the new values at r=2');
  assert.ok(echo.cosine[1].mean > 0.8, 'Echo should have adopted the new value at r=3');
  assert.equal(echo.top1[1].mean, 1);
  assert.ok(echo.cosine[2].mean > echo.cosine[1].mean);
  assert.equal(result.series.Delta.top1[0].mean, 1);
});

test('ablation: Echo full beats K=1, K=never and one candidate slot', () => {
  const result = runAblationExperiment({
    seeds: [1, 2], noise: 0.5, reps: 16,
    variants: [
      { id: 'full', label: 'Full', options: {} },
      { id: 'k1', label: 'K=1', options: { confirmations: 1 } },
      { id: 'never', label: 'K=never', options: { confirmations: Infinity } },
      { id: 'one', label: 'One slot', options: { maxCandidates: 1 } },
    ],
  });
  assert.equal(result.variants.length, 4);
  assert.equal(result.series.full.top1.mean, 1);
  assert.ok(result.series.full.cosine.mean > 0.97);
  assert.ok(result.series.k1.cosine.mean < result.series.full.cosine.mean - 0.3);
  assert.ok(result.series.never.cosine.mean < result.series.full.cosine.mean - 0.3);
  assert.ok(result.series.one.cosine.mean < result.series.full.cosine.mean);
});

test('capacity and query-noise runners return aligned series', () => {
  const cap = runCapacityExperiment({ seeds: [1], ns: [8, 16], reps: 3 });
  assert.equal(cap.ns.length, 2);
  for (const method of METHODS) {
    assert.equal(cap.series[method].cosine.length, 2);
    assert.equal(cap.series[method].top1.length, 2);
  }
  assert.ok(cap.series.Echo.cosine[1].mean > 0.95);
  assert.ok(cap.series.Hebbian.cosine[1].mean < cap.series.Echo.cosine[1].mean);

  const query = runQueryNoiseExperiment({ seeds: [1], noises: [0, 0.5], reps: 4 });
  assert.equal(query.noises.length, 2);
  assert.ok(query.series.Echo.cosine[0].mean > 0.99);
  assert.ok(query.series.Echo.cosine[1].mean < 0.9);
  assert.ok(query.series.ModernHopfield.cosine[1].mean > query.series.Echo.cosine[1].mean);
});

test('Delta memory is a valid reference for the evaluation helper', () => {
  const memory = new DeltaMemory({ keyDim: 16, valueDim: 16 });
  const rng = mulberry32(40);
  const k = randomUnit(rng, 16);
  const v = randomUnit(rng, 16);
  memory.observe(k, v);
  const result = evaluateMemory(memory, [k], [v]);
  assert.equal(result.top1, 1);
  assert.ok(result.cosine > 0.999);
});

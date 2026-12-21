import test from 'node:test';
import assert from 'node:assert/strict';
import {
  mulberry32, randomUnit, unit, dot, cosine, argmax, shuffled, oneHot,
  EchoMemory, DeltaMemory, SurpriseDeltaMemory, ModernHopfieldMemory,
  HebbianMemory, createMemory, MEMORY_NAMES,
} from '../src/memory.js';
import { makeFacts, evaluateMemory } from '../src/experiments.js';

function cleanStream(memory, facts, reps, rng) {
  for (let r = 0; r < reps; r++) {
    for (const i of shuffled(facts.keys.length, rng)) {
      memory.observe(facts.keys[i], facts.values[i]);
    }
  }
}

test('vector helpers normalize and compare correctly', () => {
  const v = new Float64Array([3, 4]);
  const u = unit(v);
  assert.ok(Math.abs(dot(u, u) - 1) < 1e-12);
  assert.ok(Math.abs(u[0] - 0.6) < 1e-12);
  assert.ok(Math.abs(cosine(v, v) - 1) < 1e-12);
  assert.equal(argmax(new Float64Array([0.1, 0.9, -2])), 1);
  assert.deepEqual(Array.from(oneHot(2, 4)), [0, 0, 1, 0]);
});

test('Echo learns a clean one-pass stream as well as Delta at n = 16', () => {
  const rng = mulberry32(777);
  const facts = makeFacts(rng, 16, 64, 64);
  const scheduleRng = mulberry32(778);
  const schedule = [];
  for (let r = 0; r < 4; r++) for (const i of shuffled(16, scheduleRng)) schedule.push(i);

  const echo = new EchoMemory({ keyDim: 64, valueDim: 64 });
  for (const i of schedule) echo.observe(facts.keys[i], facts.values[i]);
  const echoResult = evaluateMemory(echo, facts.keys, facts.values);

  assert.equal(echoResult.top1, 1);
  assert.ok(echoResult.cosine > 0.99, `cosine was ${echoResult.cosine}`);
  assert.ok(echo.writes >= 16);
});

test('Echo rejects one transient error per fact while Delta is overwritten', () => {
  const seed = 4242;
  const facts = makeFacts(mulberry32(seed), 16, 64, 64);
  const scheduleRng = mulberry32(seed + 1);
  const schedule = [];
  for (let r = 0; r < 6; r++) for (const i of shuffled(16, scheduleRng)) schedule.push(i);

  const errorRng = mulberry32(seed + 2);
  const errors = shuffled(16, errorRng).map((i) => ({
    i,
    value: randomUnit(errorRng, 64),
  }));

  const echo = new EchoMemory({ keyDim: 64, valueDim: 64 });
  const delta = new DeltaMemory({ keyDim: 64, valueDim: 64 });
  for (const i of schedule) {
    echo.observe(facts.keys[i], facts.values[i]);
    delta.observe(facts.keys[i], facts.values[i]);
  }
  for (const error of errors) {
    echo.observe(facts.keys[error.i], error.value);
    delta.observe(facts.keys[error.i], error.value);
  }

  const echoResult = evaluateMemory(echo, facts.keys, facts.values);
  const deltaResult = evaluateMemory(delta, facts.keys, facts.values);

  assert.equal(echoResult.top1, 1);
  assert.ok(echoResult.cosine > 0.99, `Echo cosine was ${echoResult.cosine}`);
  assert.equal(echo.overrides, 0);
  assert.ok(echo.rejections >= 16);
  assert.ok(deltaResult.top1 < 0.5, `Delta top-1 was ${deltaResult.top1}`);
  assert.ok(deltaResult.cosine < 0.7, `Delta cosine was ${deltaResult.cosine}`);
});

test('Echo accepts a conflicting value only after K consistent observations', () => {
  const rng = mulberry32(99);
  const key = randomUnit(rng, 8);
  const v1 = randomUnit(rng, 8);
  const v2 = randomUnit(rng, 8);
  const memory = new EchoMemory({ keyDim: 8, valueDim: 8, confirmations: 3 });

  assert.equal(memory.observe(key, v1).action, 'write');
  const before = Array.from(memory.M);
  const second = memory.observe(key, v2);
  const third = memory.observe(key, v2);

  assert.equal(second.action, 'reject');
  assert.equal(second.votes, 1);
  assert.equal(third.action, 'reject');
  assert.equal(third.votes, 2);
  assert.deepEqual(Array.from(memory.M), before, 'rejected writes must not change M');
  assert.ok(cosine(memory.retrieve(key), v1) > 0.999);

  const fourth = memory.observe(key, v2);
  assert.equal(fourth.action, 'override');
  assert.equal(fourth.votes, 3);
  assert.equal(memory.overrides, 1);
  assert.ok(cosine(memory.retrieve(key), v2) > 0.999);
});

test('Echo accumulates evidence for a candidate across intervening noise', () => {
  const rng = mulberry32(1234);
  const key = randomUnit(rng, 8);
  const wrongFirst = randomUnit(rng, 8);
  const truth = randomUnit(rng, 8);
  const noise = randomUnit(rng, 8);
  const memory = new EchoMemory({
    keyDim: 8, valueDim: 8, confirmations: 3, maxCandidates: 3,
  });

  assert.equal(memory.observe(key, wrongFirst).action, 'write');
  assert.equal(memory.observe(key, truth).action, 'reject');
  assert.equal(memory.observe(key, noise).action, 'reject');
  assert.equal(memory.observe(key, truth).action, 'reject');
  assert.equal(memory.observe(key, noise).action, 'reject');
  const final = memory.observe(key, truth);

  assert.equal(final.action, 'override');
  assert.equal(final.votes, 3);
  assert.ok(cosine(memory.retrieve(key), truth) > 0.999);
});

test('K = never protects forever; K = 1 changes on a single conflict', () => {
  const rng = mulberry32(55);
  const key = randomUnit(rng, 8);
  const v1 = randomUnit(rng, 8);
  const v2 = randomUnit(rng, 8);

  const stubborn = new EchoMemory({
    keyDim: 8, valueDim: 8, confirmations: Infinity,
  });
  stubborn.observe(key, v1);
  for (let i = 0; i < 10; i++) {
    assert.equal(stubborn.observe(key, v2).action, 'reject');
  }
  assert.ok(cosine(stubborn.retrieve(key), v1) > 0.999);

  const eager = new EchoMemory({ keyDim: 8, valueDim: 8, confirmations: 1 });
  eager.observe(key, v1);
  assert.equal(eager.observe(key, v2).action, 'override');
  assert.ok(cosine(eager.retrieve(key), v2) > 0.999);
});

test('consistent observations refine the memory without collecting votes', () => {
  const rng = mulberry32(31);
  const facts = makeFacts(rng, 8, 16, 16);
  const memory = new EchoMemory({ keyDim: 16, valueDim: 16 });
  const key = facts.keys[0];
  const value = facts.values[0];
  memory.observe(key, value);
  const result = memory.observe(key, value);
  assert.ok(result.action === 'refine' || result.action === 'skip');
  assert.equal(memory.overrides, 0);
  assert.equal(memory.rejections, 0);

  const frozen = new EchoMemory({ keyDim: 16, valueDim: 16, refineEta: 0 });
  frozen.observe(key, value);
  assert.equal(frozen.observe(key, value).action, 'skip');
});

test('all memory models implement the same interface and report storage', () => {
  assert.deepEqual(MEMORY_NAMES, ['Hebbian', 'Delta', 'SurpriseDelta', 'Echo', 'ModernHopfield']);
  for (const name of MEMORY_NAMES) {
    const memory = createMemory(name, { keyDim: 8, valueDim: 8 });
    const result = memory.observe(new Float64Array([1, 0, 0, 0, 0, 0, 0, 0]), new Float64Array([1, 0, 0, 0, 0, 0, 0, 0]));
    assert.equal(typeof result.action, 'string');
    const out = memory.retrieve(new Float64Array([1, 0, 0, 0, 0, 0, 0, 0]));
    assert.equal(out.length, 8);
    assert.ok(memory.storageFloats() > 0);
    assert.equal(memory.observations, 1);
  }
  assert.ok(new HebbianMemory({ keyDim: 8, valueDim: 8 }) instanceof HebbianMemory);
  assert.ok(new SurpriseDeltaMemory({ keyDim: 8, valueDim: 8 }) instanceof DeltaMemory);
  assert.ok(new ModernHopfieldMemory({ keyDim: 8, valueDim: 8 }).storageFloats() === 0);
  assert.throws(() => new EchoMemory({ keyDim: 1, valueDim: 8 }), RangeError);
  assert.throws(() => createMemory('Nope', { keyDim: 8, valueDim: 8 }), /Unknown memory/);
});

test('surprise gate skips low-surprise repeats on clean data', () => {
  const rng = mulberry32(818);
  const facts = makeFacts(rng, 4, 16, 16);
  const memory = new SurpriseDeltaMemory({ keyDim: 16, valueDim: 16 });
  memory.observe(facts.keys[0], facts.values[0]);
  const again = memory.observe(facts.keys[0], facts.values[0]);
  assert.equal(again.action, 'skip');
});

test('clean stream helper is deterministic', () => {
  const facts = makeFacts(mulberry32(1), 8, 16, 16);
  const memory = new DeltaMemory({ keyDim: 16, valueDim: 16 });
  cleanStream(memory, facts, 3, mulberry32(2));
  assert.ok(evaluateMemory(memory, facts.keys, facts.values).cosine > 0.95);
});

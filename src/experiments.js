// Reproducible experiments for Echo Memory.
//
// Every experiment uses dense random unit vectors for keys and values.
// Unless stated otherwise, means and standard deviations are taken over seeds.

import {
  mulberry32, gaussian, randomUnit, unit, cosine, shuffled, createMemory,
} from './memory.js';

export const METHODS = ['Hebbian', 'Delta', 'SurpriseDelta', 'Echo', 'ModernHopfield'];

export const DEFAULTS = {
  keyDim: 64,
  valueDim: 64,
  nFacts: 16,
};

const SALTS = {
  capacityTask: 1101,
  capacityStream: 1201,
  noiseTask: 2101,
  noiseStream: 2201,
  protectionTask: 3101,
  protectionStream: 3201,
  protectionError: 3301,
  driftTask: 4101,
  driftValues: 4151,
  driftStream: 4201,
  driftOrder: 4301,
  queryTask: 5101,
  queryStream: 5201,
  queryEval: 5301,
  ablationTask: 6101,
  ablationStream: 6201,
};

function makeRng(seed, salt) {
  return mulberry32((Math.imul(seed, 2654435761) ^ salt) >>> 0);
}

export function makeFacts(rng, count, keyDim, valueDim) {
  const keys = [];
  const values = [];
  for (let i = 0; i < count; i++) {
    keys.push(randomUnit(rng, keyDim));
    values.push(randomUnit(rng, valueDim));
  }
  return { keys, values };
}

export function stats(values) {
  const count = values.length;
  const mean = values.reduce((a, b) => a + b, 0) / count;
  const variance = values.reduce((a, b) => a + (b - mean) ** 2, 0) / count;
  return { mean, std: Math.sqrt(variance) };
}

function summarize(perSeed) {
  return perSeed.map(stats);
}

// Retrieval quality against the N true value vectors.
//   cosine: mean cosine similarity between output and the true value
//   top1:   share of queries whose output is nearest to the true value
export function evaluateMemory(memory, queries, values) {
  const n = queries.length;
  if (values.length !== n) throw new Error('queries and values must have the same length');
  let cosSum = 0;
  let hits = 0;
  for (let i = 0; i < n; i++) {
    const out = memory.retrieve(queries[i]);
    cosSum += cosine(out, values[i]);
    let best = 0;
    let bestSim = cosine(out, values[0]);
    for (let j = 1; j < values.length; j++) {
      const sim = cosine(out, values[j]);
      if (sim > bestSim) {
        bestSim = sim;
        best = j;
      }
    }
    if (best === i) hits++;
  }
  return { cosine: cosSum / n, top1: hits / n };
}

export function makeQueries(keys, noise, rng) {
  if (noise === 0) return keys;
  return keys.map((key) => {
    const noisy = new Float64Array(key.length);
    for (let i = 0; i < noisy.length; i++) noisy[i] = key[i] + noise * gaussian(rng);
    return unit(noisy);
  });
}

// ---------------------------------------------------------------------------
// 1. Clean capacity: how many facts can each memory hold in one pass?
// ---------------------------------------------------------------------------

export function runCapacityExperiment({
  seeds = [1, 2, 3, 4, 5],
  ns = [8, 16, 32, 48, 64, 96],
  keyDim = DEFAULTS.keyDim,
  valueDim = DEFAULTS.valueDim,
  reps = 4,
} = {}) {
  const cosineBy = Object.fromEntries(METHODS.map((m) => [m, ns.map(() => [])]));
  const top1By = Object.fromEntries(METHODS.map((m) => [m, ns.map(() => [])]));

  for (let ni = 0; ni < ns.length; ni++) {
    const n = ns[ni];
    for (const seed of seeds) {
      const facts = makeFacts(makeRng(seed, SALTS.capacityTask + n), n, keyDim, valueDim);
      const scheduleRng = makeRng(seed, SALTS.capacityStream + n);
      const schedule = [];
      for (let r = 0; r < reps; r++) {
        for (const i of shuffled(n, scheduleRng)) schedule.push(i);
      }
      for (const method of METHODS) {
        const memory = createMemory(method, { keyDim, valueDim });
        for (const i of schedule) memory.observe(facts.keys[i], facts.values[i]);
        const result = evaluateMemory(memory, facts.keys, facts.values);
        cosineBy[method][ni].push(result.cosine);
        top1By[method][ni].push(result.top1);
      }
    }
  }

  const series = {};
  for (const method of METHODS) {
    series[method] = {
      cosine: summarize(cosineBy[method]),
      top1: summarize(top1By[method]),
    };
  }
  return {
    config: { seeds, ns, keyDim, valueDim, reps, data: 'dense random unit vectors' },
    ns,
    series,
  };
}

// ---------------------------------------------------------------------------
// 2. Noisy stream: random corruptions mixed into repeated observations
// ---------------------------------------------------------------------------

export function runNoiseExperiment({
  seeds = [1, 2, 3, 4, 5, 6, 7, 8],
  rates = [0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8],
  nFacts = DEFAULTS.nFacts,
  keyDim = DEFAULTS.keyDim,
  valueDim = DEFAULTS.valueDim,
  reps = 16,
} = {}) {
  const cosineBy = Object.fromEntries(METHODS.map((m) => [m, rates.map(() => [])]));
  const top1By = Object.fromEntries(METHODS.map((m) => [m, rates.map(() => [])]));
  const storageBy = Object.fromEntries(METHODS.map((m) => [m, rates.map(() => [])]));

  for (let ri = 0; ri < rates.length; ri++) {
    const rate = rates[ri];
    for (const seed of seeds) {
      const facts = makeFacts(makeRng(seed, SALTS.noiseTask), nFacts, keyDim, valueDim);
      const streamRng = makeRng(seed, SALTS.noiseStream + ri);
      const schedule = [];
      for (let r = 0; r < reps; r++) {
        for (const i of shuffled(nFacts, streamRng)) schedule.push(i);
      }
      // Precompute the stream once so every memory sees the same events.
      const stream = schedule.map((i) => {
        if (streamRng() < rate) {
          return { i, value: randomUnit(streamRng, valueDim), corrupted: true };
        }
        return { i, value: facts.values[i], corrupted: false };
      });

      for (const method of METHODS) {
        const memory = createMemory(method, { keyDim, valueDim });
        for (const event of stream) memory.observe(facts.keys[event.i], event.value);
        const result = evaluateMemory(memory, facts.keys, facts.values);
        cosineBy[method][ri].push(result.cosine);
        top1By[method][ri].push(result.top1);
        storageBy[method][ri].push(memory.storageFloats());
      }
    }
  }

  const series = {};
  const storageFloats = {};
  for (const method of METHODS) {
    series[method] = {
      cosine: summarize(cosineBy[method]),
      top1: summarize(top1By[method]),
    };
    storageFloats[method] = summarize(storageBy[method]);
  }
  return {
    config: {
      seeds, rates, nFacts, keyDim, valueDim, reps,
      corruption: 'with probability p, a value is replaced by a fresh random unit vector',
    },
    rates,
    series,
    storageFloats,
  };
}

// ---------------------------------------------------------------------------
// 3a. Write protection: one transient error after clean learning
// ---------------------------------------------------------------------------

export function runProtectionExperiment({
  seeds = [1, 2, 3, 4, 5, 6, 7, 8],
  nFacts = DEFAULTS.nFacts,
  keyDim = DEFAULTS.keyDim,
  valueDim = DEFAULTS.valueDim,
  reps = 6,
} = {}) {
  const cleanCos = Object.fromEntries(METHODS.map((m) => [m, []]));
  const cleanTop1 = Object.fromEntries(METHODS.map((m) => [m, []]));
  const afterCos = Object.fromEntries(METHODS.map((m) => [m, []]));
  const afterTop1 = Object.fromEntries(METHODS.map((m) => [m, []]));

  for (const seed of seeds) {
    const facts = makeFacts(makeRng(seed, SALTS.protectionTask), nFacts, keyDim, valueDim);
    const scheduleRng = makeRng(seed, SALTS.protectionStream);
    const schedule = [];
    for (let r = 0; r < reps; r++) {
      for (const i of shuffled(nFacts, scheduleRng)) schedule.push(i);
    }
    // One random wrong value per fact. Same errors for every memory.
    const errorRng = makeRng(seed, SALTS.protectionError);
    const errors = shuffled(nFacts, errorRng).map((i) => ({
      i, value: randomUnit(errorRng, valueDim),
    }));

    for (const method of METHODS) {
      const memory = createMemory(method, { keyDim, valueDim });
      for (const i of schedule) memory.observe(facts.keys[i], facts.values[i]);
      const clean = evaluateMemory(memory, facts.keys, facts.values);
      for (const error of errors) memory.observe(facts.keys[error.i], error.value);
      const after = evaluateMemory(memory, facts.keys, facts.values);
      cleanCos[method].push(clean.cosine);
      cleanTop1[method].push(clean.top1);
      afterCos[method].push(after.cosine);
      afterTop1[method].push(after.top1);
    }
  }

  const series = {};
  for (const method of METHODS) {
    series[method] = {
      clean: { cosine: stats(cleanCos[method]), top1: stats(cleanTop1[method]) },
      afterError: { cosine: stats(afterCos[method]), top1: stats(afterTop1[method]) },
    };
  }
  return {
    config: {
      seeds, nFacts, keyDim, valueDim, reps,
      interference: 'one random wrong value per fact, in shuffled order',
    },
    series,
  };
}

// ---------------------------------------------------------------------------
// 3b. Legitimate drift: consistent new values for every fact
// ---------------------------------------------------------------------------

export function runDriftExperiment({
  seeds = [1, 2, 3, 4, 5, 6, 7, 8],
  nFacts = DEFAULTS.nFacts,
  keyDim = DEFAULTS.keyDim,
  valueDim = DEFAULTS.valueDim,
  reps = 6,
  rounds = 6,
  checkpoints = [1, 2, 3, 4, 6],
} = {}) {
  const cosineBy = Object.fromEntries(METHODS.map((m) => [m, checkpoints.map(() => [])]));
  const top1By = Object.fromEntries(METHODS.map((m) => [m, checkpoints.map(() => [])]));

  for (const seed of seeds) {
    const facts = makeFacts(makeRng(seed, SALTS.driftTask), nFacts, keyDim, valueDim);
    const freshRng = makeRng(seed, SALTS.driftValues);
    const fresh = Array.from({ length: nFacts }, () => randomUnit(freshRng, valueDim));
    const scheduleRng = makeRng(seed, SALTS.driftStream);
    const schedule = [];
    for (let r = 0; r < reps; r++) {
      for (const i of shuffled(nFacts, scheduleRng)) schedule.push(i);
    }
    const orderRng = makeRng(seed, SALTS.driftOrder);
    const roundOrders = [];
    for (let r = 0; r < rounds; r++) roundOrders.push(shuffled(nFacts, orderRng));

    for (const method of METHODS) {
      const memory = createMemory(method, { keyDim, valueDim });
      for (const i of schedule) memory.observe(facts.keys[i], facts.values[i]);
      for (let round = 1; round <= rounds; round++) {
        for (const i of roundOrders[round - 1]) memory.observe(facts.keys[i], fresh[i]);
        const checkpointIndex = checkpoints.indexOf(round);
        if (checkpointIndex !== -1) {
          const result = evaluateMemory(memory, facts.keys, fresh);
          cosineBy[method][checkpointIndex].push(result.cosine);
          top1By[method][checkpointIndex].push(result.top1);
        }
      }
    }
  }

  const series = {};
  for (const method of METHODS) {
    series[method] = {
      cosine: summarize(cosineBy[method]),
      top1: summarize(top1By[method]),
    };
  }
  return {
    config: {
      seeds, nFacts, keyDim, valueDim, reps, rounds, checkpoints,
      change: 'every fact receives the same new random value in every round',
    },
    checkpoints,
    series,
  };
}

// ---------------------------------------------------------------------------
// 4. Query noise: retrieval from a noisy cue after clean learning
// ---------------------------------------------------------------------------

export function runQueryNoiseExperiment({
  seeds = [1, 2, 3, 4, 5, 6, 7, 8],
  noises = [0, 0.25, 0.5, 0.75, 1.0],
  nFacts = DEFAULTS.nFacts,
  keyDim = DEFAULTS.keyDim,
  valueDim = DEFAULTS.valueDim,
  reps = 6,
} = {}) {
  const cosineBy = Object.fromEntries(METHODS.map((m) => [m, noises.map(() => [])]));
  const top1By = Object.fromEntries(METHODS.map((m) => [m, noises.map(() => [])]));

  for (let si = 0; si < noises.length; si++) {
    const noise = noises[si];
    for (const seed of seeds) {
      const facts = makeFacts(makeRng(seed, SALTS.queryTask), nFacts, keyDim, valueDim);
      const scheduleRng = makeRng(seed, SALTS.queryStream);
      const schedule = [];
      for (let r = 0; r < reps; r++) {
        for (const i of shuffled(nFacts, scheduleRng)) schedule.push(i);
      }
      // Shared noisy queries for all methods.
      const queries = makeQueries(facts.keys, noise, makeRng(seed, SALTS.queryEval + si));

      for (const method of METHODS) {
        const memory = createMemory(method, { keyDim, valueDim });
        for (const i of schedule) memory.observe(facts.keys[i], facts.values[i]);
        const result = evaluateMemory(memory, queries, facts.values);
        cosineBy[method][si].push(result.cosine);
        top1By[method][si].push(result.top1);
      }
    }
  }

  const series = {};
  for (const method of METHODS) {
    series[method] = {
      cosine: summarize(cosineBy[method]),
      top1: summarize(top1By[method]),
    };
  }
  return {
    config: { seeds, noises, nFacts, keyDim, valueDim, reps },
    noises,
    series,
  };
}

// ---------------------------------------------------------------------------
// 5. Ablation: which parts of Echo matter?
// ---------------------------------------------------------------------------

export const ABLATION_VARIANTS = [
  { id: 'echo-full', label: 'Echo (full, K = 3)', options: {} },
  { id: 'echo-k1', label: 'Echo, K = 1', options: { confirmations: 1 } },
  { id: 'echo-k2', label: 'Echo, K = 2', options: { confirmations: 2 } },
  { id: 'echo-k5', label: 'Echo, K = 5', options: { confirmations: 5 } },
  { id: 'echo-no-override', label: 'Echo, K = never', options: { confirmations: Infinity } },
  { id: 'echo-no-refine', label: 'Echo, no consistent refinement', options: { refineEta: 0 } },
  { id: 'echo-one-candidate', label: 'Echo, one candidate slot', options: { maxCandidates: 1 } },
];

export function runAblationExperiment({
  seeds = [1, 2, 3, 4, 5, 6, 7, 8],
  noise = 0.5,
  nFacts = DEFAULTS.nFacts,
  keyDim = DEFAULTS.keyDim,
  valueDim = DEFAULTS.valueDim,
  reps = 16,
  variants = ABLATION_VARIANTS,
} = {}) {
  const cosineBy = Object.fromEntries(variants.map((v) => [v.id, []]));
  const top1By = Object.fromEntries(variants.map((v) => [v.id, []]));

  for (const seed of seeds) {
    const facts = makeFacts(makeRng(seed, SALTS.ablationTask), nFacts, keyDim, valueDim);
    const streamRng = makeRng(seed, SALTS.ablationStream);
    const schedule = [];
    for (let r = 0; r < reps; r++) {
      for (const i of shuffled(nFacts, streamRng)) schedule.push(i);
    }
    const stream = schedule.map((i) => {
      if (streamRng() < noise) {
        return { i, value: randomUnit(streamRng, valueDim), corrupted: true };
      }
      return { i, value: facts.values[i], corrupted: false };
    });

    for (const variant of variants) {
      const memory = createMemory('Echo', { keyDim, valueDim, ...variant.options });
      for (const event of stream) memory.observe(facts.keys[event.i], event.value);
      const result = evaluateMemory(memory, facts.keys, facts.values);
      cosineBy[variant.id].push(result.cosine);
      top1By[variant.id].push(result.top1);
    }
  }

  const series = {};
  for (const variant of variants) {
    series[variant.id] = {
      cosine: stats(cosineBy[variant.id]),
      top1: stats(top1By[variant.id]),
    };
  }
  return {
    config: {
      seeds, noise, nFacts, keyDim, valueDim, reps,
      corruption: 'with probability p, a value is replaced by a fresh random unit vector',
    },
    variants: variants.map(({ id, label }) => ({ id, label })),
    series,
  };
}

// ---------------------------------------------------------------------------
// Run all experiments
// ---------------------------------------------------------------------------

export function runAllExperiments() {
  const started = performance.now();
  const results = {
    meta: {
      title: 'Echo: Write-Protected Associative Memory',
      version: '0.1.0',
      date: new Date().toISOString().slice(0, 10),
      node: process.version,
      note: 'All reported values are means over the listed seeds. Standard deviations are stored with each mean.',
    },
    capacity: runCapacityExperiment(),
    noise: runNoiseExperiment(),
    protection: runProtectionExperiment(),
    drift: runDriftExperiment(),
    queryNoise: runQueryNoiseExperiment(),
    ablation: runAblationExperiment(),
  };
  results.meta.runtimeMs = Math.round(performance.now() - started);
  return results;
}

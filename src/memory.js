// Echo Memory: core associative memory models.
//
// A memory stores key -> value pairs. Keys and values are real vectors.
// All keys and values are unit-normalized on input so that error thresholds
// have the same meaning for every task. Vectors are Float64Array.

// ---------------------------------------------------------------------------
// Math and random utilities
// ---------------------------------------------------------------------------

export function mulberry32(seed) {
  let a = seed >>> 0;
  return function next() {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function gaussian(rng) {
  let u = 0;
  let v = 0;
  while (u === 0) u = rng();
  while (v === 0) v = rng();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

export function randomUnit(rng, dim) {
  const v = new Float64Array(dim);
  for (let i = 0; i < dim; i++) v[i] = gaussian(rng);
  return unit(v);
}

export function oneHot(index, dim) {
  const v = new Float64Array(dim);
  v[index] = 1;
  return v;
}

export function dot(a, b) {
  let sum = 0;
  for (let i = 0; i < a.length; i++) sum += a[i] * b[i];
  return sum;
}

export function norm(a) {
  return Math.sqrt(dot(a, a));
}

export function unit(a) {
  const n = norm(a);
  const out = new Float64Array(a.length);
  if (n === 0) return out;
  for (let i = 0; i < a.length; i++) out[i] = a[i] / n;
  return out;
}

export function cosine(a, b) {
  const na = norm(a);
  const nb = norm(b);
  if (na === 0 || nb === 0) return 0;
  return dot(a, b) / (na * nb);
}

export function argmax(values) {
  let best = 0;
  for (let i = 1; i < values.length; i++) {
    if (values[i] > values[best]) best = i;
  }
  return best;
}

export function shuffled(n, rng) {
  const order = Array.from({ length: n }, (_, i) => i);
  for (let i = n - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    const t = order[i];
    order[i] = order[j];
    order[j] = t;
  }
  return order;
}

function checkDimension(name, value) {
  if (!Number.isInteger(value) || value < 2) {
    throw new RangeError(`${name} must be an integer >= 2`);
  }
}

// ---------------------------------------------------------------------------
// Linear hetero-associative memories
// ---------------------------------------------------------------------------

class LinearMemory {
  constructor({ keyDim, valueDim }) {
    checkDimension('keyDim', keyDim);
    checkDimension('valueDim', valueDim);
    this.keyDim = keyDim;
    this.valueDim = valueDim;
    this.M = new Float64Array(valueDim * keyDim);
    this.observations = 0;
  }

  // Returns the raw mapped vector M k for unit key k.
  _retrieveUnit(k) {
    const out = new Float64Array(this.valueDim);
    const kd = this.keyDim;
    for (let r = 0; r < this.valueDim; r++) {
      const row = r * kd;
      let sum = 0;
      for (let c = 0; c < kd; c++) sum += this.M[row + c] * k[c];
      out[r] = sum;
    }
    return out;
  }

  retrieve(rawKey) {
    return this._retrieveUnit(unit(rawKey));
  }

  // One delta-rule write: M <- M + eta * (v - M k) k^T.
  // Returns the pre-update residual norm.
  _deltaWrite(k, v, eta, prediction = null) {
    const pred = prediction || this._retrieveUnit(k);
    const residual = new Float64Array(this.valueDim);
    const kd = this.keyDim;
    let squared = 0;
    for (let r = 0; r < this.valueDim; r++) {
      const d = v[r] - pred[r];
      residual[r] = d;
      squared += d * d;
    }
    for (let r = 0; r < this.valueDim; r++) {
      const factor = eta * residual[r];
      if (factor === 0) continue;
      const row = r * kd;
      for (let c = 0; c < kd; c++) this.M[row + c] += factor * k[c];
    }
    return Math.sqrt(squared);
  }

  // Number of Float64 values used by this memory.
  storageFloats() {
    return this.M.length;
  }
}

// Classic Hebbian outer-product memory: every observation adds v k^T.
export class HebbianMemory extends LinearMemory {
  constructor({ keyDim, valueDim, eta = 1 }) {
    super({ keyDim, valueDim });
    this.eta = eta;
  }

  observe(rawKey, rawValue) {
    const k = unit(rawKey);
    const v = unit(rawValue);
    const kd = this.keyDim;
    for (let r = 0; r < this.valueDim; r++) {
      const factor = this.eta * v[r];
      if (factor === 0) continue;
      const row = r * kd;
      for (let c = 0; c < kd; c++) this.M[row + c] += factor * k[c];
    }
    this.observations++;
    return { action: 'write', error: null };
  }
}

// Delta-rule memory: every observation overwrites the prediction for its key.
export class DeltaMemory extends LinearMemory {
  constructor({ keyDim, valueDim, eta = 1 }) {
    super({ keyDim, valueDim });
    this.eta = eta;
  }

  observe(rawKey, rawValue) {
    const k = unit(rawKey);
    const v = unit(rawValue);
    const pred = this._retrieveUnit(k);
    const error = this._deltaWrite(k, v, this.eta, pred);
    this.observations++;
    return { action: 'write', error };
  }
}

// Titans-style surprise gate: skip low-surprise writes, accept high-surprise ones.
export class SurpriseDeltaMemory extends DeltaMemory {
  constructor({ keyDim, valueDim, eta = 1, surpriseThreshold = 0.75 }) {
    super({ keyDim, valueDim, eta });
    this.surpriseThreshold = surpriseThreshold;
  }

  observe(rawKey, rawValue) {
    const k = unit(rawKey);
    const v = unit(rawValue);
    const pred = this._retrieveUnit(k);
    let squared = 0;
    for (let r = 0; r < this.valueDim; r++) {
      const d = v[r] - pred[r];
      squared += d * d;
    }
    const error = Math.sqrt(squared);
    if (error > this.surpriseThreshold) {
      this._deltaWrite(k, v, this.eta, pred);
      this.observations++;
      return { action: 'write', error };
    }
    return { action: 'skip', error };
  }
}

// ---------------------------------------------------------------------------
// Echo: write-protected associative memory
// ---------------------------------------------------------------------------

export class EchoMemory extends LinearMemory {
  constructor({
    keyDim,
    valueDim,
    eta = 1,
    refineEta = 1,
    conflictThreshold = 1,
    matchThreshold = 0.8,
    confirmations = 3,
    confirmationThreshold = 0.9,
    maxCandidates = 3,
  }) {
    super({ keyDim, valueDim });
    this.eta = eta;
    this.refineEta = refineEta;
    this.conflictThreshold = conflictThreshold;
    this.matchThreshold = matchThreshold;
    this.confirmations = confirmations;
    this.confirmationThreshold = confirmationThreshold;
    this.maxCandidates = maxCandidates;
    this.prototypes = [];
    this.pending = [];
    this._tick = 0;
    this.writes = 0;
    this.refinements = 0;
    this.overrides = 0;
    this.rejections = 0;
  }

  _findPrototype(k) {
    let best = -1;
    let bestScore = -Infinity;
    for (let i = 0; i < this.prototypes.length; i++) {
      const score = dot(this.prototypes[i], k);
      if (score > bestScore) {
        bestScore = score;
        best = i;
      }
    }
    return bestScore >= this.matchThreshold ? best : -1;
  }

  // Process one observation. Returns the write-controller decision:
  //   write    - first observation of an unfamiliar key
  //   refine   - consistent with memory; small update
  //   skip     - consistent with memory; update is negligible
  //   reject   - conflicts with memory and is not yet confirmed
  //   override - a conflicting value reached the confirmation count
  observe(rawKey, rawValue) {
    const k = unit(rawKey);
    const v = unit(rawValue);
    const pred = this._retrieveUnit(k);
    let squared = 0;
    for (let r = 0; r < this.valueDim; r++) {
      const d = v[r] - pred[r];
      squared += d * d;
    }
    const error = Math.sqrt(squared);
    const index = this._findPrototype(k);
    this._tick++;

    // Unfamiliar key: always write. Write protection starts after first contact.
    if (index === -1) {
      this._deltaWrite(k, v, this.eta, pred);
      this.prototypes.push(k);
      this.pending.push(null);
      this.observations++;
      this.writes++;
      return { action: 'write', error, keyIndex: this.prototypes.length - 1, votes: null };
    }

    // Familiar key, value agrees with memory: keep the memory and clear doubts.
    if (error <= this.conflictThreshold) {
      let action = 'skip';
      if (this.refineEta > 0 && error > 1e-12) {
        this._deltaWrite(k, v, this.refineEta, pred);
        this.refinements++;
        this.observations++;
        action = 'refine';
      }
      this.pending[index] = null;
      return { action, error, keyIndex: index, votes: null };
    }

    // Familiar key, conflicting value: collect evidence for each candidate.
    let list = this.pending[index];
    if (!list) {
      list = [];
      this.pending[index] = list;
    }
    let candidate = null;
    for (const item of list) {
      if (dot(item.value, v) >= this.confirmationThreshold) {
        candidate = item;
        break;
      }
    }
    if (candidate) {
      candidate.count++;
      candidate.age = this._tick;
    } else {
      if (list.length >= this.maxCandidates) {
        let evict = 0;
        for (let i = 1; i < list.length; i++) {
          const worseCount = list[i].count < list[evict].count;
          const olderTie = list[i].count === list[evict].count && list[i].age < list[evict].age;
          if (worseCount || olderTie) evict = i;
        }
        list.splice(evict, 1);
      }
      list.push({ value: v, count: 1, age: this._tick });
    }

    let best = list[0];
    for (let i = 1; i < list.length; i++) {
      if (list[i].count > best.count) best = list[i];
    }

    if (best.count >= this.confirmations) {
      this._deltaWrite(k, v, this.eta, pred);
      this.pending[index] = null;
      this.observations++;
      this.writes++;
      this.overrides++;
      return { action: 'override', error, keyIndex: index, votes: best.count };
    }

    this.rejections++;
    return { action: 'reject', error, keyIndex: index, votes: best.count };
  }

  storageFloats() {
    let total = this.M.length + this.prototypes.length * this.keyDim;
    for (const list of this.pending) {
      if (!list) continue;
      for (const item of list) total += item.value.length;
    }
    return total;
  }
}

// ---------------------------------------------------------------------------
// Modern Hopfield network (Ramsauer et al., 2021) as an attention baseline
// ---------------------------------------------------------------------------

export class ModernHopfieldMemory {
  constructor({ keyDim, valueDim, beta = 16 }) {
    checkDimension('keyDim', keyDim);
    checkDimension('valueDim', valueDim);
    this.keyDim = keyDim;
    this.valueDim = valueDim;
    this.beta = beta;
    this.keys = [];
    this.values = [];
    this.observations = 0;
  }

  // The dense modern Hopfield layer stores every presented pair.
  observe(rawKey, rawValue) {
    this.keys.push(unit(rawKey));
    this.values.push(unit(rawValue));
    this.observations++;
    return { action: 'store', error: null };
  }

  retrieve(rawKey) {
    const k = unit(rawKey);
    const n = this.keys.length;
    const out = new Float64Array(this.valueDim);
    if (n === 0) return out;

    const logits = new Float64Array(n);
    let max = -Infinity;
    for (let i = 0; i < n; i++) {
      logits[i] = this.beta * dot(this.keys[i], k);
      if (logits[i] > max) max = logits[i];
    }
    let total = 0;
    for (let i = 0; i < n; i++) {
      logits[i] = Math.exp(logits[i] - max);
      total += logits[i];
    }
    for (let i = 0; i < n; i++) {
      const weight = logits[i] / total;
      const v = this.values[i];
      for (let r = 0; r < this.valueDim; r++) out[r] += weight * v[r];
    }
    return out;
  }

  storageFloats() {
    return this.keys.length * (this.keyDim + this.valueDim);
  }
}

export const MEMORY_NAMES = ['Hebbian', 'Delta', 'SurpriseDelta', 'Echo', 'ModernHopfield'];

export function createMemory(name, options = {}) {
  switch (name) {
    case 'Hebbian':
      return new HebbianMemory(options);
    case 'Delta':
      return new DeltaMemory(options);
    case 'SurpriseDelta':
      return new SurpriseDeltaMemory(options);
    case 'Echo':
      return new EchoMemory(options);
    case 'ModernHopfield':
      return new ModernHopfieldMemory(options);
    default:
      throw new Error(`Unknown memory: ${name}`);
  }
}

# Echo: Write-Protected Associative Memory for Streaming Facts

**Uditha Manohara Prasad**  
Independent research prototype · 21 December 2026

> **Status.** Preprint-style technical report. Not peer reviewed. This is a small synthetic study, not a benchmark against state-of-the-art language-model memory systems.

## Abstract

We study one-pass associative memory that learns key–value facts from a stream. A standard delta-rule memory updates its matrix on every observation, so one corrupted value can overwrite a well-learned fact. We introduce **Echo**, a delta-rule fast-weight memory with a small write controller. Echo predicts before writing. For a familiar key, an observation that agrees with memory is refined; a conflicting value is held and counted; conflicting values are committed only after `K` consistent votes. On synthetic streams of dense random key–value pairs, Echo holds **0.990 ± 0.019** mean cosine fidelity at 50% random corruption, against **0.475 ± 0.107** for a delta-rule memory, **0.828 ± 0.015** for Hebbian memory, and **0.922 ± 0.018** for a modern Hopfield layer. After one transient error per fact, Echo retains **1.000 ± 0.000** fidelity, while the delta rule falls to **0.092 ± 0.032**. Echo adopts a legitimate new value at the third consistent update (0.880 cosine and 1.00 top-1 recall, versus 0.878 cosine for Delta after the first update). These benefits have clear costs. An adversary who can repeat a false value `K` times can still change memory. Echo trails Delta slightly at high clean load (0.591 versus 0.638 cosine at 96 facts), stores a growing controller alongside its fixed matrix, and does not improve noisy-cue retrieval over Delta; Modern Hopfield is stronger there. Code, tests, a browser lab, and every number in this report are available in the project repository.

**Keywords:** associative memory, fast weights, delta rule, memory poisoning, continual learning, modern Hopfield networks.

## 1. Introduction

A fast-weight associative memory maps keys to values in a matrix `M`. Given a key `k`, it predicts `M k`. Learning can happen in one pass with the delta rule: move the prediction for `k` toward the observed value `v` (Schlag et al., 2021; Widrow & Hoff, 1960). This is simple, local, and cheap. It is also fragile in a specific way. Every observation writes. If a known fact receives one corrupted value, the memory may replace the correct association with the corrupted one.

Other associative memories handle parts of this problem. Hebbian outer-product memory averages repeated observations, which resists zero-mean random noise, but it mixes old and new values and loses fidelity as load grows. A modern Hopfield network stores the stream and retrieves with softmax attention (Ramsauer et al., 2021); it is robust when the stream is mostly clean, but its memory grows with the stream and corruptions are still averaged into recall. Surprise-gated memory modules such as Titans (Behrouz et al., 2025) use prediction error to decide how strongly to write: surprising observations write more. That helps learn new information, but a surprising corrupted value on a familiar key is still a surprise.

This report asks a narrow question: can a small write controller make a delta-rule memory resist transient corruptions **without freezing it** against legitimate change? The proposed rule is simple. For a key that memory already knows, do not overwrite it when a conflicting value arrives once. Count consistent votes for that conflicting value. Commit an override only when one candidate value has been observed `K` times. Random errors scatter across candidate values; real changes repeat.

The contributions are:

1. **A write-protection rule with a consistency override.** Echo wraps a delta-rule matrix with a key-familiarity check, per-key candidate evidence, and a `K`-vote override. A conflicting value for a familiar key is rejected until it reaches `K` consistent votes.
2. **A small reproducible benchmark.** We compare Echo with Hebbian, Delta, Surprise Delta, and Modern Hopfield memories on clean capacity, random corruption, single transient errors, legitimate drift, noisy cues, and ablations.
3. **An honest account of the trade-offs.** Echo improves fidelity under transient corruption and switches cleanly when evidence repeats. It does not prevent `K`-consistent poisoning, it costs extra controller memory, it weakens slightly at very high clean load, and it inherits the noisy-cue weakness of its linear core.

Echo is a memory-level write policy, not a new language model or a complete memory system. The delta rule, fast weights, surprise gating, and modern Hopfield retrieval are prior art. The contribution is the specific combination of familiarity-aware conflict gating and evidence accumulation, and its measurement.

## 2. Related work

**Hebbian and delta-rule associative memory.** The outer-product rule `M ← M + v kᵀ` stores associations without error correction. The delta (Widrow–Hoff) rule `M ← M + η(v − M k)kᵀ` corrects the current prediction and, with a unit key and `η = 1`, sets the association for that key exactly at the time of the write. The delta rule is a core building block of linear transformers and fast-weight programmers (Schlag et al., 2021). Echo uses this rule as its associative core and changes only when writes are allowed.

**Modern Hopfield networks.** Ramsauer et al. (2021) show that continuous modern Hopfield networks with a softmax update are equivalent to attention and have high storage capacity with one-step retrieval. We use a simple modern Hopfield layer as a baseline. It stores every observation as a separate pattern and retrieves `y = Σ_i α_i v_i` with `α = softmax(β K q)`.

**Surprise-gated memory.** Titans (Behrouz et al., 2025) learns to memorize at test time and uses prediction error (surprise), along with momentum and forgetting, to control memory updates. Our Surprise Delta baseline keeps only the simplest version of that idea: skip low-error writes, accept high-error writes. Echo differs in the opposite direction on familiar keys: a high-error write is exactly what the controller blocks until evidence repeats.

**Complementary memory systems.** The split between a fast associative core and a slower write controller is conceptually related to complementary learning systems (McClelland et al., 1995). Echo does not model a biological system; the analogy only motivates separating representation from write policy.

**Write protection and poisoning.** Echo is also close in spirit to concurrency control or to quorum writes: a familiar key's value is treated as provisionally locked, and conflicting updates need repeated evidence. This raises the cost of an overwrite from one observation to `K` consistent observations. It is not authentication. An adversary who can repeat a false value `K` times can still flip a belief.

## 3. Method

### 3.1 Setting and metrics

A stream presents observations `(k_t, v_t)` with `k_t ∈ R^{d_k}` and `v_t ∈ R^{d_v}`. Echo normalizes every input key and value to unit length. A memory holds a matrix `M ∈ R^{d_v × d_k}` and returns `y = M q` for a normalized query `q`. Most experiments use `d_k = d_v = 64` and `N = 16` facts.

We report two metrics:

- **Cosine fidelity:** mean cosine similarity between the memory output and the true value vector for the queried fact. This is the primary metric because it is sensitive to partial corruption and mixing.
- **Top-1 nearest-value recall:** the share of queries whose output is closest (by cosine similarity) to the true value among the `N` true value vectors.

Top-1 recall is coarse for dense random values. An output can remain nearest to its true value while its fidelity has fallen substantially. For example, in the clean capacity experiment Hebbian memory keeps top-1 recall at 1.00 for all tested loads while its cosine fidelity falls from 0.953 at `N = 8` to 0.634 at `N = 96`. We therefore treat top-1 as a secondary metric.

For cue-noise tests, queries are `q = (k + σ ε) / ‖k + σ ε‖` with `ε ∼ N(0, I)`. Larger `σ` means a noisier cue. At `σ = 0` the query is the exact key.

### 3.2 Delta-rule core

For an observation `(k, v)` with normalized key and value, the core computes

```text
v̂ = M k                         (prediction)
e = ‖v − v̂‖₂                   (error)
M ← M + η (v − v̂) kᵀ           (delta update)
```

With `η = 1` and `‖k‖ = 1`, the updated matrix predicts exactly `v` for that same key immediately after the write:

```text
(M + (v − M k) kᵀ) k = M k + (v − M k) (kᵀ k) = v.
```

Later writes to other keys can perturb that prediction through crosstalk. Repeated consistent observations refine it. The matrix has `d_v d_k = 4,096` entries for the main experiments (32 KiB as Float64 values).

### 3.3 Echo write controller

Echo adds three pieces of state and a decision rule:

- **Key prototypes.** One normalized key vector per known fact, appended on the first observation of an unfamiliar key. A key is *familiar* if its maximum cosine similarity to a prototype is at least `τ_match = 0.8`; otherwise it is new. For 64-dimensional random keys, unrelated keys are far below this threshold; correlated keys would need a different threshold or approximate nearest-neighbor lookup.
- **Candidate evidence.** For each familiar key, up to `C = 3` conflicting value candidates, each with a normalized value vector and a vote count.
- **Confirmations.** `K = 3` consistent votes are required to override a familiar belief.

The controller works as follows for each observation `(k, v)`.

1. Compute the prediction error `e = ‖v − M k‖₂` before changing `M`.
2. **Unfamiliar key.** Apply the delta write, store `k` as a prototype, and return `write`. Write protection starts after first contact.
3. **Familiar key, agreeing value (`e ≤ τ_e`).** Apply a delta update with rate `η_refine = 1` (or skip it if the residual is negligible), clear that key's candidate list, and return `refine` or `skip`. Agreement is treated as safe refinement.
4. **Familiar key, conflicting value (`e > τ_e`).** Do not change `M`. Find a candidate whose cosine similarity to `v` is at least `τ_c = 0.9`; if found, increment its count, otherwise add a new candidate with count 1. If the list is full, evict the candidate with the smallest count (the oldest on a tie). If any candidate reaches `K` votes, apply the delta write with rate `η = 1`, clear the candidates, and return `override`. Otherwise return `reject`.

A conflicting update never modifies `M` until it reaches `K` votes. Votes are counted across conflicting observations of that key, not necessarily on consecutive stream steps. A consistent observation of the familiar key clears pending candidates, so drift evidence must accumulate without being interrupted by agreement with the old value. The noise protocol can present random corruptions between clean repetitions; candidate slots let clean repetitions of the true value accumulate while stray corruptions are evicted.

The default conflict threshold `τ_e = 1.0` is set for unit-norm values. An unrelated random unit vector is at expected squared distance 2 from the true value (cosine 0), so its error is about `√2 ≈ 1.414`. Typical crosstalk errors at the tested loads are below 1.0. This threshold is a modeling assumption, not a universal constant.

The combined effect is a memory that acts like a delta-rule fast-weight matrix with a small evidence counter in front of every familiar association. The associative core stays fixed-size. The controller grows with the number of known facts and pending conflict candidates.

### 3.4 Baselines

All methods receive identical streams and queries within each seed.

- **Hebbian.** For every observation, `M ← M + v kᵀ` with unit vectors. Repeated observations add up; there is no error correction.
- **Delta.** For every observation, apply the delta rule with `η = 1`.
- **Surprise Delta.** Apply the delta rule only when `e > 0.75`; otherwise skip the write. The first observation has error `e = 1` from a zero memory and is written. This is a simplified surprise gate in the spirit of Titans, without a key-familiarity check or evidence accumulation.
- **Modern Hopfield.** Store every observed pair as a separate pattern. Retrieve with `y = Σ_i α_i v_i` and `α = softmax(β K q)`, with `β = 16`, where `K` is the matrix of stored normalized keys and `q` is the normalized query. Memory grows linearly with the number of stored observations.
- **Echo.** The controller described in Section 3.3, with `η = 1`, `η_refine = 1`, `τ_e = 1.0`, `τ_match = 0.8`, `K = 3`, `τ_c = 0.9`, `C = 3`.

The baselines are reference points, not optimized competitors. No per-method hyperparameter search was performed.

### 3.5 Memory and time costs

For Echo with `N` known facts:

- Associative matrix: `d_v d_k` Float64 values, fixed.
- Key prototypes: `N d_k` values.
- Candidate slots: at most `N C d_v` values in the worst case, and fewer in practice.
- Each observation costs `O(d_v d_k)` for prediction, `O(N d_k)` to scan prototypes, and `O(C d_v)` to compare candidates. A write adds `O(d_v d_k)`.

For comparison, Delta and Hebbian need only `d_v d_k` values and `O(d_v d_k)` per write. Modern Hopfield needs `T(d_k + d_v)` values after `T` observations and `O(T(d_k + d_v))` per retrieval.

At 16 facts and 256 observations in the noisy-stream experiment, the measured mean memory at the end of the `p = 0.5` stream is:

| Memory | Float64 values | Approx. size |
| --- | ---: | ---: |
| Hebbian, Delta, Surprise Delta | 4,096 | 32.0 KiB |
| **Echo** | **6,128** | **47.9 KiB** |
| Modern Hopfield | 32,768 | 256.0 KiB |

Echo's worst case at 16 facts is `4,096 + 16×64 + 3×16×64 = 8,192` values (64 KiB) if every candidate slot is full for every fact.

## 4. Experimental setup

All experiments are implemented in `src/experiments.js` and run with `npm run experiments` (Node 26.13.0, zero dependencies). Random numbers come from a seeded Mulberry32 generator. Every method within a seed sees the same fact set, the same stream order, the same corruptions, and, for cue-noise tests, the same noisy queries. Values in all experiments are dense random unit vectors in 64 dimensions.

| Experiment | Protocol | Seeds |
| --- | --- | --- |
| Clean capacity | `N ∈ {8, 16, 32, 48, 64, 96}` facts, 4 shuffled passes each, query with exact keys. | 1–5 |
| Noisy stream | `N = 16`, 16 shuffled presentations per fact (`T = 256`). Each presentation is corrupted with probability `p ∈ {0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8}` by replacing its value with a fresh random unit vector. | 1–8 |
| Write protection | `N = 16`, 6 clean presentations per fact, then one random wrong value per fact in shuffled order. | 1–8 |
| Legitimate drift | `N = 16`, 6 clean presentations per fact, then 6 rounds in which every fact receives the same new random value (one update per fact per round). Checkpoints at rounds 1, 2, 3, 4, 6, scored against the new values. | 1–8 |
| Query noise | `N = 16`, clean training with 6 presentations per fact, then exact or noisy cues with `σ ∈ {0, 0.25, 0.5, 0.75, 1.0}`. | 1–8 |
| Ablation | Noisy stream with `p = 0.5`, 16 presentations per fact, Echo variants: `K ∈ {1, 2, 3, 5, never}`, no consistent refinement, one candidate slot. | 1–8 |

Unless noted otherwise, table values are means over seeds. Standard deviations are stored with every mean in `results/results.json`. No statistical tests are reported; the standard deviations are descriptive. Hyperparameters were fixed across the reported experiments and were not selected by a held-out search. Exploratory development runs on the same synthetic generator informed defaults such as `τ_e = 1.0` and `K = 3`.

## 5. Results

### 5.1 Clean capacity

**Table 1.** Mean cosine fidelity after four passes over `N` clean facts (64-dimensional keys and values; mean of 5 seeds).

| Method | N=8 | N=16 | N=32 | N=48 | N=64 | N=96 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Hebbian | 0.953 | 0.893 | 0.827 | 0.760 | 0.717 | 0.634 |
| Delta | 1.000 | 0.999 | 0.985 | 0.925 | 0.842 | 0.638 |
| Surprise Delta | 0.971 | 0.923 | 0.871 | 0.856 | 0.814 | 0.637 |
| Echo | 1.000 | 0.999 | 0.985 | 0.908 | 0.809 | 0.591 |
| Modern Hopfield | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

Echo matches Delta for `N ≤ 32` (both 0.985 at `N = 32`) and trails slightly at higher loads: 0.908 versus 0.925 at `N = 48`, 0.809 versus 0.842 at `N = 64`, and 0.591 versus 0.638 at `N = 96`. The write controller is therefore not a capacity improvement. Its conservative conflict handling costs a small amount of clean fidelity when the matrix is crowded. Hebbian memory decays steadily (0.953 to 0.634). Modern Hopfield stays at 1.000 but stores all `4N` observations as separate patterns rather than a fixed matrix.

Top-1 recall (in `results/tables.md`) is 1.00 for Echo through `N = 32`, 0.99 at `N = 48` and 64, and 0.80 at `N = 96`. Delta stays at 1.00 through `N = 64` and drops to 0.88 at `N = 96`. Hebbian and Modern Hopfield stay at 1.00, which illustrates why top-1 is a coarse metric for dense random values.

### 5.2 Noisy stream

**Table 2.** Noisy stream with 16 facts and 16 presentations per fact (`T = 256`). Each cell is `mean cosine fidelity / mean top-1 recall` over 8 seeds. Higher is better.

| Method | p=0.0 | p=0.2 | p=0.4 | p=0.5 | p=0.6 | p=0.7 | p=0.8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Hebbian | 0.906 / 1.00 | 0.894 / 1.00 | 0.866 / 1.00 | 0.828 / 0.99 | 0.791 / 0.98 | 0.707 / 0.96 | 0.570 / 0.90 |
| Delta | 1.000 / 1.00 | 0.786 / 0.83 | 0.597 / 0.64 | 0.475 / 0.53 | 0.427 / 0.52 | 0.275 / 0.34 | 0.189 / 0.23 |
| Surprise Delta | 0.933 / 1.00 | 0.749 / 0.82 | 0.557 / 0.62 | 0.440 / 0.52 | 0.412 / 0.52 | 0.266 / 0.36 | 0.184 / 0.22 |
| **Echo** | **1.000 / 1.00** | **1.000 / 1.00** | **1.000 / 1.00** | **0.990 / 0.99** | **0.954 / 0.97** | **0.861 / 0.88** | **0.624 / 0.63** |
| Modern Hopfield | 1.000 / 1.00 | 0.990 / 1.00 | 0.961 / 1.00 | 0.922 / 1.00 | 0.878 / 0.99 | 0.782 / 0.98 | 0.629 / 0.92 |

Echo keeps a mean cosine fidelity of 1.000 through `p = 0.4`, 0.990 at `p = 0.5`, and 0.954 at `p = 0.6`. Delta falls to 0.786 already at `p = 0.2` and reaches 0.475 at `p = 0.5`, because each corrupted presentation overwrites the association. Surprise Delta behaves similarly (0.440 at `p = 0.5`): a corrupted value has high error and is accepted, while the key-familiarity check that Echo uses is absent.

Hebbian memory is a strong baseline against zero-mean random noise because it averages observations: 0.866 at `p = 0.4`, 0.828 at `p = 0.5`, and 0.791 at `p = 0.6`. Its fidelity is still lower than Echo's because Hebbian crosstalk already lowers clean fidelity to 0.906 and because corruptions add noise around the true value. Modern Hopfield is stronger than Hebbian here (0.961, 0.922, 0.878 at `p = 0.4, 0.5, 0.6`): its softmax weights concentrate on copies of the queried key and average their stored values. It still mixes corrupted values into the average, and it stores 256 patterns (256 KiB).

Echo's advantage on this benchmark comes from refusing to write a conflicting value at all, not from better averaging. Consistent refinements preserve clean fidelity, and corruptions are rejected. At high corruption (`p = 0.7` and 0.8) Echo also declines: for `p = 0.8`, a fact receives only 3.2 clean presentations on average in its 16 presentations, so a fact whose first write was corrupted may not receive the three consistent clean observations needed to correct it. A likely explanation for the drop is this shortage of clean evidence; we did not measure per-fact correction counts.

### 5.3 Write protection after one transient error

**Table 3.** Fidelity and top-1 recall after clean learning and after one random wrong value per fact (mean of 8 seeds).

| Method | Clean cos / top-1 | After error cos / top-1 |
| --- | ---: | ---: |
| Hebbian | 0.909 / 1.00 | 0.898 / 1.00 |
| Delta | 1.000 / 1.00 | 0.092 / 0.12 |
| Surprise Delta | 0.936 / 1.00 | 0.031 / 0.05 |
| **Echo** | **1.000 / 1.00** | **1.000 / 1.00** |
| Modern Hopfield | 1.000 / 1.00 | 0.987 / 1.00 |

After every fact has been learned cleanly and then receives one wrong value, Echo's fidelity and top-1 recall do not change at the reported precision. The controller rejects each conflicting single observation. Delta is overwritten for nearly every fact: fidelity falls to 0.092 and top-1 to 0.12. Surprise Delta falls even further (0.031) because low-error clean repeats are skipped while high-error wrong values are written. Hebbian and Modern Hopfield stay high under this particular interference (0.898 and 0.987) because they average the new value with the old copies. Averaging helps against a single symmetric error; it does not give clean switching under repeated change, as the drift experiment shows.

### 5.4 Legitimate drift

**Table 4.** New-value fidelity and top-1 recall after `r` consistent updates of every fact (clean learning first; mean of 8 seeds).

| Method | r=1 | r=2 | r=3 | r=4 | r=6 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hebbian | 0.142 / 0.33 | 0.278 / 0.65 | 0.396 / 0.87 | 0.495 / 0.96 | 0.635 / 1.00 |
| Delta | 0.878 / 1.00 | 0.977 / 1.00 | 0.995 / 1.00 | 0.999 / 1.00 | 1.000 / 1.00 |
| Surprise Delta | 0.899 / 1.00 | 0.904 / 1.00 | 0.904 / 1.00 | 0.904 / 1.00 | 0.904 / 1.00 |
| **Echo** | **−0.005 / 0.08** | **−0.005 / 0.08** | **0.880 / 1.00** | **0.976 / 1.00** | **0.999 / 1.00** |
| Modern Hopfield | 0.157 / 0.38 | 0.307 / 0.73 | 0.438 / 0.94 | 0.547 / 1.00 | 0.704 / 1.00 |

Echo holds the old value through round 2. Its new-value cosine is −0.005 and top-1 against the new values is 0.08, close to chance (1/12) for a fixed old output. At round 3, the third consistent vote triggers the override: new-value cosine jumps to 0.880 and top-1 to 1.00. Rounds 4 and 6 refine the new value further (0.976 and 0.999).

Delta adopts new values immediately: 0.878 at round 1, 0.977 at round 2, and 1.000 by round 6. Surprise Delta rises to 0.904 at round 1 and then stays there; in this protocol, later updates do not improve the new value once its error falls below the surprise threshold. Hebbian and Modern Hopfield mix old and new values: new-value cosine rises slowly (Hebbian 0.396 at round 3 and 0.635 at round 6; Modern Hopfield 0.438 and 0.704). Their top-1 recall against the new values can be high even while the retrieved vector is a mixture, another reminder that top-1 is coarse.

Echo's switch is sharp at `K`. It takes two more consistent presentations than Delta before changing, and the new value becomes dominant immediately when the threshold is reached.

### 5.5 Query noise

**Table 5.** Cue-noise retrieval after clean learning (mean of 8 seeds). Cells are `cosine fidelity / top-1 recall`. `σ` is the noise level in `q = (k + σ ε)/‖k + σ ε‖`.

| Method | σ=0.00 | σ=0.25 | σ=0.50 | σ=0.75 | σ=1.00 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hebbian | 0.901 / 1.00 | 0.670 / 0.93 | 0.434 / 0.54 | 0.353 / 0.41 | 0.245 / 0.21 |
| Delta | 1.000 / 1.00 | 0.649 / 0.86 | 0.395 / 0.43 | 0.314 / 0.30 | 0.197 / 0.16 |
| Surprise Delta | 0.930 / 1.00 | 0.657 / 0.91 | 0.410 / 0.48 | 0.334 / 0.37 | 0.221 / 0.20 |
| Echo | 1.000 / 1.00 | 0.649 / 0.86 | 0.395 / 0.43 | 0.314 / 0.30 | 0.197 / 0.16 |
| Modern Hopfield | 1.000 / 1.00 | 0.954 / 0.95 | 0.601 / 0.51 | 0.503 / 0.41 | 0.323 / 0.20 |

Echo's retrieval curve is indistinguishable from Delta's at the reported precision, as expected: the write controller changes which values are stored, not how the linear matrix retrieves. At `σ = 0.5`, Echo and Delta reach 0.395 cosine fidelity, while Hebbian (0.434) and Modern Hopfield (0.601) do better. Modern Hopfield's softmax cleanup is a clear advantage for noisy cues. Echo inherits the limited cue-noise robustness of a linear hetero-associative memory. Combining write protection with attractor cleanup is a natural next step.

### 5.6 Ablation

**Table 6.** Echo variants on the noisy stream at `p = 0.5`, 16 facts and 16 presentations per fact (mean of 8 seeds, same protocol as Section 5.2).

| Variant | Cosine | Top-1 |
| --- | ---: | ---: |
| **Echo (full, K = 3)** | **0.997** | **1.00** |
| Echo, K = 1 | 0.530 | 0.57 |
| Echo, K = 2 | 0.999 | 1.00 |
| Echo, K = 5 | 0.982 | 0.99 |
| Echo, K = never | 0.476 | 0.51 |
| Echo, no consistent refinement | 0.911 | 1.00 |
| Echo, one candidate slot | 0.867 | 0.88 |

Each component matters on this benchmark:

- **`K = 1`** accepts the first conflicting value, like Delta, and loses protection (0.530).
- **`K = never`** never overrides. If a fact's first write is corrupted, later clean observations are conflicts and can never replace it. At `p = 0.5`, roughly half of first writes are expected to be corrupted, consistent with the observed 0.476 fidelity and 0.51 top-1. The override is necessary for plasticity.
- **`K = 2` and `K = 5`** both work well here (0.999 and 0.982). `K` trades protection against responsiveness. `K = 3` is the default choice for a margin between one-off errors and repeated evidence, not because it is uniquely optimal on this stream. A larger `K` would need more clean repeats to repair an initially bad write and would slow legitimate change.
- **No consistent refinement** keeps top-1 at 1.00 but reduces fidelity to 0.911; repeated consistent observations are doing real work on the matrix even when no conflict is present.
- **One candidate slot** reduces fidelity to 0.867 (top-1 0.88). A single slot lets stray conflicting values evict the accumulating candidate before it reaches `K` votes. Keeping a small candidate list improves evidence accumulation.

## 6. Limitations and threats to validity

**Synthetic scale.** All experiments use 64-dimensional dense random unit vectors, at most 96 facts, and repeated presentations. Real memory streams may have correlated keys and values, different distance distributions, and far more facts. The thresholds `τ_e`, `τ_match`, and `τ_c` depend on those distributions. Correlated keys could make prototype matching ambiguous or cause false conflicts; this was not tested.

**Memory growth.** Echo is not a fixed-size fast-weight memory. The associative matrix is fixed (`4,096` values for 64 × 64), but the controller stores one key prototype per known fact and up to `C` candidate vectors per pending conflict. At 16 facts the measured mean is 47.9 KiB and the worst case is 64 KiB, versus 32 KiB for Delta. Prototype lookup is a linear scan in the current implementation. Approximate nearest-neighbor search, hashing, or a bounded prototype cache would be needed for large streams.

**Consistent poisoning.** If an adversary repeats one false value `K` times, Echo will override the true memory. The rule raises the number of poisoned observations needed from 1 to `K`; it does not authenticate the source or detect a coordinated poisoning campaign. An honest stream that keeps presenting the old value slows an attack because consistent observations clear pending candidates, but a determined adversary can supply all `K` false observations. Trust, provenance, and authentication are out of scope.

**Initial corruption.** The first observation of an unfamiliar key is always written. If it is corrupted and never followed by enough clean observations to reach `K`, the error remains. The `K = never` ablation and the high-`p` noisy-stream results show this failure mode. A confirmation delay for first writes would trade one-shot learning for robustness; we did not test that variant.

**Noisy cues.** Echo's linear retrieval inherits Delta's limited cue-noise robustness (Section 5.5) and does not recover as well as Modern Hopfield. Write protection and retrieval cleanup are separate concerns.

**Baselines and tuning.** Hebbian, Delta, Surprise Delta, and Modern Hopfield baselines use fixed, simple hyperparameters (`η = 1`, β = 16, threshold 0.75) and were not tuned. A different Modern Hopfield temperature, a gated Hebbian rule, or a modified surprise threshold could shift the comparisons. In particular, Hebbian memory already resists zero-mean random noise; Echo's advantage over it is in fidelity at moderate-to-high corruption and clean switching under drift, not in simplicity or memory footprint.

**Statistical scope.** Results are means over 5 or 8 seeds from a small synthetic generator. We report standard deviations in `results/results.json` but no confidence intervals or hypothesis tests. The same streams are used across methods within a seed, which reduces variance in comparisons, but the seed count is small. Hyperparameter defaults were informed by exploratory runs on the same generator; there is no held-out validation set. This is a prototype report, not a preregistered benchmark.

**What is new.** The delta rule, fast weights, surprise-gated updates, and modern Hopfield networks are prior work. Echo's specific contribution is the familiar-key conflict gate with candidate evidence and a `K`-vote override, plus an open, reproducible benchmark and reference implementation. We make no claim that this combination has not appeared in unpublished or unsearched work, and no claim of state-of-the-art performance.

## 7. Conclusion and future work

Echo is a small, interpretable write policy for associative memory. It separates two problems that a plain delta rule conflates: recalling stored facts and deciding when a new observation deserves to overwrite them. On synthetic streams, the rule rejects transient corruptions, keeps high fidelity under random corruption, and still switches cleanly after `K` consistent updates. The price is a short confirmation delay for real change, a growing controller, a small loss of clean capacity at high load, and no improvement in noisy-cue retrieval.

Natural next steps are:

- **Real embeddings.** Test Echo on language-model embedding streams and actual knowledge updates, where keys are correlated and corruptions may be structured rather than random.
- **Controlled poisoning and authentication.** Combine the `K`-vote rule with provenance, trust scores, or cryptographic attestation of write sources, and evaluate adaptive adversaries.
- **Adaptive thresholds.** Learn or calibrate `τ_e`, `τ_match`, and `K` from stream statistics instead of fixing them for unit-normalized values.
- **Scalable controller.** Replace the linear prototype scan and unbounded candidate store with approximate lookup and bounded buffers.
- **Hybrid retrieval.** Pair the write-protected delta core with a modern Hopfield cleanup step or a second retrieval stage for noisy cues.
- **Delayed first writes.** Test a confirmation rule for unfamiliar keys to address initial corruption.

## Reproducibility statement

The repository contains the full engine (`src/memory.js`), experiment runners (`src/experiments.js`), generated results (`results/results.json`, `results/tables.md`), tests (`npm test`, 19 tests with `node:test`), a browser lab (`npm run demo`), and this report. `npm run experiments` regenerates every number in about four seconds on the test machine (Node 26.13.0). Given the fixed seeds, the numeric results are deterministic; only the date and runtime fields in the results metadata change between runs. The browser lab uses the same `EchoMemory` and `DeltaMemory` classes as the benchmark, with one-hot answer codes for readable heatmaps.

## References

- A. Behrouz, P. Zhong, V. Mirrokni. [Titans: Learning to Memorize at Test Time](https://arxiv.org/abs/2501.00663). arXiv:2501.00663, 2025.
- J. L. McClelland, B. L. McNaughton, R. C. O'Reilly. Why there are complementary learning systems in the hippocampus and neocortex: Insights from the successes and failures of connectionist models of learning and memory. *Psychological Review* 102(3):419–457, 1995.
- H. Ramsauer, B. Schäfl, J. Lehner, P. Seidl, M. Widrich, T. Adler, L. Gruber, M. Holzleitner, M. Pavlović, G. K. Sandve, V. Greiff, D. Kreil, M. Kopp, G. Klambauer, J. Brandstetter, S. Hochreiter. [Hopfield Networks is All You Need](https://arxiv.org/abs/2008.02217). ICLR, 2021.
- I. Schlag, K. Irie, J. Schmidhuber. [Linear Transformers Are Secretly Fast Weight Programmers](https://arxiv.org/abs/2102.11174). ICML 2021, PMLR 139:9355–9366.
- B. Widrow, M. E. Hoff. Adaptive switching circuits. *IRE WESCON Convention Record*, Part 4:96–104, 1960.

## Appendix: demonstration details

The browser lab uses 12 country→capital pairs, 48-dimensional seeded keys, and 12-dimensional one-hot values. It trains `EchoMemory` and `DeltaMemory` for four shuffled passes. Each click of "Inject transient noise" presents one wrong answer per fact, with a different wrong answer for each fact and noise round, so no wrong candidate can collect three votes. In the "Change a belief" drill, both memories learn the 12 facts cleanly; each click presents the selected conflicting answer for the selected fact. Echo returns `reject` with vote counts 1 and 2, then `override` on click 3, after which its prediction changes from Colombo to Tokyo (for the default Sri Lanka example); Delta changes its prediction on click 1. The lab is illustrative and is not part of the measured results above.

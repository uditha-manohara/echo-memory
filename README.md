# Echo

**A memory that knows when not to learn.**

Echo is a small associative memory for streaming facts. It rejects corrupted updates that arrive once, and it still changes its mind when new evidence repeats.

This is an independent research prototype: a preprint-style paper, reproducible experiments, tests, and an interactive browser lab. It has no runtime dependencies.

> Status: not peer reviewed. See [Scope and prior art](#scope-and-prior-art) and [Limitations](#limitations).

## Results at a glance

Synthetic stream: 64-dimensional unit keys and values, 16 facts, 8 seeds. Metric: mean cosine similarity between the memory output and the true value vector (higher is better).

| Method | 40% random corruption | 50% random corruption | 60% random corruption |
| --- | ---: | ---: | ---: |
| **Echo** | **1.000** | **0.990** | **0.954** |
| Modern Hopfield | 0.961 | 0.922 | 0.878 |
| Hebbian | 0.866 | 0.828 | 0.791 |
| Delta | 0.597 | 0.475 | 0.427 |
| Surprise Delta | 0.557 | 0.440 | 0.412 |

Other findings:

- **One transient error per fact.** Echo keeps 1.000 fidelity (top-1 1.00). Delta falls to 0.092 (top-1 0.12); Surprise Delta falls to 0.031.
- **Legitimate change.** Echo still holds the old value after 2 consistent updates (new-value cosine −0.005). It adopts the new value at update 3 (cosine 0.880, top-1 1.00) and reaches 0.999 by update 6.
- **Memory.** At 16 facts and 256 observations, Echo uses about 47.9 KiB on average (worst case 64 KiB). Delta and Hebbian use 32 KiB. Modern Hopfield uses 256 KiB because it stores the stream.

Full tables: [`results/tables.md`](results/tables.md). Paper: [`PAPER.md`](PAPER.md).

## Quick start

Requires Node.js 22 or newer. Tested on Node 26.13.0.

```bash
git clone https://github.com/uditha-manohara/echo-memory.git
cd echo-memory

npm test              # 19 tests, no dependencies
npm run experiments   # rebuilds results/results.json and results/tables.md (~4 s)
npm run demo          # browser lab at http://127.0.0.1:4340
```

There is no `npm install` step. The code uses only the Node standard library and plain browser JavaScript.

Use a different demo port with `DEMO_PORT=4341 npm run demo`. Run `npm run check` to syntax-check all source files.

## Browser lab

`npm run demo` starts a local page with two experiments that use the same `EchoMemory` and `DeltaMemory` classes as the benchmark:

1. **Noisy stream.** Learn 12 country→capital facts. Each click sends one fresh wrong answer per fact into both memories. Watch Echo hold at 12/12 while Delta drops to 0/12, and watch only Delta's memory matrix change.
2. **Change a belief.** Pick a fact and a conflicting new answer. Echo holds for the first two updates and accepts on the third. Delta overwrites on the first.

The results section renders charts directly from `results/results.json`. The page has no build step, no external fonts, and no analytics.

## Use as a library

```js
import { EchoMemory } from './src/memory.js';

const memory = new EchoMemory({ keyDim: 64, valueDim: 64 });

memory.observe(key, value);      // { action: 'write', error, keyIndex }
const retrieved = memory.retrieve(query); // Float64Array(64)

memory.observe(key, conflicting); // { action: 'reject', votes: 1 }
memory.observe(key, conflicting); // { action: 'reject', votes: 2 }
memory.observe(key, conflicting); // { action: 'override', votes: 3 }
```

Keys and values are real vectors (`Float64Array`). Echo normalizes them internally. The returned action is one of `write`, `refine`, `skip`, `reject`, or `override`.

Main options (defaults):

| Option | Default | Meaning |
| --- | ---: | --- |
| `keyDim`, `valueDim` | required | Vector sizes. |
| `eta` | `1` | Delta-rule write rate. |
| `refineEta` | `1` | Update rate when a familiar key agrees with memory. |
| `conflictThreshold` | `1.0` | Error above this counts as a conflict for a familiar key. Suitable for unit-normalized values. |
| `matchThreshold` | `0.8` | Key cosine similarity needed to treat a key as familiar. |
| `confirmations` | `3` | Consistent votes needed to override a familiar belief (`K`). |
| `confirmationThreshold` | `0.9` | Cosine similarity at which two conflicting values count as the same candidate. |
| `maxCandidates` | `3` | Candidate value slots kept per familiar key. |

`src/memory.js` also exports `HebbianMemory`, `DeltaMemory`, `SurpriseDeltaMemory`, and `ModernHopfieldMemory`.

## How it works

Echo keeps a delta-rule fast-weight matrix `M`:

```text
prediction = M k
error      = ‖v − M k‖
update     = M ← M + η (v − M k) kᵀ
```

Delta alone writes every observation. One bad observation overwrites a known fact.

Echo adds a write controller with three rules:

1. **New key:** write once and remember the key as familiar.
2. **Familiar key, value agrees with memory** (`error ≤ conflictThreshold`): refine the memory. Clear pending conflict candidates.
3. **Familiar key, value conflicts with memory:** do not change `M`. Record the candidate value and count consistent votes. If one candidate reaches `K = 3` votes, commit it and clear the candidates. Otherwise reject the update.

A random wrong value rarely repeats exactly, so its votes scatter and never reach `K`. A real new value repeats and is accepted after `K` consistent observations.

The controller stores one key prototype per known fact and a few candidate vectors for pending conflicts. The associative matrix stays the same size; the controller grows with the number of facts. This is a deliberate trade-off, not a pure fixed-size fast-weight memory.

## Experiments

Run `npm run experiments`. All seeds are fixed. The script writes `results/results.json` (means and standard deviations) and `results/tables.md`.

| Experiment | Setup | What it measures |
| --- | --- | --- |
| Clean capacity | 16–96 facts, 4 passes, 5 seeds | Fidelity as load grows. |
| Noisy stream | 16 facts, 16 presentations each, random corruption rate 0–0.8, 8 seeds | Robustness to transient wrong values. |
| Write protection | Clean learning, then one wrong value per fact, 8 seeds | Single-error overwrite resistance. |
| Legitimate drift | Clean learning, then a new value for every fact once per round, 8 seeds | Clean switching when evidence repeats. |
| Query noise | Clean learning, then noisy cues (σ = 0–1), 8 seeds | Content-addressable recall from imperfect cues. |
| Ablation | 50% corruption, `K` ∈ {1, 2, 3, 5, never}, no refinement, one candidate slot, 8 seeds | Which parts of Echo matter. |

Baselines:

- **Hebbian:** every observation adds `v kᵀ`.
- **Delta:** every observation applies the delta rule.
- **Surprise Delta:** delta rule that skips writes with error ≤ 0.75 (a simplified surprise gate in the spirit of Titans).
- **Modern Hopfield:** stores every observed pair and retrieves with softmax attention (`β = 16`).

All experiments use dense random unit vectors. The browser lab uses one-hot answer codes so its heatmaps are easy to read; it calls the same engine.

## Scope and prior art

Echo does **not** claim the delta rule, fast weights, surprise-gated memory, or modern Hopfield networks. Those are prior work:

- Schlag, Irie & Schmidhuber, *Linear Transformers Are Secretly Fast Weight Programmers* (ICML 2021): delta-rule fast weights.
- Ramsauer et al., *Hopfield Networks is All You Need* (ICLR 2021): modern Hopfield retrieval.
- Behrouz, Zhong & Mirrokni, *Titans: Learning to Memorize at Test Time* (2025): surprise-based test-time memory.
- McClelland, McNaughton & O'Reilly (1995): complementary learning systems, a conceptual inspiration for separating a fast memory from a slower controller.

Echo's contribution is small and specific: a **write-protection rule with a consistency override** around a delta-rule memory, plus a reproducible mini-benchmark that compares it with standard baselines and tests its limits. The paper states plainly what the data does and does not support.

## Limitations

- **K-consistent poisoning still works.** An adversary who can repeat a false value `K` times can flip a fact. Echo raises the cost from one write to `K` consistent writes; it does not authenticate values or prevent collusion.
- **First writes are unprotected.** If a fact's first observation is corrupted and never followed by `K` clean observations, the error persists. The ablation with `K = never` shows this failure mode.
- **The controller grows with facts.** Key prototypes and candidate values cost memory. Worst case at 16 facts is 8,192 Float64 values (64 KiB) versus 4,096 (32 KiB) for the plain delta matrix.
- **Noisy cues are a weak point.** After clean learning, Echo has the same retrieval curve as Delta under cue noise (0.395 cosine at σ = 0.5) and does not recover as well as Modern Hopfield (0.601).
- **High-load capacity drops slightly.** At 48 facts Echo reaches 0.908 cosine versus 0.925 for Delta; at 96 facts, 0.591 versus 0.638. The conservative policy costs some clean fidelity at high load.
- **Thresholds assume unit values.** `conflictThreshold = 1.0` separates a random unrelated unit vector (error ≈ √2 = 1.414) from typical crosstalk with 64-dimensional values. Other value distributions need calibration.
- **Synthetic benchmark only.** These are dense random 64-dimensional vectors, not language-model embeddings or real corpora. Hyperparameters were not tuned per method, and no statistical tests are reported; standard deviations are descriptive.
- **Not peer reviewed.** This is a self-contained prototype and report.

## Project structure

```text
echo-memory/
  src/
    memory.js          core memory engines (zero dependencies, works in Node and browser)
    experiments.js     deterministic experiment runners and metrics
    server.js          static demo server
  public/
    index.html         browser lab
    app.js             lab logic and SVG charts
    styles.css         page styles
    favicon.svg
  scripts/
    run-experiments.js writes results/results.json and results/tables.md
    demo.js            starts the demo on port 4340 (or DEMO_PORT)
  test/
    memory.test.js     engine behavior, write protection, overrides
    experiments.test.js benchmark runners and sanity checks
  results/
    results.json       all means and standard deviations
    tables.md          generated tables
  PAPER.md             preprint-style technical report
  README.md
  CITATION.cff         citation metadata
  LICENSE              MIT
```

## Citation

```bibtex
@misc{prasad2026echo,
  author       = {Uditha Manohara Prasad},
  title        = {Echo: Write-Protected Associative Memory for Streaming Facts},
  year         = {2026},
  howpublished = {\url{https://github.com/uditha-manohara/echo-memory}},
  note         = {Independent research prototype, not peer reviewed}
}
```

## References

- I. Schlag, K. Irie, J. Schmidhuber. [Linear Transformers Are Secretly Fast Weight Programmers](https://arxiv.org/abs/2102.11174). ICML 2021.
- H. Ramsauer et al. [Hopfield Networks is All You Need](https://arxiv.org/abs/2008.02217). ICLR 2021.
- A. Behrouz, P. Zhong, V. Mirrokni. [Titans: Learning to Memorize at Test Time](https://arxiv.org/abs/2501.00663). arXiv:2501.00663, 2025.
- J. L. McClelland, B. L. McNaughton, R. C. O'Reilly. Why there are complementary learning systems in the hippocampus and neocortex. *Psychological Review* 102(3):419–457, 1995.

## License and credit

MIT License. See [`LICENSE`](LICENSE).

Built by Uditha Manohara Prasad. If you find an error, open an issue.

// Run every Echo experiment and write results/results.json + results/tables.md.
// Usage: npm run experiments

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { METHODS, runAllExperiments } from '../src/experiments.js';

const scriptDir = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(scriptDir, '..');
const resultsDir = path.join(root, 'results');

const f = (value, digits = 3) => Number(value).toFixed(digits);
const cosCell = (stat, digits = 3) => f(stat.mean, digits);
const pairCell = (cos, top1) => `${f(cos.mean, 3)} / ${f(top1.mean, 2)}`;

function markdownTable(header, rows) {
  const lines = [];
  lines.push(`| ${header.join(' | ')} |`);
  lines.push(`| ${header.map((_, index) => (index === 0 ? '---' : '---:')).join(' | ')} |`);
  for (const row of rows) lines.push(`| ${row.join(' | ')} |`);
  return lines.join('\n');
}

function buildTables(results) {
  const out = [];
  out.push('# Echo Memory — Experimental Results');
  out.push('');
  out.push(`Generated on ${results.meta.date} with Node ${results.meta.node}. Runtime: ${results.meta.runtimeMs} ms.`);
  out.push('');
  out.push('All values are means over the listed seeds. Standard deviations are in `results/results.json`.');
  out.push('A cell marked `cos / top-1` shows mean cosine similarity to the true value vector, then top-1 nearest-value recall.');

  // 1. Capacity
  const cap = results.capacity;
  out.push('');
  out.push('## 1. Clean capacity — mean cosine similarity');
  out.push('');
  out.push(`Config: keyDim=${cap.config.keyDim}, valueDim=${cap.config.valueDim}, reps=${cap.config.reps}, seeds=${cap.config.seeds.join(', ')}.`);
  out.push('');
  out.push(markdownTable(
    ['Method', ...cap.ns.map((n) => `N=${n}`)],
    METHODS.map((m) => [m, ...cap.ns.map((_, i) => cosCell(cap.series[m].cosine[i]))]),
  ));
  out.push('');
  out.push('Top-1 recall:');
  out.push('');
  out.push(markdownTable(
    ['Method', ...cap.ns.map((n) => `N=${n}`)],
    METHODS.map((m) => [m, ...cap.ns.map((_, i) => cosCell(cap.series[m].top1[i], 2))]),
  ));

  // 2. Noise stream
  const noise = results.noise;
  out.push('');
  out.push('## 2. Noisy stream — cos / top-1 by corruption rate');
  out.push('');
  out.push(`Config: nFacts=${noise.config.nFacts}, keyDim=${noise.config.keyDim}, valueDim=${noise.config.valueDim}, reps=${noise.config.reps}, seeds=${noise.config.seeds.join(', ')}.`);
  out.push(`Corruption: ${noise.config.corruption}.`);
  out.push('');
  out.push(markdownTable(
    ['Method', ...noise.rates.map((p) => `p=${p.toFixed(1)}`)],
    METHODS.map((m) => [m, ...noise.rates.map((_, i) => pairCell(noise.series[m].cosine[i], noise.series[m].top1[i]))]),
  ));
  out.push('');
  const storageIndex = noise.rates.indexOf(0.5);
  if (storageIndex !== -1) {
    out.push('Memory footprint at the end of the p = 0.5 stream (mean over seeds):');
    out.push('');
    out.push(markdownTable(
      ['Method', 'Float64 values', 'Approx. KiB'],
      METHODS.map((m) => {
        const mean = noise.storageFloats[m][storageIndex].mean;
        return [m, f(mean, 0), f((mean * 8) / 1024, 1)];
      }),
    ));
  }

  // 3a. Protection
  const prot = results.protection;
  out.push('');
  out.push('## 3a. Write protection — cos / top-1 before and after one transient error per fact');
  out.push('');
  out.push(`Config: nFacts=${prot.config.nFacts}, reps=${prot.config.reps}, seeds=${prot.config.seeds.join(', ')}. Interference: ${prot.config.interference}.`);
  out.push('');
  out.push(markdownTable(
    ['Method', 'Clean cos / top-1', 'After error cos / top-1'],
    METHODS.map((m) => [
      m,
      pairCell(prot.series[m].clean.cosine, prot.series[m].clean.top1),
      pairCell(prot.series[m].afterError.cosine, prot.series[m].afterError.top1),
    ]),
  ));

  // 3b. Drift
  const drift = results.drift;
  out.push('');
  out.push('## 3b. Legitimate drift — cos / top-1 against new values after r consistent updates');
  out.push('');
  out.push(`Config: nFacts=${drift.config.nFacts}, reps=${drift.config.reps}, rounds=${drift.config.rounds}, seeds=${drift.config.seeds.join(', ')}.`);
  out.push('');
  out.push(markdownTable(
    ['Method', ...drift.checkpoints.map((r) => `r=${r}`)],
    METHODS.map((m) => [m, ...drift.checkpoints.map((_, i) => pairCell(drift.series[m].cosine[i], drift.series[m].top1[i]))]),
  ));

  // 4. Query noise
  const query = results.queryNoise;
  out.push('');
  out.push('## 4. Query noise — cos / top-1 after clean learning');
  out.push('');
  out.push(`Config: nFacts=${query.config.nFacts}, reps=${query.config.reps}, seeds=${query.config.seeds.join(', ')}.`);
  out.push('');
  out.push(markdownTable(
    ['Method', ...query.noises.map((s) => `noise=${s.toFixed(2)}`)],
    METHODS.map((m) => [m, ...query.noises.map((_, i) => pairCell(query.series[m].cosine[i], query.series[m].top1[i]))]),
  ));

  // 5. Ablation
  const abl = results.ablation;
  out.push('');
  out.push('## 5. Ablation at p = 0.5');
  out.push('');
  out.push(`Config: noise=${abl.config.noise}, nFacts=${abl.config.nFacts}, reps=${abl.config.reps}, seeds=${abl.config.seeds.join(', ')}.`);
  out.push('');
  out.push(markdownTable(
    ['Variant', 'Cosine', 'Top-1'],
    abl.variants.map((v) => [v.label, f(abl.series[v.id].cosine.mean, 3), f(abl.series[v.id].top1.mean, 2)]),
  ));

  out.push('');
  return out.join('\n');
}

const results = runAllExperiments();
fs.mkdirSync(resultsDir, { recursive: true });
fs.writeFileSync(path.join(resultsDir, 'results.json'), `${JSON.stringify(results, null, 2)}\n`);
const tables = buildTables(results);
fs.writeFileSync(path.join(resultsDir, 'tables.md'), `${tables}\n`);

console.log(`Wrote ${path.join('results', 'results.json')}`);
console.log(`Wrote ${path.join('results', 'tables.md')}`);
console.log(`Runtime: ${results.meta.runtimeMs} ms`);
console.log('');
const n = results.noise;
const i04 = n.rates.indexOf(0.4);
const i05 = n.rates.indexOf(0.5);
const i06 = n.rates.indexOf(0.6);
console.log('Key numbers (mean cosine similarity on noisy stream):');
for (const method of METHODS) {
  console.log(
    `  ${method.padEnd(15)} p=0.4: ${f(n.series[method].cosine[i04].mean, 3)}   p=0.5: ${f(n.series[method].cosine[i05].mean, 3)}   p=0.6: ${f(n.series[method].cosine[i06].mean, 3)}`,
  );
}

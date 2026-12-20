// Node.js 24, no packages. Input data adapted from Kachamba, Eid and Gobakken (2016),
// table A1, https://doi.org/10.3390/f7020038, © the authors, CC BY 4.0.
// Charles C. Phiri, XQ Labs. From a Greener Canopy to a Carbon Estimate (18 December 2026).
// The source repository is private. This Journal version adds refit results by reserve.
// Methods and interpretation: Hyperlocal Calibration of Forest Carbon Estimates from Remote Imagery.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

const sum = (a: number[]) => a.reduce((total, x) => total + x, 0);
const mean = (a: number[]) => sum(a) / a.length;
const rms = (a: number[]) => Math.sqrt(mean(a.map(x => x * x)));
const round = (x: number) => Number(x.toFixed(1));

// The woody carbon stock is constant. The whole apparent change is an error.
const phases = Array.from({ length: 23 }, (_, j) => 0.50 - 0.20 * Math.cos(2 * Math.PI * j / 23));
const proxy = (index: number) => 0.47 * (100 * index - 5);
const timing = [-2, -1, 0, 1, 2].map(k => {
  const changes = phases.map((start, j) => proxy(phases[(j + k + phases.length) % phases.length]) - proxy(start));
  const maximum = Math.max(...changes.map(Math.abs));
  const error = rms(changes);
  const gains = changes.filter(v => v > 1).length;
  const losses = changes.filter(v => v < -1).length;
  const amplitude = 18.8 * Math.abs(Math.sin(Math.PI * k / phases.length));
  assert(Math.abs(mean(changes)) < 1e-12);
  assert(Math.abs(error - amplitude / Math.sqrt(2)) < 1e-12);
  assert.equal(maximum.toFixed(3), ['0.000', '2.554', '5.060'][Math.abs(k)]);
  assert.equal(gains, [0, 9, 10][Math.abs(k)]);
  assert.equal(losses, gains);
  return { days: 16 * k, maximum, rmse: error, gains, losses, changes };
});

const [header, ...lines] = readFileSync(new URL('./trees.csv', import.meta.url), 'utf8').trim().split(/\r?\n/);
assert.equal(header, 'reserve,diameter_cm,height_m,dry_biomass_kg');
const trees = lines.map((line, i) => {
  const [site, ...values] = line.split(',');
  assert.equal(values.length, 3);
  const [diameter, height, mass] = values.map(Number);
  assert([diameter, height, mass].every(x => x > 0 && Number.isFinite(x)));
  return { row: i + 1, site, diameter, height, mass };
});
type Tree = typeof trees[number];
const sites = ['A', 'B', 'C', 'D'];
assert.equal(trees.length, 74);
assert.deepEqual(sites.map(site => trees.filter(t => t.site === site).length), [20, 18, 18, 18]);
assert.equal(round(sum(trees.map(t => t.mass))), 91739.5);

function fit(training: Tree[], includeHeight: boolean) {
  const logD = training.map(t => Math.log(t.diameter));
  const logH = training.map(t => Math.log(t.height));
  const logB = training.map(t => Math.log(t.mass));
  const centre = (x: number[]) => {
    const average = mean(x);
    return x.map(v => v - average);
  };
  const d = centre(logD), h = centre(logH), y = centre(logB);
  const dot = (x: number[], z: number[]) => sum(x.map((v, i) => v * z[i]));
  // Solve the centred normal equations. The diameter-only fit fixes c to zero.
  const dd = dot(d, d), dh = dot(d, h), hh = dot(h, h), dy = dot(d, y), hy = dot(h, y);
  assert(dd > 0 && (!includeHeight || dd * hh > dh ** 2));
  const c = includeHeight ? (hy * dd - dy * dh) / (dd * hh - dh ** 2) : 0;
  const b = (dy - c * dh) / dd;
  const a = mean(logB) - b * mean(logD) - c * mean(logH);
  const smear = mean(logB.map((v, i) => Math.exp(v - a - b * logD[i] - c * logH[i])));
  return { a, b, c, smear };
}

function predict(model: ReturnType<typeof fit>, tree: Tree) {
  return model.smear * Math.exp(model.a) * tree.diameter ** model.b * tree.height ** model.c;
}

function errors(values: number[]) {
  return { rmse: rms(values), bias: mean(values), mae: mean(values.map(Math.abs)) };
}

function crossValidate(sample: Tree[]) {
  return sites.map(held => {
    const training = sample.filter(t => t.site !== held);
    const diameter = fit(training, false);
    const withHeight = fit(training, true);
    const predictions = sample.filter(t => t.site === held).map(t => ({
      ...t, diameterOnly: predict(diameter, t), withHeight: predict(withHeight, t), exponent: withHeight.c,
    }));
    return { held, trainingSize: training.length, diameter, withHeight, predictions };
  });
}

type Result = ReturnType<typeof crossValidate>[number]['predictions'][number];

function summary(rows: Result[]) {
  const d = rows.map(t => t.diameterOnly - t.mass);
  const h = rows.map(t => t.withHeight - t.mass);
  const improved = h.filter((e, i) => Math.abs(e) < Math.abs(d[i])).length;
  const reduction = 100 * (1 - rms(h) / rms(d));
  return { n: rows.length, diameter: errors(d), withHeight: errors(h), improved, reduction };
}

const folds = crossValidate(trees);
const held = folds.flatMap(f => f.predictions);
const perSite = folds.map(f => ({ site: f.held, ...summary(f.predictions) }));
const pooled = summary(held);
assert.deepEqual([...perSite, pooled].map(s => [round(s.diameter.rmse), round(s.withHeight.rmse), s.improved]),
  [[1143.3, 614.8, 15], [742.2, 573.0, 11], [247.2, 173.1, 8], [259.7, 173.8, 7], [720.1, 443.5, 41]]);
assert.deepEqual([pooled.diameter.bias, pooled.withHeight.bias, pooled.diameter.mae, pooled.withHeight.mae,
  pooled.reduction].map(round), [45.9, 33.8, 277.3, 197.9, 38.4]);
const pair = held.filter(t => t.site === 'D' && t.diameter === 32);
assert.deepEqual(pair.map(t => [t.mass, round(t.diameterOnly), round(t.withHeight)]),
  [[867.6, 621.1, 721.9], [445.9, 621.1, 647.4]]);

const largest = held.reduce((a, b) => a.diameter > b.diameter ? a : b);
const shares = [100 * (largest.diameterOnly - largest.mass) ** 2 / (pooled.n * pooled.diameter.rmse ** 2),
  100 * (largest.withHeight - largest.mass) ** 2 / (pooled.n * pooled.withHeight.rmse ** 2)];
assert.deepEqual(shares.map(round), [62, 43.7]);
// Remove the tree from every fit as well as from the held-out outcomes.
const refitted = crossValidate(trees.filter(t => t.row !== largest.row));
const refitPerSite = refitted.map(f => ({ site: f.held, ...summary(f.predictions) }));
const refit = summary(refitted.flatMap(f => f.predictions));
assert.deepEqual([refit.diameter.rmse, refit.withHeight.rmse, refit.reduction].map(round), [447.8, 350.6, 21.7]);

// Alter only the test height, using the same fitted coefficients as the main analysis.
const sensitivity = [0.9, 1, 1.1, 1.2, 1.4].map(q => ({
  q, ...errors(held.map(t => t.withHeight * q ** t.exponent - t.mass)),
}));
assert.deepEqual(sensitivity.map(s => [round(s.rmse), round(s.bias)]),
  [[411.8, -41.9], [443.5, 33.8], [512.3, 106.8], [603.0, 177.5], [813.0, 312.8]]);

console.log(JSON.stringify({ phases, timing, perSite, pooled, largestRow: largest.row,
  squaredErrorSharesPercent: shares, refit, refitPerSite, sensitivity, folds }, null, 2));

// “Just Add a Human” · Journal experiment · Charles C. Phiri, XQ Labs.
// Run with Node.js 24. The cases are constructed and require no external data.
import assert from 'node:assert/strict';

// All widths and offsets are integer tenths of a millimetre. In each pair
// the first box fits and the second is too wide. No sampling or telemetry.
const pairs = [
  { id: 'A', scanner: 996, reference: [995, 1001], bench: [995, 1002] },
  { id: 'B', scanner: 998, reference: [998, 1001], bench: [998, 1002] },
  { id: 'C', scanner: 1000, reference: [999, 1001], bench: [1000, 1000] },
  { id: 'D', scanner: 1001, reference: [998, 1002], bench: [998, 1002] },
  { id: 'E', scanner: 1002, reference: [1000, 1001], bench: [1000, 1000] },
  { id: 'F', scanner: 1004, reference: [999, 1004], bench: [998, 1004] },
] as const;

const initialPolicy = {
  evidence: false, authority: false, pause: false, all: false,
  offset: 0, releaseCost: 1, holdCost: 0.5,
};

function classify(scanner: number, bench: number, policy: typeof initialPolicy) {
  const initial = scanner <= 1000 ? 'Release' : 'Reject';
  const routed = policy.all || Math.abs(scanner - 1000) <= 2;
  const reading = routed && policy.evidence ? bench + policy.offset : null;
  const verdict = reading === null ? null
    : reading + 1 <= 1000 ? 'Release' : reading - 1 > 1000 ? 'Reject' : null;
  const usable = verdict && (policy.authority || verdict === initial);
  const action = usable ? verdict : routed && policy.pause ? 'Hold' : initial;
  return { initial, routed, reading, action, verdict };
}

function analyseReview(policy: typeof initialPolicy) {
  const rows = pairs.flatMap(pair => pair.reference.map((width, i) => {
    // The reference belongs to the audit. Never pass it as an input to the policy.
    const decision = classify(pair.scanner, pair.bench[i], policy);
    const expected = width <= 1000 ? 'Release' : 'Reject';
    const wasWrong = decision.initial !== expected;
    const effect = decision.action === 'Hold' ? 'Pending'
      : decision.action === expected ? wasWrong ? 'Fixed' : 'Correct'
      : wasWrong ? 'Missed' : 'Added';
    return { id: pair.id + (i + 1), width, scanner: pair.scanner, ...decision, effect };
  }));
  const routed = rows.filter(r => r.routed).length;
  const holds = rows.filter(r => r.action === 'Hold').length;
  const decided = rows.length - holds;
  const releases = rows.filter(r => r.action === 'Release' && r.width > 1000).length;
  const rejects = rows.filter(r => r.action === 'Reject' && r.width <= 1000).length;
  const loss = releases * policy.releaseCost + rejects + holds * policy.holdCost;
  const scannerLoss = rows.reduce((sum, r) => sum + (r.initial === 'Release'
    ? r.width > 1000 ? policy.releaseCost : 0
    : r.width <= 1000 ? 1 : 0), 0);
  return { rows, routed, holds, decided, releases, rejects, loss, scannerLoss };
}

const review = { ...initialPolicy, evidence: true, authority: true };
const scenarios: [string, typeof initialPolicy][] = [
  ['Scanner alone', initialPolicy],
  ['Bench only', { ...initialPolicy, evidence: true }],
  ['Authority only', { ...initialPolicy, authority: true }],
  ['Bench and authority', review],
  ['Add a pause', { ...review, pause: true }],
  ['Review all twelve', { ...review, all: true }],
  ['Review all with a pause', { ...review, all: true, pause: true }],
  ['Hold all twelve', { ...initialPolicy, all: true, pause: true }],
  ['Bench reads 0.2 mm low', { ...review, offset: -2, releaseCost: 3 }],
];
const cases = scenarios.map(([name, policy]) => {
  const { rows, routed, holds, decided, releases, rejects, loss, scannerLoss } = analyseReview(policy);
  const ids = (effect: string) => rows.filter(row => row.effect === effect).map(row => row.id);
  return { name, routed, decided, holds, falseReleases: releases, falseRejections: rejects,
    errors: releases + rejects, errorRate: decided ? (releases + rejects) / decided : null,
    scannerLoss, loss, fixed: ids('Fixed'), introduced: ids('Added'), missed: ids('Missed') };
});
assert.deepEqual(cases.map(c => [c.decided, c.errors, c.holds]), [
  [12, 6, 0], [12, 6, 0], [12, 6, 0], [12, 4, 0], [8, 2, 4], [12, 2, 0], [8, 0, 4],
  [0, 0, 12], [12, 5, 0],
]);
assert.deepEqual(cases[3].fixed, ['B2', 'D1']);
assert.deepEqual(cases[4].missed, ['A2', 'F1']);
assert.equal(cases[7].errorRate, null);
assert.deepEqual(cases[8].introduced, ['E2']);
assert.deepEqual([cases[8].scannerLoss, cases[8].loss], [12, 13]);

// m counts pairs that remain indistinguishable at the desk, including bypasses.
for (const pair of pairs) {
  assert.ok(pair.reference[0] <= 1000 && pair.reference[1] > 1000);
  assert.ok(pair.reference.every((w, i) => Math.abs(w - pair.bench[i]) <= 1));
}
let checked = 0;
for (let mask = 0; mask < 16; mask++) {
  const powers = { evidence: !!(mask & 1), authority: !!(mask & 2), pause: !!(mask & 4), all: !!(mask & 8) };
  for (const offset of [-2, 0, 2]) for (const holdCost of [0, 0.25, 0.5, 1]) {
    for (const releaseCost of [0.25, 0.5, 1, 2, 3]) {
      const result = analyseReview({ ...powers, offset, holdCost, releaseCost });
      const { rows, releases, rejects, holds, loss } = result;
      let m = 0;
      for (let i = 0; i < rows.length; i += 2) {
        if (rows[i].reading !== rows[i + 1].reading) continue;
        assert.equal(rows[i].action, rows[i + 1].action);
        m++;
      }
      assert.equal(m, !powers.evidence ? 6 : powers.all ? 2 : 4);
      assert.ok(2 * (releases + rejects) + holds >= 2 * m);
      assert.ok(loss >= m * Math.min(releaseCost, 1, 2 * holdCost));
      checked++;
    }
  }
}
assert.equal(checked, 960);
console.log(JSON.stringify({ checked, cases }, null, 2));

// Apply detect to decoded RGB pixels, in row order from the top left.
// Example with Node 24 and sharp, from the folder containing both files:
// import sharp from 'sharp';
// import { detect } from './count.ts';
// const rgb = await sharp('cabbages.webp').removeAlpha().raw().toBuffer();
// console.log(detect(rgb));
// A scale-dependent colour heuristic, not a maturity classifier.
export function detect(rgb: Uint8Array, threshold = 11) {
  const W = 768, H = 1024;
  if (rgb.length !== W * H * 3) throw new Error('Expected a 768 × 1024 RGB photograph');
  // Integral image of excess green above the red/blue baseline.
  const sum = new Float64Array((W + 1) * (H + 1));
  for (let y = 0; y < H; y++) {
    let row = 0;
    for (let x = 0; x < W; x++) {
      const i = 3 * (y * W + x);
      const [r, g, b] = [rgb[i], rgb[i + 1], rgb[i + 2]];
      row += Math.min(50, Math.max(0, 2 * g - r - b - 4));
      sum[(y + 1) * (W + 1) + x + 1] = row + sum[y * (W + 1) + x + 1];
    }
  }
  const at = (x: number, y: number) => sum[y * (W + 1) + x];
  function mean(x: number, y: number, w: number) {
    const h = Math.round(w * .64);
    const l = Math.max(0, x - w), r = Math.min(W, x + w);
    const t = Math.max(0, y - h), b = Math.min(H, y + h);
    return (at(r, b) - at(l, b) - at(r, t) + at(l, t)) / (4 * w * h);
  }
  const hits = [];
  for (let y = 570; y < H; y += 2) {
    const w = Math.round((y - 450) * .093);
    for (let x = 0; x < W; x += 2) {
      const score = mean(x, y, w) - .6 * mean(x, y, w * 2);
      if (score >= threshold) hits.push({ x, y, w, score });
    }
  }
  const chosen: typeof hits = [];
  for (const p of hits.sort((a, b) => b.score - a.score)) {
    if (chosen.every(q => Math.hypot(p.x - q.x, (p.y - q.y) / .68) >= 1.32 * (p.w + q.w))) chosen.push(p);
  }
  return chosen.filter(p => p.y >= 630 && p.x >= p.w && p.x + p.w <= W && p.y + Math.round(p.w * .64) <= H).sort((a, b) => a.y - b.y).map(p => [p.x, p.y]);
}

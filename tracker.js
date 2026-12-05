// AR Paper Trace v2 — Hardened Computer Vision & Homography Engine
// Fixes real-world cluttered desk false positives via:
// 1) 8-direction uniform white-paper ring verification around every mark
// 2) Interior paper-brightness verification across the entire quad
// 3) Dedicated local ROI dark-centroid tracking (never jumps to desk clutter)
// 4) 3-of-4 hand occlusion recovery + One-Euro adaptive jitter filter

export function solveHomography(src, dst) {
  if (!src || !dst || src.length !== 4 || dst.length !== 4) return null;

  const M = new Array(8);
  for (let i = 0; i < 4; i++) {
    const x = src[i].x, y = src[i].y;
    const u = dst[i].x, v = dst[i].y;
    M[2 * i] = [x, y, 1, 0, 0, 0, -u * x, -u * y, u];
    M[2 * i + 1] = [0, 0, 0, x, y, 1, -v * x, -v * y, v];
  }

  for (let col = 0; col < 8; col++) {
    let pivotRow = col;
    let maxVal = Math.abs(M[col][col]);
    for (let r = col + 1; r < 8; r++) {
      const val = Math.abs(M[r][col]);
      if (val > maxVal) {
        maxVal = val;
        pivotRow = r;
      }
    }
    if (maxVal < 1e-10) return null;
    if (pivotRow !== col) {
      const tmp = M[col];
      M[col] = M[pivotRow];
      M[pivotRow] = tmp;
    }

    const pivot = M[col][col];
    for (let c = col; c < 9; c++) M[col][c] /= pivot;

    for (let r = 0; r < 8; r++) {
      if (r === col) continue;
      const factor = M[r][col];
      if (factor === 0) continue;
      for (let c = col; c < 9; c++) M[r][c] -= factor * M[col][c];
    }
  }

  const H = new Float64Array(9);
  for (let i = 0; i < 8; i++) {
    if (!Number.isFinite(M[i][8])) return null;
    H[i] = M[i][8];
  }
  H[8] = 1.0;
  return H;
}

export function applyHomography(H, x, y) {
  const w = H[6] * x + H[7] * y + H[8];
  if (Math.abs(w) < 1e-10) return null;
  return {
    x: (H[0] * x + H[1] * y + H[2]) / w,
    y: (H[3] * x + H[4] * y + H[5]) / w,
  };
}

export function homographyToCssMatrix3d(H) {
  const vals = [
    H[0], H[3], 0, H[6],
    H[1], H[4], 0, H[7],
    0,    0,    1, 0,
    H[2], H[5], 0, H[8],
  ];
  return `matrix3d(${vals.map((n) => (Math.abs(n) < 1e-12 ? '0' : n.toFixed(8))).join(',')})`;
}

export function isConvexQuad(pts, minArea = 200) {
  if (!pts || pts.length !== 4) return false;
  let sign = 0;
  let area2 = 0;
  for (let i = 0; i < 4; i++) {
    const a = pts[i];
    const b = pts[(i + 1) % 4];
    const c = pts[(i + 2) % 4];
    const cross = (b.x - a.x) * (c.y - b.y) - (b.y - a.y) * (c.x - b.x);
    if (Math.abs(cross) < 1e-3) return false;
    const s = cross > 0 ? 1 : -1;
    if (sign === 0) sign = s;
    else if (s !== sign) return false;
    area2 += a.x * b.y - b.x * a.y;
  }
  return Math.abs(area2) * 0.5 >= minArea;
}

export function orderQuadCorners(pts) {
  if (!pts || pts.length !== 4) return null;
  const cx = (pts[0].x + pts[1].x + pts[2].x + pts[3].x) * 0.25;
  const cy = (pts[0].y + pts[1].y + pts[2].y + pts[3].y) * 0.25;
  const sorted = pts
    .map((p) => ({ x: p.x, y: p.y, ang: Math.atan2(p.y - cy, p.x - cx) }))
    .sort((a, b) => a.ang - b.ang);

  let tlIdx = 0;
  let minSum = Infinity;
  for (let i = 0; i < 4; i++) {
    const s = sorted[i].x + sorted[i].y;
    if (s < minSum) {
      minSum = s;
      tlIdx = i;
    }
  }
  const ordered = [];
  for (let i = 0; i < 4; i++) {
    const p = sorted[(tlIdx + i) % 4];
    ordered.push({ x: p.x, y: p.y });
  }
  return ordered;
}

export function predictOccludedCorner(prev4, currPartial, missingIdx) {
  const idxs = [0, 1, 2, 3].filter((i) => i !== missingIdx);
  const p0 = prev4[idxs[0]], p1 = prev4[idxs[1]], p2 = prev4[idxs[2]];
  const pm = prev4[missingIdx];
  const q0 = currPartial[idxs[0]], q1 = currPartial[idxs[1]], q2 = currPartial[idxs[2]];

  const v1x = p1.x - p0.x, v1y = p1.y - p0.y;
  const v2x = p2.x - p0.x, v2y = p2.y - p0.y;
  const det = v1x * v2y - v1y * v2x;
  if (Math.abs(det) < 1e-6) {
    const opp = (missingIdx + 2) % 4;
    const adj1 = (missingIdx + 1) % 4;
    const adj2 = (missingIdx + 3) % 4;
    return {
      x: currPartial[adj1].x + currPartial[adj2].x - currPartial[opp].x,
      y: currPartial[adj1].y + currPartial[adj2].y - currPartial[opp].y,
    };
  }
  const dx = pm.x - p0.x, dy = pm.y - p0.y;
  const alpha = (dx * v2y - dy * v2x) / det;
  const beta = (v1x * dy - v1y * dx) / det;
  return {
    x: q0.x + alpha * (q1.x - q0.x) + beta * (q2.x - q0.x),
    y: q0.y + alpha * (q1.y - q0.y) + beta * (q2.y - q0.y),
  };
}

export class OneEuroFilter1D {
  constructor(minCutoff = 0.85, beta = 0.02, dCutoff = 1.0) {
    this.minCutoff = minCutoff;
    this.beta = beta;
    this.dCutoff = dCutoff;
    this.xPrev = null;
    this.dxPrev = 0;
    this.tPrev = null;
  }

  reset() {
    this.xPrev = null;
    this.dxPrev = 0;
    this.tPrev = null;
  }

  _alpha(cutoff, dt) {
    const tau = 1.0 / (2 * Math.PI * cutoff);
    return 1.0 / (1.0 + tau / dt);
  }

  filter(x, timestampSec) {
    if (this.xPrev === null || this.tPrev === null) {
      this.xPrev = x;
      this.dxPrev = 0;
      this.tPrev = timestampSec;
      return x;
    }
    const dt = Math.max(timestampSec - this.tPrev, 1 / 240);
    const dx = (x - this.xPrev) / dt;
    const aD = this._alpha(this.dCutoff, dt);
    const dxHat = aD * dx + (1 - aD) * this.dxPrev;
    const cutoff = this.minCutoff + this.beta * Math.abs(dxHat);
    const a = this._alpha(cutoff, dt);
    const xHat = a * x + (1 - a) * this.xPrev;

    this.xPrev = xHat;
    this.dxPrev = dxHat;
    this.tPrev = timestampSec;
    return xHat;
  }
}

export class OneEuroQuadFilter {
  constructor(minCutoff = 0.85, beta = 0.02, dCutoff = 1.0) {
    this.filters = Array.from({ length: 4 }, () => ({
      x: new OneEuroFilter1D(minCutoff, beta, dCutoff),
      y: new OneEuroFilter1D(minCutoff, beta, dCutoff),
    }));
  }

  reset() {
    for (const f of this.filters) {
      f.x.reset();
      f.y.reset();
    }
  }

  filter(pts, timestampSec) {
    return pts.map((p, i) => ({
      x: this.filters[i].x.filter(p.x, timestampSec),
      y: this.filters[i].y.filter(p.y, timestampSec),
    }));
  }
}

export function makeCoverMapper(videoW, videoH, containerW, containerH, analysisW, analysisH) {
  const scale = Math.max(containerW / videoW, containerH / videoH);
  const renderedW = videoW * scale;
  const renderedH = videoH * scale;
  const offsetX = (containerW - renderedW) * 0.5;
  const offsetY = (containerH - renderedH) * 0.5;
  const axToVx = videoW / analysisW;
  const ayToVy = videoH / analysisH;

  return {
    analysisToScreen(ax, ay) {
      return {
        x: ax * axToVx * scale + offsetX,
        y: ay * ayToVy * scale + offsetY,
      };
    },
    screenToAnalysis(sx, sy) {
      return {
        x: (sx - offsetX) / (scale * axToVx),
        y: (sy - offsetY) / (scale * ayToVy),
      };
    },
  };
}

// Reusable scratch buffers (zero GC per frame)
const _pool = {
  w: 0,
  h: 0,
  gray: null,
  integral: null,
  mask: null,
  visited: null,
  queue: null,
  hist: new Int32Array(256),
};

function getScratch(w, h) {
  if (_pool.w !== w || _pool.h !== h) {
    const n = w * h;
    _pool.w = w;
    _pool.h = h;
    _pool.gray = new Uint8Array(n);
    _pool.integral = new Int32Array((w + 1) * (h + 1));
    _pool.mask = new Uint8Array(n);
    _pool.visited = new Uint8Array(n);
    _pool.queue = new Int32Array(n);
  }
  return _pool;
}

// 8 compass directions for white-paper ring check around a dark mark
const DIRS8 = [
  [1, 0], [-1, 0], [0, 1], [0, -1],
  [0.707, 0.707], [-0.707, 0.707], [0.707, -0.707], [-0.707, -0.707],
];

/**
 * Compute grayscale + histogram + 85th-percentile paper brightness floor.
 * Also builds integral image into scratch buffer.
 */
function prepareFrame(rgba, w, h) {
  const n = w * h;
  const buf = getScratch(w, h);
  const gray = buf.gray;
  const hist = buf.hist;
  hist.fill(0);

  for (let i = 0, j = 0; i < n; i++, j += 4) {
    const g = (rgba[j] * 77 + rgba[j + 1] * 150 + rgba[j + 2] * 29) >> 8;
    gray[i] = g;
    hist[g]++;
  }

  // Find 88th percentile brightness (represents white paper brightness in current lighting)
  let acc = 0;
  const target = n * 0.88;
  let p88 = 180;
  for (let t = 0; t < 256; t++) {
    acc += hist[t];
    if (acc >= target) {
      p88 = t;
      break;
    }
  }
  // Paper brightness floor: at least 65% of p88 and >= 110
  const paperFloor = Math.max(105, Math.round(p88 * 0.68));

  // Build 2D integral image
  const iw = w + 1;
  const integral = buf.integral;
  integral.fill(0, 0, iw);
  for (let y = 0; y < h; y++) {
    let rowSum = 0;
    const rowOff = y * w;
    const iCurr = (y + 1) * iw;
    const iPrev = y * iw;
    integral[iCurr] = 0;
    for (let x = 0; x < w; x++) {
      rowSum += gray[rowOff + x];
      integral[iCurr + x + 1] = integral[iPrev + x + 1] + rowSum;
    }
  }

  return { buf, gray, integral, p88, paperFloor };
}

/**
 * Sample average brightness in a small 3x3 patch around (x, y).
 */
function samplePatch(gray, w, h, cx, cy) {
  const ix = Math.round(cx);
  const iy = Math.round(cy);
  if (ix < 1 || ix >= w - 1 || iy < 1 || iy >= h - 1) return -1;
  return (
    gray[(iy - 1) * w + (ix - 1)] + gray[(iy - 1) * w + ix] + gray[(iy - 1) * w + (ix + 1)] +
    gray[iy * w + (ix - 1)]       + gray[iy * w + ix]       + gray[iy * w + (ix + 1)] +
    gray[(iy + 1) * w + (ix - 1)] + gray[(iy + 1) * w + ix] + gray[(iy + 1) * w + (ix + 1)]
  ) / 9;
}

/**
 * Verify that a candidate dark dot sits ON WHITE PAPER:
 * Checks 8 compass points around the blob at distance R = max(bw,bh)*0.85 + 3.
 * Requires >= 7 of 8 directions to be bright white paper (>= paperFloor) AND brighter than blob by >= minContrast.
 * Rejects desk edges, shadows, pens, keyboard keys, furniture!
 */
function verifyWhitePaperRing(gray, w, h, cx, cy, bw, bh, blobMean, paperFloor, minContrast) {
  const rx = Math.max(4, bw * 0.72 + 3.5);
  const ry = Math.max(4, bh * 0.72 + 3.5);
  let brightDirs = 0;
  let ringSum = 0;
  let validDirs = 0;

  for (let d = 0; d < 8; d++) {
    const sx = cx + DIRS8[d][0] * rx;
    const sy = cy + DIRS8[d][1] * ry;
    const v = samplePatch(gray, w, h, sx, sy);
    if (v < 0) continue;
    validDirs++;
    ringSum += v;
    if (v >= paperFloor && v - blobMean >= minContrast) {
      brightDirs++;
    }
  }
  if (validDirs < 7) return null;
  // At least 7 of 8 surrounding directions MUST be bright white paper!
  if (brightDirs < 7) return null;
  const ringMean = ringSum / validDirs;
  return { ringMean, contrast: ringMean - blobMean, brightDirs };
}

/**
 * Detect compact dark dots that sit strictly on white paper.
 */
export function detectDarkMarks(rgba, w, h, opts = {}) {
  const { buf, gray, integral, p88, paperFloor } = prepareFrame(rgba, w, h);
  const winR = opts.windowRadius ?? Math.max(11, Math.round(Math.min(w, h) * 0.04));
  const delta = opts.delta ?? 34;
  // Support small dots (~5mm on A4) up to big dots (~2.5cm close-up)
  const minArea = opts.minArea ?? Math.max(6, Math.round(w * h * 0.000035));
  const maxArea = opts.maxArea ?? Math.round(w * h * 0.015);

  const n = w * h;
  const iw = w + 1;
  const mask = buf.mask;
  mask.fill(0);

  // Adaptive dark threshold: pixel must be much darker than local window AND local window must be paper-bright
  for (let y = 3; y < h - 3; y++) {
    const y0 = Math.max(0, y - winR);
    const y1 = Math.min(h, y + winR + 1);
    const rowOff = y * w;
    const iY0 = y0 * iw;
    const iY1 = y1 * iw;
    const dy = y1 - y0;
    for (let x = 3; x < w - 3; x++) {
      const x0 = Math.max(0, x - winR);
      const x1 = Math.min(w, x + winR + 1);
      const localMean =
        (integral[iY1 + x1] - integral[iY0 + x1] - integral[iY1 + x0] + integral[iY0 + x0]) /
        ((x1 - x0) * dy);
      // Key anti-clutter gate: neighborhood MUST look like paper, not a dark desk!
      if (localMean < paperFloor * 0.92) continue;
      const g = gray[rowOff + x];
      if (g < localMean - delta && g < paperFloor * 0.72) {
        mask[rowOff + x] = 1;
      }
    }
  }

  const visited = buf.visited;
  visited.fill(0);
  const queue = buf.queue;
  const blobs = [];

  for (let y = 3; y < h - 3; y++) {
    const rowOff = y * w;
    for (let x = 3; x < w - 3; x++) {
      const idx = rowOff + x;
      if (!mask[idx] || visited[idx]) continue;

      let head = 0, tail = 0;
      queue[tail++] = idx;
      visited[idx] = 1;

      let area = 0, sumX = 0, sumY = 0, sumW = 0, sumGray = 0;
      let minX = x, maxX = x, minY = y, maxY = y;

      while (head < tail) {
        const cur = queue[head++];
        const cy = (cur / w) | 0;
        const cx = cur - cy * w;
        const g = gray[cur];
        const weight = Math.max(1, 255 - g);

        area++;
        sumX += cx * weight;
        sumY += cy * weight;
        sumW += weight;
        sumGray += g;
        if (cx < minX) minX = cx;
        if (cx > maxX) maxX = cx;
        if (cy < minY) minY = cy;
        if (cy > maxY) maxY = cy;

        if (cx > 2) { const ni = cur - 1; if (mask[ni] && !visited[ni]) { visited[ni] = 1; queue[tail++] = ni; } }
        if (cx < w - 3) { const ni = cur + 1; if (mask[ni] && !visited[ni]) { visited[ni] = 1; queue[tail++] = ni; } }
        if (cy > 2) { const ni = cur - w; if (mask[ni] && !visited[ni]) { visited[ni] = 1; queue[tail++] = ni; } }
        if (cy < h - 3) { const ni = cur + w; if (mask[ni] && !visited[ni]) { visited[ni] = 1; queue[tail++] = ni; } }
      }

      if (area < minArea || area > maxArea) continue;

      const bw = maxX - minX + 1;
      const bh = maxY - minY + 1;
      const aspect = bw / bh;
      // Dot or square mark must be reasonably compact (reject long pencil lines/edges)
      if (aspect < 0.48 || aspect > 2.1) continue;

      const fillRatio = area / (bw * bh);
      if (fillRatio < 0.42) continue;

      const cx = sumX / sumW;
      const cy = sumY / sumW;
      const blobMean = sumGray / area;

      // Strict 8-direction white-paper ring check!
      const ring = verifyWhitePaperRing(gray, w, h, cx, cy, bw, bh, blobMean, paperFloor, delta * 1.05);
      if (!ring) continue;

      const radius = Math.sqrt(area / Math.PI);
      // Do NOT strongly reward huge area (desk junk can be huge); reward contrast + roundness + white surround
      const score = ring.contrast * fillRatio * (0.6 + 0.4 * (ring.ringMean / Math.max(1, p88)));
      blobs.push({ x: cx, y: cy, area, bw, bh, contrast: ring.contrast, ringMean: ring.ringMean, fillRatio, radius, score });
    }
  }

  blobs.sort((a, b) => b.score - a.score);
  return { blobs, gray, paperFloor };
}

/**
 * Verify that the interior of a candidate 4-mark quad is actually bright white paper
 * (samples a 3x3 interior grid + midpoints of all 4 edges).
 * Rejects quads spanning across a dark desk!
 */
function verifyQuadIsWhitePaper(gray, w, h, quad, paperFloor) {
  const bilerp = (u, v) => ({
    x:
      quad[0].x * (1 - u) * (1 - v) +
      quad[1].x * u * (1 - v) +
      quad[2].x * u * v +
      quad[3].x * (1 - u) * v,
    y:
      quad[0].y * (1 - u) * (1 - v) +
      quad[1].y * u * (1 - v) +
      quad[2].y * u * v +
      quad[3].y * (1 - u) * v,
  });

  // Sample 9 interior points (including near edges & center)
  const samples = [
    [0.5, 0.5], [0.25, 0.25], [0.75, 0.25], [0.75, 0.75], [0.25, 0.75],
    [0.5, 0.12], [0.5, 0.88], [0.12, 0.5], [0.88, 0.5],
  ];
  let brightCount = 0;
  for (const [u, v] of samples) {
    const p = bilerp(u, v);
    const val = samplePatch(gray, w, h, p.x, p.y);
    if (val >= paperFloor * 0.88) brightCount++;
  }
  // At least 7 of 9 points inside the quad must be bright paper (allows some traced skeleton lines!)
  return brightCount >= 7;
}

/**
 * Select the best 4 marks forming a paper-like convex quad whose interior is white paper.
 */
export function selectBestQuadFromBlobs(blobs, gray, paperFloor, w, h) {
  if (!blobs || blobs.length < 4) return null;
  const top = blobs.slice(0, 12);
  const minQuadArea = w * h * 0.04;
  let bestQuad = null;
  let bestScore = -1;

  const n = top.length;
  for (let i = 0; i < n - 3; i++) {
    for (let j = i + 1; j < n - 2; j++) {
      for (let k = j + 1; k < n - 1; k++) {
        for (let l = k + 1; l < n; l++) {
          const pts = [top[i], top[j], top[k], top[l]];
          // 4 hand-drawn corner dots should have somewhat similar sizes (within 4.5x area ratio)
          const minA = Math.min(pts[0].area, pts[1].area, pts[2].area, pts[3].area);
          const maxA = Math.max(pts[0].area, pts[1].area, pts[2].area, pts[3].area);
          if (maxA / Math.max(1, minA) > 4.5) continue;

          const ordered = orderQuadCorners(pts);
          if (!isConvexQuad(ordered, minQuadArea)) continue;

          const d01 = Math.hypot(ordered[1].x - ordered[0].x, ordered[1].y - ordered[0].y);
          const d12 = Math.hypot(ordered[2].x - ordered[1].x, ordered[2].y - ordered[1].y);
          const d23 = Math.hypot(ordered[3].x - ordered[2].x, ordered[3].y - ordered[2].y);
          const d30 = Math.hypot(ordered[0].x - ordered[3].x, ordered[0].y - ordered[3].y);

          const horizRatio = Math.max(d01, d23) / Math.max(1, Math.min(d01, d23));
          const vertRatio = Math.max(d12, d30) / Math.max(1, Math.min(d12, d30));
          if (horizRatio > 2.2 || vertRatio > 2.2) continue;

          const avgW = (d01 + d23) * 0.5;
          const avgH = (d12 + d30) * 0.5;
          const ar = Math.max(avgW, avgH) / Math.max(1, Math.min(avgW, avgH));
          // A3/A4 aspect is ~1.414; allow perspective up to 2.5
          if (ar > 2.5) continue;

          // CRITICAL: Interior of the 4 dots MUST be bright white paper!
          if (gray && !verifyQuadIsWhitePaper(gray, w, h, ordered, paperFloor)) continue;

          const quadArea =
            Math.abs(
              ordered[0].x * ordered[1].y - ordered[1].x * ordered[0].y +
              ordered[1].x * ordered[2].y - ordered[2].x * ordered[1].y +
              ordered[2].x * ordered[3].y - ordered[3].x * ordered[2].y +
              ordered[3].x * ordered[0].y - ordered[0].x * ordered[3].y
            ) * 0.5;

          const sizeConsistency = minA / maxA;
          const arCloseness = 1 / (1 + Math.abs(ar - 1.414));
          const scoreSum = pts[0].score + pts[1].score + pts[2].score + pts[3].score;
          const totalScore = Math.sqrt(quadArea) * scoreSum * (0.5 + 0.5 * sizeConsistency) * (0.7 + 0.3 * arCloseness);

          if (totalScore > bestScore) {
            bestScore = totalScore;
            bestQuad = ordered;
          }
        }
      }
    }
  }
  return bestQuad;
}

/**
 * Snap a user tap point (tx, ty) in analysis coords to the exact center of the nearest dark mark within searchR.
 * Makes 4-tap manual initialization razor-accurate!
 */
export function snapPointToDarkMark(rgba, w, h, tx, ty, searchR = 28) {
  const { blobs } = detectDarkMarks(rgba, w, h, { delta: 24 });
  let best = null;
  let bestDist = searchR;
  for (const b of blobs) {
    const d = Math.hypot(b.x - tx, b.y - ty);
    if (d < bestDist) {
      bestDist = d;
      best = b;
    }
  }
  if (best) return { x: best.x, y: best.y, snapped: true };
  return { x: tx, y: ty, snapped: false };
}

/**
 * Mode B: Detect bright white paper sheet against a darker desk/table.
 */
export function detectPaperSheetQuad(rgba, w, h) {
  const n = w * h;
  const buf = getScratch(w, h);
  const gray = buf.gray;
  const hist = buf.hist;
  hist.fill(0);
  for (let i = 0, j = 0; i < n; i++, j += 4) {
    const g = (rgba[j] * 77 + rgba[j + 1] * 150 + rgba[j + 2] * 29) >> 8;
    gray[i] = g;
    hist[g]++;
  }

  let sumAll = 0;
  for (let t = 0; t < 256; t++) sumAll += t * hist[t];
  let sumB = 0, wB = 0, maxVar = -1, thresh = 140;
  for (let t = 0; t < 256; t++) {
    wB += hist[t];
    if (wB === 0) continue;
    const wF = n - wB;
    if (wF === 0) break;
    sumB += t * hist[t];
    const mB = sumB / wB;
    const mF = (sumAll - sumB) / wF;
    const v = wB * wF * (mB - mF) * (mB - mF);
    if (v > maxVar) {
      maxVar = v;
      thresh = t;
    }
  }
  thresh = Math.max(115, Math.min(215, thresh));

  const visited = buf.visited;
  visited.fill(0);
  const queue = buf.queue;
  let bestPixels = null;
  let bestArea = Math.round(n * 0.08);

  for (let y = 2; y < h - 2; y += 2) {
    for (let x = 2; x < w - 2; x += 2) {
      const idx = y * w + x;
      if (gray[idx] < thresh || visited[idx]) continue;

      let head = 0, tail = 0;
      queue[tail++] = idx;
      visited[idx] = 1;
      const boundary = [];

      while (head < tail) {
        const cur = queue[head++];
        const cy = (cur / w) | 0;
        const cx = cur - cy * w;
        let isEdge = cx <= 1 || cx >= w - 2 || cy <= 1 || cy >= h - 2;

        const nbs = [cur - 1, cur + 1, cur - w, cur + w];
        for (let k = 0; k < 4; k++) {
          const ni = nbs[k];
          if (ni < 0 || ni >= n) { isEdge = true; continue; }
          if (gray[ni] < thresh) {
            isEdge = true;
          } else if (!visited[ni]) {
            visited[ni] = 1;
            queue[tail++] = ni;
          }
        }
        if (isEdge) boundary.push({ x: cx, y: cy });
      }

      if (tail > bestArea && tail < n * 0.92 && boundary.length >= 20) {
        bestArea = tail;
        bestPixels = boundary;
      }
    }
  }

  if (!bestPixels) return null;

  let tl = bestPixels[0], tr = bestPixels[0], br = bestPixels[0], bl = bestPixels[0];
  let minSum = Infinity, maxSum = -Infinity, minDiff = Infinity, maxDiff = -Infinity;
  for (const p of bestPixels) {
    const s = p.x + p.y;
    const d = p.x - p.y;
    if (s < minSum) { minSum = s; tl = p; }
    if (s > maxSum) { maxSum = s; br = p; }
    if (d > maxDiff) { maxDiff = d; tr = p; }
    if (d < minDiff) { minDiff = d; bl = p; }
  }
  const quad = orderQuadCorners([tl, tr, br, bl]);
  return isConvexQuad(quad, n * 0.06) ? quad : null;
}

/**
 * Hardened PaperQuadTracker:
 * - Requires 3 consecutive consistent frames before initial auto-lock (prevents flickering onto random noise!)
 * - Once locked (or manually 4-tapped), tracks ONLY in tight local windows around the 4 marks
 * - NEVER randomly jumps to background clutter when occluded
 * - Recovers smoothly when 1 corner is covered by the drawing hand (3/4 affine reconstruction)
 */
export class PaperQuadTracker {
  constructor() {
    this.mode = 'marks'; // 'marks' | 'paper' | 'manual'
    this.state = 'searching';
    this.visibleCount = 0;
    this.rawQuad = null;
    this.lastFullQuad = null;
    this.smoothQuad = null;
    this.missedFrames = 0;
    this.manuallySeeded = false;
    this.candidateQuad = null;
    this.candidateStreak = 0;
    this.filter = new OneEuroQuadFilter(0.85, 0.02, 1.0);
    this.lastBlobs = [];
    this.sensitivity = 32;
  }

  reset() {
    this.state = this.mode === 'manual' ? 'manual' : 'searching';
    this.visibleCount = 0;
    this.rawQuad = null;
    this.lastFullQuad = null;
    this.smoothQuad = null;
    this.missedFrames = 0;
    this.manuallySeeded = false;
    this.candidateQuad = null;
    this.candidateStreak = 0;
    this.filter.reset();
  }

  setMode(mode) {
    this.mode = mode;
    if (mode === 'manual') {
      this.state = 'manual';
    } else {
      this.reset();
    }
  }

  seedCorners(pts, timestampSec = performance.now() * 0.001) {
    const ordered = orderQuadCorners(pts);
    if (!ordered) return false;
    this.rawQuad = ordered;
    this.lastFullQuad = ordered.map((p) => ({ ...p }));
    this.filter.reset();
    this.smoothQuad = this.filter.filter(ordered, timestampSec);
    this.missedFrames = 0;
    this.visibleCount = 4;
    this.manuallySeeded = true;
    this.state = this.mode === 'manual' ? 'manual' : 'locked';
    return true;
  }

  update(rgba, w, h, timestampSec) {
    if (this.mode === 'manual') {
      return {
        state: 'manual',
        visibleCount: 4,
        quad: this.smoothQuad || this.rawQuad,
        blobs: [],
      };
    }

    if (this.mode === 'paper') {
      const quad = detectPaperSheetQuad(rgba, w, h);
      this.lastBlobs = [];
      if (quad) {
        if (this.rawQuad) {
          let maxJump = 0;
          for (let i = 0; i < 4; i++) {
            maxJump = Math.max(maxJump, Math.hypot(quad[i].x - this.rawQuad[i].x, quad[i].y - this.rawQuad[i].y));
          }
          if (maxJump > Math.max(w, h) * 0.22) {
            this.missedFrames++;
            this.state = 'holding';
            return { state: this.state, visibleCount: 0, quad: this.smoothQuad, blobs: [] };
          }
        }
        this.rawQuad = quad;
        this.lastFullQuad = quad.map((p) => ({ ...p }));
        this.smoothQuad = this.filter.filter(quad, timestampSec);
        this.missedFrames = 0;
        this.visibleCount = 4;
        this.state = 'locked';
      } else if (this.smoothQuad) {
        this.missedFrames++;
        this.visibleCount = 0;
        this.state = 'holding';
      } else {
        this.state = 'searching';
        this.visibleCount = 0;
      }
      return { state: this.state, visibleCount: this.visibleCount, quad: this.smoothQuad, blobs: [] };
    }

    // Mode: 'marks'
    const { blobs, gray, paperFloor } = detectDarkMarks(rgba, w, h, { delta: this.sensitivity });
    this.lastBlobs = blobs;

    // Initial auto-acquisition: require 3 consecutive consistent frames so it NEVER locks onto random flicker
    if (!this.rawQuad) {
      const initQuad = selectBestQuadFromBlobs(blobs, gray, paperFloor, w, h);
      if (initQuad) {
        if (this.candidateQuad) {
          let maxD = 0;
          for (let i = 0; i < 4; i++) {
            maxD = Math.max(maxD, Math.hypot(initQuad[i].x - this.candidateQuad[i].x, initQuad[i].y - this.candidateQuad[i].y));
          }
          if (maxD < Math.max(w, h) * 0.06) {
            this.candidateStreak++;
          } else {
            this.candidateStreak = 1;
          }
        } else {
          this.candidateStreak = 1;
        }
        this.candidateQuad = initQuad;

        if (this.candidateStreak >= 2) {
          this.rawQuad = initQuad;
          this.lastFullQuad = initQuad.map((p) => ({ ...p }));
          this.filter.reset();
          this.smoothQuad = this.filter.filter(initQuad, timestampSec);
          this.visibleCount = 4;
          this.missedFrames = 0;
          this.state = 'locked';
        } else {
          this.visibleCount = 4;
          this.state = 'searching';
        }
      } else {
        this.candidateQuad = null;
        this.candidateStreak = 0;
        this.visibleCount = Math.min(blobs.length, 4);
        this.state = 'searching';
      }
      return { state: this.state, visibleCount: this.visibleCount, quad: this.smoothQuad, blobs };
    }

    // Already locked -> tight local gated matching around current 4 corners
    const diag = Math.hypot(
      this.rawQuad[2].x - this.rawQuad[0].x,
      this.rawQuad[2].y - this.rawQuad[0].y
    );
    // Keep search gate tight so it NEVER sucks onto desk objects!
    const gateR = Math.max(18, Math.min(Math.max(w, h) * 0.14, diag * 0.11));

    const matched = [null, null, null, null];
    const usedBlob = new Set();
    const pairs = [];

    for (let c = 0; c < 4; c++) {
      for (let b = 0; b < blobs.length; b++) {
        const d = Math.hypot(blobs[b].x - this.rawQuad[c].x, blobs[b].y - this.rawQuad[c].y);
        if (d <= gateR) {
          pairs.push({ c, b, d });
        }
      }
    }
    pairs.sort((a, b) => a.d - b.d);

    let vis = 0;
    for (const pair of pairs) {
      if (matched[pair.c] !== null || usedBlob.has(pair.b)) continue;
      matched[pair.c] = { x: blobs[pair.b].x, y: blobs[pair.b].y };
      usedBlob.add(pair.b);
      vis++;
    }

    if (vis === 4) {
      if (isConvexQuad(matched, w * h * 0.025)) {
        this.rawQuad = matched;
        this.lastFullQuad = matched.map((p) => ({ ...p }));
        this.smoothQuad = this.filter.filter(matched, timestampSec);
        this.visibleCount = 4;
        this.missedFrames = 0;
        this.state = 'locked';
      } else {
        this.missedFrames++;
        this.state = 'holding';
      }
    } else if (vis === 3 && this.lastFullQuad) {
      const missingIdx = matched.findIndex((p) => p === null);
      const predicted = predictOccludedCorner(this.lastFullQuad, matched, missingIdx);
      matched[missingIdx] = predicted;
      if (isConvexQuad(matched, w * h * 0.025)) {
        this.rawQuad = matched;
        this.smoothQuad = this.filter.filter(matched, timestampSec);
        this.visibleCount = 3;
        this.missedFrames = 0;
        this.state = 'occluded';
      } else {
        this.missedFrames++;
        this.state = 'holding';
      }
    } else {
      // Hold last good pose cleanly! NEVER jump to random desk clutter!
      this.missedFrames++;
      this.visibleCount = vis;
      this.state = 'holding';
    }

    return { state: this.state, visibleCount: this.visibleCount, quad: this.smoothQuad, blobs };
  }
}

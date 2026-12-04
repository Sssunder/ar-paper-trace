// AR Paper Trace — Pure JS Computer Vision & Homography Engine
// Zero dependencies, runs at 60 FPS on mobile browsers without ARCore.

/**
 * Exact 8-DOF Projective Homography via DLT (Direct Linear Transform)
 * Maps 4 source points [{x,y} x4] to 4 destination points [{x,y} x4].
 * Returns 9-element row-major Float64Array [h0..h8] with h8 = 1, or null if singular.
 */
export function solveHomography(src, dst) {
  if (!src || !dst || src.length !== 4 || dst.length !== 4) return null;

  // Build 8x9 augmented matrix A * h = b
  const M = new Array(8);
  for (let i = 0; i < 4; i++) {
    const x = src[i].x;
    const y = src[i].y;
    const u = dst[i].x;
    const v = dst[i].y;
    M[2 * i] = [x, y, 1, 0, 0, 0, -u * x, -u * y, u];
    M[2 * i + 1] = [0, 0, 0, x, y, 1, -v * x, -v * y, v];
  }

  // Gaussian elimination with partial pivoting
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
      for (let c = col; c < 9; c++) {
        M[r][c] -= factor * M[col][c];
      }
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

/**
 * Apply 3x3 homography H to point (x, y).
 */
export function applyHomography(H, x, y) {
  const w = H[6] * x + H[7] * y + H[8];
  if (Math.abs(w) < 1e-10) return null;
  return {
    x: (H[0] * x + H[1] * y + H[2]) / w,
    y: (H[3] * x + H[4] * y + H[5]) / w,
  };
}

/**
 * Convert 3x3 homography H (mapping element pixel coordinates 0..W, 0..H -> screen CSS coords)
 * into a GPU-accelerated CSS matrix3d(...) string (column-major 4x4).
 */
export function homographyToCssMatrix3d(H) {
  // CSS matrix3d expects column-major order:
  // [h0, h3, 0, h6,  h1, h4, 0, h7,  0, 0, 1, 0,  h2, h5, 0, h8]
  const vals = [
    H[0], H[3], 0, H[6],
    H[1], H[4], 0, H[7],
    0,    0,    1, 0,
    H[2], H[5], 0, H[8],
  ];
  return `matrix3d(${vals.map((n) => (Math.abs(n) < 1e-12 ? '0' : n.toFixed(8))).join(',')})`;
}

/**
 * Check if 4 points ordered clockwise [TL, TR, BR, BL] form a valid non-degenerate convex quad.
 */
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

/**
 * Order 4 arbitrary corner points into canonical clockwise [TL, TR, BR, BL]
 * in screen coordinates (x right, y down).
 */
export function orderQuadCorners(pts) {
  if (!pts || pts.length !== 4) return null;
  // Sort by angle around centroid
  const cx = (pts[0].x + pts[1].x + pts[2].x + pts[3].x) * 0.25;
  const cy = (pts[0].y + pts[1].y + pts[2].y + pts[3].y) * 0.25;
  const sorted = pts
    .map((p) => ({ x: p.x, y: p.y, ang: Math.atan2(p.y - cy, p.x - cx) }))
    .sort((a, b) => a.ang - b.ang); // clockwise in y-down coords

  // Find TL: smallest (x + y)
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

/**
 * Predict a single occluded corner (missingIdx in 0..3) when 3 of 4 corners are visible.
 * Uses exact affine transformation from last complete 4-corner frame (prev4) to current 3 visible corners.
 * Preserves perspective geometry smoothly when a hand covers one mark!
 */
export function predictOccludedCorner(prev4, currPartial, missingIdx) {
  const idxs = [0, 1, 2, 3].filter((i) => i !== missingIdx);
  const p0 = prev4[idxs[0]];
  const p1 = prev4[idxs[1]];
  const p2 = prev4[idxs[2]];
  const pm = prev4[missingIdx];

  const q0 = currPartial[idxs[0]];
  const q1 = currPartial[idxs[1]];
  const q2 = currPartial[idxs[2]];

  // Express pm in barycentric / affine coordinates of (p0, p1, p2):
  // pm - p0 = alpha * (p1 - p0) + beta * (p2 - p0)
  const v1x = p1.x - p0.x;
  const v1y = p1.y - p0.y;
  const v2x = p2.x - p0.x;
  const v2y = p2.y - p0.y;
  const det = v1x * v2y - v1y * v2x;
  if (Math.abs(det) < 1e-6) {
    // Fallback parallelogram
    const opp = (missingIdx + 2) % 4;
    const adj1 = (missingIdx + 1) % 4;
    const adj2 = (missingIdx + 3) % 4;
    return {
      x: currPartial[adj1].x + currPartial[adj2].x - currPartial[opp].x,
      y: currPartial[adj1].y + currPartial[adj2].y - currPartial[opp].y,
    };
  }

  const dx = pm.x - p0.x;
  const dy = pm.y - p0.y;
  const alpha = (dx * v2y - dy * v2x) / det;
  const beta = (v1x * dy - v1y * dx) / det;

  return {
    x: q0.x + alpha * (q1.x - q0.x) + beta * (q2.x - q0.x),
    y: q0.y + alpha * (q1.y - q0.y) + beta * (q2.y - q0.y),
  };
}

/**
 * 1€ (One-Euro) Low-Pass Filter for jitter-free static hold + low-latency motion.
 */
export class OneEuroFilter1D {
  constructor(minCutoff = 1.2, beta = 0.035, dCutoff = 1.0) {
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
  constructor(minCutoff = 1.1, beta = 0.03, dCutoff = 1.0) {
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

/**
 * Exact coordinate mapper between video analysis buffer (aw x ah) and CSS screen rect (cw x ch)
 * for a <video> rendered with `object-fit: cover`.
 */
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

// Reusable scratch buffers to avoid per-frame GC allocations at 60 FPS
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

/**
 * Detect compact dark markers on bright paper using 2D integral image adaptive thresholding.
 * Handles strong desk lamp lighting gradients gracefully.
 * Returns array of blobs: { x, y, area, contrast, compactness, radius }
 */
export function detectDarkMarks(rgba, w, h, opts = {}) {
  const winR = opts.windowRadius ?? Math.max(10, Math.round(Math.min(w, h) * 0.045));
  const delta = opts.delta ?? 28;
  const minArea = opts.minArea ?? Math.max(10, Math.round(w * h * 0.00008));
  const maxArea = opts.maxArea ?? Math.round(w * h * 0.03);

  const n = w * h;
  const buf = getScratch(w, h);
  const gray = buf.gray;
  for (let i = 0, j = 0; i < n; i++, j += 4) {
    // Fast perceptual luma
    gray[i] = (rgba[j] * 77 + rgba[j + 1] * 150 + rgba[j + 2] * 29) >> 8;
  }

  // 2D Integral image (stride = w + 1)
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

  const boxMean = (x0, y0, x1, y1) => {
    const ax = x0 < 0 ? 0 : x0;
    const ay = y0 < 0 ? 0 : y0;
    const bx = x1 > w ? w : x1;
    const by = y1 > h ? h : y1;
    const cnt = (bx - ax) * (by - ay);
    if (cnt <= 0) return 128;
    const sum =
      integral[by * iw + bx] -
      integral[ay * iw + bx] -
      integral[by * iw + ax] +
      integral[ay * iw + ax];
    return sum / cnt;
  };

  // Adaptive dark mask (skip 2px border)
  const mask = buf.mask;
  mask.fill(0);
  for (let y = 2; y < h - 2; y++) {
    const y0 = Math.max(0, y - winR);
    const y1 = Math.min(h, y + winR + 1);
    const rowOff = y * w;
    const iY0 = y0 * iw;
    const iY1 = y1 * iw;
    const dy = y1 - y0;
    for (let x = 2; x < w - 2; x++) {
      const x0 = Math.max(0, x - winR);
      const x1 = Math.min(w, x + winR + 1);
      const sum =
        integral[iY1 + x1] -
        integral[iY0 + x1] -
        integral[iY1 + x0] +
        integral[iY0 + x0];
      const localMean = sum / ((x1 - x0) * dy);
      const g = gray[rowOff + x];
      // Must be significantly darker than local neighborhood AND reasonably dark itself
      if (g < localMean - delta && g < 165) {
        mask[rowOff + x] = 1;
      }
    }
  }

  // Connected component labeling (4-connected BFS with preallocated queue)
  const visited = buf.visited;
  visited.fill(0);
  const queue = buf.queue;
  const blobs = [];

  for (let y = 2; y < h - 2; y++) {
    const rowOff = y * w;
    for (let x = 2; x < w - 2; x++) {
      const idx = rowOff + x;
      if (!mask[idx] || visited[idx]) continue;

      let head = 0;
      let tail = 0;
      queue[tail++] = idx;
      visited[idx] = 1;

      let area = 0;
      let sumX = 0;
      let sumY = 0;
      let sumW = 0;
      let sumGray = 0;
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

        // 4 neighbors
        if (cx > 1) {
          const ni = cur - 1;
          if (mask[ni] && !visited[ni]) { visited[ni] = 1; queue[tail++] = ni; }
        }
        if (cx < w - 2) {
          const ni = cur + 1;
          if (mask[ni] && !visited[ni]) { visited[ni] = 1; queue[tail++] = ni; }
        }
        if (cy > 1) {
          const ni = cur - w;
          if (mask[ni] && !visited[ni]) { visited[ni] = 1; queue[tail++] = ni; }
        }
        if (cy < h - 2) {
          const ni = cur + w;
          if (mask[ni] && !visited[ni]) { visited[ni] = 1; queue[tail++] = ni; }
        }
      }

      if (area < minArea || area > maxArea) continue;

      const bw = maxX - minX + 1;
      const bh = maxY - minY + 1;
      const aspect = bw / bh;
      if (aspect < 0.42 || aspect > 2.38) continue;

      const fillRatio = area / (bw * bh);
      // Solid circle ~0.785, solid square ~1.0, plus sign ~0.45 -> reject thin lines (<0.36)
      if (fillRatio < 0.36) continue;

      const cx = sumX / sumW;
      const cy = sumY / sumW;
      const blobMean = sumGray / area;

      // Measure bright paper ring surrounding the mark
      const pad = Math.max(4, Math.round(Math.max(bw, bh) * 0.85));
      const outerArea = (bw + 2 * pad) * (bh + 2 * pad);
      const outerMean = boxMean(minX - pad, minY - pad, maxX + 1 + pad, maxY + 1 + pad);
      // Approximate ring brightness excluding blob
      const ringMean =
        outerArea > area
          ? (outerMean * outerArea - blobMean * area) / (outerArea - area)
          : outerMean;

      const contrast = ringMean - blobMean;
      // Paper around a drawn mark must be noticeably brighter than the mark
      if (contrast < delta * 0.95 || ringMean < 95) continue;

      const radius = Math.sqrt(area / Math.PI);
      const score = contrast * Math.min(fillRatio, 0.9) * Math.log2(area + 2);
      blobs.push({ x: cx, y: cy, area, contrast, fillRatio, radius, score });
    }
  }

  blobs.sort((a, b) => b.score - a.score);
  return blobs;
}

/**
 * Given candidate dark blobs, choose the best 4 corner marks forming a large convex paper-like quad.
 */
export function selectBestQuadFromBlobs(blobs, w, h) {
  if (!blobs || blobs.length < 4) return null;
  // Limit to top 12 highest-scoring compact dark marks
  const top = blobs.slice(0, 12);
  const minQuadArea = w * h * 0.04;
  let bestQuad = null;
  let bestScore = -1;

  const n = top.length;
  for (let i = 0; i < n - 3; i++) {
    for (let j = i + 1; j < n - 2; j++) {
      for (let k = j + 1; k < n - 1; k++) {
        for (let l = k + 1; l < n; l++) {
          const ordered = orderQuadCorners([top[i], top[j], top[k], top[l]]);
          if (!isConvexQuad(ordered, minQuadArea)) continue;

          // Compute side lengths and area
          const d01 = Math.hypot(ordered[1].x - ordered[0].x, ordered[1].y - ordered[0].y);
          const d12 = Math.hypot(ordered[2].x - ordered[1].x, ordered[2].y - ordered[1].y);
          const d23 = Math.hypot(ordered[3].x - ordered[2].x, ordered[3].y - ordered[2].y);
          const d30 = Math.hypot(ordered[0].x - ordered[3].x, ordered[0].y - ordered[3].y);

          // Reject wildly skewed non-rectangular quads (opposite sides shouldn't differ > 2.6x)
          const horizRatio = Math.max(d01, d23) / Math.max(1, Math.min(d01, d23));
          const vertRatio = Math.max(d12, d30) / Math.max(1, Math.min(d12, d30));
          if (horizRatio > 2.6 || vertRatio > 2.6) continue;

          // Aspect ratio sanity (A3 is 1:1.414; allow perspective foreshortening up to ~3.2x)
          const avgW = (d01 + d23) * 0.5;
          const avgH = (d12 + d30) * 0.5;
          const ar = Math.max(avgW, avgH) / Math.max(1, Math.min(avgW, avgH));
          if (ar > 3.2) continue;

          // Prefer large outer quad with consistent mark sizes and high contrast
          const areas = [top[i].area, top[j].area, top[k].area, top[l].area];
          const sizeConsistency = Math.min(...areas) / Math.max(...areas);
          const quadArea =
            Math.abs(
              ordered[0].x * ordered[1].y - ordered[1].x * ordered[0].y +
              ordered[1].x * ordered[2].y - ordered[2].x * ordered[1].y +
              ordered[2].x * ordered[3].y - ordered[3].x * ordered[2].y +
              ordered[3].x * ordered[0].y - ordered[0].x * ordered[3].y
            ) * 0.5;

          const contrastSum = top[i].contrast + top[j].contrast + top[k].contrast + top[l].contrast;
          // Favor larger area (outer corners of A3) + strong mark contrast + similar dot sizes
          const totalScore = Math.sqrt(quadArea) * contrastSum * (0.5 + 0.5 * sizeConsistency);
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
 * Mode B: Auto-detect bright white paper sheet against a darker desk/table.
 * Finds the largest bright connected component and extracts its 4 extremal corners.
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

  // Otsu threshold to separate bright paper from darker desk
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
  thresh = Math.max(105, Math.min(210, thresh));

  const visited = buf.visited;
  visited.fill(0);
  const queue = buf.queue;
  let bestPixels = null;
  let bestArea = Math.round(n * 0.08);

  // Sample every 2nd pixel as seed for speed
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

  // Extract 4 corners via extremal projections (x+y, x-y)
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
 * High-level stateful tracker with:
 * - Auto lock onto 4 marks (or paper edges)
 * - Local gated nearest-neighbor tracking
 * - 3-of-4 hand-occlusion recovery (affine prediction from last full 4-corner frame)
 * - Hold-last-pose when <3 marks visible
 * - 1€ adaptive temporal smoothing
 */
export class PaperQuadTracker {
  constructor() {
    this.mode = 'marks'; // 'marks' | 'paper' | 'manual'
    this.state = 'searching'; // 'searching' | 'locked' | 'occluded' | 'holding' | 'manual'
    this.visibleCount = 0;
    this.rawQuad = null;       // Current unsmoothed quad in analysis coords [TL, TR, BR, BL]
    this.lastFullQuad = null;  // Last frame where all 4 corners were directly observed
    this.smoothQuad = null;    // 1€ filtered quad in analysis coords
    this.missedFrames = 0;
    this.filter = new OneEuroQuadFilter(1.0, 0.025, 1.0);
    this.lastBlobs = [];
    this.sensitivity = 28;
  }

  reset() {
    this.state = this.mode === 'manual' ? 'manual' : 'searching';
    this.visibleCount = 0;
    this.rawQuad = null;
    this.lastFullQuad = null;
    this.smoothQuad = null;
    this.missedFrames = 0;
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

  /**
   * Manually seed 4 corners (in analysis coords) — e.g. when user drags handles onto their marks.
   */
  seedCorners(pts, timestampSec = performance.now() * 0.001) {
    const ordered = orderQuadCorners(pts);
    if (!ordered) return false;
    this.rawQuad = ordered;
    this.lastFullQuad = ordered.map((p) => ({ ...p }));
    this.filter.reset();
    this.smoothQuad = this.filter.filter(ordered, timestampSec);
    this.missedFrames = 0;
    this.visibleCount = 4;
    this.state = this.mode === 'manual' ? 'manual' : 'locked';
    return true;
  }

  /**
   * Process one downscaled RGBA frame. Returns { state, visibleCount, quad, blobs }.
   */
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
          // Reject sudden huge jumps (e.g. hand crossing whole frame)
          let maxJump = 0;
          for (let i = 0; i < 4; i++) {
            maxJump = Math.max(maxJump, Math.hypot(quad[i].x - this.rawQuad[i].x, quad[i].y - this.rawQuad[i].y));
          }
          if (maxJump > Math.max(w, h) * 0.28 && this.missedFrames < 10) {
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

    // Mode: 'marks' (4 dark corner marks)
    const blobs = detectDarkMarks(rgba, w, h, { delta: this.sensitivity });
    this.lastBlobs = blobs;

    // Case 1: Not yet locked -> find initial 4-corner quad
    if (!this.rawQuad) {
      const initQuad = selectBestQuadFromBlobs(blobs, w, h);
      if (initQuad) {
        this.rawQuad = initQuad;
        this.lastFullQuad = initQuad.map((p) => ({ ...p }));
        this.filter.reset();
        this.smoothQuad = this.filter.filter(initQuad, timestampSec);
        this.visibleCount = 4;
        this.missedFrames = 0;
        this.state = 'locked';
      } else {
        this.visibleCount = Math.min(blobs.length, 4);
        this.state = 'searching';
      }
      return { state: this.state, visibleCount: this.visibleCount, quad: this.smoothQuad, blobs };
    }

    // Case 2: Already locked -> gated nearest-neighbor matching per corner
    const diag = Math.hypot(
      this.rawQuad[2].x - this.rawQuad[0].x,
      this.rawQuad[2].y - this.rawQuad[0].y
    );
    // Search radius scales with sheet size and slightly expands if we've been holding
    const gateR = Math.max(24, Math.min(Math.max(w, h) * 0.24, diag * (0.15 + Math.min(this.missedFrames, 10) * 0.015)));

    const matched = [null, null, null, null];
    const usedBlob = new Set();

    // Greedy optimal assignment sorted by distance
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
      // Hand occlusion recovery: reconstruct missing 4th corner from 3 visible marks!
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
      // < 3 visible: hold last good pose smoothly, and if lost for > 18 frames try global re-acquisition
      this.missedFrames++;
      this.visibleCount = vis;
      this.state = 'holding';
      if (this.missedFrames > 18) {
        const reacq = selectBestQuadFromBlobs(blobs, w, h);
        if (reacq) {
          this.rawQuad = reacq;
          this.lastFullQuad = reacq.map((p) => ({ ...p }));
          this.smoothQuad = this.filter.filter(reacq, timestampSec);
          this.visibleCount = 4;
          this.missedFrames = 0;
          this.state = 'locked';
        }
      }
    }

    return { state: this.state, visibleCount: this.visibleCount, quad: this.smoothQuad, blobs };
  }
}

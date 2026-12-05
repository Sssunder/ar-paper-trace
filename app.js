import {
  PaperQuadTracker,
  solveHomography,
  homographyToCssMatrix3d,
  makeCoverMapper,
  snapPointToDarkMark,
} from './tracker.js';

// DOM references
const stage = document.getElementById('stage');
const zoomContainer = document.getElementById('zoomContainer');
const video = document.getElementById('cam');
const demoCanvas = document.getElementById('demoCanvas');
const warpedCanvas = document.getElementById('warpedCanvas');
const hudCanvas = document.getElementById('hudCanvas');
const handlesLayer = document.getElementById('handlesLayer');

const statusLed = document.getElementById('statusLed');
const statusText = document.getElementById('statusText');
const startOverlay = document.getElementById('startOverlay');
const camError = document.getElementById('camError');
const helpModal = document.getElementById('helpModal');
const bottomSheet = document.getElementById('bottomSheet');
const toastEl = document.getElementById('toast');

const btnStartCam = document.getElementById('btnStartCam');
const btnStartDemo = document.getElementById('btnStartDemo');
const btnTorch = document.getElementById('btnTorch');
const btnCamSwitch = document.getElementById('btnCamSwitch');
const btnFreeze = document.getElementById('btnFreeze');
const btnLockUi = document.getElementById('btnLockUi');
const unlockBtn = document.getElementById('unlockBtn');
const btnHelp = document.getElementById('btnHelp');
const btnCloseHelp = document.getElementById('btnCloseHelp');
const btnCollapse = document.getElementById('btnCollapse');

const rangeOpacity = document.getElementById('rangeOpacity');
const valOpacity = document.getElementById('valOpacity');
const rangeScale = document.getElementById('rangeScale');
const valScale = document.getElementById('valScale');
const rangeZoom = document.getElementById('rangeZoom');
const valZoom = document.getElementById('valZoom');
const colorSwatches = document.getElementById('colorSwatches');

const btnTap4 = document.getElementById('btnTap4');
const btnBold = document.getElementById('btnBold');
const btnRotate = document.getElementById('btnRotate');
const btnFlip = document.getElementById('btnFlip');
const btnSeedHandles = document.getElementById('btnSeedHandles');
const btnReset = document.getElementById('btnReset');
const btnUpload = document.getElementById('btnUpload');
const fileInput = document.getElementById('fileInput');
const modeTabs = Array.from(document.querySelectorAll('.mode-tab'));

// Offscreen analysis canvas (fast 320px width)
const analysisCanvas = document.createElement('canvas');
const analysisCtx = analysisCanvas.getContext('2d', { willReadFrequently: true });
const hudCtx = hudCanvas.getContext('2d');
const demoCtx = demoCanvas.getContext('2d');

// App State
const tracker = new PaperQuadTracker();
const state = {
  running: false,
  demoMode: false,
  frozen: false,
  frozenQuadScreen: null,
  showHandles: false,
  draggingHandle: false,
  manualQuadScreen: null,
  tapPickActive: false,
  tapPickPts: [], // analysis coords collected during 4-tap calibration
  lastFrameData: null,
  lastMapper: null,
  opacity: 0.78,
  scale: 1.06,
  zoom: 1.0,
  color: '#ff2d2d',
  bold: false,
  rotationSteps: 0, // 0, 1, 2, 3 (90 deg)
  flipX: false,
  torchOn: false,
  stream: null,
  videoTrack: null,
  cameraDevices: [],
  cameraIdx: 0,
  wakeLock: null,
  sourceImg: null,
  sourceBaseCanvas: null, // alpha mask extracted from skeleton/custom image
  lastScreenQuad: null,
};

// Toast helper
let toastTimer = null;
function showToast(msg) {
  toastEl.textContent = msg;
  toastEl.classList.add('show');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => toastEl.classList.remove('show'), 2200);
}

// Load default skeleton PNG and prepare tinted warpedCanvas
function loadImageFromUrl(url, removeWhiteBg = false) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => {
      state.sourceImg = img;
      prepareSourceAlpha(img, removeWhiteBg);
      renderTintedOverlayImage();
      resolve(img);
    };
    img.onerror = reject;
    img.src = url;
  });
}

function prepareSourceAlpha(img, removeWhiteBg) {
  // Keep canvas crisp (max 1200px long edge so mobile GPU matrix3d stays razor sharp)
  const maxDim = 1200;
  const k = Math.min(1, maxDim / Math.max(img.naturalWidth, img.naturalHeight));
  const w = Math.max(1, Math.round(img.naturalWidth * k));
  const h = Math.max(1, Math.round(img.naturalHeight * k));

  const c = document.createElement('canvas');
  c.width = w;
  c.height = h;
  const ctx = c.getContext('2d', { willReadFrequently: true });
  ctx.drawImage(img, 0, 0, w, h);

  if (removeWhiteBg) {
    const id = ctx.getImageData(0, 0, w, h);
    const d = id.data;
    for (let i = 0; i < d.length; i += 4) {
      const lum = (d[i] * 77 + d[i + 1] * 150 + d[i + 2] * 29) >> 8;
      // Map white (>225) -> transparent, dark -> opaque
      const a = Math.max(0, Math.min(255, Math.round(((232 - lum) / 140) * 255)));
      d[i] = 0;
      d[i + 1] = 0;
      d[i + 2] = 0;
      d[i + 3] = Math.min(d[i + 3], a);
    }
    ctx.putImageData(id, 0, 0);
  }
  state.sourceBaseCanvas = c;
}

function renderTintedOverlayImage() {
  const base = state.sourceBaseCanvas;
  if (!base) return;
  const w = base.width;
  const h = base.height;

  warpedCanvas.width = w;
  warpedCanvas.height = h;
  warpedCanvas.style.width = `${w}px`;
  warpedCanvas.style.height = `${h}px`;

  const ctx = warpedCanvas.getContext('2d');
  ctx.clearRect(0, 0, w, h);

  // Draw base alpha mask (optionally dilated for Bold mode)
  ctx.globalCompositeOperation = 'source-over';
  if (state.bold) {
    const offsets = [
      [-1, 0], [1, 0], [0, -1], [0, 1],
      [-1, -1], [1, 1], [-1, 1], [1, -1], [0, 0],
    ];
    for (const [ox, oy] of offsets) {
      ctx.drawImage(base, ox, oy);
    }
  } else {
    ctx.drawImage(base, 0, 0);
  }

  // Tint non-transparent pixels to selected high-contrast color
  ctx.globalCompositeOperation = 'source-in';
  ctx.fillStyle = state.color;
  ctx.fillRect(0, 0, w, h);
  ctx.globalCompositeOperation = 'source-over';
}

// Compute source quad on warpedCanvas taking into account Scale/Margin, Flip, and 90° Rotation
function getSourceQuadForOverlay() {
  const w = warpedCanvas.width || 1055;
  const h = warpedCanvas.height || 1491;
  // Scale > 1 means expand image outward beyond the 4 corner dots (if dots are inset on A3)
  const s = state.scale;
  const cx = w * 0.5;
  const cy = h * 0.5;
  const hw = (w * 0.5) / s;
  const hh = (h * 0.5) / s;

  let pts = [
    { x: cx - hw, y: cy - hh }, // TL
    { x: cx + hw, y: cy - hh }, // TR
    { x: cx + hw, y: cy + hh }, // BR
    { x: cx - hw, y: cy + hh }, // BL
  ];

  // Apply 90° rotations by cycling corners
  const rot = ((state.rotationSteps % 4) + 4) % 4;
  for (let r = 0; r < rot; r++) {
    pts = [pts[3], pts[0], pts[1], pts[2]];
  }

  // Apply horizontal mirror
  if (state.flipX) {
    pts = [pts[1], pts[0], pts[3], pts[2]];
  }
  return pts;
}

function applyQuadToOverlay(screenQuad) {
  if (!screenQuad || screenQuad.length !== 4) {
    warpedCanvas.style.opacity = '0';
    return;
  }
  const srcQuad = getSourceQuadForOverlay();
  const H = solveHomography(srcQuad, screenQuad);
  if (!H) return;
  warpedCanvas.style.transform = homographyToCssMatrix3d(H);
  warpedCanvas.style.opacity = String(state.opacity);
}

// Draggable handles for Manual mode / Manual corner seeding
const handleLabels = ['ЛВ', 'ПВ', 'ПН', 'ЛН'];
const handleEls = [];

function createHandles() {
  handlesLayer.innerHTML = '';
  handleEls.length = 0;
  for (let i = 0; i < 4; i++) {
    const el = document.createElement('div');
    el.className = 'corner-handle';
    el.dataset.idx = String(i);
    el.innerHTML = `<span>${handleLabels[i]}</span>`;
    handlesLayer.appendChild(el);
    handleEls.push(el);

    let activePtr = null;
    el.addEventListener('pointerdown', (e) => {
      e.preventDefault();
      e.stopPropagation();
      activePtr = e.pointerId;
      state.draggingHandle = true;
      el.setPointerCapture(activePtr);
    });

    el.addEventListener('pointermove', (e) => {
      if (activePtr !== e.pointerId || !state.manualQuadScreen) return;
      const rect = stage.getBoundingClientRect();
      // Account for CSS digital zoom around stage center
      const cx = rect.width * 0.5;
      const cy = rect.height * 0.5;
      const sx = cx + (e.clientX - rect.left - cx) / state.zoom;
      const sy = cy + (e.clientY - rect.top - cy) / state.zoom;
      state.manualQuadScreen[i] = {
        x: Math.max(8, Math.min(rect.width - 8, sx)),
        y: Math.max(8, Math.min(rect.height - 8, sy)),
      };
      positionHandles(state.manualQuadScreen);
      applyQuadToOverlay(state.manualQuadScreen);
      if (state.frozen) {
        state.frozenQuadScreen = state.manualQuadScreen.map((p) => ({ ...p }));
      }
    });

    const endDrag = (e) => {
      if (activePtr !== e.pointerId) return;
      activePtr = null;
      state.draggingHandle = false;
      if (tracker.mode === 'marks' && state.showHandles && state.manualQuadScreen) {
        // Seed the live tracker from user's adjusted handles!
        seedTrackerFromScreenQuad(state.manualQuadScreen);
      }
    };
    el.addEventListener('pointerup', endDrag);
    el.addEventListener('pointercancel', endDrag);
  }
}

function defaultScreenQuad() {
  const w = stage.clientWidth;
  const h = stage.clientHeight;
  // A3 proportion centered on screen
  const padX = w * 0.14;
  const qw = w - padX * 2;
  const qh = Math.min(h * 0.66, qw * 1.414);
  const actualW = qh / 1.414;
  const x0 = (w - actualW) * 0.5;
  const y0 = Math.max(76, (h - qh) * 0.42);
  return [
    { x: x0, y: y0 },
    { x: x0 + actualW, y: y0 },
    { x: x0 + actualW, y: y0 + qh },
    { x: x0, y: y0 + qh },
  ];
}

function positionHandles(quad) {
  if (!quad || !state.showHandles) {
    handlesLayer.style.display = 'none';
    return;
  }
  handlesLayer.style.display = 'block';
  for (let i = 0; i < 4; i++) {
    handleEls[i].style.left = `${quad[i].x}px`;
    handleEls[i].style.top = `${quad[i].y}px`;
  }
}

function seedTrackerFromScreenQuad(screenQuad) {
  const srcW = state.demoMode ? demoCanvas.width : video.videoWidth;
  const srcH = state.demoMode ? demoCanvas.height : video.videoHeight;
  if (!srcW || !srcH || !analysisCanvas.width) return;
  const mapper = makeCoverMapper(
    srcW,
    srcH,
    stage.clientWidth,
    stage.clientHeight,
    analysisCanvas.width,
    analysisCanvas.height
  );
  const analysisPts = screenQuad.map((p) => mapper.screenToAnalysis(p.x, p.y));
  tracker.seedCorners(analysisPts, performance.now() * 0.001);
}

// Wake Lock so phone screen stays awake while drawing
async function requestWakeLock() {
  try {
    if ('wakeLock' in navigator) {
      state.wakeLock = await navigator.wakeLock.request('screen');
    }
  } catch {
    // Ignore if unavailable
  }
}

document.addEventListener('visibilitychange', () => {
  if (document.visibilityState === 'visible' && state.running) {
    requestWakeLock();
  }
});

// Camera Setup (supports multiple rear lenses on Xiaomi Ultra!)
async function enumerateCameras() {
  try {
    const devs = await navigator.mediaDevices.enumerateDevices();
    const videos = devs.filter((d) => d.kind === 'videoinput');
    // Prefer rear cameras first
    const rear = videos.filter((d) => /back|rear|environment|wide|ultra/i.test(d.label));
    state.cameraDevices = rear.length > 0 ? rear : videos;
  } catch {
    state.cameraDevices = [];
  }
}

async function startCamera(deviceId = null) {
  camError.style.display = 'none';
  if (state.stream) {
    for (const t of state.stream.getTracks()) t.stop();
  }

  const videoConstraints = deviceId
    ? { deviceId: { exact: deviceId }, width: { ideal: 1280, max: 1920 }, height: { ideal: 1280, max: 1920 } }
    : { facingMode: { ideal: 'environment' }, width: { ideal: 1280, max: 1920 }, height: { ideal: 1280, max: 1920 } };

  try {
    let stream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({ video: videoConstraints, audio: false });
    } catch {
      // Fallback for strict Android/Xiaomi HALs that reject resolution hints
      stream = await navigator.mediaDevices.getUserMedia({
        video: deviceId ? { deviceId: { exact: deviceId } } : { facingMode: 'environment' },
        audio: false,
      });
    }
    state.stream = stream;
    state.videoTrack = stream.getVideoTracks()[0];
    state.demoMode = false;
    video.style.display = 'block';
    demoCanvas.style.display = 'none';
    video.srcObject = stream;
    await video.play();

    if (state.cameraDevices.length === 0) {
      await enumerateCameras();
    }
    startOverlay.style.display = 'none';
    state.running = true;
    requestWakeLock();
    showToast('Камера активна — наведи на 4 метки листа А3');
  } catch (err) {
    camError.style.display = 'block';
    camError.textContent =
      `Не удалось открыть камеру (${err.name || 'Ошибка'}). ` +
      `Проверь разрешение камеры в Chrome и убедись, что страница открыта по HTTPS.`;
  }
}

// Synthetic Demo Mode (moving tilted A3 paper + 4 corner marks + periodic hand occlusion!)
let demoStartTime = 0;
function startDemoMode() {
  state.demoMode = true;
  state.running = true;
  video.style.display = 'none';
  demoCanvas.style.display = 'block';
  demoCanvas.width = 720;
  demoCanvas.height = 1280;
  demoStartTime = performance.now();
  startOverlay.style.display = 'none';
  tracker.reset();
  showToast('Демо-режим: имитация листа А3 + перекрытие угла рукой');
}

function renderDemoFrame(nowMs) {
  const t = (nowMs - demoStartTime) * 0.001;
  const w = demoCanvas.width;
  const h = demoCanvas.height;

  // Dark wooden desk with gentle lamp gradient
  const bgGrad = demoCtx.createRadialGradient(w * 0.35, h * 0.25, 40, w * 0.5, h * 0.5, h * 0.85);
  bgGrad.addColorStop(0, '#5a4636');
  bgGrad.addColorStop(1, '#261d17');
  demoCtx.fillStyle = bgGrad;
  demoCtx.fillRect(0, 0, w, h);

  // Gently moving & perspective-tilting A3 sheet
  const cx = w * 0.5 + Math.sin(t * 0.7) * 32;
  const cy = h * 0.46 + Math.cos(t * 0.5) * 26;
  const tilt = Math.sin(t * 0.9) * 24;
  const pitch = Math.cos(t * 0.6) * 20;
  const hw = 225;
  const hh = 318; // A3 ratio 1:1.414

  const paper = [
    { x: cx - hw + tilt, y: cy - hh + pitch },
    { x: cx + hw - tilt * 0.6, y: cy - hh - pitch * 0.5 },
    { x: cx + hw + tilt * 0.8, y: cy + hh + pitch * 0.4 },
    { x: cx - hw - tilt * 0.5, y: cy + hh - pitch * 0.6 },
  ];

  // Paper drop shadow
  demoCtx.save();
  demoCtx.shadowColor = 'rgba(0,0,0,0.45)';
  demoCtx.shadowBlur = 24;
  demoCtx.shadowOffsetY = 10;
  demoCtx.beginPath();
  demoCtx.moveTo(paper[0].x, paper[0].y);
  for (let i = 1; i < 4; i++) demoCtx.lineTo(paper[i].x, paper[i].y);
  demoCtx.closePath();
  // Realistic uneven desk-lamp illumination across the white paper
  const pGrad = demoCtx.createLinearGradient(paper[0].x, paper[0].y, paper[2].x, paper[2].y);
  pGrad.addColorStop(0, '#f8f7f2');
  pGrad.addColorStop(1, '#d8d4ca');
  demoCtx.fillStyle = pGrad;
  demoCtx.fill();
  demoCtx.restore();

  // Compute 4 corner marks inset 7% from paper corners using bilinear interpolation
  const bilerp = (u, v) => ({
    x:
      paper[0].x * (1 - u) * (1 - v) +
      paper[1].x * u * (1 - v) +
      paper[2].x * u * v +
      paper[3].x * (1 - u) * v,
    y:
      paper[0].y * (1 - u) * (1 - v) +
      paper[1].y * u * (1 - v) +
      paper[2].y * u * v +
      paper[3].y * (1 - u) * v,
  });

  const inset = 0.065;
  const marks = [
    bilerp(inset, inset),
    bilerp(1 - inset, inset),
    bilerp(1 - inset, 1 - inset),
    bilerp(inset, 1 - inset),
  ];

  // Draw 4 solid black corner dots
  demoCtx.fillStyle = '#141414';
  for (const m of marks) {
    demoCtx.beginPath();
    demoCtx.arc(m.x, m.y, 13, 0, Math.PI * 2);
    demoCtx.fill();
  }

  // Every 6 seconds, simulate a drawing hand briefly covering bottom-right corner mark (for 2.2s)
  const cycle = t % 6.5;
  if (cycle > 3.5 && cycle < 5.7) {
    const coverPt = marks[2];
    demoCtx.fillStyle = '#d4a37f';
    demoCtx.beginPath();
    demoCtx.ellipse(coverPt.x + 18, coverPt.y + 18, 62, 40, -0.5, 0, Math.PI * 2);
    demoCtx.fill();
    // Pencil
    demoCtx.strokeStyle = '#333';
    demoCtx.lineWidth = 7;
    demoCtx.beginPath();
    demoCtx.moveTo(coverPt.x - 16, coverPt.y - 16);
    demoCtx.lineTo(coverPt.x + 85, coverPt.y + 55);
    demoCtx.stroke();
  }
}

// Draw clean HUD feedback (subtle frame + corner reticles + searching candidate blobs)
function drawHud(screenQuad, result, mapper) {
  const cw = stage.clientWidth;
  const ch = stage.clientHeight;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  if (hudCanvas.width !== Math.round(cw * dpr) || hudCanvas.height !== Math.round(ch * dpr)) {
    hudCanvas.width = Math.round(cw * dpr);
    hudCanvas.height = Math.round(ch * dpr);
  }
  hudCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
  hudCtx.clearRect(0, 0, cw, ch);

  // If 4-tap picking mode is active, draw numbered targets for already-tapped corners
  if (state.tapPickActive && mapper) {
    for (let i = 0; i < state.tapPickPts.length; i++) {
      const sp = mapper.analysisToScreen(state.tapPickPts[i].x, state.tapPickPts[i].y);
      hudCtx.beginPath();
      hudCtx.arc(sp.x, sp.y, 14, 0, Math.PI * 2);
      hudCtx.fillStyle = 'rgba(40, 209, 96, 0.28)';
      hudCtx.fill();
      hudCtx.lineWidth = 2.5;
      hudCtx.strokeStyle = '#28d160';
      hudCtx.stroke();
      hudCtx.fillStyle = '#ffffff';
      hudCtx.font = 'bold 13px sans-serif';
      hudCtx.textAlign = 'center';
      hudCtx.textBaseline = 'middle';
      hudCtx.fillText(String(i + 1), sp.x, sp.y);
    }
  }

  // If searching in marks mode (or picking 4 points), highlight valid white-paper dot candidates
  if ((result.state === 'searching' || state.tapPickActive) && result.blobs && mapper) {
    hudCtx.strokeStyle = 'rgba(255, 184, 0, 0.9)';
    hudCtx.lineWidth = 2;
    for (const b of result.blobs.slice(0, 8)) {
      const sp = mapper.analysisToScreen(b.x, b.y);
      hudCtx.beginPath();
      hudCtx.arc(sp.x, sp.y, 11, 0, Math.PI * 2);
      hudCtx.stroke();
    }
  }

  if (!screenQuad) return;

  const color =
    state.frozen || result.state === 'manual'
      ? 'rgba(47, 140, 255, 0.85)'
      : result.state === 'occluded'
      ? 'rgba(255, 184, 0, 0.9)'
      : result.state === 'holding'
      ? 'rgba(255, 90, 90, 0.7)'
      : 'rgba(40, 209, 96, 0.75)';

  // Thin crisp frame around tracked sheet corners
  hudCtx.strokeStyle = color;
  hudCtx.lineWidth = 1.75;
  hudCtx.setLineDash(result.state === 'occluded' || result.state === 'holding' ? [6, 5] : []);
  hudCtx.beginPath();
  hudCtx.moveTo(screenQuad[0].x, screenQuad[0].y);
  for (let i = 1; i < 4; i++) hudCtx.lineTo(screenQuad[i].x, screenQuad[i].y);
  hudCtx.closePath();
  hudCtx.stroke();
  hudCtx.setLineDash([]);

  // Minimal corner target rings
  if (!state.showHandles) {
    for (let i = 0; i < 4; i++) {
      const p = screenQuad[i];
      hudCtx.beginPath();
      hudCtx.arc(p.x, p.y, 7, 0, Math.PI * 2);
      hudCtx.strokeStyle = color;
      hudCtx.lineWidth = 2;
      hudCtx.stroke();
    }
  }
}

function updateStatusBadge(result) {
  statusLed.className = 'led';
  if (state.tapPickActive) {
    const names = ['1/4: Лев. верх', '2/4: Прав. верх', '3/4: Прав. низ', '4/4: Лев. низ'];
    statusLed.classList.add('occluded');
    statusText.textContent = `Тапни ${names[state.tapPickPts.length] || ''}`;
    return;
  }
  if (state.frozen) {
    statusLed.classList.add('frozen');
    statusText.textContent = 'Заморожен';
    return;
  }
  if (tracker.mode === 'manual') {
    statusLed.classList.add('manual');
    statusText.textContent = 'Ручной (штатив)';
    return;
  }
  if (result.state === 'locked') {
    statusLed.classList.add('locked');
    statusText.textContent = tracker.mode === 'marks' ? 'Привязан 4/4' : 'Лист А3 захвачен';
  } else if (result.state === 'occluded') {
    statusLed.classList.add('occluded');
    statusText.textContent = 'Рука на угле · 3/4';
  } else if (result.state === 'holding') {
    statusLed.classList.add('occluded');
    statusText.textContent = `Держу контур (${result.visibleCount}/4)`;
  } else {
    statusText.textContent =
      tracker.mode === 'marks'
        ? `Ищу 4 метки (${result.visibleCount}/4)…`
        : 'Наведи на лист А3…';
  }
}

// Main 60 FPS processing loop
function tick(nowMs) {
  requestAnimationFrame(tick);
  if (!state.running) return;

  if (state.demoMode) {
    renderDemoFrame(nowMs);
  }

  const srcEl = state.demoMode ? demoCanvas : video;
  const srcW = state.demoMode ? demoCanvas.width : video.videoWidth;
  const srcH = state.demoMode ? demoCanvas.height : video.videoHeight;
  if (!srcW || !srcH) return;

  // Use 480px analysis width so small 5-7mm pen dots on A4/A3 stay crisp and detectable
  const targetW = 480;
  const targetH = Math.max(240, Math.round((srcH / srcW) * targetW));
  if (analysisCanvas.width !== targetW || analysisCanvas.height !== targetH) {
    analysisCanvas.width = targetW;
    analysisCanvas.height = targetH;
  }

  const mapper = makeCoverMapper(
    srcW,
    srcH,
    stage.clientWidth,
    stage.clientHeight,
    targetW,
    targetH
  );
  state.lastMapper = mapper;

  // If frozen or manual mode -> skip CV tracking and hold exact perspective quad
  if (state.frozen && state.frozenQuadScreen) {
    applyQuadToOverlay(state.frozenQuadScreen);
    drawHud(state.frozenQuadScreen, { state: 'manual' }, mapper);
    updateStatusBadge({ state: 'manual' });
    return;
  }

  if (tracker.mode === 'manual') {
    if (!state.manualQuadScreen) {
      state.manualQuadScreen = defaultScreenQuad();
    }
    state.showHandles = !state.tapPickActive;
    positionHandles(state.showHandles ? state.manualQuadScreen : null);
    applyQuadToOverlay(state.manualQuadScreen);
    drawHud(state.tapPickActive ? null : state.manualQuadScreen, { state: 'manual' }, mapper);
    updateStatusBadge({ state: 'manual' });
    return;
  }

  // Draw current video frame into analysis buffer and run CV tracker
  analysisCtx.drawImage(srcEl, 0, 0, targetW, targetH);
  const frameData = analysisCtx.getImageData(0, 0, targetW, targetH).data;
  state.lastFrameData = frameData;
  const result = state.tapPickActive
    ? { state: 'searching', visibleCount: state.tapPickPts.length, quad: null, blobs: tracker.lastBlobs }
    : tracker.update(frameData, targetW, targetH, nowMs * 0.001);

  let screenQuad = null;
  if (result.quad) {
    screenQuad = result.quad.map((p) => mapper.analysisToScreen(p.x, p.y));
    state.lastScreenQuad = screenQuad;
    if (!state.draggingHandle) {
      if (state.showHandles) {
        state.manualQuadScreen = screenQuad.map((p) => ({ ...p }));
        positionHandles(state.manualQuadScreen);
      }
      applyQuadToOverlay(screenQuad);
    }
  } else if (!state.draggingHandle) {
    warpedCanvas.style.opacity = '0';
  }

  drawHud(screenQuad, result, mapper);
  updateStatusBadge(result);
}

// UI Events
btnStartCam.addEventListener('click', () => startCamera());
btnStartDemo.addEventListener('click', () => startDemoMode());

btnHelp.addEventListener('click', () => helpModal.classList.add('open'));
btnCloseHelp.addEventListener('click', () => helpModal.classList.remove('open'));
helpModal.addEventListener('click', (e) => {
  if (e.target === helpModal) helpModal.classList.remove('open');
});

btnCollapse.addEventListener('click', () => {
  const collapsed = bottomSheet.classList.toggle('collapsed');
  btnCollapse.textContent = collapsed ? '▴' : '▾';
});

btnLockUi.addEventListener('click', () => {
  document.body.classList.add('ui-locked');
  showToast('Экран заблокирован от случайных нажатий');
});

unlockBtn.addEventListener('click', () => {
  document.body.classList.remove('ui-locked');
});

btnFreeze.addEventListener('click', () => {
  if (!state.frozen) {
    const q = state.lastScreenQuad || state.manualQuadScreen;
    if (!q) {
      showToast('Сначала наведи на лист, чтобы было что заморозить');
      return;
    }
    state.frozen = true;
    state.frozenQuadScreen = q.map((p) => ({ ...p }));
    btnFreeze.classList.add('active');
    showToast('Позиция заморожена');
  } else {
    state.frozen = false;
    state.frozenQuadScreen = null;
    btnFreeze.classList.remove('active');
    showToast('Трекинг снова активен');
  }
});

btnTorch.addEventListener('click', async () => {
  if (!state.videoTrack) {
    showToast('Фонарик доступен только с камерой');
    return;
  }
  const caps = state.videoTrack.getCapabilities ? state.videoTrack.getCapabilities() : {};
  if (!caps.torch) {
    showToast('Этот объектив не отдаёт фонарик в браузер');
    return;
  }
  state.torchOn = !state.torchOn;
  try {
    await state.videoTrack.applyConstraints({ advanced: [{ torch: state.torchOn }] });
    btnTorch.classList.toggle('warn-active', state.torchOn);
  } catch {
    state.torchOn = false;
    showToast('Не удалось включить фонарик');
  }
});

btnCamSwitch.addEventListener('click', async () => {
  if (state.demoMode) {
    await startCamera();
    return;
  }
  await enumerateCameras();
  if (state.cameraDevices.length <= 1) {
    showToast('Браузер видит только 1 заднюю камеру');
    return;
  }
  state.cameraIdx = (state.cameraIdx + 1) % state.cameraDevices.length;
  const dev = state.cameraDevices[state.cameraIdx];
  state.torchOn = false;
  btnTorch.classList.remove('warn-active');
  await startCamera(dev.deviceId);
  showToast(`Камера: ${dev.label || '#' + (state.cameraIdx + 1)}`);
});

// Mode switching
for (const tab of modeTabs) {
  tab.addEventListener('click', () => {
    const mode = tab.dataset.mode;
    modeTabs.forEach((t) => t.classList.toggle('active', t === tab));
    state.frozen = false;
    btnFreeze.classList.remove('active');
    tracker.setMode(mode);

    if (mode === 'manual') {
      state.manualQuadScreen = state.lastScreenQuad
        ? state.lastScreenQuad.map((p) => ({ ...p }))
        : defaultScreenQuad();
      state.showHandles = true;
      positionHandles(state.manualQuadScreen);
      showToast('Перетащи 4 зелёные точки на углы листа А3');
    } else {
      state.showHandles = false;
      positionHandles(null);
      showToast(mode === 'marks' ? 'Режим 4 меток по углам' : 'Режим контура белого листа А3');
    }
  });
}

btnTap4.addEventListener('click', () => {
  state.tapPickActive = !state.tapPickActive;
  state.tapPickPts = [];
  btnTap4.classList.toggle('active', state.tapPickActive);
  if (state.tapPickActive) {
    state.frozen = false;
    btnFreeze.classList.remove('active');
    state.showHandles = false;
    positionHandles(null);
    if (tracker.mode === 'paper') {
      tracker.setMode('marks');
      modeTabs.forEach((t) => t.classList.toggle('active', t.dataset.mode === 'marks'));
    }
    showToast('Тапни по очереди 4 точки: Лев.верх → Прав.верх → Прав.низ → Лев.низ');
  } else {
    showToast('Режим указания точек отменён');
  }
});

// Tap directly on camera viewport to pick & magnetically snap 4 corner marks
stage.addEventListener('pointerdown', (e) => {
  if (!state.tapPickActive || !state.lastMapper) return;
  if (e.target.closest('#topBar, #bottomSheet, #startOverlay, #helpModal, .corner-handle')) return;
  e.preventDefault();

  const rect = stage.getBoundingClientRect();
  const cx = rect.width * 0.5;
  const cy = rect.height * 0.5;
  const sx = cx + (e.clientX - rect.left - cx) / state.zoom;
  const sy = cy + (e.clientY - rect.top - cy) / state.zoom;
  const ap = state.lastMapper.screenToAnalysis(sx, sy);

  let finalPt = ap;
  if (tracker.mode === 'marks' && state.lastFrameData && analysisCanvas.width) {
    const snapped = snapPointToDarkMark(
      state.lastFrameData,
      analysisCanvas.width,
      analysisCanvas.height,
      ap.x,
      ap.y,
      36
    );
    finalPt = { x: snapped.x, y: snapped.y };
  }

  state.tapPickPts.push(finalPt);
  if (state.tapPickPts.length >= 4) {
    const pts = state.tapPickPts.slice(0, 4);
    state.tapPickActive = false;
    state.tapPickPts = [];
    btnTap4.classList.remove('active');

    if (tracker.mode === 'manual') {
      state.manualQuadScreen = pts.map((p) => state.lastMapper.analysisToScreen(p.x, p.y));
      positionHandles(state.manualQuadScreen);
      applyQuadToOverlay(state.manualQuadScreen);
      showToast('4 угла зафиксированы!');
    } else {
      tracker.seedCorners(pts, performance.now() * 0.001);
      showToast('Привязано к твоим 4 точкам!');
    }
  }
});

btnSeedHandles.addEventListener('click', () => {
  state.showHandles = !state.showHandles;
  btnSeedHandles.classList.toggle('active', state.showHandles);
  if (state.showHandles) {
    state.manualQuadScreen = state.lastScreenQuad
      ? state.lastScreenQuad.map((p) => ({ ...p }))
      : defaultScreenQuad();
    positionHandles(state.manualQuadScreen);
    showToast('Подвинь зелёные кружки прямо на свои 4 метки');
  } else {
    positionHandles(null);
  }
});

btnReset.addEventListener('click', () => {
  state.frozen = false;
  btnFreeze.classList.remove('active');
  state.lastScreenQuad = null;
  tracker.reset();
  if (tracker.mode === 'manual') {
    state.manualQuadScreen = defaultScreenQuad();
    positionHandles(state.manualQuadScreen);
  }
  showToast('Перезахват меток…');
});

rangeOpacity.addEventListener('input', () => {
  state.opacity = Number(rangeOpacity.value) / 100;
  valOpacity.textContent = `${rangeOpacity.value}%`;
  if (warpedCanvas.style.opacity !== '0') {
    warpedCanvas.style.opacity = String(state.opacity);
  }
});

rangeScale.addEventListener('input', () => {
  state.scale = Number(rangeScale.value) / 100;
  valScale.textContent = `${rangeScale.value}%`;
  const q = state.frozen ? state.frozenQuadScreen : state.lastScreenQuad || state.manualQuadScreen;
  if (q) applyQuadToOverlay(q);
});

rangeZoom.addEventListener('input', async () => {
  const z = Number(rangeZoom.value) / 100;
  state.zoom = z;
  valZoom.textContent = `${z.toFixed(1)}×`;
  // Smooth CSS zoom around viewport center preserves exact alignment between video & overlay!
  zoomContainer.style.transform = z === 1 ? '' : `scale(${z})`;
});

colorSwatches.addEventListener('click', (e) => {
  const btn = e.target.closest('.swatch');
  if (!btn) return;
  colorSwatches.querySelectorAll('.swatch').forEach((s) => s.classList.remove('active'));
  btn.classList.add('active');
  state.color = btn.dataset.color;
  renderTintedOverlayImage();
});

btnBold.addEventListener('click', () => {
  state.bold = !state.bold;
  btnBold.classList.toggle('active', state.bold);
  renderTintedOverlayImage();
});

btnRotate.addEventListener('click', () => {
  state.rotationSteps = (state.rotationSteps + 1) % 4;
  const q = state.frozen ? state.frozenQuadScreen : state.lastScreenQuad || state.manualQuadScreen;
  if (q) applyQuadToOverlay(q);
  showToast(`Поворот: ${state.rotationSteps * 90}°`);
});

btnFlip.addEventListener('click', () => {
  state.flipX = !state.flipX;
  btnFlip.classList.toggle('active', state.flipX);
  const q = state.frozen ? state.frozenQuadScreen : state.lastScreenQuad || state.manualQuadScreen;
  if (q) applyQuadToOverlay(q);
});

btnUpload.addEventListener('click', () => fileInput.click());
fileInput.addEventListener('change', () => {
  const file = fileInput.files && fileInput.files[0];
  if (!file) return;
  const url = URL.createObjectURL(file);
  loadImageFromUrl(url, true)
    .then(() => {
      showToast('Картинка загружена (белый фон убран)');
      URL.revokeObjectURL(url);
    })
    .catch(() => showToast('Не удалось прочитать картинку'));
});

// Boot
createHandles();
loadImageFromUrl('./skeleton.png', false).catch(() => {
  showToast('Не удалось загрузить встроенный скелет');
});
requestAnimationFrame(tick);

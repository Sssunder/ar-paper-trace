// Native Google ARCore 6-DoF Plane Anchor via WebXR (immersive-ar + hit-test + anchors + WebGL)
// Zero dependencies, exact physical A3 (0.297 x 0.420 m) and A4 (0.210 x 0.297 m) real-world scale.

const PAPER_SIZES = {
  A3: { w: 0.297, h: 0.420 },
  A4: { w: 0.210, h: 0.297 },
};

const xrCanvas = document.getElementById('xrCanvas');
const startScreen = document.getElementById('startScreen');
const btnEnterAr = document.getElementById('btnEnterAr');
const supportNote = document.getElementById('supportNote');
const xrOverlay = document.getElementById('xrOverlay');

const led = document.getElementById('led');
const statusTxt = document.getElementById('statusTxt');
const btnLock = document.getElementById('btnLock');
const btnExit = document.getElementById('btnExit');
const unlockBtn = document.getElementById('unlockBtn');

const placeBar = document.getElementById('placeBar');
const btnPlace = document.getElementById('btnPlace');
const fmtBtns = Array.from(document.querySelectorAll('.fmt-btn'));

const controlsSheet = document.getElementById('controlsSheet');
const btnFmtToggle = document.getElementById('btnFmtToggle');
const btnReplace = document.getElementById('btnReplace');
const btnCollapse = document.getElementById('btnCollapse');
const rngOpacity = document.getElementById('rngOpacity');
const valOpacity = document.getElementById('valOpacity');
const rngScale = document.getElementById('rngScale');
const valScale = document.getElementById('valScale');
const rngYaw = document.getElementById('rngYaw');
const valYaw = document.getElementById('valYaw');
const btnYawMinus = document.getElementById('btnYawMinus');
const btnYawPlus = document.getElementById('btnYawPlus');
const swatches = document.getElementById('swatches');
const btnBold = document.getElementById('btnBold');
const btnFrame = document.getElementById('btnFrame');
const btnFlip = document.getElementById('btnFlip');
const btnUpload = document.getElementById('btnUpload');
const fileInput = document.getElementById('fileInput');
const btnCenterNudge = document.getElementById('btnCenterNudge');
const nudgeBtns = Array.from(document.querySelectorAll('.nudge-btn'));

// Prevent UI interactions from firing XR select events
xrOverlay.addEventListener('beforexrselect', (e) => {
  e.preventDefault();
});

// State (default tuned for physical A4: 21.0 x 29.7 cm)
const st = {
  format: 'A4',
  scale: 1.0,
  opacity: 0.85,
  yawDeg: 0,
  baseYawRad: 0, // initial phone-facing yaw captured at placement
  nudgeX: 0,
  nudgeZ: 0,
  color: '#ff2d2d',
  bold: false,
  showFrame: true,
  flipX: false,

  // WebXR runtime
  session: null,
  gl: null,
  refSpace: null,
  viewerSpace: null,
  hitTestSource: null,
  placed: false,
  anchor: null,
  placedMatrix: null, // fallback 4x4 Float32Array if anchor unavailable
  latestHitMatrix: null,
  latestHitResult: null,
  latestViewerYaw: 0,
  pendingPlaceRequest: false,

  // GL objects
  prog: null,
  vbo: null,
  tex: null,
  uMVP: null,
  uTex: null,
  uOpacity: null,
  uFlipX: null,
  uFrameMode: null,
  uFrameColor: null,

  // Image mask canvas
  baseMaskCanvas: null,
  texCanvas: document.createElement('canvas'),
};

// Minimal 4x4 column-major matrix helpers (WebGL / WebXR standard)
function mat4Mul(out, a, b) {
  for (let c = 0; c < 4; c++) {
    const b0 = b[c * 4 + 0];
    const b1 = b[c * 4 + 1];
    const b2 = b[c * 4 + 2];
    const b3 = b[c * 4 + 3];
    out[c * 4 + 0] = a[0] * b0 + a[4] * b1 + a[8] * b2 + a[12] * b3;
    out[c * 4 + 1] = a[1] * b0 + a[5] * b1 + a[9] * b2 + a[13] * b3;
    out[c * 4 + 2] = a[2] * b0 + a[6] * b1 + a[10] * b2 + a[14] * b3;
    out[c * 4 + 3] = a[3] * b0 + a[7] * b1 + a[11] * b2 + a[15] * b3;
  }
  return out;
}

function mat4TRS(tx, ty, tz, yawRad, sx, sy, sz) {
  const c = Math.cos(yawRad);
  const s = Math.sin(yawRad);
  // Column-major: T * Ry(yaw) * S
  return new Float32Array([
    c * sx,  0, -s * sx, 0,
    0,       sy, 0,      0,
    s * sz,  0,  c * sz, 0,
    tx,      ty, tz,     1,
  ]);
}

function extractHorizontalMatrix(hitMatrix, viewerYaw) {
  // Keep exact 3D hit translation (px, py, pz) on the horizontal table plane,
  // aligned cleanly horizontal (flat XZ) with yaw facing the user so skull is right-side up!
  const px = hitMatrix[12];
  const py = hitMatrix[13];
  const pz = hitMatrix[14];
  return mat4TRS(px, py, pz, viewerYaw, 1, 1, 1);
}

// Load skeleton image and build crisp tinted texture
function loadSourceImage(url, removeWhiteBg = false) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => {
      const maxDim = 1491;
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
          const a = Math.max(0, Math.min(255, Math.round(((232 - lum) / 140) * 255)));
          d[i] = 0; d[i + 1] = 0; d[i + 2] = 0;
          d[i + 3] = Math.min(d[i + 3], a);
        }
        ctx.putImageData(id, 0, 0);
      }

      st.baseMaskCanvas = c;
      rebuildTexture();
      resolve();
    };
    img.onerror = reject;
    img.src = url;
  });
}

function rebuildTexture() {
  const base = st.baseMaskCanvas;
  if (!base) return;
  const tc = st.texCanvas;
  tc.width = base.width;
  tc.height = base.height;
  const ctx = tc.getContext('2d');
  ctx.clearRect(0, 0, tc.width, tc.height);

  ctx.globalCompositeOperation = 'source-over';
  if (st.bold) {
    const offs = [[-1, 0], [1, 0], [0, -1], [0, 1], [-1, -1], [1, 1], [-1, 1], [1, -1], [0, 0]];
    for (const [ox, oy] of offs) ctx.drawImage(base, ox, oy);
  } else {
    ctx.drawImage(base, 0, 0);
  }

  ctx.globalCompositeOperation = 'source-in';
  ctx.fillStyle = st.color;
  ctx.fillRect(0, 0, tc.width, tc.height);
  ctx.globalCompositeOperation = 'source-over';

  uploadTextureToGL();
}

function uploadTextureToGL() {
  const gl = st.gl;
  if (!gl || !st.tex || !st.texCanvas.width) return;
  gl.bindTexture(gl.TEXTURE_2D, st.tex);
  gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, st.texCanvas);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);

  // WebGL2 supports NPOT mipmaps + anisotropic filtering -> razor-sharp lines at tilted angles on A4!
  const isWebGL2 = typeof WebGL2RenderingContext !== 'undefined' && gl instanceof WebGL2RenderingContext;
  if (isWebGL2) {
    gl.generateMipmap(gl.TEXTURE_2D);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
    const aniso =
      gl.getExtension('EXT_texture_filter_anisotropic') ||
      gl.getExtension('WEBKIT_EXT_texture_filter_anisotropic');
    if (aniso) {
      const maxAniso = gl.getParameter(aniso.MAX_TEXTURE_MAX_ANISOTROPY_EXT) || 4;
      gl.texParameterf(gl.TEXTURE_2D, aniso.TEXTURE_MAX_ANISOTROPY_EXT, Math.min(maxAniso, 8));
    }
  } else {
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  }
}

function initWebGL(gl) {
  const vsSrc = `
    attribute vec3 aPos;
    attribute vec2 aUv;
    uniform mat4 uMVP;
    uniform float uFlipX;
    varying vec2 vUv;
    void main() {
      gl_Position = uMVP * vec4(aPos, 1.0);
      vUv = vec2(uFlipX > 0.5 ? (1.0 - aUv.x) : aUv.x, aUv.y);
    }
  `;
  const fsSrc = `
    precision mediump float;
    uniform sampler2D uTex;
    uniform float uOpacity;
    uniform float uFrameMode;
    uniform vec4 uFrameColor;
    varying vec2 vUv;
    void main() {
      // Crisp A4/A3 border + bold L-shaped corner guides for exact alignment with paper corners
      float bx = min(vUv.x, 1.0 - vUv.x);
      float by = min(vUv.y, 1.0 - vUv.y);
      float thinEdge = max(step(bx, 0.005), step(by, 0.0036));
      float cornerZone = step(bx, 0.08) * step(by, 0.06);
      float boldCorner = cornerZone * max(step(bx, 0.014), step(by, 0.010));
      vec4 texCol = texture2D(uTex, vUv);

      if (uFrameMode > 0.5 && boldCorner > 0.5) {
        gl_FragColor = vec4(uFrameColor.rgb, 1.0);
        return;
      }
      if (uFrameMode > 0.5 && thinEdge > 0.5) {
        gl_FragColor = vec4(uFrameColor.rgb, uFrameColor.a * 0.55);
        return;
      }
      if (texCol.a < 0.03) discard;
      gl_FragColor = vec4(texCol.rgb, texCol.a * uOpacity);
    }
  `;

  const compile = (type, src) => {
    const sh = gl.createShader(type);
    gl.shaderSource(sh, src);
    gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
      throw new Error(gl.getShaderInfoLog(sh));
    }
    return sh;
  };

  const prog = gl.createProgram();
  gl.attachShader(prog, compile(gl.VERTEX_SHADER, vsSrc));
  gl.attachShader(prog, compile(gl.FRAGMENT_SHADER, fsSrc));
  gl.linkProgram(prog);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
    throw new Error(gl.getProgramInfoLog(prog));
  }

  // Unit quad lying flat in XZ plane (y = +0.001m above detected paper surface)
  // Top-left (-0.5, -0.5) -> uv (0, 0), Bottom-right (+0.5, +0.5) -> uv (1, 1)
  const verts = new Float32Array([
    -0.5, 0.001, -0.5,  0, 0,
     0.5, 0.001, -0.5,  1, 0,
    -0.5, 0.001,  0.5,  0, 1,
     0.5, 0.001, -0.5,  1, 0,
     0.5, 0.001,  0.5,  1, 1,
    -0.5, 0.001,  0.5,  0, 1,
  ]);
  const vbo = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
  gl.bufferData(gl.ARRAY_BUFFER, verts, gl.STATIC_DRAW);

  const tex = gl.createTexture();

  st.prog = prog;
  st.vbo = vbo;
  st.tex = tex;
  st.uMVP = gl.getUniformLocation(prog, 'uMVP');
  st.uTex = gl.getUniformLocation(prog, 'uTex');
  st.uOpacity = gl.getUniformLocation(prog, 'uOpacity');
  st.uFlipX = gl.getUniformLocation(prog, 'uFlipX');
  st.uFrameMode = gl.getUniformLocation(prog, 'uFrameMode');
  st.uFrameColor = gl.getUniformLocation(prog, 'uFrameColor');

  uploadTextureToGL();
}

function drawQuad(gl, view, baseMatrix, isPreview) {
  const dim = PAPER_SIZES[st.format];
  const w = dim.w * st.scale;
  const h = dim.h * st.scale;
  const extraYaw = (st.yawDeg * Math.PI) / 180;

  // Local adjustment in paper coordinates: nudge + rotation + physical size scale
  const localAdjust = mat4TRS(st.nudgeX, 0, st.nudgeZ, extraYaw, w, 1, h);
  const model = mat4Mul(new Float32Array(16), baseMatrix, localAdjust);
  const mv = mat4Mul(new Float32Array(16), view.transform.inverse.matrix, model);
  const mvp = mat4Mul(new Float32Array(16), view.projectionMatrix, mv);

  gl.useProgram(st.prog);
  gl.bindBuffer(gl.ARRAY_BUFFER, st.vbo);

  const aPos = gl.getAttribLocation(st.prog, 'aPos');
  const aUv = gl.getAttribLocation(st.prog, 'aUv');
  gl.enableVertexAttribArray(aPos);
  gl.enableVertexAttribArray(aUv);
  gl.vertexAttribPointer(aPos, 3, gl.FLOAT, false, 20, 0);
  gl.vertexAttribPointer(aUv, 2, gl.FLOAT, false, 20, 12);

  gl.activeTexture(gl.TEXTURE0);
  gl.bindTexture(gl.TEXTURE_2D, st.tex);
  gl.uniform1i(st.uTex, 0);
  gl.uniformMatrix4fv(st.uMVP, false, mvp);
  gl.uniform1f(st.uOpacity, isPreview ? Math.min(0.65, st.opacity) : st.opacity);
  gl.uniform1f(st.uFlipX, st.flipX ? 1.0 : 0.0);
  gl.uniform1f(st.uFrameMode, (isPreview || st.showFrame) ? 1.0 : 0.0);
  if (isPreview) {
    gl.uniform4f(st.uFrameColor, 0.16, 0.82, 0.38, 0.92); // bright green reticle frame before lock
  } else {
    gl.uniform4f(st.uFrameColor, 0.18, 0.55, 1.0, 0.72); // subtle blue border after lock
  }

  gl.disable(gl.CULL_FACE);
  gl.disable(gl.DEPTH_TEST);
  gl.enable(gl.BLEND);
  gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);

  gl.drawArrays(gl.TRIANGLES, 0, 6);
}

// Main WebXR ARCore frame loop
function onXRFrame(time, frame) {
  const session = frame.session;
  session.requestAnimationFrame(onXRFrame);

  const gl = st.gl;
  const pose = frame.getViewerPose(st.refSpace);
  if (!pose) return;

  // Compute horizontal "top-of-phone" facing yaw cleanly even when looking straight down at a desk!
  // Combine camera +Y (top edge of phone) and -Z (camera forward) projected onto XZ plane:
  // never degenerates at 0° or 90° downward pitch.
  const vm = pose.transform.matrix;
  const dirX = vm[4] - vm[8];
  const dirZ = vm[6] - vm[10];
  if (Math.hypot(dirX, dirZ) > 0.05) {
    st.latestViewerYaw = Math.atan2(-dirX, -dirZ);
  }

  // Track table plane via ARCore hit-test when not yet placed
  let freshHitResult = null;
  if (!st.placed && st.hitTestSource) {
    const hits = frame.getHitTestResults(st.hitTestSource);
    if (hits.length > 0) {
      const hitPose = hits[0].getPose(st.refSpace);
      if (hitPose) {
        freshHitResult = hits[0];
        st.latestHitMatrix = extractHorizontalMatrix(hitPose.transform.matrix, st.latestViewerYaw);
        led.className = 'led ready';
        statusTxt.textContent = `Плоскость найдена (${st.format})`;
        btnPlace.disabled = false;
        btnPlace.textContent = '📌 Закрепить на листе';
      }
    } else if (!st.latestHitMatrix) {
      led.className = 'led';
      statusTxt.textContent = 'Поводи телефоном над столом…';
      btnPlace.disabled = true;
      btnPlace.textContent = 'Ищу поверхность стола…';
    }
  }

  // Handle user tap on "Закрепить на листе" inside XR frame so we create a native ARCore XRAnchor
  // strictly on a fresh XRHitTestResult from THIS exact frame!
  if (st.pendingPlaceRequest && st.latestHitMatrix) {
    st.pendingPlaceRequest = false;
    st.placed = true;
    st.placedMatrix = new Float32Array(st.latestHitMatrix);
    st.baseYawRad = st.latestViewerYaw;
    st.yawDeg = 0;
    st.nudgeX = 0;
    st.nudgeZ = 0;
    rngYaw.value = '0';
    valYaw.textContent = '0°';

    if (freshHitResult && typeof freshHitResult.createAnchor === 'function') {
      freshHitResult
        .createAnchor()
        .then((anchor) => {
          st.anchor = anchor;
        })
        .catch(() => {
          st.anchor = null;
        });
    }

    placeBar.style.display = 'none';
    controlsSheet.classList.add('open');
    led.className = 'led locked';
    statusTxt.textContent = `Закреплено в 3D (${st.format})`;
  }

  // Resolve current world matrix of the locked paper quad
  let activeMatrix = null;
  if (st.placed) {
    if (st.anchor) {
      const anchorPose = frame.getPose(st.anchor.anchorSpace, st.refSpace);
      if (anchorPose) {
        // Keep ARCore's live refined anchor position, paired with clean flat horizontal orientation
        activeMatrix = extractHorizontalMatrix(anchorPose.transform.matrix, st.baseYawRad);
        st.placedMatrix = activeMatrix;
      } else {
        activeMatrix = st.placedMatrix;
      }
    } else {
      activeMatrix = st.placedMatrix;
    }
  } else {
    activeMatrix = st.latestHitMatrix;
  }

  // Render onto XR WebGL layer
  const baseLayer = session.renderState.baseLayer;
  gl.bindFramebuffer(gl.FRAMEBUFFER, baseLayer.framebuffer);
  gl.clearColor(0, 0, 0, 0);
  gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

  for (const view of pose.views) {
    const vp = baseLayer.getViewport(view);
    gl.viewport(vp.x, vp.y, vp.width, vp.height);
    if (activeMatrix && st.texCanvas.width > 0) {
      drawQuad(gl, view, activeMatrix, !st.placed);
    }
  }
}

async function startARCoreSession() {
  try {
    btnEnterAr.disabled = true;
    supportNote.className = '';
    supportNote.textContent = 'Запускаю Google ARCore…';

    const session = await navigator.xr.requestSession('immersive-ar', {
      requiredFeatures: ['hit-test'],
      optionalFeatures: ['dom-overlay', 'anchors'],
      domOverlay: { root: xrOverlay },
    });

    st.session = session;
    const gl = xrCanvas.getContext('webgl2', { xrCompatible: true, alpha: true, antialias: true })
      || xrCanvas.getContext('webgl', { xrCompatible: true, alpha: true, antialias: true });
    if (!gl) throw new Error('WebGL недоступен');

    await gl.makeXRCompatible();
    st.gl = gl;
    initWebGL(gl);

    await session.updateRenderState({
      baseLayer: new XRWebGLLayer(session, gl),
    });

    st.refSpace = await session.requestReferenceSpace('local');
    st.viewerSpace = await session.requestReferenceSpace('viewer');
    st.hitTestSource = await session.requestHitTestSource({ space: st.viewerSpace });

    st.placed = false;
    st.anchor = null;
    st.placedMatrix = null;
    st.latestHitMatrix = null;
    st.latestHitResult = null;

    startScreen.style.display = 'none';
    xrOverlay.classList.add('active');
    placeBar.style.display = 'flex';
    controlsSheet.classList.remove('open');

    session.addEventListener('end', () => {
      if (st.hitTestSource) {
        try { st.hitTestSource.cancel(); } catch {}
      }
      if (st.anchor && typeof st.anchor.delete === 'function') {
        try { st.anchor.delete(); } catch {}
      }
      st.session = null;
      st.hitTestSource = null;
      st.anchor = null;
      xrOverlay.classList.remove('active', 'ui-locked');
      startScreen.style.display = 'flex';
      btnEnterAr.disabled = false;
      supportNote.textContent = 'ARCore готов к запуску';
    });

    session.requestAnimationFrame(onXRFrame);
  } catch (err) {
    btnEnterAr.disabled = false;
    supportNote.className = 'err';
    supportNote.textContent =
      `Не удалось запустить ARCore (${err.name || 'Ошибка'}: ${err.message || ''}). ` +
      `Убедись, что страница открыта в Google Chrome и выдано разрешение на камеру.`;
  }
}

// Check WebXR ARCore support on load
async function checkSupport() {
  if (!navigator.xr) {
    supportNote.className = 'err';
    supportNote.textContent = 'В этом браузере нет WebXR ARCore. Открой эту ссылку в Google Chrome на Xiaomi.';
    btnEnterAr.disabled = true;
    return;
  }
  try {
    const ok = await navigator.xr.isSessionSupported('immersive-ar');
    if (ok) {
      supportNote.textContent = '✓ Google ARCore 6-DoF поддерживается этим телефоном!';
      btnEnterAr.disabled = false;
    } else {
      supportNote.className = 'err';
      supportNote.textContent = 'ARCore immersive-ar недоступен в этом браузере. Попробуй Google Chrome или запасной режим.';
      btnEnterAr.disabled = true;
    }
  } catch {
    supportNote.textContent = 'Нажми кнопку выше, чтобы запустить ARCore.';
  }
}

// UI Handlers
btnEnterAr.addEventListener('click', startARCoreSession);

btnPlace.addEventListener('click', () => {
  if (!st.latestHitMatrix) return;
  st.pendingPlaceRequest = true;
});

btnReplace.addEventListener('click', () => {
  if (st.anchor && typeof st.anchor.delete === 'function') {
    try { st.anchor.delete(); } catch {}
  }
  st.anchor = null;
  st.placed = false;
  st.placedMatrix = null;
  controlsSheet.classList.remove('open');
  placeBar.style.display = 'flex';
  led.className = 'led ready';
  statusTxt.textContent = 'Выбери новое место и закрепи';
});

btnExit.addEventListener('click', () => {
  if (st.session) st.session.end();
});

btnLock.addEventListener('click', () => xrOverlay.classList.add('ui-locked'));
unlockBtn.addEventListener('click', () => xrOverlay.classList.remove('ui-locked'));

btnCollapse.addEventListener('click', () => {
  const c = controlsSheet.classList.toggle('collapsed');
  btnCollapse.textContent = c ? '▴' : '▾';
});

function setFormat(fmt) {
  st.format = fmt;
  fmtBtns.forEach((b) => b.classList.toggle('active', b.dataset.fmt === fmt));
  btnFmtToggle.textContent = `Формат: ${fmt}`;
  if (st.placed) statusTxt.textContent = `Закреплено в 3D (${fmt})`;
}

fmtBtns.forEach((b) => b.addEventListener('click', () => setFormat(b.dataset.fmt)));
btnFmtToggle.addEventListener('click', () => setFormat(st.format === 'A3' ? 'A4' : 'A3'));

rngOpacity.addEventListener('input', () => {
  st.opacity = Number(rngOpacity.value) / 100;
  valOpacity.textContent = `${rngOpacity.value}%`;
});

rngScale.addEventListener('input', () => {
  st.scale = Number(rngScale.value) / 100;
  valScale.textContent = `${rngScale.value}%`;
});

function setYaw(deg) {
  const clamped = Math.max(-180, Math.min(180, Math.round(deg)));
  st.yawDeg = clamped;
  rngYaw.value = String(clamped);
  valYaw.textContent = `${clamped}°`;
}

rngYaw.addEventListener('input', () => setYaw(Number(rngYaw.value)));
btnYawMinus.addEventListener('click', () => setYaw(st.yawDeg - 1));
btnYawPlus.addEventListener('click', () => setYaw(st.yawDeg + 1));

nudgeBtns.forEach((b) => {
  b.addEventListener('click', () => {
    st.nudgeX += Number(b.dataset.dx);
    st.nudgeZ += Number(b.dataset.dz);
  });
});

btnCenterNudge.addEventListener('click', () => {
  st.nudgeX = 0;
  st.nudgeZ = 0;
});

swatches.addEventListener('click', (e) => {
  const btn = e.target.closest('.swatch');
  if (!btn) return;
  swatches.querySelectorAll('.swatch').forEach((s) => s.classList.remove('active'));
  btn.classList.add('active');
  st.color = btn.dataset.color;
  rebuildTexture();
});

btnBold.addEventListener('click', () => {
  st.bold = !st.bold;
  btnBold.classList.toggle('active', st.bold);
  rebuildTexture();
});

btnFrame.addEventListener('click', () => {
  st.showFrame = !st.showFrame;
  btnFrame.textContent = st.showFrame ? 'Рамка: вкл' : 'Рамка: выкл';
});

btnFlip.addEventListener('click', () => {
  st.flipX = !st.flipX;
  btnFlip.classList.toggle('active', st.flipX);
});

btnUpload.addEventListener('click', () => fileInput.click());
fileInput.addEventListener('change', () => {
  const f = fileInput.files && fileInput.files[0];
  if (!f) return;
  const u = URL.createObjectURL(f);
  loadSourceImage(u, true).finally(() => URL.revokeObjectURL(u));
});

// Boot
loadSourceImage('./skeleton.png', false);
checkSupport();

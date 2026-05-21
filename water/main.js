import { initCameraInput, writeRenderUniforms } from './camera.js';
import { MAX_PARTICLES, PARTICLE_SZ, SUBSTEPS,
         simState, createInitialParticleData,
         buildSimParamData, spawnTick } from './simulation.js';
import { initRenderer, onResize,
         getParticleBuffers, getRenderUniformBuffer,
         runSimSubstep, runSSFR } from './renderer.js';

const canvas  = document.getElementById('canvas');
const countEl = document.getElementById('count');
const activeEl = document.getElementById('active');
const fpsEl   = document.getElementById('fps');
countEl.textContent = MAX_PARTICLES.toString();

let device, context, presentationFormat;
let lastTime   = performance.now();
let frameCount = 0;
let fpsTime    = 0;

async function init() {
  if (!navigator.gpu) throw new Error('WebGPU not supported');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter');
  device = await adapter.requestDevice();

  presentationFormat = navigator.gpu.getPreferredCanvasFormat();
  context = canvas.getContext('webgpu');
  context.configure({ device, format: presentationFormat, alphaMode: 'opaque' });

  setCanvasSize();
  window.addEventListener('resize', setCanvasSize);

  initCameraInput(canvas);

  const initialData = createInitialParticleData();
  await initRenderer(device, canvas, presentationFormat, initialData);

  requestAnimationFrame(frame);
}

function setCanvasSize() {
  const dpr = Math.min(window.devicePixelRatio, 2);
  canvas.width  = Math.floor(canvas.clientWidth  * dpr);
  canvas.height = Math.floor(canvas.clientHeight * dpr);
}

function frame() {
  const now = performance.now();
  const dt  = Math.min((now - lastTime) / 1000, 0.05);
  lastTime  = now;

  // FPS counter
  frameCount++;
  fpsTime += dt;
  if (fpsTime >= 1.0) {
    fpsEl.textContent = Math.round(frameCount / fpsTime).toString();
    frameCount = 0;
    fpsTime    = 0;
  }
  activeEl.textContent = simState.activeParticleCount.toString();

  // Resize GPU textures if canvas size changed
  const dpr = Math.min(window.devicePixelRatio, 2);
  const w   = Math.floor(canvas.clientWidth  * dpr);
  const h   = Math.floor(canvas.clientHeight * dpr);
  if (canvas.width !== w || canvas.height !== h) {
    setCanvasSize();
    onResize(w, h);
  }

  writeRenderUniforms(device, canvas, getRenderUniformBuffer());
  spawnTick(device, getParticleBuffers());

  // SPH simulation substeps
  const simDt     = Math.min(dt, 0.012) / SUBSTEPS;
  const workgroups = Math.ceil(simState.activeParticleCount / 64);
  for (let s = 0; s < SUBSTEPS; s++) {
    runSimSubstep(buildSimParamData(simDt), workgroups);
  }

  // SSFR rendering
  const finalBufIdx = SUBSTEPS % 2 === 0 ? 0 : 1;
  runSSFR(finalBufIdx, simState.activeParticleCount, w, h,
          context.getCurrentTexture().createView());

  requestAnimationFrame(frame);
}

init().catch(console.error);

import { MAX_PARTICLES, PARTICLE_SZ, BOX_MIN, BOX_MAX } from './simulation.js';

// ── Module-level GPU state ────────────────────────────────────────────────────

let _device;
let simParamBuffer, renderUniformBuffer;
let particleBuffers = [];
let boxVertexBuffer, quadVertexBuffer;
let computePipelineDensity, computePipelineForce;
let computeBindGroups = [];
let renderBindGroups  = [];
let renderPipelineBox;
let depthTexture, fluidDepthTexture, smoothDepthTexture, thicknessTexture;
let fluidDepthPipeline, thicknessPipeline, smoothComputePipeline, fluidShadePipeline;
let smoothBindGroup, smoothBindGroup2, fluidShadeBindGroup;

// ── Public accessors needed by other modules ──────────────────────────────────

export function getParticleBuffers()      { return particleBuffers; }
export function getRenderUniformBuffer()  { return renderUniformBuffer; }

// ── Initialization ────────────────────────────────────────────────────────────

export async function initRenderer(device, canvas, presentationFormat, initialParticleData) {
  _device = device;

  _createStaticBuffers(initialParticleData);
  const { sphModule, renderModule, smoothModule } = await _loadShaderModules();
  _createComputePipelines(sphModule);
  _createRenderPipelines(renderModule, presentationFormat);

  const dpr = Math.min(window.devicePixelRatio, 2);
  const w   = Math.floor(canvas.clientWidth  * dpr);
  const h   = Math.floor(canvas.clientHeight * dpr);
  _createScreenTextures(w, h);
  _createSmoothPipeline(smoothModule);
  _createShadePipeline(renderModule, presentationFormat);
  _rebuildScreenBindGroups();
}

// ── Resize ────────────────────────────────────────────────────────────────────

export function onResize(w, h) {
  depthTexture.destroy();
  fluidDepthTexture.destroy();
  smoothDepthTexture.destroy();
  thicknessTexture.destroy();
  _createScreenTextures(w, h);
  _rebuildScreenBindGroups();
}

// ── Per-frame operations ──────────────────────────────────────────────────────

export function runSimSubstep(simParamData, workgroups) {
  _device.queue.writeBuffer(simParamBuffer, 0, simParamData);

  const enc = _device.createCommandEncoder();

  const cp1 = enc.beginComputePass();
  cp1.setPipeline(computePipelineDensity);
  cp1.setBindGroup(0, computeBindGroups[0]);
  cp1.dispatchWorkgroups(workgroups);
  cp1.end();

  const cp2 = enc.beginComputePass();
  cp2.setPipeline(computePipelineForce);
  cp2.setBindGroup(0, computeBindGroups[1]);
  cp2.dispatchWorkgroups(workgroups);
  cp2.end();

  _device.queue.submit([enc.finish()]);
}

// Runs the full SSFR pipeline: thickness → depth → 2× smooth → shade + box.
export function runSSFR(finalBufferIdx, activeCount, w, h, swapChainView) {
  _runThicknessPass(finalBufferIdx, activeCount);
  _runDepthPass(finalBufferIdx, activeCount);
  _runSmoothPasses(w, h);
  _runShadeAndBoxPass(swapChainView);
}

// ── Private helpers ───────────────────────────────────────────────────────────

function _createStaticBuffers(initialParticleData) {
  simParamBuffer = _device.createBuffer({
    size: 64,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
  renderUniformBuffer = _device.createBuffer({
    size: 208,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });

  particleBuffers = [0, 1].map(() => _device.createBuffer({
    size:  MAX_PARTICLES * PARTICLE_SZ,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.VERTEX,
  }));
  const initCount = initialParticleData.length / 8;
  particleBuffers.forEach(b =>
    _device.queue.writeBuffer(b, 0, initialParticleData, 0, initCount * 8));

  // Box wireframe vertices
  const [mn, mx] = [BOX_MIN, BOX_MAX];
  const bv = new Float32Array([
    mn[0],mn[1],mn[2],  mx[0],mn[1],mn[2],
    mx[0],mn[1],mn[2],  mx[0],mx[1],mn[2],
    mx[0],mx[1],mn[2],  mn[0],mx[1],mn[2],
    mn[0],mx[1],mn[2],  mn[0],mn[1],mn[2],
    mn[0],mn[1],mx[2],  mx[0],mn[1],mx[2],
    mx[0],mn[1],mx[2],  mx[0],mx[1],mx[2],
    mx[0],mx[1],mx[2],  mn[0],mx[1],mx[2],
    mn[0],mx[1],mx[2],  mn[0],mn[1],mx[2],
    mn[0],mn[1],mn[2],  mn[0],mn[1],mx[2],
    mx[0],mn[1],mn[2],  mx[0],mn[1],mx[2],
    mx[0],mx[1],mn[2],  mx[0],mx[1],mx[2],
    mn[0],mx[1],mn[2],  mn[0],mx[1],mx[2],
  ]);
  boxVertexBuffer = _device.createBuffer({ size: bv.byteLength, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
  _device.queue.writeBuffer(boxVertexBuffer, 0, bv);

  // Billboard quad vertices
  const qv = new Float32Array([-1,-1, 1,-1, -1,1, 1,1]);
  quadVertexBuffer = _device.createBuffer({ size: qv.byteLength, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
  _device.queue.writeBuffer(quadVertexBuffer, 0, qv);
}

async function _loadShaderModules() {
  const [sphCode, renderCode, smoothCode] = await Promise.all([
    fetch('sph.wgsl').then(r => r.text()),
    fetch('render.wgsl').then(r => r.text()),
    fetch('smooth.wgsl').then(r => r.text()),
  ]);
  return {
    sphModule:    _device.createShaderModule({ code: sphCode }),
    renderModule: _device.createShaderModule({ code: renderCode }),
    smoothModule: _device.createShaderModule({ code: smoothCode }),
  };
}

function _createComputePipelines(sphModule) {
  const layout = _device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
      { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
      { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
    ],
  });
  const pipelineLayout = _device.createPipelineLayout({ bindGroupLayouts: [layout] });

  computePipelineDensity = _device.createComputePipeline({ layout: pipelineLayout, compute: { module: sphModule, entryPoint: 'densityPressure' } });
  computePipelineForce   = _device.createComputePipeline({ layout: pipelineLayout, compute: { module: sphModule, entryPoint: 'forceIntegrate' } });

  computeBindGroups = [
    [particleBuffers[0], particleBuffers[1]],
    [particleBuffers[1], particleBuffers[0]],
  ].map(([src, dst]) => _device.createBindGroup({
    layout,
    entries: [
      { binding: 0, resource: { buffer: simParamBuffer } },
      { binding: 1, resource: { buffer: src } },
      { binding: 2, resource: { buffer: dst } },
    ],
  }));
}

function _createRenderPipelines(renderModule, presentationFormat) {
  const renderLayout = _device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
      { binding: 1, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
    ],
  });
  const renderPipelineLayout = _device.createPipelineLayout({ bindGroupLayouts: [renderLayout] });
  const billboardBuffers = [{ arrayStride: 8, attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x2' }] }];

  renderBindGroups = particleBuffers.map(buf => _device.createBindGroup({
    layout: renderLayout,
    entries: [
      { binding: 0, resource: { buffer: renderUniformBuffer } },
      { binding: 1, resource: { buffer: buf } },
    ],
  }));

  fluidDepthPipeline = _device.createRenderPipeline({
    layout: renderPipelineLayout,
    vertex:   { module: renderModule, entryPoint: 'vsFluidDepth', buffers: billboardBuffers },
    fragment: { module: renderModule, entryPoint: 'fsFluidDepth', targets: [{ format: 'r32float' }] },
    primitive: { topology: 'triangle-strip' },
    depthStencil: { depthWriteEnabled: true, depthCompare: 'less', format: 'depth24plus' },
  });

  thicknessPipeline = _device.createRenderPipeline({
    layout: renderPipelineLayout,
    vertex:   { module: renderModule, entryPoint: 'vsThickness', buffers: billboardBuffers },
    fragment: { module: renderModule, entryPoint: 'fsThickness', targets: [{
      format: 'rgba16float',
      blend: {
        color: { srcFactor: 'one', dstFactor: 'one', operation: 'add' },
        alpha: { srcFactor: 'one', dstFactor: 'one', operation: 'add' },
      },
    }]},
    primitive: { topology: 'triangle-strip' },
  });

  renderPipelineBox = _device.createRenderPipeline({
    layout: renderPipelineLayout,
    vertex:   { module: renderModule, entryPoint: 'vsBox', buffers: [{ arrayStride: 12, attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }] }] },
    fragment: { module: renderModule, entryPoint: 'fsBox', targets: [{ format: presentationFormat }] },
    primitive: { topology: 'line-list' },
  });
}

function _createScreenTextures(w, h) {
  depthTexture = _device.createTexture({
    size: [w, h], format: 'depth24plus',
    usage: GPUTextureUsage.RENDER_ATTACHMENT,
  });
  fluidDepthTexture = _device.createTexture({
    size: [w, h], format: 'r32float',
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING,
  });
  smoothDepthTexture = _device.createTexture({
    size: [w, h], format: 'r32float',
    usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
  });
  thicknessTexture = _device.createTexture({
    size: [w, h], format: 'rgba16float',
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
  });
}

function _createSmoothPipeline(smoothModule) {
  const smoothLayout = _device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'unfilterable-float' } },
      { binding: 1, visibility: GPUShaderStage.COMPUTE, storageTexture: { access: 'write-only', format: 'r32float' } },
    ],
  });
  smoothComputePipeline = _device.createComputePipeline({
    layout: _device.createPipelineLayout({ bindGroupLayouts: [smoothLayout] }),
    compute: { module: smoothModule, entryPoint: 'smoothDepth' },
  });
}

function _createShadePipeline(renderModule, presentationFormat) {
  const shadeLayout = _device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
      { binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'unfilterable-float' } },
      { binding: 3, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
    ],
  });
  fluidShadePipeline = _device.createRenderPipeline({
    layout: _device.createPipelineLayout({ bindGroupLayouts: [shadeLayout] }),
    vertex:   { module: renderModule, entryPoint: 'vsFluidShade' },
    fragment: { module: renderModule, entryPoint: 'fsFluidShade', targets: [{ format: presentationFormat }] },
    primitive: { topology: 'triangle-list' },
  });
  _rebuildShadeBindGroup();
}

function _rebuildScreenBindGroups() {
  if (!smoothComputePipeline) return;
  const layout = smoothComputePipeline.getBindGroupLayout(0);
  smoothBindGroup = _device.createBindGroup({
    layout,
    entries: [
      { binding: 0, resource: fluidDepthTexture.createView() },
      { binding: 1, resource: smoothDepthTexture.createView() },
    ],
  });
  smoothBindGroup2 = _device.createBindGroup({
    layout,
    entries: [
      { binding: 0, resource: smoothDepthTexture.createView() },
      { binding: 1, resource: fluidDepthTexture.createView() },
    ],
  });
  _rebuildShadeBindGroup();
}

function _rebuildShadeBindGroup() {
  if (!fluidShadePipeline) return;
  fluidShadeBindGroup = _device.createBindGroup({
    layout: fluidShadePipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: renderUniformBuffer } },
      { binding: 2, resource: fluidDepthTexture.createView() },
      { binding: 3, resource: thicknessTexture.createView() },
    ],
  });
}

// ── Render pass implementations ───────────────────────────────────────────────

function _runThicknessPass(finalBufferIdx, activeCount) {
  const enc  = _device.createCommandEncoder();
  const pass = enc.beginRenderPass({
    colorAttachments: [{
      view: thicknessTexture.createView(),
      clearValue: { r: 0, g: 0, b: 0, a: 0 },
      loadOp: 'clear', storeOp: 'store',
    }],
  });
  pass.setPipeline(thicknessPipeline);
  pass.setBindGroup(0, renderBindGroups[finalBufferIdx]);
  pass.setVertexBuffer(0, quadVertexBuffer);
  pass.draw(4, activeCount);
  pass.end();
  _device.queue.submit([enc.finish()]);
}

function _runDepthPass(finalBufferIdx, activeCount) {
  const enc  = _device.createCommandEncoder();
  const pass = enc.beginRenderPass({
    colorAttachments: [{
      view: fluidDepthTexture.createView(),
      clearValue: { r: 9999, g: 0, b: 0, a: 1 },
      loadOp: 'clear', storeOp: 'store',
    }],
    depthStencilAttachment: {
      view: depthTexture.createView(),
      depthClearValue: 1, depthLoadOp: 'clear', depthStoreOp: 'store',
    },
  });
  pass.setPipeline(fluidDepthPipeline);
  pass.setBindGroup(0, renderBindGroups[finalBufferIdx]);
  pass.setVertexBuffer(0, quadVertexBuffer);
  pass.draw(4, activeCount);
  pass.end();
  _device.queue.submit([enc.finish()]);
}

function _runSmoothPasses(w, h) {
  if (!smoothComputePipeline || !smoothBindGroup) return;
  const wg  = [Math.ceil(w / 8), Math.ceil(h / 8)];
  const enc = _device.createCommandEncoder();

  const p1 = enc.beginComputePass();
  p1.setPipeline(smoothComputePipeline);
  p1.setBindGroup(0, smoothBindGroup);
  p1.dispatchWorkgroups(...wg);
  p1.end();

  const p2 = enc.beginComputePass();
  p2.setPipeline(smoothComputePipeline);
  p2.setBindGroup(0, smoothBindGroup2);
  p2.dispatchWorkgroups(...wg);
  p2.end();

  _device.queue.submit([enc.finish()]);
}

function _runShadeAndBoxPass(swapChainView) {
  const enc  = _device.createCommandEncoder();
  const pass = enc.beginRenderPass({
    colorAttachments: [{
      view: swapChainView,
      clearValue: { r: 0.5, g: 0.5, b: 0.5, a: 1 },
      loadOp: 'clear', storeOp: 'store',
    }],
  });

  pass.setPipeline(fluidShadePipeline);
  pass.setBindGroup(0, fluidShadeBindGroup);
  pass.draw(3);

  pass.setPipeline(renderPipelineBox);
  pass.setBindGroup(0, renderBindGroups[0]);
  pass.setVertexBuffer(0, boxVertexBuffer);
  pass.draw(24);

  pass.end();
  _device.queue.submit([enc.finish()]);
}

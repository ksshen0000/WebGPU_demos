// ── Simulation constants ────────────────────────────────────────────────────

export const MAX_PARTICLES = 8192;
export const PARTICLE_SZ   = 32;   // bytes per Particle struct
export const SUBSTEPS       = 8;

export const BOX_MIN = [-0.5, -0.5, -0.3];
export const BOX_MAX = [ 0.5,  0.5,  0.3];

const SPH = {
  h:            0.08,
  mass:         0.05,
  restDensity:  1000.0,
  gasK:         70.0,    // stiffness — higher = less compressible, less sticky
  viscosity:    0.001,   // near-zero; real water ≈ 0.001 Pa·s
  gravity:     -9.8,
  boundaryK:    300.0,   // repulsion stiffness at box walls
};

const SPAWN = {
  rate:     6,           // particles per batch
  interval: 2,           // frames between batches
  x: 0.0, y: 0.4, z: 0.0,
  radius:   0.03,
};

// ── Mutable simulation state ─────────────────────────────────────────────────

export const simState = {
  activeParticleCount: 0,
  spawnCounter: 0,
};

// ── Particle data helpers ─────────────────────────────────────────────────────

export function createInitialParticleData() {
  const DIM_XZ  = 10;
  const DIM_Y   = 10;
  const spacing = 0.036;
  const data    = new Float32Array(DIM_XZ * DIM_Y * DIM_XZ * 8);
  let idx = 0;
  for (let iy = 0; iy < DIM_Y; iy++)
    for (let iz = 0; iz < DIM_XZ; iz++)
      for (let ix = 0; ix < DIM_XZ; ix++) {
        data[idx*8+0] = (ix - DIM_XZ/2 + 0.5) * spacing;
        data[idx*8+1] = -0.38 + iy * spacing;
        data[idx*8+2] = (iz - DIM_XZ/2 + 0.5) * spacing;
        idx++;
      }
  simState.activeParticleCount = idx;
  return data;
}

// Returns the 16-float array written to simParamBuffer each substep.
export function buildSimParamData(dt) {
  const d = new Float32Array(16);
  d[0]  = dt;
  d[1]  = SPH.h;
  d[2]  = SPH.mass;
  d[3]  = SPH.restDensity;
  d[4]  = SPH.gasK;
  d[5]  = SPH.viscosity;
  d[6]  = SPH.gravity;
  d[7]  = simState.activeParticleCount;
  d[8]  = BOX_MIN[0]; d[9]  = BOX_MIN[1]; d[10] = BOX_MIN[2]; d[11] = 0;
  d[12] = BOX_MAX[0]; d[13] = BOX_MAX[1]; d[14] = BOX_MAX[2]; d[15] = SPH.boundaryK;
  return d;
}

// Spawns a batch of new particles at the top of the box if capacity allows.
export function spawnTick(device, particleBuffers) {
  if (simState.activeParticleCount >= MAX_PARTICLES) return;

  simState.spawnCounter++;
  if (simState.spawnCounter < SPAWN.interval) return;
  simState.spawnCounter = 0;

  const count = Math.min(SPAWN.rate, MAX_PARTICLES - simState.activeParticleCount);
  if (count <= 0) return;

  const data = new Float32Array(count * 8);
  for (let i = 0; i < count; i++) {
    const angle = Math.random() * Math.PI * 2;
    const r     = Math.random() * SPAWN.radius;
    data[i*8+0] = SPAWN.x + Math.cos(angle) * r;
    data[i*8+1] = SPAWN.y + Math.random() * 0.01;
    data[i*8+2] = SPAWN.z + Math.sin(angle) * r;
    data[i*8+4] = (Math.random() - 0.5) * 0.3; // vx
    data[i*8+5] = -3.0;                          // vy — initial downward velocity
    data[i*8+6] = (Math.random() - 0.5) * 0.3; // vz
  }

  const offset = simState.activeParticleCount * PARTICLE_SZ;
  device.queue.writeBuffer(particleBuffers[0], offset, data);
  device.queue.writeBuffer(particleBuffers[1], offset, data);
  simState.activeParticleCount += count;
}

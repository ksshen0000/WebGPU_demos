const PI: f32 = 3.14159265359;

struct SimParams {
    dt: f32,
    smoothingRadius: f32,
    particleMass: f32,
    restDensity: f32,
    gasConstant: f32,
    viscosity: f32,
    gravity: f32,
    _activeCountF: f32,  // 活跃粒子数 (以f32传入)
    boxMin: vec3<f32>,
    boxPad: f32,
    boxMax: vec3<f32>,
    boundaryDamping: f32,
};

struct Particle {
    position: vec3<f32>,
    density: f32,
    velocity: vec3<f32>,
    pressure: f32,
};

@binding(0) @group(0) var<uniform> params: SimParams;
@binding(1) @group(0) var<storage, read> particlesSrc: array<Particle>;
@binding(2) @group(0) var<storage, read_write> particlesDst: array<Particle>;

fn poly6(r2: f32, h: f32) -> f32 {
    let hh = h * h;
    if (r2 >= hh || r2 < 0.0) {
        return 0.0;
    }
    let d = hh - r2;
    // 标准 poly6: 315/(64πh^9) * (h^2-r^2)^3
    return 315.0 / (64.0 * PI * pow(h, 9.0)) * pow(d, 3.0);
}

fn spikyGradient(r: vec3<f32>, h: f32) -> vec3<f32> {
    let d = length(r);
    if (d >= h) {
        return vec3<f32>(0.0);
    }
    let dSafe = max(d, 1e-5);
    let coeff = -45.0 / (PI * pow(h, 6.0)) * pow(h - dSafe, 2.0);
    return coeff * r / dSafe;
}

fn viscosityLaplacian(r: f32, h: f32) -> f32 {
    if (r >= h || r <= 0.0001) {
        return 0.0;
    }
    return 45.0 / (PI * pow(h, 6.0)) * (h - r);
}

@compute @workgroup_size(64)
fn densityPressure(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    let n = u32(params._activeCountF);
    if (i >= n) { return; }

    var pi = particlesSrc[i];
    let h = params.smoothingRadius;
    
    // 自贡献（r=0 时 poly6 = 315/(64πh^9) * h^6 = 315/(64πh^3)）
    var density = params.particleMass * 315.0 / (64.0 * PI * pow(h, 3.0));

    for (var j: u32 = 0; j < n; j = j + 1) {
        if (j == i) { continue; }
        let pj = particlesSrc[j];
        let r = pi.position - pj.position;
        let r2 = dot(r, r);
        density += params.particleMass * poly6(r2, h);
    }

    // 保证密度不会过小（避免除零），但允许低于 restDensity
    pi.density = max(density, params.restDensity * 0.2);
    // 只在密度高于 restDensity 时才产生正压力（负压会吸在一起）
    pi.pressure = max(0.0, params.gasConstant * (pi.density - params.restDensity));
    particlesDst[i] = pi;
}

@compute @workgroup_size(64)
fn forceIntegrate(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    let n = u32(params._activeCountF);
    if (i >= n) { return; }

    let pi = particlesSrc[i];
    var acc = vec3<f32>(0.0, params.gravity, 0.0);
    var xsphCorr = vec3<f32>(0.0);
    let h = params.smoothingRadius;

    for (var j: u32 = 0; j < n; j = j + 1) {
        if (j == i) { continue; }
        let pj = particlesSrc[j];
        let r  = pi.position - pj.position;
        let r2 = dot(r, r);
        let d  = sqrt(r2);

        // 压力加速度：对称形式，保证动量守恒
        let pressureTerm = pi.pressure / (pi.density * pi.density) + pj.pressure / (pj.density * pj.density);
        acc -= params.particleMass * pressureTerm * spikyGradient(r, h);

        // 粘度加速度（分母用平均密度，更稳定）
        let viscLap = viscosityLaplacian(d, h);
        let avgDensity = (pi.density + pj.density) * 0.5;
        acc += params.viscosity * params.particleMass * (pj.velocity - pi.velocity) / avgDensity * viscLap;

        // XSPH 速度平滑：让相邻粒子速度趋于一致，消除果冻/弹性抖动
        let w6 = poly6(r2, h);
        xsphCorr += (params.particleMass / max(pj.density, 1.0)) * (pj.velocity - pi.velocity) * w6;
    }

    // 边界排斥力（连续处理，与粒子间 SPH 物理逻辑一致）
    // 把边界当作一个连续排斥势，粒子越靠近边界受力越大
    let boundH = params.smoothingRadius * 0.75;
    let boundK = params.boundaryDamping;

    let dxMin = pi.position.x - params.boxMin.x;
    if (dxMin < boundH) {
        let t = 1.0 - dxMin / boundH;
        acc.x += boundK * t * t;
    }
    let dxMax = params.boxMax.x - pi.position.x;
    if (dxMax < boundH) {
        let t = 1.0 - dxMax / boundH;
        acc.x -= boundK * t * t;
    }
    let dyMin = pi.position.y - params.boxMin.y;
    if (dyMin < boundH) {
        let t = 1.0 - dyMin / boundH;
        acc.y += boundK * t * t;
    }
    let dyMax = params.boxMax.y - pi.position.y;
    if (dyMax < boundH) {
        let t = 1.0 - dyMax / boundH;
        acc.y -= boundK * t * t;
    }
    let dzMin = pi.position.z - params.boxMin.z;
    if (dzMin < boundH) {
        let t = 1.0 - dzMin / boundH;
        acc.z += boundK * t * t;
    }
    let dzMax = params.boxMax.z - pi.position.z;
    if (dzMax < boundH) {
        let t = 1.0 - dzMax / boundH;
        acc.z -= boundK * t * t;
    }

    var vel = pi.velocity + acc * params.dt;
    // ε=0.18：混入邻居速度，减少弹性抖动，不影响整体能量守恒
    vel += 0.03 * xsphCorr;
    var pos = pi.position + vel * params.dt;

    // 速度限制（放宽上限，允许溅射时的高速）
    let maxVel = 18.0;
    let vlen = length(vel);
    if (vlen > maxVel) {
        vel = vel / vlen * maxVel;
    }

    // 安全网：极简边界修正（只在异常穿透时阻止粒子离开，不再反转速度）
    let margin = 0.0001;
    if (pos.x < params.boxMin.x + margin) { pos.x = params.boxMin.x + margin; vel.x = max(vel.x, 0.0); }
    if (pos.x > params.boxMax.x - margin) { pos.x = params.boxMax.x - margin; vel.x = min(vel.x, 0.0); }
    if (pos.y < params.boxMin.y + margin) { pos.y = params.boxMin.y + margin; vel.y = max(vel.y, 0.0); }
    if (pos.y > params.boxMax.y - margin) { pos.y = params.boxMax.y - margin; vel.y = min(vel.y, 0.0); }
    if (pos.z < params.boxMin.z + margin) { pos.z = params.boxMin.z + margin; vel.z = max(vel.z, 0.0); }
    if (pos.z > params.boxMax.z - margin) { pos.z = params.boxMax.z - margin; vel.z = min(vel.z, 0.0); }

    var pout: Particle;
    pout.position = pos;
    pout.density = pi.density;
    pout.velocity = vel;
    pout.pressure = pi.pressure;
    particlesDst[i] = pout;
}

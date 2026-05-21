struct Uniforms {
    mvp: mat4x4<f32>,
    view: mat4x4<f32>,
    proj: mat4x4<f32>,
    lightDir: vec3<f32>,
    particleRadius: f32,
};

struct Particle {
    position: vec3<f32>,
    density: f32,
    velocity: vec3<f32>,
    pressure: f32,
};

@binding(0) @group(0) var<uniform> uniforms: Uniforms;
@binding(1) @group(0) var<storage, read> particles: array<Particle>;

// ==================== Particle Billboard (debug fallback) ====================
struct VertexIn {
    @location(0) corner: vec2<f32>,
    @builtin(instance_index) instance: u32,
};

struct VertexOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) normal: vec3<f32>,
};

@vertex
fn vsParticle(v: VertexIn) -> VertexOut {
    let p = particles[v.instance];
    let viewCenter = (uniforms.view * vec4<f32>(p.position, 1.0)).xyz;
    let r = uniforms.particleRadius;
    let viewPos = viewCenter + vec3<f32>(v.corner * r, 0.0);
    var out: VertexOut;
    out.pos = uniforms.proj * vec4<f32>(viewPos, 1.0);
    out.uv = v.corner;
    let z = sqrt(max(1.0 - dot(v.corner, v.corner), 0.0));
    out.normal = normalize(vec3<f32>(v.corner, z));
    return out;
}

@fragment
fn fsParticle(in: VertexOut) -> @location(0) vec4<f32> {
    if (dot(in.uv, in.uv) > 1.0) { discard; }
    let light = normalize(uniforms.lightDir);
    let diff = max(dot(in.normal, light), 0.0);
    var color = vec3<f32>(0.1, 0.5, 0.8) * (0.3 + diff * 0.7);
    color += vec3<f32>(0.5, 0.7, 0.9) * pow(1.0 - max(in.normal.z, 0.0), 3.0) * 0.4;
    return vec4<f32>(color, 1.0);
}

// ==================== Box Wireframe ====================
struct BoxIn { @location(0) pos: vec3<f32> };

@vertex
fn vsBox(v: BoxIn) -> @builtin(position) vec4<f32> {
    return uniforms.mvp * vec4<f32>(v.pos, 1.0);
}
@fragment
fn fsBox() -> @location(0) vec4<f32> {
    return vec4<f32>(0.4, 0.52, 0.62, 0.6);
}

// ==================== Fluid Depth Pass ====================
struct FluidDepthOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) centerViewZ: f32,
    @location(1) corner: vec2<f32>,
};

@vertex
fn vsFluidDepth(v: VertexIn) -> FluidDepthOut {
    let p = particles[v.instance];
    let viewCenter = (uniforms.view * vec4<f32>(p.position, 1.0)).xyz;
    let r = uniforms.particleRadius * 2.2;
    let viewPos = viewCenter + vec3<f32>(v.corner * r, 0.0);
    var out: FluidDepthOut;
    out.pos = uniforms.proj * vec4<f32>(viewPos, 1.0);
    out.centerViewZ = -viewCenter.z;
    out.corner = v.corner;
    return out;
}

@fragment
fn fsFluidDepth(in: FluidDepthOut) -> @location(0) f32 {
    let d2 = dot(in.corner, in.corner);
    if (d2 > 1.0) { discard; }
    // Push depth to sphere front surface (bulges toward camera)
    let dz = sqrt(max(1.0 - d2, 0.0)) * uniforms.particleRadius * 2.2;
    return in.centerViewZ - dz;
}

// ==================== Thickness Pass (additive) ====================
struct ThicknessOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) corner: vec2<f32>,
};

@vertex
fn vsThickness(v: VertexIn) -> ThicknessOut {
    let p = particles[v.instance];
    let viewCenter = (uniforms.view * vec4<f32>(p.position, 1.0)).xyz;
    let r = uniforms.particleRadius * 3.0;
    let viewPos = viewCenter + vec3<f32>(v.corner * r, 0.0);
    var out: ThicknessOut;
    out.pos = uniforms.proj * vec4<f32>(viewPos, 1.0);
    out.corner = v.corner;
    return out;
}

@fragment
fn fsThickness(in: ThicknessOut) -> @location(0) vec4<f32> {
    let d2 = dot(in.corner, in.corner);
    if (d2 > 1.0) { discard; }
    // Gaussian contribution; scale so that a ~10-particle column gives thickness ~3-5
    let t = exp(-d2 * 3.0) * uniforms.particleRadius * 40.0;
    return vec4<f32>(t, t, t, 1.0);
}

// ==================== Fluid Shade Pass ====================
@group(0) @binding(2) var depthTex:     texture_2d<f32>;
@group(0) @binding(3) var thicknessTex: texture_2d<f32>;

struct ShadeIn {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vsFluidShade(@builtin(vertex_index) vi: u32) -> ShadeIn {
    let x = f32(vi % 2u) * 4.0 - 1.0;
    let y = f32(vi / 2u) * 4.0 - 1.0;
    var out: ShadeIn;
    out.pos = vec4<f32>(x, y, 0.0, 1.0);
    out.uv  = vec2<f32>(x * 0.5 + 0.5, -y * 0.5 + 0.5);
    return out;
}

// Reconstruct view-space 3D position from screen UV + positive depth.
fn viewPos(uv: vec2<f32>, depth: f32) -> vec3<f32> {
    let nx = 2.0 * uv.x - 1.0;
    let ny = 1.0 - 2.0 * uv.y;
    return vec3<f32>(
        nx * depth / uniforms.proj[0][0],
        ny * depth / uniforms.proj[1][1],
        -depth
    );
}

fn skyColor(uv: vec2<f32>) -> vec3<f32> {
    return vec3<f32>(0.50, 0.50, 0.50);
}

@fragment
fn fsFluidShade(in: ShadeIn) -> @location(0) vec4<f32> {
    let FAR = 9999.0 * 0.9;
    let size = textureDimensions(depthTex);
    let coord = vec2<i32>(in.uv * vec2<f32>(size));
    let depth = textureLoad(depthTex, coord, 0).r;

    // Background sky
    if (depth >= FAR) {
        return vec4<f32>(skyColor(in.uv), 1.0);
    }

    // Use 2-pixel step for normals — averages out residual bumps after smoothing
    let S = 2;
    let ts = vec2<f32>(f32(S) / f32(size.x), f32(S) / f32(size.y));

    // Neighbor depths (S pixels away)
    let dL = textureLoad(depthTex, coord + vec2<i32>(-S,  0), 0).r;
    let dR = textureLoad(depthTex, coord + vec2<i32>( S,  0), 0).r;
    let dU = textureLoad(depthTex, coord + vec2<i32>( 0, -S), 0).r;
    let dD = textureLoad(depthTex, coord + vec2<i32>( 0,  S), 0).r;

    let pC = viewPos(in.uv, depth);

    // Build tangent vectors from reconstructed 3-D positions
    var tx: vec3<f32>;
    if (dL < FAR && dR < FAR) {
        tx = viewPos(in.uv + vec2<f32>( ts.x, 0.0), dR) - viewPos(in.uv - vec2<f32>(ts.x, 0.0), dL);
    } else if (dR < FAR) {
        tx = viewPos(in.uv + vec2<f32>(ts.x, 0.0), dR) - pC;
    } else if (dL < FAR) {
        tx = pC - viewPos(in.uv - vec2<f32>(ts.x, 0.0), dL);
    } else {
        tx = vec3<f32>(1.0, 0.0, 0.0);
    }
    var ty: vec3<f32>;
    if (dU < FAR && dD < FAR) {
        ty = viewPos(in.uv + vec2<f32>(0.0,  ts.y), dD) - viewPos(in.uv - vec2<f32>(0.0, ts.y), dU);
    } else if (dD < FAR) {
        ty = viewPos(in.uv + vec2<f32>(0.0, ts.y), dD) - pC;
    } else if (dU < FAR) {
        ty = pC - viewPos(in.uv - vec2<f32>(0.0, ts.y), dU);
    } else {
        ty = vec3<f32>(0.0, 1.0, 0.0);
    }

    // View-space normal, always facing camera (+Z)
    var N = normalize(cross(tx, ty));
    if (N.z < 0.0) { N = -N; }

    // Lighting vectors (view space)
    let L = normalize((uniforms.view * vec4<f32>(uniforms.lightDir, 0.0)).xyz);
    let V = normalize(-pC);
    let H = normalize(L + V);

    let NdotL = max(dot(N, L), 0.0);
    let NdotH = max(dot(N, H), 0.0);
    let NdotV = max(dot(N, V), 0.0);

    // Schlick Fresnel (F0 = 0.02 for water, n ≈ 1.33)
    let fresnel = 0.02 + 0.98 * pow(1.0 - NdotV, 5.0);

    // --- Thickness → Beer-Lambert absorption ---
    let thickness = textureLoad(thicknessTex, coord, 0).r;
    // Water absorbs red strongly, blue barely; gives blue-green interior colour.
    let absorb     = vec3<f32>(0.55, 0.08, 0.015);
    let transmit   = exp(-absorb * thickness);

    // --- Refraction: distort UV by surface normal, sample background sky ---
    // Normal.xy in view space ≈ screen-space tilt; scale gives convincing wobble.
    let refractUV  = clamp(in.uv + N.xy * 0.06, vec2<f32>(0.0), vec2<f32>(1.0));
    let refractBg  = skyColor(refractUV);

    // Transmitted water colour = attenuated background
    let waterBody  = refractBg * transmit;

    // --- Reflection: mirror the sky at the surface normal ---
    let reflectCol = skyColor(vec2<f32>(in.uv.x - N.x * 0.1, in.uv.y - N.y * 0.1));

    // --- Blinn-Phong specular (sharp highlight for water) ---
    let spec = pow(NdotH, 200.0) * 1.8;

    // --- Composite ---
    // Base = mix(refracted water body, sky reflection) by Fresnel
    var color = mix(waterBody, reflectCol, fresnel);
    // Diffuse light on the water surface itself (subtle depth cueing)
    color += waterBody * NdotL * 0.15;
    // White specular on top
    color += vec3<f32>(1.0, 0.98, 0.95) * spec;

    return vec4<f32>(color, 1.0);
}

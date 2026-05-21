const FAR: f32 = 9999.0;
const RADIUS: i32 = 9;

@group(0) @binding(0) var srcDepth: texture_2d<f32>;
@group(0) @binding(1) var dstDepth: texture_storage_2d<r32float, write>;

@compute @workgroup_size(8, 8)
fn smoothDepth(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(srcDepth);
    let coord = vec2<i32>(id.xy);
    if (coord.x >= i32(size.x) || coord.y >= i32(size.y)) { return; }

    let center = textureLoad(srcDepth, coord, 0).r;
    if (center >= FAR * 0.9) {
        textureStore(dstDepth, coord, vec4<f32>(FAR, 0.0, 0.0, 1.0));
        return;
    }

    var sum = 0.0;
    var totalWeight = 0.0;

    // Pure spatial Gaussian — no depth weighting so individual sphere bumps
    // get averaged into a flat surface. FAR pixels are excluded to avoid
    // blending background into the fluid boundary.
    for (var dy = -RADIUS; dy <= RADIUS; dy++) {
        for (var dx = -RADIUS; dx <= RADIUS; dx++) {
            let sc = coord + vec2<i32>(dx, dy);
            if (sc.x < 0 || sc.x >= i32(size.x) || sc.y < 0 || sc.y >= i32(size.y)) { continue; }
            let s = textureLoad(srcDepth, sc, 0).r;
            if (s >= FAR * 0.9) { continue; }

            let w = exp(-f32(dx * dx + dy * dy) / 120.0);  // sigma ≈ 11 px
            sum += s * w;
            totalWeight += w;
        }
    }

    if (totalWeight > 0.0) {
        textureStore(dstDepth, coord, vec4<f32>(sum / totalWeight, 0.0, 0.0, 1.0));
    } else {
        textureStore(dstDepth, coord, vec4<f32>(center, 0.0, 0.0, 1.0));
    }
}

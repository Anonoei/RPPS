// Block timing's window sums (rpps.sync.time.OerderMeyr): a workgroup a window.
// A phase is in turns as a wrapping u32 (2^32 a turn), phi0 + k rate: exact however long the window is.
@group(0) @binding(1) var<storage, read> x: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> win: array<vec4<u32>>;       // (first sample, count, phi0, rate)
@group(0) @binding(3) var<storage, read_write> sums: array<vec4<f32>>;
var<workgroup> pa: array<vec4<f32>, 256>;
var<workgroup> pb: array<vec4<f32>, 256>;

fn phasor(t: u32) -> vec2<f32> {
    let a = f32(bitcast<i32>(t))*1.4629180792671596e-9;     // 2 pi / 2^32
    return vec2<f32>(cos(a), -sin(a));
}

// |x|^2 e^{-j phase}: (first half), (second half), then the energy. Two vec4 a window.
@compute @workgroup_size(256)
fn line(@builtin(workgroup_id) w: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let s = win[w.x];
    let half = s.y/2u;
    var v = vec4<f32>(0.0);
    var e = vec4<f32>(0.0);
    for (var k = lane; k < s.y; k += 256u) {
        let y = x[s.x + k];
        let p = dot(y, y);
        let q = p*phasor(s.z + s.w*k);
        if (k < half) { v += vec4<f32>(q, 0.0, 0.0); } else { v += vec4<f32>(0.0, 0.0, q); }
        e.x += p;
    }
    pa[lane] = v; pb[lane] = e;
    workgroupBarrier();
    for (var h = 128u; h > 0u; h >>= 1u) {
        if (lane < h) { pa[lane] += pa[lane + h]; pb[lane] += pb[lane + h]; }
        workgroupBarrier();
    }
    if (lane == 0u) { sums[2u*w.x] = pa[0]; sums[2u*w.x + 1u] = pb[0]; }
}

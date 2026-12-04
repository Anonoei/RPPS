// Block timing and carrier estimation (rpps.sync.time.OerderMeyr, rpps.sync.phase.MPower): a workgroup a window.
// A phase is in turns as a wrapping u32 (2^32 a turn), phi0 + k rate: exact however long the window is.
struct Params { a: u32, b: u32, c: u32, d: u32 };
@group(0) @binding(0) var<uniform> u: Params;
@group(0) @binding(1) var<storage, read> x: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> win: array<vec4<u32>>;       // (first sample, count, phi0, rate)
@group(0) @binding(3) var<storage, read_write> sums: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> out: array<vec2<f32>>;
@group(0) @binding(5) var<storage, read> starts_: array<u32>;         // each window's first output, one more than them
var<workgroup> pa: array<vec4<f32>, 256>;
var<workgroup> pb: array<vec4<f32>, 256>;

fn phasor(t: u32) -> vec2<f32> {
    let a = f32(bitcast<i32>(t))*1.4629180792671596e-9;     // 2 pi / 2^32
    return vec2<f32>(cos(a), -sin(a));
}
fn cmul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> { return vec2<f32>(a.x*b.x - a.y*b.y, a.x*b.y + a.y*b.x); }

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

// z = unit(x e^{-j phase})^order (u.a = order): (sum z, sum |z|)
@compute @workgroup_size(256)
fn power(@builtin(workgroup_id) w: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let s = win[w.x];
    var v = vec4<f32>(0.0);
    for (var k = lane; k < s.y; k += 256u) {
        let y = cmul(x[s.x + k], phasor(s.z + s.w*k));
        let m = length(y);
        if (m > 0.0) {
            var base = y/m;
            var z = vec2<f32>(1.0, 0.0);
            for (var n = u.a; n > 0u; n >>= 1u) {
                if ((n & 1u) != 0u) { z = cmul(z, base); }
                base = cmul(base, base);
            }
            v += vec4<f32>(z, length(z), 0.0);
        }
    }
    pa[lane] = v;
    workgroupBarrier();
    for (var h = 128u; h > 0u; h >>= 1u) {
        if (lane < h) { pa[lane] += pa[lane + h]; }
        workgroupBarrier();
    }
    if (lane == 0u) { sums[w.x] = pa[0]; }
}

// every window's samples turned back by its line. u.a: outputs, u.b: windows
@compute @workgroup_size(256)
fn turn(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) wg: vec3<u32>) {
    let t = g.y*wg.x*256u + g.x;
    if (t >= u.a) { return; }
    var a = 0u;
    var b = u.b - 1u;
    while (a < b) {
        let mid = (a + b + 1u)/2u;
        if (starts_[mid] <= t) { a = mid; } else { b = mid - 1u; }
    }
    let s = win[a];
    let k = t - starts_[a];
    out[t] = cmul(x[s.x + k], phasor(s.z + s.w*k));
}

// acquisition: row r of spec [rows, u.b] is unit(x)^u.a of window r, zeros after its samples. u.c: rows
@group(0) @binding(6) var<storage, read_write> spec: array<vec2<f32>>;
@compute @workgroup_size(256)
fn pad(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) wg: vec3<u32>) {
    let t = g.y*wg.x*256u + g.x;
    if (t >= u.b*u.c) { return; }
    let s = win[t/u.b];
    let k = t % u.b;
    var z = vec2<f32>(0.0, 0.0);
    if (k < s.y) {
        let y = x[s.x + k];
        let m = length(y);
        if (m > 0.0) {
            var base = y/m;
            z = vec2<f32>(1.0, 0.0);
            for (var n = u.a; n > 0u; n >>= 1u) {
                if ((n & 1u) != 0u) { z = cmul(z, base); }
                base = cmul(base, base);
            }
        }
    }
    spec[t] = z;
}

// each row's largest magnitude: (its bin, the magnitude before, at, after), circular. u.b: bins; a workgroup a row
@compute @workgroup_size(256)
fn peak(@builtin(workgroup_id) w: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let first = w.x*u.b;
    var best = vec4<f32>(-1.0, 0.0, 0.0, 0.0);
    for (var k = lane; k < u.b; k += 256u) {
        let m = length(spec[first + k]);
        if (m > best.x) { best = vec4<f32>(m, f32(k), 0.0, 0.0); }
    }
    pa[lane] = best;
    workgroupBarrier();
    for (var h = 128u; h > 0u; h >>= 1u) {
        if (lane < h) {
            let o = pa[lane + h];
            if (o.x > pa[lane].x || (o.x == pa[lane].x && o.y < pa[lane].y)) { pa[lane] = o; }
        }
        workgroupBarrier();
    }
    if (lane == 0u) {
        let i = u32(pa[0].y);
        sums[w.x] = vec4<f32>(pa[0].y, length(spec[first + (i + u.b - 1u) % u.b]), pa[0].x,
                              length(spec[first + (i + 1u) % u.b]));
    }
}

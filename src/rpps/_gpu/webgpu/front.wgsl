// The receive front: frame sync's correlation, and the matched filter at instants
// (rpps.sync.time.MatTrack). An instant is 32.32 fixed point as two words (WGSL has no 64-bit integers):
// t = A + k S, its integer part `hi` and the fraction lo/2^32.
struct Params { a: u32, b: u32, c: u32, f: f32 };
@group(0) @binding(0) var<uniform> u: Params;
@group(0) @binding(1) var<storage, read> x: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> taps: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read_write> out: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read_write> real: array<f32>;
@group(0) @binding(5) var<storage, read> sets: array<vec4<u32>>;     // (A lo, A hi, S lo, S hi)
@group(0) @binding(6) var<storage, read> starts_: array<u32>;        // each set's first item, one more than the sets
var<workgroup> part: array<f32, 256>;

fn cmul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> { return vec2<f32>(a.x*b.x - a.y*b.y, a.x*b.y + a.y*b.x); }

// the high and low words of a 32 x 32 product
fn wide(a: u32, b: u32) -> vec2<u32> {
    let al = a & 0xffffu; let ah = a >> 16u; let bl = b & 0xffffu; let bh = b >> 16u;
    let ll = al*bl; let lh = al*bh; let hl = ah*bl;
    let mid = (ll >> 16u) + (lh & 0xffffu) + (hl & 0xffffu);
    return vec2<u32>((ll & 0xffffu) | (mid << 16u), ah*bh + (lh >> 16u) + (hl >> 16u) + (mid >> 16u));
}

// A + k S as (lo, hi), modulo 2^64 (two's complement: negative values come out right)
fn instant(A: vec2<u32>, S: vec2<u32>, k: u32) -> vec2<u32> {
    let p = wide(S.x, k);
    let lo = A.x + p.x;
    return vec2<u32>(lo, A.y + p.y + S.y*k + u32(lo < A.x));
}

// 1: FrameSync's metric. a: positions, b: preamble length, f: the preamble's energy
@compute @workgroup_size(256)
fn preamble(@builtin(global_invocation_id) g: vec3<u32>) {
    let j = g.x;
    if (j >= u.a) { return; }
    var c = vec2<f32>(0.0, 0.0);
    var e = 0.0;
    for (var l = 0u; l < u.b; l++) {
        let v = x[j + l];
        c += cmul(v, taps[l]);
        e += dot(v, v);
    }
    out[j] = c;
    real[j] = length(c)/sqrt(max(e, 1e-30)*u.f);
}

// 2: y[n] = sum_k h[k] x[n - k], x before its start zeros. a: samples, b: taps
@compute @workgroup_size(256)
fn fir(@builtin(global_invocation_id) g: vec3<u32>) {
    let n = g.x;
    if (n >= u.a) { return; }
    var s = vec2<f32>(0.0, 0.0);
    for (var k = 0u; k < min(u.b, n + 1u); k++) { s += cmul(taps[k], x[n - k]); }
    out[n] = s;
}

// x at an instant, cubic through x[i - 1 .. i + 2] (outside x, of `n` samples from `first`: zeros)
fn cubic(t: vec2<u32>, first: u32, n: u32) -> vec2<f32> {
    let i = bitcast<i32>(t.y);
    let v = f32(t.x)*2.3283064365386963e-10;
    let c = vec4<f32>(-v*(v - 1.0)*(v - 2.0)/6.0, (v + 1.0)*(v - 1.0)*(v - 2.0)/2.0,
                      -(v + 1.0)*v*(v - 2.0)/2.0, (v + 1.0)*v*(v - 1.0)/6.0);
    var s = vec2<f32>(0.0, 0.0);
    for (var m = 0; m < 4; m++) {
        let q = i - 1 + m;
        if (q >= 0 && q < i32(n)) { s += c[m]*x[first + u32(q)]; }
    }
    return s;
}

// 3: the sum of |x|^2 over each set, a workgroup a set. a: samples; item counts from starts_
@compute @workgroup_size(256)
fn energy(@builtin(workgroup_id) w: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let s = w.x;
    let count = starts_[s + 1u] - starts_[s];
    var acc = 0.0;
    for (var k = lane; k < count; k += 256u) {
        let v = cubic(instant(sets[s].xy, sets[s].zw, k), 0u, u.a);
        acc += dot(v, v);
    }
    part[lane] = acc;
    workgroupBarrier();
    for (var h = 128u; h > 0u; h >>= 1u) {
        if (lane < h) { part[lane] += part[lane + h]; }
        workgroupBarrier();
    }
    if (lane == 0u) { real[s] = part[0]; }
}

// 4: x at every item of the sets, one after another. a: samples, b: sets, c: items
@compute @workgroup_size(256)
fn values(@builtin(global_invocation_id) g: vec3<u32>) {
    let t = g.x;
    if (t >= u.c) { return; }
    var a = 0u;
    var b = u.b - 1u;
    while (a < b) {
        let mid = (a + b + 1u)/2u;
        if (starts_[mid] <= t) { a = mid; } else { b = mid - 1u; }
    }
    out[t] = cubic(instant(sets[a].xy, sets[a].zw, t - starts_[a]), 0u, u.a);
}

// The demapper over rows of differing counts, as rpps.math.demap.llr_rows on each row's symbols: `noise` (a workgroup a
// row) estimates a row's variance by EM over every stride-th of its symbols, `llr` gives each bit's log(P0/P1).
struct Params { rows: u32, cap: u32, P: u32, bps: u32, maxlog: u32, iters: u32, em: u32, floor_: f32 };
@group(0) @binding(0) var<uniform> u: Params;
@group(0) @binding(1) var<storage, read> y: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> pts: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read> lab: array<u32>;
@group(0) @binding(4) var<storage, read> count: array<u32>;
@group(0) @binding(5) var<storage, read_write> variance: array<f32>;
@group(0) @binding(6) var<storage, read_write> out: array<f32>;
@group(0) @binding(7) var<storage, read_write> out_count: array<u32>;
const BIG: f32 = 3.4028234e38;
var<workgroup> part: array<f32, 256>;
var<workgroup> shared_n: u32;
var<workgroup> shared_v: f32;

fn total(lane: u32, a: f32) -> f32 {
    part[lane] = a;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s >>= 1u) {
        if (lane < s) { part[lane] += part[lane + s]; }
        workgroupBarrier();
    }
    return part[0];
}

@compute @workgroup_size(256)
fn noise(@builtin(workgroup_id) w: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let row = w.x;
    if (lane == 0u) {
        shared_n = min(count[row], u.cap);
        out_count[row] = shared_n*u.bps;
        shared_v = 0.0;
    }
    let n = workgroupUniformLoad(&shared_n);
    if (n == 0u) { return; }
    let stride = max(1u, (n + u.em - 1u)/u.em);
    let Ls = (n + stride - 1u)/stride;
    for (var it = 0u; it <= u.iters; it++) {
        let v = workgroupUniformLoad(&shared_v);
        var iv = 0.0;
        if (it > 0u) { iv = 0.5/v; }
        var acc = 0.0;
        for (var k = lane; k < Ls; k += 256u) {
            let s = y[row*u.cap + k*stride];
            var m = BIG;
            for (var p = 0u; p < u.P; p++) { let d = s - pts[p]; m = min(m, dot(d, d)); }
            if (it == 0u) { acc += m; continue; }
            var sr = 0.0;
            var srd = 0.0;
            for (var p = 0u; p < u.P; p++) {
                let d = s - pts[p];
                let d2 = dot(d, d);
                let r = exp(-(d2 - m)*iv);
                sr += r;
                srd += r*d2;
            }
            acc += srd/sr;
        }
        let sum = total(lane, acc);
        if (lane == 0u) {
            let mean = sum/(2.0*f32(Ls));
            if (it == 0u) { shared_v = mean + u.floor_; } else { shared_v = max(mean, u.floor_); }
        }
        workgroupBarrier();
    }
    if (lane == 0u) { variance[row] = shared_v; }
}

@compute @workgroup_size(256)
fn llr(@builtin(workgroup_id) w: vec3<u32>, @builtin(local_invocation_id) l: vec3<u32>,
       @builtin(num_workgroups) groups: vec3<u32>) {
    let t = (w.y*groups.x + w.x)*256u + l.x;
    if (t >= u.rows*u.cap) { return; }
    let row = t/u.cap;
    if (t % u.cap >= count[row]) { return; }
    let s = y[t];
    let iv = 1.0/max(2.0*variance[row], 2.0*u.floor_);
    for (var j = 0u; j < u.bps; j++) {
        let bit = 1u << (u.bps - 1u - j);
        var m0 = -BIG;
        var m1 = -BIG;
        for (var p = 0u; p < u.P; p++) {
            let d = s - pts[p];
            let lp = -dot(d, d)*iv;
            if ((lab[p] & bit) != 0u) { m1 = max(m1, lp); } else { m0 = max(m0, lp); }
        }
        var v = m0 - m1;
        if (u.maxlog == 0u) {
            var s0 = 0.0;
            var s1 = 0.0;
            for (var p = 0u; p < u.P; p++) {
                let d = s - pts[p];
                let lp = -dot(d, d)*iv;
                if ((lab[p] & bit) != 0u) { s1 += exp(lp - m1); } else { s0 += exp(lp - m0); }
            }
            v += log(s0) - log(s1);
        }
        out[t*u.bps + j] = v;
    }
}

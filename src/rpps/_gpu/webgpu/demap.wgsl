// The demapper, as rpps.math.demap.llr_rows: one invocation a symbol. `em` gives each symbol's EM term
// (sum r d2 / sum r, r = exp(-(d2 - dmin)/(2 var))) and its nearest distance, `var0`/`var1` reduce a row of them to its
// noise variance (a workgroup a row), `llr` each bit's log(P0/P1), every log-sum-exp shifted by its own maximum.
struct Params { P: u32, bps: u32, L: u32, n: u32, Ls: u32, stride: u32, maxlog: u32, floor_: f32 };
@group(0) @binding(0) var<uniform> u: Params;
@group(0) @binding(1) var<storage, read> y: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> pts: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read> lab: array<u32>;
@group(0) @binding(4) var<storage, read_write> variance: array<f32>;
@group(0) @binding(5) var<storage, read_write> term: array<vec2<f32>>;
@group(0) @binding(6) var<storage, read_write> out: array<f32>;
const BIG: f32 = 3.4028234e38;
var<workgroup> part: array<f32, 256>;

@compute @workgroup_size(256)
fn em(@builtin(global_invocation_id) g: vec3<u32>) {
    let t = g.x;
    if (t >= u.n*u.Ls) { return; }
    let row = t/u.Ls;
    let s = y[row*u.L + (t % u.Ls)*u.stride];
    var m = BIG;
    for (var p = 0u; p < u.P; p++) { let d = s - pts[p]; m = min(m, dot(d, d)); }
    let v = variance[row];
    var iv = 0.0;
    if (v > 0.0) { iv = 0.5/v; }
    var sr = 0.0;
    var srd = 0.0;
    for (var p = 0u; p < u.P; p++) {
        let d = s - pts[p];
        let d2 = dot(d, d);
        let r = exp(-(d2 - m)*iv);
        sr += r;
        srd += r*d2;
    }
    term[t] = vec2<f32>(srd/sr, m);
}

fn reduce(row: u32, lane: u32, which: u32) {
    var a = 0.0;
    for (var k = lane; k < u.Ls; k += 256u) { a += term[row*u.Ls + k][which]; }
    part[lane] = a;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s >>= 1u) {
        if (lane < s) { part[lane] += part[lane + s]; }
        workgroupBarrier();
    }
}

@compute @workgroup_size(256)
fn var0(@builtin(workgroup_id) w: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    reduce(w.x, lane, 1u);
    if (lane == 0u) { variance[w.x] = part[0]/f32(u.Ls)/2.0 + u.floor_; }
}

@compute @workgroup_size(256)
fn var1(@builtin(workgroup_id) w: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    reduce(w.x, lane, 0u);
    if (lane == 0u) { variance[w.x] = max(part[0]/(2.0*f32(u.Ls)), u.floor_); }
}

@compute @workgroup_size(256)
fn llr(@builtin(global_invocation_id) g: vec3<u32>) {
    let t = g.x;
    if (t >= u.n*u.L) { return; }
    let s = y[t];
    let iv = 1.0/max(2.0*variance[t/u.L], 2.0*u.floor_);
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

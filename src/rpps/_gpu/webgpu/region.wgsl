// A region's symbol operations on rows of complex symbols: a rotation by one phasor a position (rpps.symbol.kernels
// Rotate) and the pilot line (rpps.sync.kernels PilotLine): each block's phase, a least-squares line through them a row,
// taken off.
struct Params { rows: u32, L: u32, blocks: u32, length: u32, total: u32, lead: u32, left: u32, lead_at: f32 };
@group(0) @binding(0) var<uniform> u: Params;
@group(0) @binding(1) var<storage, read> x: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> ref_: array<vec2<f32>>;      // phasors, or the blocks' conjugated values
@group(0) @binding(3) var<storage, read> starts: array<u32>;
@group(0) @binding(4) var<storage, read> pos: array<vec2<f32>>;       // (position, position - their mean)
@group(0) @binding(5) var<storage, read_write> out: array<vec2<f32>>;
@group(0) @binding(6) var<storage, read_write> means: array<vec2<f32>>;
@group(0) @binding(7) var<storage, read_write> line: array<vec2<f32>>; // (intercept, slope) a row
@group(0) @binding(8) var<storage, read> lefts: array<f32>;           // cycles a symbol still on each row
const TAU: f32 = 6.283185307179586;

fn cmul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> { return vec2<f32>(a.x*b.x - a.y*b.y, a.x*b.y + a.y*b.x); }
fn cis(t: f32) -> vec2<f32> { return vec2<f32>(cos(t), sin(t)); }
fn wrap(t: f32) -> f32 { return t - TAU*round(t/TAU); }
// the frequency left on row k, from `lead_at`
fn left_at(k: u32, n: u32) -> f32 { return TAU*fract(lefts[k]*(f32(n) - u.lead_at)); }

@compute @workgroup_size(256)
fn rotate(@builtin(global_invocation_id) g: vec3<u32>) {
    let t = g.x;
    if (t >= u.rows*u.L) { return; }
    out[t] = cmul(x[t], ref_[t % u.L]);
}

@compute @workgroup_size(64)
fn block_means(@builtin(global_invocation_id) g: vec3<u32>) {
    let t = g.x;
    if (t >= u.rows*u.blocks) { return; }
    let k = t/u.blocks;
    let i = t % u.blocks;
    var s = vec2<f32>(0.0, 0.0);
    for (var l = 0u; l < u.length; l++) {
        let n = starts[i] + l;
        var v = x[k*u.L + n];
        if (u.left != 0u) { v = cmul(v, cis(-left_at(k, n))); }
        s += cmul(v, ref_[i*u.length + l]);
    }
    means[t] = s;
}

// through (position, unwrapped phase), `lead` (0 or 1) points of phase 0 first
@compute @workgroup_size(1)
fn fit(@builtin(workgroup_id) w: vec3<u32>) {
    let k = w.x;
    let n = u.blocks + u.lead;
    var prev = 0.0;
    var sum = 0.0;
    var num = 0.0;
    var den = 0.0;
    var mean = 0.0;
    for (var i = 0u; i < n; i++) {
        var v = 0.0;
        if (i >= u.lead) {
            let m = means[k*u.blocks + i - u.lead];
            v = atan2(m.y, m.x);
            if (i > 0u) { v = prev + wrap(v - prev); }
        }
        prev = v;
        sum += v;
        num += v*pos[i].y;
        den += pos[i].y*pos[i].y;
        mean += pos[i].x;
    }
    let slope = num/den;
    line[k] = vec2<f32>(sum/f32(n) - slope*mean/f32(n), slope);
}

@compute @workgroup_size(256)
fn unturn(@builtin(global_invocation_id) g: vec3<u32>) {
    let t = g.x;
    if (t >= u.rows*u.L) { return; }
    let n = t % u.L;
    if (n >= u.total) { out[t] = x[t]; return; }
    let l = line[t/u.L];
    var th = l.x + l.y*f32(n);
    if (u.left != 0u) { th += left_at(t/u.L, n); }
    out[t] = cmul(x[t], cis(-wrap(th)));
}

// One block of samples to many channels (downconvert.py): each row mixed, filtered and decimated, then resampled
//#include common

// ---- row r of y: x turned by phase0[r] + step[r]*n of a turn of 2^32
struct Mix { rows: u32, n: u32 };
@group(0) @binding(0) var<uniform> m: Mix;
@group(0) @binding(1) var<storage, read> x: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> osc: array<vec2<u32>>;        // (phase0, step) a row
@group(0) @binding(3) var<storage, read_write> y: array<vec2<f32>>;

@compute @workgroup_size(256)
fn mix_rows(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) wg: vec3<u32>) {
    let t = grid(g, wg);
    if (t >= m.rows*m.n) { return; }
    let r = t/m.n;
    let n = t % m.n;
    let a = f32(osc[r].x + osc[r].y*n)*(TAU/4294967296.0);             // (u32 arithmetic wraps: exact)
    y[t] = cmul(x[n], vec2<f32>(cos(a), sin(a)));
}

// ---- y[r, k] = sum_j h[j] x[r, off + k*D - j], samples before a row from its history
struct Dec { rows: u32, n: u32, taps: u32, D: u32, off: u32, out: u32 };
@group(0) @binding(0) var<uniform> d: Dec;
@group(0) @binding(1) var<storage, read> dx: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> h: array<f32>;
@group(0) @binding(3) var<storage, read> past: array<vec2<f32>>;       // [rows, taps - 1]
@group(0) @binding(4) var<storage, read_write> dy: array<vec2<f32>>;

// sample i - (taps - 1) of row r
fn sample(r: u32, i: u32) -> vec2<f32> {
    let back = d.taps - 1u;
    if (i >= back) { if (i - back < d.n) { return dx[r*d.n + i - back]; } return vec2<f32>(0.0); }
    return past[r*back + i];
}

@compute @workgroup_size(256)
fn decimate(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) wg: vec3<u32>) {
    let t = grid(g, wg);
    if (t >= d.rows*d.out) { return; }
    let r = t/d.out;
    let at = d.off + (t % d.out)*d.D + d.taps - 1u;
    var s = vec2<f32>(0.0);
    for (var j = 0u; j < d.taps; j++) { s += h[j]*sample(r, at - j); }
    dy[t] = s;
}

// the last taps - 1 samples of each row, for the next block (dy: [rows, taps - 1])
@compute @workgroup_size(256)
fn keep(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) wg: vec3<u32>) {
    let t = grid(g, wg);
    let back = d.taps - 1u;
    if (t >= d.rows*back) { return; }
    dy[t] = sample(t/back, d.n + t % back);
}

// ---- resampling: output k of every row is its buffer (history then block) read from reads[k].x with kernel reads[k].y
struct Poly { rows: u32, n: u32, held: u32, taps: u32, out: u32, drop: u32, left: u32, room: u32 };
@group(0) @binding(0) var<uniform> p: Poly;
@group(0) @binding(1) var<storage, read> px: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> bank: array<f32>;             // [phases + 1, taps]
@group(0) @binding(3) var<storage, read> tail: array<vec2<f32>>;       // [rows, room], `held` of each meant
@group(0) @binding(4) var<storage, read_write> py: array<vec2<f32>>;
@group(0) @binding(5) var<storage, read> reads: array<vec2<u32>>;

fn buffered(r: u32, i: u32) -> vec2<f32> {
    if (i < p.held) { return tail[r*p.room + i]; }
    return px[r*p.n + i - p.held];
}

@compute @workgroup_size(256)
fn poly(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) wg: vec3<u32>) {
    let t = grid(g, wg);
    if (t >= p.rows*p.out) { return; }
    let r = t/p.out;
    let read = reads[t % p.out];
    var s = vec2<f32>(0.0);
    for (var j = 0u; j < p.taps; j++) { s += bank[read.y*p.taps + j]*buffered(r, read.x + j); }
    py[t] = s;
}

@compute @workgroup_size(256)
fn poly_keep(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) wg: vec3<u32>) {
    let t = grid(g, wg);
    if (t >= p.rows*p.left) { return; }
    let r = t/p.left;
    py[r*p.room + t % p.left] = buffered(r, p.drop + t % p.left);
}

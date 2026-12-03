// FFTBank's transforms (rpps.signal.fftbank): Stockham radix-2 autosort over rows of a power-of-two length, a table of
// twiddles (computed on the host: a shader's sin and cos are not accurate enough), the gather of a channel's bins under
// its mask, and the crop and turn of its samples.
struct Params { n: u32, rows: u32, span: u32, stride: u32, m: u32, first: u32, keep: u32, sign: f32, at: u32 };
@group(0) @binding(0) var<uniform> u: Params;
@group(0) @binding(1) var<storage, read> src: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read_write> dst: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read> twiddle: array<vec2<f32>>;   // exp(-2 pi j k / N), k < N/2
@group(0) @binding(4) var<storage, read> bins: array<u32>;
@group(0) @binding(5) var<storage, read> mask: array<f32>;
@group(0) @binding(6) var<storage, read> ramp: array<vec2<f32>>;
@group(0) @binding(7) var<storage, read> turn: array<vec2<f32>>;

fn cmul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> { return vec2<f32>(a.x*b.x - a.y*b.y, a.x*b.y + a.y*b.x); }

// one stage over every row: butterflies of `span`, rows of n; stride: N/(2 span) in the table; sign: -1 inverse
@compute @workgroup_size(256)
fn stage(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) wg: vec3<u32>) {
    let t = g.y*wg.x*256u + g.x;
    let half = u.n/2u;
    if (t >= half*u.rows) { return; }
    let row = (t/half)*u.n;
    let j = t % half;
    let k = j & (u.span - 1u);
    var w = twiddle[k*u.stride];
    w.y *= u.sign;
    let a = src[row + j];
    let b = cmul(src[row + j + half], w);
    let o = row + 2u*(j - k) + k;
    dst[o] = a + b;
    dst[o + u.span] = a - b;
}

// rows of n into rows of m: bin i of a row is the row's bin bins[i] times mask[i]
@compute @workgroup_size(256)
fn gather(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) wg: vec3<u32>) {
    let t = g.y*wg.x*256u + g.x;
    if (t >= u.m*u.rows) { return; }
    let i = t % u.m;
    dst[t] = src[(t/u.m)*u.n + bins[i]]*mask[i];
}

// the samples first .. first + keep of each row of m, turned: ramp[j] turn[row]
@compute @workgroup_size(256)
fn crop(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) wg: vec3<u32>) {
    let t = g.y*wg.x*256u + g.x;
    if (t >= u.keep*u.rows) { return; }
    let j = t % u.keep;
    let row = t/u.keep;
    dst[u.at + t] = cmul(src[row*u.m + u.first + j], cmul(ramp[j], turn[row]));
}

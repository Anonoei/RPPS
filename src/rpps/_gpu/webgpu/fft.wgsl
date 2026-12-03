// FFTBank's transforms (rpps.signal.fftbank): Stockham autosort over rows of a power-of-two length (radix 4, a last
// radix 2 for the odd powers), a table of
// twiddles (computed on the host: a shader's sin and cos are not accurate enough), the gather of a channel's bins under
// its mask, and the crop and turn of its samples.
struct Params { n: u32, rows: u32, span: u32, stride: u32, m: u32, first: u32, keep: u32, sign: f32, at: u32 };
@group(0) @binding(0) var<uniform> u: Params;
@group(0) @binding(1) var<storage, read> src: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read_write> dst: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read> twiddle: array<vec2<f32>>;   // exp(-2 pi j k / N), k < N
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

// the same by 4: the table's stride: N/(4 span)
@compute @workgroup_size(256)
fn stage4(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) wg: vec3<u32>) {
    let t = g.y*wg.x*256u + g.x;
    let q = u.n/4u;
    if (t >= q*u.rows) { return; }
    let row = (t/q)*u.n;
    let j = t % q;
    let k = j & (u.span - 1u);
    var w1 = twiddle[k*u.stride];
    var w2 = twiddle[2u*k*u.stride];
    var w3 = twiddle[3u*k*u.stride];
    w1.y *= u.sign;
    w2.y *= u.sign;
    w3.y *= u.sign;
    let v0 = src[row + j];
    let v1 = cmul(src[row + j + q], w1);
    let v2 = cmul(src[row + j + 2u*q], w2);
    let v3 = cmul(src[row + j + 3u*q], w3);
    let a = v0 + v2;
    let b = v0 - v2;
    let c = v1 + v3;
    let d = v1 - v3;
    let jd = vec2<f32>(d.y, -d.x)*u.sign; // -j d forward, j d inverse
    let o = row + 4u*(j - k) + k;
    dst[o] = a + c;
    dst[o + u.span] = b + jd;
    dst[o + 2u*u.span] = a - c;
    dst[o + 3u*u.span] = b - jd;
}

// rows of n into rows of m, written from `at`: bin i of a row is the row's bin bins[i] times mask[i]
@compute @workgroup_size(256)
fn gather(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) wg: vec3<u32>) {
    let t = g.y*wg.x*256u + g.x;
    if (t >= u.m*u.rows) { return; }
    let i = t % u.m;
    dst[u.at + t] = src[(t/u.m)*u.n + bins[i]]*mask[i];
}

// the samples first .. first + keep of each row of m (the rows from `stride`), turned: ramp[j] turn[row]
@compute @workgroup_size(256)
fn crop(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) wg: vec3<u32>) {
    let t = g.y*wg.x*256u + g.x;
    if (t >= u.keep*u.rows) { return; }
    let j = t % u.keep;
    let row = t/u.keep;
    dst[u.at + t] = cmul(src[u.stride + row*u.m + u.first + j], cmul(ramp[j], turn[row]));
}

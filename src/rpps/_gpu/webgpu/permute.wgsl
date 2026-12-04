// Rows gathered by one index (a block deinterleaver that is a permutation)
struct Params { rows: u32, n_in: u32, n_out: u32 };
@group(0) @binding(0) var<uniform> u: Params;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read> index: array<u32>;
@group(0) @binding(3) var<storage, read_write> dst: array<f32>;

@compute @workgroup_size(256)
fn permute(@builtin(global_invocation_id) g: vec3<u32>) {
    let t = g.x;
    if (t >= u.rows*u.n_out) { return; }
    dst[t] = src[(t/u.n_out)*u.n_in + index[t % u.n_out]];
}

// the same of complex rows
@group(0) @binding(4) var<storage, read> src2: array<vec2<f32>>;
@group(0) @binding(5) var<storage, read_write> dst2: array<vec2<f32>>;

@compute @workgroup_size(256)
fn permute2(@builtin(global_invocation_id) g: vec3<u32>) {
    let t = g.x;
    if (t >= u.rows*u.n_out) { return; }
    dst2[t] = src2[(t/u.n_out)*u.n_in + index[t % u.n_out]];
}

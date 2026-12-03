// Layered normalized min-sum, as rpps.code.types.ldpc: one dispatch a layer over every (check, codeword) of it (a
// layer's checks share no variable, so they write without races), a parity dispatch, then `settle`, which freezes the
// codewords whose parity holds. The codewords are the fastest axis (total [N, W], r [E, W]).
struct Params { r0: u32, nrows: u32, W: u32, M: u32, alpha: f32, N: u32, K: u32, dstW: u32 };
@group(0) @binding(0) var<uniform> u: Params;
@group(0) @binding(1) var<storage, read_write> total: array<f32>;
@group(0) @binding(2) var<storage, read_write> r: array<f32>;
@group(0) @binding(3) var<storage, read> edge_var: array<u32>;
@group(0) @binding(4) var<storage, read> cstart: array<u32>;
@group(0) @binding(5) var<storage, read> deg: array<u32>;
@group(0) @binding(6) var<storage, read> rows: array<u32>;
@group(0) @binding(7) var<storage, read_write> done: array<u32>;
@group(0) @binding(8) var<storage, read_write> fail: array<atomic<u32>>;
@group(0) @binding(9) var<storage, read> src: array<f32>;
@group(0) @binding(10) var<storage, read_write> dst: array<f32>;
@group(0) @binding(11) var<storage, read> info: array<u32>;
@group(0) @binding(12) var<storage, read_write> words: array<u32>;
@group(0) @binding(13) var<storage, read> pairs: array<vec2<u32>>;  // (source column, destination column)

@compute @workgroup_size(256)
fn layer(@builtin(global_invocation_id) g: vec3<u32>) {
    let t = g.x;
    if (t >= u.nrows*u.W) { return; }
    let W = u.W;
    let b = t % W;
    let c = rows[u.r0 + t/W];
    if (done[b] != 0u) { return; }
    let e0 = cstart[c];
    let d = deg[c];
    var m1 = 3.4028234e38;
    var m2 = 3.4028234e38;
    var i1 = 0u;
    var neg = false;
    for (var j = 0u; j < d; j++) {
        let v = total[edge_var[e0 + j]*W + b] - r[(e0 + j)*W + b];
        let a = abs(v);
        neg = neg != (v < 0.0);
        if (j == 0u || a < m1) { m2 = m1; m1 = a; i1 = j; } else if (a < m2) { m2 = a; }
    }
    for (var j = 0u; j < d; j++) {
        let ti = edge_var[e0 + j]*W + b;
        let ri = (e0 + j)*W + b;
        let v = total[ti] - r[ri];
        let s = select(u.alpha, -u.alpha, neg != (v < 0.0));
        let nr = s*select(m1, m2, j == i1);
        r[ri] = nr;
        total[ti] = v + nr;
    }
}

@compute @workgroup_size(256)
fn parity(@builtin(global_invocation_id) g: vec3<u32>) {
    let t = g.x;
    if (t >= u.M*u.W) { return; }
    let b = t % u.W;
    let c = t/u.W;
    if (done[b] != 0u) { return; }
    var par = false;
    for (var j = 0u; j < deg[c]; j++) { par = par != (total[edge_var[cstart[c] + j]*u.W + b] < 0.0); }
    if (par) { atomicStore(&fail[b], 1u); }
}

@compute @workgroup_size(64)
fn settle(@builtin(global_invocation_id) g: vec3<u32>) {
    let b = g.x;
    if (b >= u.W) { return; }
    if (atomicLoad(&fail[b]) == 0u) { done[b] = 1u; }
    atomicStore(&fail[b], 0u);
}

// codewords [W, N] into total [N, W]
@compute @workgroup_size(256)
fn transpose(@builtin(global_invocation_id) g: vec3<u32>) {
    let t = g.x;
    if (t >= u.N*u.W) { return; }
    dst[t] = src[(t % u.W)*u.N + t/u.W];
}

// nrows rows of `nrows x count` columns moved: src [nrows, W] into dst [nrows, dstW], by `pairs`; r0: how many pairs
@compute @workgroup_size(256)
fn move_columns(@builtin(global_invocation_id) g: vec3<u32>) {
    let t = g.x;
    if (t >= u.nrows*u.r0) { return; }
    let k = pairs[t % u.r0];
    let i = t/u.r0;
    dst[i*u.dstW + k.y] = src[i*u.W + k.x];
}

// the information bits of every codeword, 32 to a word, the first lowest
@compute @workgroup_size(256)
fn pack(@builtin(global_invocation_id) g: vec3<u32>) {
    let n = (u.K + 31u)/32u;
    let t = g.x;
    if (t >= n*u.W) { return; }
    let b = t/n;
    let w = t % n;
    var acc = 0u;
    for (var i = 0u; i < 32u && w*32u + i < u.K; i++) {
        if (total[info[w*32u + i]*u.W + b] < 0.0) { acc |= 1u << i; }
    }
    words[t] = acc;
}

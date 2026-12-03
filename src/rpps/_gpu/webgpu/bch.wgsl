// A binary BCH code's syndromes, as rpps._native gf_syndromes (fcr = prim = 1): a workgroup per (word, root), its
// invocations over the word's bits (32 to a u32, the first lowest; only those set are visited),
// S_j = XOR of alpha^(j (n-1-k)) over the bits k that are set.
struct Params { n: u32, q: u32, nroots: u32, stride: u32, first: u32, count: u32 };
@group(0) @binding(0) var<uniform> u: Params;
@group(0) @binding(1) var<storage, read> words: array<u32>;
@group(0) @binding(2) var<storage, read> alpha: array<u32>;
@group(0) @binding(3) var<storage, read_write> S: array<u32>;
var<workgroup> part: array<u32, 256>;

@compute @workgroup_size(256)
fn syndromes(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let w = u.first + wg.x;
    let j = wg.y + 1u;
    var acc = 0u;
    for (var i = lane; i < u.stride; i += 256u) {
        var v = words[w*u.stride + i];
        while (v != 0u) {
            let k = i*32u + firstTrailingBit(v);
            acc ^= alpha[(j*(u.n - 1u - k)) % u.q];
            v &= v - 1u;
        }
    }
    part[lane] = acc;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s >>= 1u) {
        if (lane < s) { part[lane] ^= part[lane + s]; }
        workgroupBarrier();
    }
    if (lane == 0u) { S[w*u.nroots + wg.y] = part[0]; }
}

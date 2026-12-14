// The order 3 search of ordered statistics decoding (rpps.code.types.osd): over the sums of two and three rows of each
// word's reduced generator, the one that leaves the least weight differing from the hard decisions. One invocation a
// word and pair of rows (i, j), which also tries every third row past j. A pattern's flipped basis positions alone
// bound its cost from below: past the word's best so far (kept in `best`, seeded by the host's orders 0 and 1) it is
// not formed. Weights are scaled so that a word's sum fits a u32.
struct Params { k: u32, nw: u32, nbytes: u32, B: u32, first: u32, count: u32, jobs: u32 };
@group(0) @binding(0) var<uniform> u: Params;
@group(0) @binding(1) var<storage, read> R: array<u32>;       // [B][k][nw], bit i of word w: position 32 w + i
@group(0) @binding(2) var<storage, read> d: array<u32>;       // [B][nw]: where the order 0 word differs
@group(0) @binding(3) var<storage, read> table: array<u32>;   // [B][nbytes][256]: the weight of a byte's set positions
@group(0) @binding(4) var<storage, read> bound: array<u32>;   // [B][k]: the weight of each row's basis position
@group(0) @binding(5) var<storage, read> pairs: array<vec2<u32>>;
@group(0) @binding(6) var<storage, read_write> best: array<atomic<u32>>;
@group(0) @binding(7) var<storage, read_write> found: array<vec4<u32>>; // [B][jobs]: (cost of two, of three, third row)

var<private> v2: array<u32, 128>;  // the word's mismatches with rows i and j flipped

// the weight of v2 ^ row, given up once past `limit`
fn cost(b: u32, row: u32, limit: u32) -> u32 {
    var c = 0u;
    for (var w = 0u; w < u.nw; w++) {
        let v = v2[w] ^ R[row + w];
        let t = b*u.nbytes*256u + 1024u*w;
        for (var q = 0u; q < 4u && 4u*w + q < u.nbytes; q++) { c += table[t + 256u*q + ((v >> (8u*q)) & 255u)]; }
        if (c > limit) { break; }
    }
    return c;
}

@compute @workgroup_size(64)
fn search(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) n: vec3<u32>) {
    let t = g.y*n.x*64u + g.x;
    if (t >= u.count*u.B) { return; }
    let b = t/u.count;  // (a word's jobs side by side: lanes read its table together)
    let job = u.first + t % u.count;
    let i = pairs[job].x;
    let j = pairs[job].y;
    var out = vec4<u32>(0xffffffffu, 0xffffffffu, 0u, 0u);
    let bij = bound[b*u.k + i] + bound[b*u.k + j];
    var limit = atomicLoad(&best[b]);
    if (bij <= limit) {
        let ri = (b*u.k + i)*u.nw;
        let rj = (b*u.k + j)*u.nw;
        for (var w = 0u; w < u.nw; w++) { v2[w] = d[b*u.nw + w] ^ R[ri + w] ^ R[rj + w]; }
        // the two rows alone (cost of v2 ^ 0)
        var c = 0u;
        for (var w = 0u; w < u.nw; w++) {
            let v = v2[w];
            let at = b*u.nbytes*256u + 1024u*w;
            for (var q = 0u; q < 4u && 4u*w + q < u.nbytes; q++) { c += table[at + 256u*q + ((v >> (8u*q)) & 255u)]; }
        }
        out.x = c;
        limit = min(limit, atomicMin(&best[b], c));
        for (var m = j + 1u; m < u.k; m++) {
            if (bij + bound[b*u.k + m] > limit) { continue; }
            let c3 = cost(b, (b*u.k + m)*u.nw, min(limit, out.y));
            if (c3 < out.y && c3 <= limit) {
                out.y = c3;
                out.z = m;
                limit = min(limit, atomicMin(&best[b], c3));
            }
        }
    }
    found[b*u.jobs + job] = out;
}

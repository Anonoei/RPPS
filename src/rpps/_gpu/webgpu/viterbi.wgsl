// Viterbi over a batch of words (rpps.code.types.viterbi): a workgroup a word, its states spread over the lanes, so a
// step is one barrier. Two branches into a state. The metrics are held less the metric of state 0 a step before (the
// comparisons are the host's: only a common offset differs). A lane keeps 32 steps' decisions of each of its states (at
// most four) and writes them together; one lane traces them back.
struct Params { S: u32, T: u32, n: u32, W: u32, tw: u32, end: i32, outw: u32, z: u32 };
@group(0) @binding(0) var<uniform> u: Params;
@group(0) @binding(1) var<storage, read> llr: array<f32>;             // [W, T, n]
@group(0) @binding(2) var<storage, read> branch: array<vec4<u32>>;    // a state: (pred 0, pred 1, mask 0, mask 1)
@group(0) @binding(3) var<storage, read> first: array<vec2<f32>>;     // a state: (starting metric, its input bit)
@group(0) @binding(4) var<storage, read_write> dec: array<u32>;       // [W, tw = ceil(T/32), S]
@group(0) @binding(5) var<storage, read_write> bits: array<u32>;      // [W, outw]: input bits, 32 to a word, first lowest
var<workgroup> pm: array<f32, 512>;

@compute @workgroup_size(64)
fn decode(@builtin(workgroup_id) g: vec3<u32>, @builtin(num_workgroups) wg: vec3<u32>,
          @builtin(local_invocation_index) lane: u32) {
    let w = g.y*wg.x + g.x;
    let S = u.S;
    for (var s = lane; s < S; s += 64u) { pm[s] = first[s].x; }
    var hist: array<u32, 4>;
    var br: array<vec4<u32>, 4>;
    for (var s = lane; s < S; s += 64u) { br[s/64u] = branch[s]; }
    var now = 0u;
    for (var t = 0u; t < u.T; t++) {
        workgroupBarrier();
        if (w >= u.W) { continue; }
        let ref_ = pm[now];
        let at = (w*u.T + t)*u.n;
        let other = 256u - now;
        var k = 0u;
        for (var s = lane; s < S; s += 64u) {
            let b = br[k];
            var c0 = pm[now + b.x] - ref_;
            var c1 = pm[now + b.y] - ref_;
            for (var i = 0u; i < u.n; i++) {
                let v = llr[at + i];
                c0 += select(0.0, v, ((b.z >> i) & 1u) != 0u);
                c1 += select(0.0, v, ((b.w >> i) & 1u) != 0u);
            }
            pm[other + s] = min(c0, c1);
            hist[k] |= u32(c1 < c0) << (t & 31u);
            if ((t & 31u) == 31u || t + 1u == u.T) {
                dec[(w*u.tw + (t >> 5u))*S + s] = hist[k];
                hist[k] = 0u;
            }
            k += 1u;
        }
        now = other;
    }
    workgroupBarrier();
    storageBarrier();
    if (w >= u.W || lane != 0u) { return; }
    var s = 0u;
    if (u.end >= 0) {
        s = u32(u.end);
    } else {
        for (var i = 1u; i < S; i++) { if (pm[now + i] < pm[now + s]) { s = i; } }
    }
    var word = 0u;
    var t = u.T;
    while (t > 0u) {
        t -= 1u;
        word |= u32(first[s].y > 0.5) << (t & 31u);
        if ((t & 31u) == 0u) { bits[w*u.outw + (t >> 5u)] = word; word = 0u; }
        let d = (dec[(w*u.tw + (t >> 5u))*S + s] >> (t & 31u)) & 1u;
        s = select(branch[s].x, branch[s].y, d != 0u);
    }
}

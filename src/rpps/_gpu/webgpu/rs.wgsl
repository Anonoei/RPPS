// Reed-Solomon over GF(256), errors only, as rpps.code.types.rs. Two passes: `syndromes`, a workgroup a codeword and a
// thread a root (nroots <= 64), then `decode`, a codeword a thread (Berlekamp-Massey, Chien search, Forney's values;
// a word of zero syndromes is only copied). A symbol a u32. Shortened words are the codeword's end. ex: the antilogs
// twice over and zeros to 1021, lg[0] = 510 (Decode.rs_tables): a product is ex[lg[a] + lg[b]] with no test for 0.
// The corrected word needs no second look: a locator with as many roots as its length, at most nroots/2, gives values
// that account for every syndrome.
struct Params { n: u32, nroots: u32, fcr: u32, prim: u32, W: u32 };
@group(0) @binding(0) var<uniform> u: Params;
@group(0) @binding(1) var<storage, read> x: array<u32>;                // [W, n] field elements
@group(0) @binding(2) var<storage, read> ex: array<u32>;
@group(0) @binding(3) var<storage, read> lg: array<u32>;
@group(0) @binding(4) var<storage, read_write> y: array<u32>;          // [W, n]
@group(0) @binding(5) var<storage, read_write> errors: array<i32>;     // symbols changed, -1: not corrected
@group(0) @binding(6) var<storage, read_write> syn: array<u32>;        // [W, nroots]

fn mul(a: u32, b: u32) -> u32 { return ex[lg[a] + lg[b]]; }
fn over(a: u32, b: u32) -> u32 { return ex[lg[a] + 255u - lg[b]]; }    // b is not 0
fn alpha(e: u32) -> u32 { return ex[e % 255u]; }

@compute @workgroup_size(64)
fn syndromes(@builtin(workgroup_id) g: vec3<u32>, @builtin(num_workgroups) wg: vec3<u32>,
             @builtin(local_invocation_index) i: u32) {
    let w = g.y*wg.x + g.x;
    if (w >= u.W || i >= u.nroots) { return; }
    let root = ((u.fcr + i)*u.prim) % 255u;
    let at = w*u.n;
    var s = 0u;
    for (var j = 0u; j < u.n; j++) { s = ex[lg[s] + root] ^ x[at + j]; }
    syn[w*u.nroots + i] = s;
}

var<private> r: array<u32, 255>;
var<private> S: array<u32, 64>;

fn correct() -> i32 {
    var lam = array<u32, 65>();
    var prev = array<u32, 65>();
    lam[0] = 1u; prev[0] = 1u;
    var L = 0u; var shift = 1u; var last = 1u;
    for (var i = 0u; i < u.nroots; i++) {
        var delta = S[i];
        for (var j = 1u; j <= L; j++) { delta ^= mul(lam[j], S[i - j]); }
        if (delta == 0u) { shift++; continue; }
        let scale = over(delta, last);
        // lambda += scale x^shift prev, and prev takes the old lambda when the length grows: from the top down, in place.
        // (Not by copying the array: Mesa's compiler gave the copy the updated values)
        let grows = 2u*L <= i;
        var j = u.nroots + 1u;
        while (j > 0u) {
            j--;
            let was = lam[j];
            if (j >= shift) { lam[j] = was ^ mul(scale, prev[j - shift]); }
            if (grows) { prev[j] = was; }
        }
        if (grows) { L = i + 1u - L; last = delta; shift = 1u; } else { shift++; }
    }
    if (2u*L > u.nroots) { return -1; }
    var omega = array<u32, 64>();
    for (var i = 0u; i < u.nroots; i++) {
        var v = 0u;
        for (var j = 0u; j <= min(i, L); j++) { v ^= mul(lam[j], S[i - j]); }
        omega[i] = v;
    }
    var at = array<u32, 32>();
    var value = array<u32, 32>();
    var found = 0u;
    for (var j = 0u; j < u.n; j++) {
        let p = ((u.n - 1u - j)*u.prim) % 255u;                 // X = alpha^p
        let inv = (255u - p) % 255u;
        var sum = 0u; var slope = 0u;
        for (var i = 0u; i <= L; i++) {
            let term = mul(lam[i], alpha(i*inv));
            sum ^= term;
            if ((i & 1u) == 1u) { slope ^= term; }
        }
        if (sum != 0u) { continue; }
        if (found >= L || slope == 0u) { return -1; }
        var w = 0u;
        for (var i = 0u; i < u.nroots; i++) { w ^= mul(omega[i], alpha(i*inv)); }
        // X^(1 - fcr) omega(1/X) / lambda'(1/X); `slope` is (1/X) lambda'(1/X)
        at[found] = j;
        value[found] = over(mul(w, alpha(p*((256u - u.fcr % 255u) % 255u))), mul(slope, alpha(p)));
        found++;
    }
    if (found != L) { return -1; }
    var changed = 0;
    for (var i = 0u; i < found; i++) { r[at[i]] ^= value[i]; changed += i32(value[i] != 0u); }
    return changed;
}

@compute @workgroup_size(64)
fn decode(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) wg: vec3<u32>) {
    let w = g.y*wg.x*64u + g.x;
    if (w >= u.W) { return; }
    var any_ = 0u;
    for (var i = 0u; i < u.nroots; i++) { S[i] = syn[w*u.nroots + i]; any_ |= S[i]; }
    var count = 0;
    if (any_ != 0u) {
        for (var j = 0u; j < u.n; j++) { r[j] = x[w*u.n + j]; }
        count = correct();
    }
    if (count > 0) {
        for (var j = 0u; j < u.n; j++) { y[w*u.n + j] = r[j]; }
    } else {
        for (var j = 0u; j < u.n; j++) { y[w*u.n + j] = x[w*u.n + j]; }
    }
    errors[w] = count;
}

// Operations on rows (a channel each) of one length

// ---- y[r, n] = sum_k h[k] x[r, n - k], the samples before a row from its history. A workgroup
// reads its samples once into shared memory.
struct Fir { rows: u32, n: u32, taps: u32 };
@group(0) @binding(0) var<uniform> f: Fir;
@group(0) @binding(1) var<storage, read> x: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> h: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read> past: array<vec2<f32>>;       // [rows, taps - 1]
@group(0) @binding(4) var<storage, read_write> y: array<vec2<f32>>;
var<workgroup> near: array<vec2<f32>, 512>;                            // 256 + the most taps - 1

// sample i - (taps - 1) of row r
fn sample(r: u32, i: u32) -> vec2<f32> {
    let back = f.taps - 1u;
    if (i >= back) { if (i - back < f.n) { return x[r*f.n + i - back]; } return vec2<f32>(0.0); }
    // (always true here, taps being 2 or more; without a branch on the history's read, a filter chain on a 2-CU RDNA2
    // iGPU under Windows runs 6-12% slower)
    if (back != 0u) { return past[r*back + i]; }
    return vec2<f32>(0.0);
}

@compute @workgroup_size(256)
fn fir(@builtin(workgroup_id) w: vec3<u32>, @builtin(num_workgroups) wg: vec3<u32>,
       @builtin(local_invocation_index) lane: u32) {
    let group = w.y*wg.x + w.x;
    let per = (f.n + 255u)/256u;                                        // workgroups a row
    let r = group/per;
    let first = (group % per)*256u;
    for (var i = lane; i < 256u + f.taps - 1u; i += 256u) {
        var v = vec2<f32>(0.0);
        if (r < f.rows) { v = sample(r, first + i); }
        near[i] = v;
    }
    workgroupBarrier();
    let n = first + lane;
    if (r >= f.rows || n >= f.n) { return; }
    var s = vec2<f32>(0.0);
    for (var k = 0u; k < f.taps; k++) {
        let a = h[k];
        let v = near[lane + f.taps - 1u - k];
        s += vec2<f32>(a.x*v.x - a.y*v.y, a.x*v.y + a.y*v.x);
    }
    y[r*f.n + n] = s;
}

// the last taps - 1 samples of each row, for the next block (y: [rows, taps - 1])
@compute @workgroup_size(256)
fn keep(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) wg: vec3<u32>) {
    let t = g.y*wg.x*256u + g.x;
    let back = f.taps - 1u;
    if (t >= f.rows*back) { return; }
    y[t] = sample(t/back, f.n + t % back);
}

// ---- Where units start periods (rpps.sync.Align's acquisition): the first window of `J` periods, a period apart,
// whose best (polarity, offset, pattern position) reaches `need` good periods; of its best the least (polarity, offset,
// position). A pattern phase g fixed in the row (position (g + window) % L) makes a window's count a running sum, and
// the lanes stop past the earliest window found. A workgroup a row.
struct Search { cap: u32, P: u32, unit: u32, J: u32, L: u32, flips: u32, need: u32, windows: u32, rows: u32 };
@group(0) @binding(0) var<uniform> s: Search;
@group(0) @binding(1) var<storage, read> bits: array<u32>;             // [rows, cap], a u32 a bit
@group(0) @binding(2) var<storage, read> count: array<u32>;            // each row's bits
@group(0) @binding(3) var<storage, read> allowed: array<u32>;          // [L, 2^unit]
@group(0) @binding(4) var<storage, read_write> found: array<u32>;      // [rows, 5]: window, missed, polarity, offset, first
@group(0) @binding(5) var<storage, read> from_: array<u32>;            // where each row's bits start
var<workgroup> best: array<array<u32, 5>, 256>;
var<workgroup> earliest: atomic<u32>;

fn less(a: array<u32, 5>, b: array<u32, 5>) -> bool {
    var p = a; var q = b;
    for (var i = 0u; i < 5u; i++) { if (p[i] != q[i]) { return p[i] < q[i]; } }
    return false;
}

@compute @workgroup_size(256)
fn search(@builtin(workgroup_id) w: vec3<u32>, @builtin(num_workgroups) wg: vec3<u32>,
          @builtin(local_invocation_index) lane: u32) {
    let c = w.y*wg.x + w.x;
    if (lane == 0u) { atomicStore(&earliest, s.windows); }
    workgroupBarrier();
    var mine = array<u32, 5>(s.windows, 0xffffffffu, 0u, 0u, 0u);
    var have = 0u;
    if (c < s.rows) { have = min(count[c], s.cap); }
    // windows that are whole: (window + J + 1) periods held
    let whole = min(s.windows, select(0u, have/s.P - s.J, have/s.P > s.J));
    let top = (1u << s.unit) - 1u;
    for (var off = lane; off < s.P && whole > 0u; off += 256u) {
        var ring = array<u32, 64>();
        var good = array<u32, 32>();
        for (var q = 0u; q + 1u < s.J + whole; q++) {
            if (q + 1u >= s.J && q + 1u - s.J > min(atomicLoad(&earliest), mine[0])) { break; }
            let at = from_[c] + off + q*s.P;
            var v = 0u;
            for (var b = 0u; b < s.unit; b++) { v = (v << 1u) | (bits[c*s.cap + at + b] & 1u); }
            let old = ring[q % s.J];
            ring[q % s.J] = v;
            for (var i = 0u; i < s.flips*s.L; i++) {
                let flip = i/s.L;
                let g = i % s.L;
                let inv = flip*top;
                good[i] += allowed[((g + q) % s.L)*(top + 1u) + (v ^ inv)];
                if (q >= s.J) { good[i] -= allowed[((g + q - s.J) % s.L)*(top + 1u) + (old ^ inv)]; }
                if (q + 1u >= s.J && good[i] >= s.need) {
                    let window = q + 1u - s.J;
                    let here = array<u32, 5>(window, s.J - good[i], flip, off, (g + window) % s.L);
                    if (window < whole && less(here, mine)) { mine = here; atomicMin(&earliest, window); }
                }
            }
        }
    }
    best[lane] = mine;
    workgroupBarrier();
    for (var half = 128u; half > 0u; half >>= 1u) {
        if (lane < half) {
            let other = best[lane + half];
            if (less(other, best[lane])) { best[lane] = other; }
        }
        workgroupBarrier();
    }
    if (lane == 0u && c < s.rows) {
        for (var i = 0u; i < 5u; i++) { found[c*5u + i] = best[0][i]; }
    }
}

// The demapper's math, as rpps.math.demap.llr_rows, for demap.wgsl and demap_rows.wgsl: they declare u (P, bps, maxlog),
// pts, lab and out
const BIG: f32 = 3.4028234e38;

// a symbol's squared distance to its nearest point
fn nearest(s: vec2<f32>) -> f32 {
    var m = BIG;
    for (var p = 0u; p < u.P; p++) { let d = s - pts[p]; m = min(m, dot(d, d)); }
    return m;
}

// its term of the noise's EM step: sum r d2 / sum r, r = exp(-(d2 - m) iv)
fn spread(s: vec2<f32>, m: f32, iv: f32) -> f32 {
    var sr = 0.0;
    var srd = 0.0;
    for (var p = 0u; p < u.P; p++) {
        let d = s - pts[p];
        let d2 = dot(d, d);
        let r = exp(-(d2 - m)*iv);
        sr += r;
        srd += r*d2;
    }
    return srd/sr;
}

// each bit's log(P0/P1) into out[at..], every log-sum-exp shifted by its own maximum
fn llrs(s: vec2<f32>, iv: f32, at: u32) {
    for (var j = 0u; j < u.bps; j++) {
        let bit = 1u << (u.bps - 1u - j);
        var m0 = -BIG;
        var m1 = -BIG;
        for (var p = 0u; p < u.P; p++) {
            let d = s - pts[p];
            let lp = -dot(d, d)*iv;
            if ((lab[p] & bit) != 0u) { m1 = max(m1, lp); } else { m0 = max(m0, lp); }
        }
        var v = m0 - m1;
        if (u.maxlog == 0u) {
            var s0 = 0.0;
            var s1 = 0.0;
            for (var p = 0u; p < u.P; p++) {
                let d = s - pts[p];
                let lp = -dot(d, d)*iv;
                if ((lab[p] & bit) != 0u) { s1 += exp(lp - m1); } else { s0 += exp(lp - m0); }
            }
            v += log(s0) - log(s1);
        }
        out[at + j] = v;
    }
}

// Oerder & Meyr block timing over rows, as rpps.sync.time.OerderMeyr, its state kept between calls (cubic reads, an
// integer 4 or more samples a symbol). Positions are relative to the samples a row holds and move down as old ones are
// dropped; the tracked phase is kept within a symbol (the symbol index takes the rest), so a stream may run for ever.
struct Params { rows: u32, n: u32, F: u32, W: u32, K: u32, cap: u32, sps: u32, held: u32,
                next: u32, windows: u32, flush: u32, begun: u32, shift: u32, drop: u32, gate: f32, bw: f32,
                clock: u32, halves: f32 };
// flags: 1 started, 2 symbols begun, 4 a window held (the signal starts in it: its tau and |X|, the window before the next)
struct State { value: f32, rate: f32, at: f32, windows: u32, m: i32, flags: u32, from_: u32, b: u32,
               held_tau: f32, held_x: f32, c0: u32, c1: u32 };
@group(0) @binding(0) var<uniform> u: Params;
@group(0) @binding(1) var<storage, read> src: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read_write> dst: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read_write> state: array<State>;
@group(0) @binding(4) var<storage, read_write> rec: array<vec4<u32>>;  // (symbol index, outputs before, value - rate at, rate)
@group(0) @binding(5) var<storage, read_write> count: array<u32>;
var<workgroup> part: array<vec4<f32>, 256>;
var<workgroup> power: array<vec2<f32>, 256>; // (each half's)

//#include common

// the new samples after the ones held. src: [rows, n]
@compute @workgroup_size(256)
fn append(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) wg: vec3<u32>) {
    let t = grid(g, wg);
    if (t >= u.rows*u.n) { return; }
    dst[(t/u.n)*u.F + u.held + t % u.n] = src[t];
}

// the samples held from `drop` on, into the other buffer
@compute @workgroup_size(256)
fn move_down(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) wg: vec3<u32>) {
    let t = grid(g, wg);
    if (t >= u.rows*u.F) { return; }
    if (t % u.F + u.drop < u.held) { dst[t] = src[t + u.drop]; }
}

// the windows ready, and the loop over them: a workgroup a row. src: [rows, F]
@compute @workgroup_size(256)
fn track(@builtin(workgroup_id) w: vec3<u32>, @builtin(num_workgroups) wg: vec3<u32>,
         @builtin(local_invocation_index) lane: u32) {
    let c = w.y*wg.x + w.x;
    let sps = f32(u.sps);
    var value = 0.0; var rate = 0.0; var at = 0.0; var windows = 0u; var m = 0; var flags = 0u;
    var held_tau = 0.0; var held_x = 0.0;
    if (c < u.rows) {
        let s = state[c];
        value = s.value; rate = s.rate; at = s.at - f32(u.shift); windows = s.windows;
        m = s.m - i32(u.shift/u.sps); flags = s.flags; held_tau = s.held_tau; held_x = s.held_x;
    }
    // a row restarted holds nothing before here
    var from_ = 0u;
    if (c < u.rows) { from_ = state[c].from_ - min(state[c].from_, u.shift); }
    var total = 0u;
    for (var k = 0u; k < u.K; k++) {
        let a0 = (u.next + k)*u.W;
        let b = min(u.held, a0 + u.W);
        let run = c < u.rows && k < u.windows && b > a0 && a0 >= from_;
        let n = select(0u, b - a0, run);
        var line = vec4<f32>(0.0);
        var energy = vec2<f32>(0.0);
        for (var i = lane; i < n; i += 256u) {
            let y = src[c*u.F + a0 + i];
            let p = dot(y, y);
            let angle = TAU*f32((a0 + i) % u.sps)/sps;
            let q = p*vec2<f32>(cos(angle), -sin(angle));
            if (i < n/2u) { line += vec4<f32>(q, 0.0, 0.0); energy.x += p; } else { line += vec4<f32>(0.0, 0.0, q); energy.y += p; }
        }
        part[lane] = line;
        power[lane] = energy;
        workgroupBarrier();
        for (var h = 128u; h > 0u; h >>= 1u) {
            if (lane < h) { part[lane] += part[lane + h]; power[lane] += power[lane + h]; }
            workgroupBarrier();
        }
        if (lane == 0u && c < u.rows) {
            var count_ = 0u; var lo = 0;
            if (run) {
                let first = part[0].xy; let second = part[0].zw; let X = first + second;
                let mid = 0.5*f32(a0 + b);
                let total = power[0].x + power[0].y;
                // the line in both halves; the signal in the whole window (where it starts or ends, a few symbols')
                let weak = min(length(first), length(second));
                let steady = weak > 0.0 && weak >= u.halves*max(length(first), length(second));
                let thin = min(power[0].x, power[0].y);
                let full = steady || (thin > 0.0 && thin >= u.halves*max(power[0].x, power[0].y));
                let last = u.flush != 0u && k + 1u == u.windows;
                if (n < 16u*u.sps) {
                    if ((flags & 5u) == 4u) { // (the stream ends too soon after the window held: it starts the loop)
                        flags = (flags & ~4u) | 1u; value = held_tau; at = f32(a0) - 0.5*f32(u.W); windows = 1u; rate = 0.0;
                    }
                } else {
                    let snr = length(X)/max(total, 1e-30)*sqrt(f32(n));
                    let tau_ = -atan2(X.y, X.x)*sps/TAU;
                    let tau = tau_ - sps*floor(tau_/sps);
                    let passes = total > 0.0 && snr >= u.gate; // (a window of zeros says nothing)
                    var hold = false;
                    if ((flags & 1u) == 0u && passes && !full && (flags & 4u) == 0u && !last) {
                        flags |= 4u; held_tau = tau; held_x = length(X); hold = true;
                    }
                    if (!hold && (flags & 5u) == 4u) { // (the window held, and now the next: it starts the loop when
                        // this one is not whole and weaker, or says nothing)
                        flags &= ~4u;
                        if (!passes || (!full && length(X) < held_x)) {
                            flags |= 1u; value = held_tau; at = f32(a0) - 0.5*f32(u.W); windows = 1u; rate = 0.0;
                        }
                    }
                    if (hold) {
                    } else if ((flags & 1u) != 0u && !full && length(first) > length(second)) { // (where the
                        // signal ends part way, its line in the first half: coast; a burst starting in it is timed by it)
                        value += rate*(mid - at); at = mid;
                    } else if (passes) {
                        if ((flags & 1u) == 0u) {
                            flags |= 1u; value = tau; at = mid; windows = 1u; rate = 0.0;
                            if (u.clock != 0u && steady) {
                                let d = vec2<f32>(second.x*first.x + second.y*first.y, second.y*first.x - second.x*first.y);
                                rate = wrap(-atan2(d.y, d.x)*sps/TAU, sps)/f32(n/2u);
                            }
                        } else {
                            let bw = select(max(u.bw, 0.6), u.bw, windows >= 4u);
                            let dt = mid - at;
                            let pred = value + rate*dt;
                            let e = wrap(tau - pred, sps);
                            value = pred + 2.0*bw*e; at = mid; windows++;
                            if (dt > 0.0) { rate += bw*bw*e/dt; }
                            if (u.clock == 0u) { rate = 0.0; }
                        }
                    } else if ((flags & 1u) != 0u) {
                        value += rate*(mid - at); at = mid;
                    }
                }
                // (a phase past a symbol: the symbol index takes whole ones)
                let whole = floor(value/sps);
                if (whole != 0.0 && (flags & 1u) != 0u) { value -= whole*sps; m += i32(whole); }
            }
            let v = value - rate*at;
            if (run && (flags & 1u) != 0u) {
                if ((flags & 2u) == 0u) {
                    // the first symbols: from the window before, too
                    let start = f32(max(i32(a0) - i32(u.W), i32(from_)));
                    m = i32(ceil((start + 1.0 - (value + rate*(start - at)))/sps));
                    flags |= 2u;
                }
                let lim = f32(select(b, min(b, u.held - 3u), u.flush != 0u));
                let hi = i32(ceil((lim*(1.0 - rate) - v)/sps));
                lo = m;
                while (u.begun == 0u && lo < hi && (f32(lo)*sps + v)/(1.0 - rate) < 1.0) { lo++; }
                if (lo < hi) { count_ = u32(hi - lo); m = hi; }
            }
            rec[c*u.K + k] = vec4<u32>(bitcast<u32>(lo), total, bitcast<u32>(v), bitcast<u32>(rate));
            total += count_;
        }
        workgroupBarrier();
    }
    if (lane == 0u && c < u.rows) {
        count[c] = total;
        state[c] = State(value, rate, at, windows, m, flags, from_, 0u, held_tau, held_x, 0u, 0u);
    }
}

// the symbols of the records, cubic. src: [rows, F], dst: [rows, cap]
@compute @workgroup_size(256)
fn read_symbols(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) wg: vec3<u32>) {
    let t = grid(g, wg);
    if (t >= u.rows*u.cap) { return; }
    let c = t/u.cap; let j = t % u.cap;
    if (j >= count[c]) { dst[t] = vec2<f32>(0.0); return; }
    var a = 0u; var b = u.K - 1u;
    while (a < b) {
        let mid = (a + b + 1u)/2u;
        if (rec[c*u.K + mid].y <= j) { a = mid; } else { b = mid - 1u; }
    }
    let r = rec[c*u.K + a];
    let base = (bitcast<i32>(r.x) + i32(j - r.y))*i32(u.sps);
    let rate = bitcast<f32>(r.w);
    let f = (bitcast<f32>(r.z) + rate*f32(base))/(1.0 - rate);
    let i = base + i32(floor(f));
    let v = f - floor(f);
    let k = vec4<f32>(-v*(v - 1.0)*(v - 2.0)/6.0, (v + 1.0)*(v - 1.0)*(v - 2.0)/2.0,
                      -(v + 1.0)*v*(v - 2.0)/2.0, (v + 1.0)*v*(v - 1.0)/6.0);
    var s = vec2<f32>(0.0);
    for (var n = 0; n < 4; n++) {
        let q = i - 1 + n;
        if (q >= 0 && q < i32(u.held)) { s += k[n]*src[c*u.F + u32(q)]; }
    }
    dst[t] = s;
}

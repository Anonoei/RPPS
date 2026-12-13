// Oerder & Meyr block timing over rows, as rpps.sync.time.OerderMeyr, its state kept between calls (cubic reads, an
// integer 4 or more samples a symbol). Positions are relative to the samples a row holds and move down as old ones are
// dropped; the tracked phase is kept within a symbol (the symbol index takes the rest), so a stream may run for ever.
// `track_mat` is rpps.sync.time.MatTrack's loop over the same rows, which hold matched-filtered samples: the energy at the
// predicted instants in place of the spectral line.
struct Params { rows: u32, n: u32, F: u32, W: u32, K: u32, cap: u32, sps: u32, held: u32,
                next: u32, windows: u32, flush: u32, begun: u32, shift: u32, drop: u32, gate: f32, bw: f32,
                clock: u32, halves: f32,
                done: u32, group: u32, relock: u32, grid: u32, delta: f32, clearer: f32 };  // (track_mat's)
// flags: 1 started, 2 symbols begun, 4 a window held (the signal starts in it: its tau and |X|, the window before the next)
struct State { value: f32, rate: f32, at: f32, windows: u32, m: i32, flags: u32, from_: u32, b: u32,
               held_tau: f32, held_x: f32, c0: u32, c1: u32, clear: f32, clearer: u32 };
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
        state[c] = State(value, rate, at, windows, m, flags, from_, 0u, held_tau, held_x, 0u, 0u, 0.0, 0u);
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
    dst[t] = cubic(c, base, (bitcast<f32>(r.z) + rate*f32(base))/(1.0 - rate));
}

// row c's samples at base + f, cubic (zeros outside what is held)
fn cubic(c: u32, base: i32, f: f32) -> vec2<f32> {
    let i = base + i32(floor(f));
    let v = f - floor(f);
    let k = vec4<f32>(-v*(v - 1.0)*(v - 2.0)/6.0, (v + 1.0)*(v - 1.0)*(v - 2.0)/2.0,
                      -(v + 1.0)*v*(v - 2.0)/2.0, (v + 1.0)*v*(v - 1.0)/6.0);
    var s = vec2<f32>(0.0);
    for (var n = 0; n < 4; n++) {
        let q = i - 1 + n;
        if (q >= 0 && q < i32(u.held)) { s += k[n]*src[c*u.F + u32(q)]; }
    }
    return s;
}

// ---- MatTrack: an energy job is the symbols `lo` .. `lo + n` of the line (v, r), moved by `off` samples. A window lists
// its jobs (3 to measure, 3 grids to acquire), the lanes share them all out at once, and lane 0 reads the sums: no
// barrier depends on what a window turns out to need (FXC allows none that does)
struct Job { lo: i32, n: u32, v: f32, r: f32, off: f32 };
var<workgroup> jobs: array<Job, 192>;
var<workgroup> listed: u32;               // jobs in this window
var<workgroup> grid_e: array<f32, 192>;   // the mean energy of each

// (phase, contrast, 1) of the grid of energies from `at`: the maximum, a parabola through its neighbours (0s: too short)
fn best_phase(at: u32, sps: f32) -> vec3<f32> {
    var k = 0u; var lo = grid_e[at]; var hi = grid_e[at]; var sum = 0.0;
    for (var g = 0u; g < u.grid; g++) {
        let e = grid_e[at + g];
        sum += e; lo = min(lo, e);
        if (e > hi) { hi = e; k = g; }
    }
    var found = vec3<f32>(0.0);
    if (jobs[at].n >= 16u) {
        let a = grid_e[at + (k + u.grid - 1u) % u.grid]; let b = grid_e[at + k]; let d = grid_e[at + (k + 1u) % u.grid];
        let den = a - 2.0*b + d;
        var x = 0.0;
        if (den != 0.0) { x = 0.5*(a - d)/den; }
        let tau = (f32(k) + x)*sps/f32(u.grid);
        found = vec3<f32>(tau - sps*floor(tau/sps), (hi - lo)/max(sum/f32(u.grid), 1e-30), 1.0);
    }
    return found;
}

// MatTrack._clarity of the `n` energies from `at`
fn clarity(at: u32, n: u32) -> f32 {
    var z = vec2<f32>(0.0); var sum = 0.0;
    for (var g = 0u; g < n; g++) {
        let a = TAU*f32(g)/f32(n);
        z += grid_e[at + g]*vec2<f32>(cos(a), -sin(a));
        sum += grid_e[at + g];
    }
    return 4.0*length(z)/max(sum, 1e-30);
}

// the windows ready, and MatTrack's loop over them: a workgroup a row. src: [rows, F] of matched-filtered samples.
// State, the fields track names otherwise: b: windows missed in a row; held_tau, held_x, c0: the snapshot line a group
// is measured at (value, rate, at); c1: its group + 1 (0: none)
@compute @workgroup_size(256)
fn track_mat(@builtin(workgroup_id) w: vec3<u32>, @builtin(num_workgroups) wg: vec3<u32>,
             @builtin(local_invocation_index) lane: u32) {
    let c = w.y*wg.x + w.x;
    let sps = f32(u.sps);
    var value = 0.0; var rate = 0.0; var at = 0.0; var windows = 0u; var m = 0; var flags = 0u;
    var missed = 0u; var snap = vec3<f32>(0.0); var group = 0u; var from_ = 0u;
    var clear = 0.0; var clearer = 0u;
    if (c < u.rows) {
        let s = state[c];
        value = s.value; rate = s.rate; at = s.at - f32(u.shift); windows = s.windows;
        m = s.m - i32(u.shift/u.sps); flags = s.flags; missed = s.b;
        snap = vec3<f32>(s.held_tau, s.held_x, bitcast<f32>(s.c0) - f32(u.shift)); group = s.c1;
        from_ = s.from_ - min(s.from_, u.shift);
        clear = s.clear; clearer = s.clearer;
    }
    var total = 0u;
    for (var k = 0u; k < u.K; k++) {
        let a0 = (u.next + k)*u.W;
        let b = min(u.held, a0 + u.W);
        let run = c < u.rows && k < u.windows && b > a0 && a0 >= from_;
        let mid = 0.5*f32(a0 + b);
        let half = (a0 + b)/2u;
        var todo = 0u; // (lane 0's) 1: acquire, 2: measure
        if (lane == 0u) {
            listed = 0u;
            if (run) {
                todo = 2u;
                if ((flags & 1u) == 0u || missed >= u.relock) { todo = 1u; }
            }
            if (todo == 1u) { // the window, then its halves, each from `grid` phases
                for (var j = 0u; j < 3u*u.grid; j++) {
                    let part_ = j/u.grid;
                    let from_s = select(a0, half, part_ == 2u);
                    let lo = i32(ceil(f32(from_s)/sps));
                    let n = i32(ceil((f32(select(b, half, part_ == 1u)) - 4.0 - sps)/sps)) - lo;
                    jobs[j] = Job(lo, u32(max(n, 0)), 0.0, 0.0, f32(j % u.grid)*sps/f32(u.grid));
                }
                listed = 3u*u.grid;
            } else if (todo == 2u) { // delta before, on, and delta after the snapshot's symbols
                var now = 0u;
                if (windows >= u.group) { now = (u.done + u.next + k)/u.group + 1u; }
                var check = false; // (a group's first window: how clear the timing is now)
                if (now == 0u || group != now) { snap = vec3<f32>(value, rate, at); group = now; check = now != 0u; }
                let v = snap.x - snap.y*snap.z;
                let lo = i32(ceil((f32(a0)*(1.0 - snap.y) - v)/sps));
                let n = i32(ceil((f32(i32(b) - 4)*(1.0 - snap.y) - v)/sps)) - lo;
                for (var j = 0u; j < 3u; j++) { jobs[j] = Job(lo, u32(max(n, 0)), v, snap.y, (f32(j) - 1.0)*u.delta); }
                listed = 3u;
                if (check) {
                    let first = i32(ceil(f32(a0)/sps));
                    let held = i32(ceil((f32(b) - 4.0 - sps)/sps)) - first;
                    if (held >= 16) {
                        for (var j = 0u; j < 4u; j++) { jobs[3u + j] = Job(first, u32(held), 0.0, 0.0, f32(j)*sps/4.0); }
                        listed = 7u;
                    }
                }
            }
        }
        workgroupBarrier();
        // `each` lanes a job
        let each = 256u/max(listed, 1u);
        var sum = 0.0;
        if (lane/each < listed) {
            let job = jobs[lane/each];
            for (var i = lane % each; i < job.n; i += each) {
                let base = (job.lo + i32(i))*i32(u.sps);
                let y = cubic(c, base, (job.v + job.r*f32(base))/(1.0 - job.r) + job.off);
                sum += dot(y, y);
            }
        }
        part[lane].x = sum;
        workgroupBarrier();
        if (lane == 0u) {
            for (var j = 0u; j < listed; j++) {
                var total_ = 0.0;
                for (var i = 0u; i < each; i++) { total_ += part[j*each + i].x; }
                grid_e[j] = total_/f32(max(jobs[j].n, 1u));
            }
        }
        if (todo == 1u) {
            let whole = best_phase(0u, sps);
            let first = best_phase(u.grid, sps);
            let second = best_phase(2u*u.grid, sps);
            if (whole.z != 0.0 && whole.y >= u.gate) {
                var tau = whole.x;
                // (again, after misses: on the old line's nearest symbol, so no symbol is given twice)
                if ((flags & 1u) != 0u) { tau += sps*round((value + rate*(mid - at) - tau)/sps); }
                rate = 0.0;
                if (first.z != 0.0 && second.z != 0.0 && min(first.y, second.y) >= u.halves*max(first.y, second.y)) {
                    rate = wrap(second.x - first.x, sps)/f32(half - a0);
                }
                value = tau; at = mid; windows = 1u; missed = 0u; flags |= 1u;
                clear = clarity(0u, u.grid); clearer = 0u;
            } else if ((flags & 1u) != 0u) {
                value += rate*(mid - at); at = mid; missed++;
            }
        } else if (todo == 2u) {
            let den = grid_e[0] - 2.0*grid_e[1] + grid_e[2];
            if (jobs[0].n >= 16u && den < 0.0) { // a maximum: its vertex, from where the snapshot put the symbols
                let d = clamp(u.delta*(grid_e[0] - grid_e[2])/(2.0*den), -sps/2.0, sps/2.0);
                let bw = select(max(u.bw, 0.6), u.bw, windows >= 4u);
                let dt = mid - at;
                let pred = value + rate*dt;
                let e = wrap(snap.x + snap.y*(mid - snap.z) + d - pred, sps);
                value = pred + 2.0*bw*e; at = mid; windows++; missed = 0u;
                if (dt > 0.0) { rate += bw*bw*e/dt; }
            } else {
                value += rate*(mid - at); at = mid; missed++;
            }
            if (listed == 7u) { // two groups far clearer than what the loop started from: the next window starts it again
                clearer = select(0u, clearer + 1u, clarity(3u, 4u) > u.clearer*clear);
                if (clearer >= 2u) { missed = u.relock; group = 0u; }
            }
        }
        if (lane == 0u && c < u.rows) {
            var count_ = 0u; var lo = 0;
            if (run && (flags & 1u) != 0u) {
                // (a phase past a symbol: the symbol index takes whole ones)
                let whole = floor(value/sps);
                if (whole != 0.0) { value -= whole*sps; m += i32(whole); }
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
        state[c] = State(value, rate, at, windows, m, flags, from_, missed, snap.x, snap.y, bitcast<u32>(snap.z), group, clear, clearer);
    }
}

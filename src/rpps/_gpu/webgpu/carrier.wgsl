// The M-th power carrier over rows, as rpps.sync.phase.MPower, its state kept between calls. Rows of symbols come with a
// count each. Windows of W symbols; a row holds the windows a long measurement of `group` takes. Positions are relative
// to what a row holds; the tracked phase is kept within a turn.
struct Params { rows: u32, incap: u32, F: u32, W: u32, K: u32, cap: u32, order: u32, group: u32,
                run: u32, NF: u32, NL: u32, relock: u32, Lb: u32, flush: u32, offset: f32, gate: f32, bw: f32 };
struct State { value: f32, rate: f32, at: f32, windows: u32, missed: u32, flags: u32, snap_value: f32, snap_rate: f32,
               snap_at: f32, gidx: i32, next: u32, base: u32, held: u32, drop: u32, a: u32, b: u32 };
@group(0) @binding(0) var<uniform> u: Params;
@group(0) @binding(1) var<storage, read> src: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read_write> dst: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read_write> state: array<State>;
@group(0) @binding(4) var<storage, read_write> rec: array<vec2<f32>>;  // each window's line: (phase at its start, rate)
@group(0) @binding(5) var<storage, read_write> count: array<u32>;      // symbols out
@group(0) @binding(6) var<storage, read> arrived: array<u32>;          // symbols in
@group(0) @binding(7) var<storage, read> spec: array<vec2<f32>>;       // each window's spectrum [rows, K, NF]
@group(0) @binding(8) var<storage, read> long_spec: array<vec2<f32>>;  // and each group's [rows, Lb, NL]
@group(0) @binding(9) var<storage, read_write> slot: array<u32>;       // each row's place among those transformed
@group(0) @binding(10) var<storage, read_write> sizes: array<u32>;     // dispatch sizes, three words each
@group(0) @binding(11) var<storage, read> listed: array<u32>;          // the rows transformed, in their order
@group(0) @binding(12) var<storage, read> slot_of: array<u32>;         // `slot`, where it is only read
var<workgroup> part: array<vec4<f32>, 256>;
var<workgroup> shared_: vec4<f32>;
var<workgroup> flag: u32;
var<workgroup> place: u32;                  // the row's slot
var<workgroup> rows_state: State;

//#include common
fn turn(p: f32) -> vec2<f32> { return vec2<f32>(cos(p), -sin(p)); }
fn power(y: vec2<f32>) -> vec2<f32> {
    let m = length(y);
    if (m == 0.0) { return vec2<f32>(0.0); }
    let one = y/m;
    var z = one;
    for (var i = 1u; i < u.order; i++) { z = cmul(z, one); }
    return z;
}
// the bins an acquisition of n symbols takes
fn bins(n: u32) -> u32 { var p = 1u; while (p < max(n, 2u)) { p *= 2u; } return 4u*p; }

// The rows that may acquire in this call, and what their transforms take: a row not locked, or close enough to giving
// up that the misses this call can bring would make it (one a long measurement, or one a window without them). Only
// those are transformed, so a locked stream pays nothing for acquisition. sizes: of pad, a radix-4 and a radix-2 stage
// of the windows' transforms, then of the groups'
@compute @workgroup_size(1)
fn plan() {
    var n = 0u;
    for (var c = 0u; c < u.rows; c++) {
        let s = state[c];
        var more = u.K;
        if (u.group > 1u) { more = u.Lb; }
        slot[c] = 0xffffffffu;
        if ((s.flags & 1u) == 0u || s.missed + more >= u.relock) { slot[c] = n; n++; }
    }
    let items = array<u32, 6>(n*u.K*u.NF, n*u.K*u.NF/4u, n*u.K*u.NF/2u, n*u.Lb*u.NL, n*u.Lb*u.NL/4u, n*u.Lb*u.NL/2u);
    for (var i = 0u; i < 6u; i++) {
        let groups = (items[i] + 255u)/256u;
        let x = min(groups, 65535u);
        sizes[3u*i] = x;
        sizes[3u*i + 1u] = select(0u, (groups + x - 1u)/x, x > 0u);
        sizes[3u*i + 2u] = 1u;
    }
}

@group(0) @binding(13) var<storage, read_write> list_: array<u32>;
@compute @workgroup_size(256)
fn list_rows(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) wg: vec3<u32>) {
    let c = grid(g, wg);
    if (c < u.rows && slot_of[c] != 0xffffffffu) { list_[slot_of[c]] = c; }
}

// the symbols that arrived, after the ones held. src: [rows, incap], dst: [rows, F]
@compute @workgroup_size(256)
fn append(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) wg: vec3<u32>) {
    let t = grid(g, wg);
    if (t >= u.rows*u.incap) { return; }
    let c = t/u.incap; let j = t % u.incap;
    if (j < arrived[c] && state[c].held + j < u.F) { dst[c*u.F + state[c].held + j] = src[t]; }
}

// row r of dst [rows K, NF]: unit^order of window (next + k), zeros past what is held. src: [rows, F]
@compute @workgroup_size(256)
fn pad(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) wg: vec3<u32>) {
    let t = grid(g, wg);
    let k = t % u.NF; let row = t/u.NF;
    if (t >= u.rows*u.K*u.NF) { return; }
    if (row/u.K >= arrayLength(&listed)) { return; }
    let c = listed[row/u.K];
    if (c >= u.rows || slot_of[c] != row/u.K) { return; }
    let held = min(state[c].held + arrived[c], u.F);
    let at = (state[c].next + row % u.K)*u.W + k;
    var z = vec2<f32>(0.0);
    if (k < u.W && at < held) { z = power(src[c*u.F + at]); }
    dst[t] = z;
}

// the same of the groups: the j-th group end the next K windows reach. dst: [rows Lb, NL]
@compute @workgroup_size(256)
fn pad_long(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) wg: vec3<u32>) {
    let t = grid(g, wg);
    if (t >= u.rows*u.Lb*u.NL) { return; }
    let k = t % u.NL; let row = t/u.NL; let j = row % u.Lb;
    if (row/u.Lb >= arrayLength(&listed)) { return; }
    let c = listed[row/u.Lb];
    if (c >= u.rows || slot_of[c] != row/u.Lb) { return; }
    let held = min(state[c].held + arrived[c], u.F);
    // windows (absolute) w with (w + 1) % group == 0, from the row's next one
    let first = (u.group - 1u) - (state[c].base + state[c].next) % u.group;
    let window = state[c].next + first + j*u.group;
    var z = vec2<f32>(0.0);
    if (window + 1u >= u.group) {
        let end = min((window + 1u)*u.W, held);
        let at = (window + 1u - u.group)*u.W + k;
        if (at < end) { z = power(src[c*u.F + at]); }
    }
    dst[t] = z;
}

// the largest bin of a spectrum row and the frequency it says (cycles a symbol), into shared_.x
fn spectrum_at(long_: bool, at: u32) -> vec2<f32> { if (long_) { return long_spec[at]; } return spec[at]; }

fn peak(lane: u32, first: u32, size: u32, long_: bool) {
    var best = vec4<f32>(-1.0, 0.0, 0.0, 0.0);
    for (var i = lane; i < size; i += 256u) {
        let m = length(spectrum_at(long_, first + i));
        if (m > best.x) { best = vec4<f32>(m, f32(i), 0.0, 0.0); }
    }
    part[lane] = best;
    workgroupBarrier();
    for (var h = 128u; h > 0u; h >>= 1u) {
        if (lane < h && (part[lane + h].x > part[lane].x ||
                         (part[lane + h].x == part[lane].x && part[lane + h].y < part[lane].y))) { part[lane] = part[lane + h]; }
        workgroupBarrier();
    }
    if (lane == 0u) {
        let i = u32(part[0].y);
        let before = length(spectrum_at(long_, first + (i + size - 1u) % size));
        let after = length(spectrum_at(long_, first + (i + 1u) % size));
        let den = before - 2.0*part[0].x + after;
        var d = 0.0;
        if (den < 0.0) { d = clamp(0.5*(before - after)/den, -0.5, 0.5); }
        let q = (f32(i) + d)/f32(size) + 0.5;
        shared_.x = (q - floor(q) - 0.5)/f32(u.order);
    }
    workgroupBarrier();
}

fn reduce(lane: u32) {
    workgroupBarrier();
    for (var h = 128u; h > 0u; h >>= 1u) {
        if (lane < h) { part[lane] += part[lane + h]; }
        workgroupBarrier();
    }
}

// (sum z, sum |z|) in part[0] over symbols [first, first + n) of row c: for an acquisition at frequency f (turned about
// the span's centre after the power), or against a line (phase at the span's start, rate; turned before it)
fn sum_at(lane: u32, c: u32, first: u32, n: u32, f: f32) {
    var v = vec4<f32>(0.0);
    for (var i = lane; i < n; i += 256u) {
        let z = cmul(power(src[c*u.F + first + i]), turn(TAU*f32(u.order)*f*(f32(i) - 0.5*f32(n))));
        v += vec4<f32>(z, length(z), 0.0);
    }
    part[lane] = v;
    reduce(lane);
}
fn sum_line(lane: u32, c: u32, first: u32, n: u32, phase: f32, rate: f32) {
    var v = vec4<f32>(0.0);
    for (var i = lane; i < n; i += 256u) {
        let z = power(cmul(src[c*u.F + first + i], turn(phase + rate*f32(i))));
        v += vec4<f32>(z, length(z), 0.0);
    }
    part[lane] = v;
    reduce(lane);
}

// an acquisition's line stood out: the tracker set
fn take(s: ptr<function, State>, sum: vec4<f32>, f: f32, n: u32, centre: f32) -> bool {
    let snr = length(sum.xy)/max(sum.z, 1e-30)*sqrt(f32(n));
    if (snr < u.gate + sqrt(2.0*log(f32(bins(n))))) { return false; }
    var phase = (atan2(sum.y, sum.x) - u.offset)/f32(u.order);
    if (((*s).flags & 1u) != 0u) {            // acquired again: on the branch nearest the line held
        let want = (*s).value + (*s).rate*(centre - (*s).at);
        phase = want + wrap(phase - want, TAU/f32(u.order));
    }
    (*s).value = phase; (*s).rate = TAU*f; (*s).at = centre; (*s).windows = 1u; (*s).missed = 0u;
    (*s).flags = 1u;                           // started, no snapshot
    return true;
}

fn update(s: ptr<function, State>, measured: f32, centre: f32, bw: f32) {
    let dt = centre - (*s).at;
    let pred = (*s).value + (*s).rate*dt;
    let e = wrap(measured - pred, TAU/f32(u.order));
    (*s).value = pred + 2.0*bw*e; (*s).at = centre;
    if (dt > 0.0) { (*s).rate += bw*bw*e/dt; }
    (*s).windows++;
    (*s).missed = 0u;
}
fn miss(s: ptr<function, State>, centre: f32) {
    if (((*s).flags & 1u) != 0u) { (*s).value += (*s).rate*(centre - (*s).at); (*s).at = centre; (*s).missed++; }
}

// the windows ready, a workgroup a row. src: [rows, F]. Lane 0 decides; what the others need goes through workgroup
// memory, so every lane takes the same path
@compute @workgroup_size(256)
fn track(@builtin(workgroup_id) w: vec3<u32>, @builtin(num_workgroups) wg: vec3<u32>,
         @builtin(local_invocation_index) lane: u32) {
    let c = w.y*wg.x + w.x;
    var s: State;
    var held = 0u;
    if (c < u.rows) { s = state[c]; held = min(s.held + arrived[c], u.F); }
    if (lane == 0u) {
        rows_state = s; flag = held;
        place = 0u;
        if (c < u.rows && slot_of[c] != 0xffffffffu) { place = slot_of[c]; }
    }
    let have = workgroupUniformLoad(&flag);
    var next = workgroupUniformLoad(&rows_state).next;
    let start = next*u.W;
    let first_end = (u.group - 1u) - (s.base + next) % u.group;      // lane 0's copy is what counts
    var total = 0u;
    // (lane 0) a window that failed to acquire before the loop started: out once the next says how, corrected by the
    // line it acquires or as it came; left last, it is tried again by the next call, as the host holds it
    var pend_k = 0u;
    var pend_n = 0u;
    var fresh = false;
    for (var k = 0u; k < u.K; k++) {
        // is window next + k whole (or, at the end, begun)?
        if (lane == 0u) {
            let a = rows_state.next + k;
            let whole = (a + 1u)*u.W <= have || (u.flush != 0u && a*u.W < have);
            flag = u32(c < u.rows && whole);
        }
        if (workgroupUniformLoad(&flag) == 0u) { continue; }
        let window = workgroupUniformLoad(&rows_state).next + k;
        let a0 = window*u.W;
        let n = min(have, a0 + u.W) - a0;
        let mid = f32(a0) + 0.5*f32(n);
        let ends = (s.base + window + 1u) % u.group == 0u;
        if (lane == 0u) {
            // 0: too short; 1: acquiring; 2: tracking
            var mode = 0u;
            if (n >= 8u) {
                mode = 2u;
                if ((s.flags & 1u) == 0u || s.missed >= u.relock) { mode = 1u; }
            }
            if (mode == 2u) {
                var g = -1;
                if (s.windows >= 4u) { g = i32((s.base + window)/16u); }
                if (g < 0 || g != s.gidx || (s.flags & 2u) == 0u) {
                    s.snap_value = s.value; s.snap_rate = s.rate; s.snap_at = s.at; s.gidx = g; s.flags |= 2u;
                }
                shared_ = vec4<f32>(0.0, s.snap_value + s.snap_rate*(f32(a0) - s.snap_at), s.snap_rate, 0.0);
            }
            fresh = (s.flags & 1u) == 0u;
            if (mode == 0u && pend_n != 0u) { total += pend_n; pend_n = 0u; }
            flag = mode;
        }
        let mode = workgroupUniformLoad(&flag);
        if (mode == 1u) {
            peak(lane, (workgroupUniformLoad(&place)*u.K + k)*u.NF, u.NF, false);
            let f = workgroupUniformLoad(&shared_).x;
            sum_at(lane, c, a0, n, f);
            if (lane == 0u) {
                var ok = take(&s, part[0], f, n, mid);
                flag = u32(!ok && u.group > 1u && ends && window + 1u >= u.group);
            }
            if (workgroupUniformLoad(&flag) != 0u) {
                let lo = (window + 1u - u.group)*u.W;
                let span = a0 + n - lo;
                let j = (k - (u.group - 1u - (s.base + workgroupUniformLoad(&rows_state).next) % u.group))/u.group;
                peak(lane, (workgroupUniformLoad(&place)*u.Lb + j)*u.NL, u.NL, true);
                let fl = workgroupUniformLoad(&shared_).x;
                sum_at(lane, c, lo, span, fl);
                if (lane == 0u) { let ok = take(&s, part[0], fl, span, f32(lo) + 0.5*f32(span)); }
            }
        } else if (mode == 2u) {
            let line = workgroupUniformLoad(&shared_);
            sum_line(lane, c, a0, n, line.y, line.z);
            if (lane == 0u) {
                var long_ = 0u;
                let snr = length(part[0].xy)/max(part[0].z, 1e-30)*sqrt(f32(n));
                if (snr >= u.gate) {
                    let e = wrap((atan2(part[0].y, part[0].x) - u.offset)/f32(u.order), TAU/f32(u.order));
                    update(&s, s.snap_value + s.snap_rate*(mid - s.snap_at) + e, mid,
                           select(max(u.bw, 0.6), u.bw, s.windows >= 4u));
                } else if (u.group > 1u) {
                    // under the gate: the last `group` windows together, at their fixed positions
                    if (ends && window + 1u >= u.group) {
                        long_ = 1u;
                        let lo = (window + 1u - u.group)*u.W;
                        shared_ = vec4<f32>(0.0, s.value + s.rate*(f32(lo) - s.at), s.rate, 0.0);
                    }
                } else {
                    miss(&s, mid);
                }
                flag = long_;
            }
            if (workgroupUniformLoad(&flag) != 0u) {
                let lo = (window + 1u - u.group)*u.W;
                let span = a0 + n - lo;
                let held_line = workgroupUniformLoad(&shared_);
                sum_line(lane, c, lo, span, held_line.y, held_line.z);
                if (lane == 0u) {
                    let snr = length(part[0].xy)/max(part[0].z, 1e-30)*sqrt(f32(span));
                    let centre = f32(lo) + 0.5*f32(span);
                    if (snr >= u.gate) {
                        let e = wrap((atan2(part[0].y, part[0].x) - u.offset)/f32(u.order), TAU/f32(u.order));
                        update(&s, held_line.y + held_line.z*(centre - f32(lo)) + e, centre, u.bw);
                    } else {
                        miss(&s, mid);
                    }
                }
            }
        }
        if (lane == 0u) {
            // (a phase past a turn: whole turns leave the rotation as it was)
            let turns = TAU*floor(s.value/TAU);
            s.value -= turns;
            var out = vec2<f32>(0.0);
            if ((s.flags & 1u) != 0u) { out = vec2<f32>(s.value + s.rate*(f32(a0) - s.at), s.rate); }
            rec[c*u.K + k] = out;
            if (mode == 1u && fresh) {
                if ((s.flags & 1u) != 0u) { // acquired: the window held too, by the line carried back
                    if (pend_n != 0u) {
                        rec[c*u.K + pend_k] = vec2<f32>(s.value + s.rate*(f32(pend_k*u.W + start) - s.at), s.rate);
                        total += pend_n; pend_n = 0u;
                    }
                    total += n;
                } else {                    // not: the one held goes as it came, this one is held
                    total += pend_n;
                    pend_k = k; pend_n = n;
                }
            } else {
                total += n;
            }
        }
        workgroupBarrier();
    }
    if (lane == 0u && u.flush != 0u) { total += pend_n; } // (the end: as it came)
    if (lane == 0u && c < u.rows) {
        // the windows done; what lies before the group a long measurement would take goes
        var done_ = 0u;
        var left = total;
        loop { if (left == 0u) { break; } done_++; left -= min(left, u.W); }
        let after = s.next + done_;
        var drop = 0u;
        if (after + 1u > u.group) { drop = after + 1u - u.group; }
        s.next = after - drop;
        s.base += drop;
        s.drop = drop*u.W;
        s.a = start;                                  // where this call's outputs begin
        s.held = select(0u, have - drop*u.W, have >= drop*u.W);
        s.at -= f32(drop*u.W);
        s.snap_at -= f32(drop*u.W);
        state[c] = s;
        count[c] = total;
    }
}

// every window done, turned back by its line. src: [rows, F], dst: [rows, cap]
@compute @workgroup_size(256)
fn turn_back(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) wg: vec3<u32>) {
    let t = grid(g, wg);
    if (t >= u.rows*u.cap) { return; }
    let c = t/u.cap; let j = t % u.cap;
    if (j >= count[c]) { dst[t] = vec2<f32>(0.0); return; }
    let r = rec[c*u.K + j/u.W];
    dst[t] = cmul(src[c*u.F + state[c].a + j], turn(r.x + r.y*f32(j % u.W)));
}

// what each row still holds, into the other buffer
@compute @workgroup_size(256)
fn move_down(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) wg: vec3<u32>) {
    let t = grid(g, wg);
    if (t >= u.rows*u.F) { return; }
    let c = t/u.F; let j = t % u.F;
    if (j < state[c].held) { dst[t] = src[t + state[c].drop]; }
}

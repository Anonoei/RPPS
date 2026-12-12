// What follows a decoder, over rows of bits (a u32 a bit), each channel its own count and state: a row's bits wait in a
// buffer [rows, F] until a stage takes them. Align (rpps.sync.Align's lock and tracking), a frame delimiter, a gather of
// blocks, a Forney deinterleaver, a descrambler, and Reed-Solomon words packed for rs.wgsl. Bit 1 of a bit's word: it is
// of a word Reed-Solomon could not correct; the stages after keep it.
struct Params { rows: u32, incap: u32, F: u32, cap: u32, a: u32, b: u32, c: u32, d: u32, e: u32, f: u32, g: u32,
                flush: u32 };
// a row: held bits, and by stage: align (locked, flip, miss, index), descrambler (position), RS (words, corrected, failed)
struct State { held: u32, s0: u32, s1: u32, s2: u32, s3: u32, out: u32, drop: u32, emit: u32 };
@group(0) @binding(0) var<uniform> u: Params;
@group(0) @binding(1) var<storage, read> src: array<u32>;
@group(0) @binding(2) var<storage, read_write> dst: array<u32>;
@group(0) @binding(3) var<storage, read_write> state: array<State>;
@group(0) @binding(4) var<storage, read> arrived: array<u32>;
@group(0) @binding(5) var<storage, read_write> count: array<u32>;
@group(0) @binding(6) var<storage, read> table: array<u32>;           // allowed, delays, or the descrambler's bits
@group(0) @binding(7) var<storage, read_write> searched: array<u32>;  // align: [rows] bits a row's search looks at
@group(0) @binding(15) var<storage, read_write> starts: array<u32>;   // ... and where they start
@group(0) @binding(8) var<storage, read> found: array<u32>;           // rows.wgsl's search: [rows, 5]
@group(0) @binding(9) var<storage, read_write> first: array<u32>;     // RS: a row's first word slot
@group(0) @binding(10) var<storage, read_write> word: array<u32>;     // slot: row K + word
@group(0) @binding(11) var<storage, read_write> sizes: array<u32>;
@group(0) @binding(12) var<storage, read_write> symbols: array<u32>;  // [slots, n]
@group(0) @binding(13) var<storage, read> corrected: array<u32>;      // [slots, n]
@group(0) @binding(14) var<storage, read> errors: array<i32>;
@group(0) @binding(16) var<storage, read> dual: array<u32>;           // RS: [2, 256] a symbol as the field's, and back

fn grid(g: vec3<u32>, wg: vec3<u32>) -> u32 { return g.y*wg.x*256u + g.x; }

@compute @workgroup_size(256)
fn append(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) wg: vec3<u32>) {
    let t = grid(g, wg);
    if (t >= u.rows*u.incap) { return; }
    let c = t/u.incap; let j = t % u.incap;
    if (j < arrived[c] && state[c].held + j < u.F) { dst[c*u.F + state[c].held + j] = src[t]; }
}

// held takes what arrived; a call starts with nothing out
@compute @workgroup_size(64)
fn take(@builtin(global_invocation_id) g: vec3<u32>) {
    let c = g.x;
    if (c >= u.rows) { return; }
    if (u.incap > 0u) { state[c].held = min(state[c].held + arrived[c], u.F); }
    state[c].out = 0u; state[c].drop = 0u; state[c].emit = 0u;
    count[c] = 0u;
}

@compute @workgroup_size(256)
fn move_down(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) wg: vec3<u32>) {
    let t = grid(g, wg);
    if (t >= u.rows*u.F) { return; }
    let c = t/u.F; let j = t % u.F;
    if (j + state[c].drop < state[c].held) { dst[t] = src[t + state[c].drop]; }
}

@compute @workgroup_size(64)
fn settle(@builtin(global_invocation_id) g: vec3<u32>) {
    let c = g.x;
    if (c >= u.rows) { return; }
    state[c].held -= min(state[c].drop, state[c].held);
    state[c].out += state[c].emit;
    state[c].drop = 0u; state[c].emit = 0u;
    count[c] = state[c].out;
}

// ---- align. a: period bits, b: unit, c: acquire periods, d: pattern length, e: misses, f: start on the pattern's first,
// g: windows the search tries. s0 locked, s1 flip, s2 misses in a row, s3 pattern position
// A call's rounds (each locks, drops or tracks) share one move_down: until it, drop is what a row has consumed. What a
// round has nothing to do for is dispatched with no groups: sizes [0] the search, [3] the tracking, [6] the copy
fn dispatch(at: u32, m: u32) {
    let x = min(m, 65535u);
    sizes[at] = x;
    sizes[at + 1u] = select(0u, (m + x - 1u)/max(x, 1u), x > 0u);
    sizes[at + 2u] = 1u;
}

@compute @workgroup_size(1)
fn align_look() {
    var search = false;
    var track = false;
    for (var c = 0u; c < u.rows; c++) {
        let have = state[c].held - state[c].drop;
        var look = 0u;
        if (state[c].s0 == 0u) { if (have/u.a > u.c) { look = have; search = true; track = true; } }
        else if (have >= u.a) { track = true; }
        searched[c] = look;
        starts[c] = state[c].drop;
    }
    dispatch(0u, select(0u, u.rows, search));
    dispatch(3u, select(0u, u.rows, track));
}

@compute @workgroup_size(1)
fn align_track(@builtin(global_invocation_id) g: vec3<u32>) {
    let c = g.x;
    if (c >= u.rows) { return; }
    var s = state[c];
    let P = u.a;
    let held = s.held - s.drop;
    s.emit = 0u;
    if (s.s0 == 0u) {
        let have = held/P;
        if (have > u.c) {
            let whole = min(u.g, have - u.c);
            let window = found[5u*c];
            if (window < u.g && found[5u*c + 1u] <= u.c) {
                s.s0 = 1u; s.s1 = found[5u*c + 2u]; s.s2 = 0u; s.s3 = found[5u*c + 4u];
                var skip = window*P + found[5u*c + 3u];
                if (u.f != 0u && s.s3 != 0u) { skip += (u.d - s.s3)*P; s.s3 = 0u; }
                s.drop += min(skip, held);
            } else {
                s.drop += whole*P;
            }
        }
    } else {
        let periods = held/P;
        var k = periods;
        var lost = false;
        for (var i = 0u; i < periods; i++) {
            var v = 0u;
            for (var b = 0u; b < u.b; b++) { v = (v << 1u) | ((src[c*u.F + s.drop + i*P + b] ^ s.s1) & 1u); }
            if (table[((s.s3 + i) % u.d)*(1u << u.b) + v] != 0u) { s.s2 = 0u; } else { s.s2 += 1u; }
            if (s.s2 >= u.e) {
                k = i + 1u - min(s.s2, i + 1u);
                lost = true;
                break;
            }
        }
        if (!lost && u.flush == 0u && s.s2 > 0u) {          // periods that missed wait for one that does not
            k -= min(s.s2, k);
            s.s2 = 0u;
        }
        s.emit = k*P;
        s.drop += k*P;
        s.s3 = (s.s3 + k) % u.d;
        if (lost) { s.s0 = 0u; s.s2 = 0u; }
    }
    state[c] = s;
}

@compute @workgroup_size(1)
fn align_copies() {
    var any_ = false;
    for (var c = 0u; c < u.rows; c++) { any_ = any_ || state[c].emit > 0u; }
    dispatch(6u, select(0u, (u.rows*u.F + 255u)/256u, any_));
}

@compute @workgroup_size(256)
fn align_emit(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) wg: vec3<u32>) {
    let t = grid(g, wg);
    if (t >= u.rows*u.F) { return; }
    let c = t/u.F; let j = t % u.F;
    if (j < state[c].emit && state[c].out + j < u.cap) {
        dst[c*u.cap + state[c].out + j] = src[c*u.F + state[c].drop - state[c].emit + j] ^ state[c].s1;
    }
}

@compute @workgroup_size(64)
fn align_next(@builtin(global_invocation_id) g: vec3<u32>) {
    let c = g.x;
    if (c >= u.rows) { return; }
    state[c].out += state[c].emit;
    state[c].emit = 0u;
    count[c] = state[c].out;
}

// ---- Forney. a: branches I, b: bits a unit, c: bits of history (the longest delay). table: each branch's delay in units
// of I units. A row's buffer starts with the history
@compute @workgroup_size(64)
fn forney_plan(@builtin(global_invocation_id) g: vec3<u32>) {
    let c = g.x;
    if (c >= u.rows) { return; }
    let whole = (state[c].held - u.c)/(u.a*u.b)*(u.a*u.b);
    state[c].emit = whole;
    state[c].drop = whole;
}

@compute @workgroup_size(256)
fn forney_emit(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) wg: vec3<u32>) {
    let t = grid(g, wg);
    if (t >= u.rows*u.cap) { return; }
    let c = t/u.cap; let j = t % u.cap;
    if (j >= state[c].emit) { return; }
    let back = table[(j/u.b) % u.a]*u.a*u.b;
    dst[t] = src[c*u.F + u.c + j - back];
}

// ---- descrambling. a: the sequence's period in bits. table: [period, 2]: the bit given for a 0, whether a 1 changes
// it. s0: the position in the period
@compute @workgroup_size(64)
fn scramble_plan(@builtin(global_invocation_id) g: vec3<u32>) {
    let c = g.x;
    if (c < u.rows) { state[c].emit = state[c].held; state[c].drop = state[c].held; }
}

@compute @workgroup_size(256)
fn scramble_emit(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) wg: vec3<u32>) {
    let t = grid(g, wg);
    if (t >= u.rows*u.cap) { return; }
    let c = t/u.cap; let j = t % u.cap;
    if (j >= state[c].emit) { return; }
    let at = 2u*((state[c].s0 + j) % u.a);
    let v = src[c*u.F + j];
    dst[t] = (table[at] ^ (v & table[at + 1u])) | (v & 2u);
}

@compute @workgroup_size(64)
fn scramble_settle(@builtin(global_invocation_id) g: vec3<u32>) {
    let c = g.x;
    if (c < u.rows) { state[c].s0 = (state[c].s0 + state[c].emit) % u.a; }
}

// ---- Reed-Solomon words of bits. a: symbols a word n, b: data symbols k, c: words a row at most, d: the most words in a
// run of rs.wgsl, e: runs. s0: words so far, s1: symbols corrected, s2: words not corrected
@compute @workgroup_size(1)
fn rs_plan() {
    var total = 0u;
    for (var c = 0u; c < u.rows; c++) {
        let words = min(state[c].held/(8u*u.a), u.c);
        first[c] = total;
        for (var w = 0u; w < words; w++) { word[total] = c*u.c + w; total += 1u; }
        state[c].emit = words*8u*u.b;
        state[c].drop = words*8u*u.a;
    }
    let pack = (total*u.a + 255u)/256u;
    for (var q = 0u; q <= 2u*u.e; q++) { // (rs_pack's, a run's decode, then a run's syndromes: a workgroup a word)
        var m = pack;
        if (q > 0u) {
            let run = (q - 1u) % u.e;
            m = min(total - min(total, run*u.d), u.d);
            if (q <= u.e) { m = (m + 63u)/64u; }
        }
        let x = min(m, 65535u);
        sizes[3u*q] = x;
        sizes[3u*q + 1u] = select(0u, (m + x - 1u)/max(x, 1u), x > 0u);
        sizes[3u*q + 2u] = 1u;
    }
}

@compute @workgroup_size(256)
fn rs_pack(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) wg: vec3<u32>) {
    let t = grid(g, wg);
    let slot = t/u.a;
    if (slot >= first[u.rows - 1u] + state[u.rows - 1u].drop/(8u*u.a)) { return; }
    let c = word[slot]/u.c; let w = word[slot] % u.c;
    let at = c*u.F + (w*u.a + t % u.a)*8u;
    var v = 0u;
    for (var b = 0u; b < 8u; b++) { v = (v << 1u) | (src[at + b] & 1u); }
    symbols[t] = dual[v];
}

@compute @workgroup_size(256)
fn rs_unpack(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) wg: vec3<u32>) {
    let t = grid(g, wg);
    if (t >= u.rows*u.cap) { return; }
    let c = t/u.cap; let j = t % u.cap;
    if (j >= state[c].emit) { return; }
    let w = j/(8u*u.b); let s = (j/8u) % u.b;
    let slot = first[c] + w;
    let failed = select(0u, 2u, errors[slot] < 0);
    dst[t] = ((dual[256u + corrected[slot*u.a + s]] >> (7u - j % 8u)) & 1u) | failed;
}

@compute @workgroup_size(64)
fn rs_tally(@builtin(global_invocation_id) g: vec3<u32>) {
    let c = g.x;
    if (c >= u.rows) { return; }
    let words = state[c].emit/(8u*u.b);
    for (var w = 0u; w < words; w++) {
        let e = errors[first[c] + w];
        if (e < 0) { state[c].s2 += 1u; } else { state[c].s1 += u32(e); }
    }
    state[c].s0 += words;
}

// ---- gather: of each block of a bits, those at table's b places, in that order
@compute @workgroup_size(64)
fn gather_plan(@builtin(global_invocation_id) g: vec3<u32>) {
    let c = g.x;
    if (c >= u.rows) { return; }
    let blocks = state[c].held/u.a;
    state[c].emit = blocks*u.b;
    state[c].drop = blocks*u.a;
}

@compute @workgroup_size(256)
fn gather_emit(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) wg: vec3<u32>) {
    let t = grid(g, wg);
    if (t >= u.rows*u.cap) { return; }
    let c = t/u.cap; let j = t % u.cap;
    if (j >= state[c].emit) { return; }
    dst[t] = src[c*u.F + (j/u.b)*u.a + table[j % u.b]];
}

// ---- frames found by the word before them (rpps.sync.Delimiter with a length). a: the word's bits n, b: bits a frame
// gives, c: errors a match may have, d: the inverted word too, e: the frame starts at the word, f: segments a row at
// most. table: the word's bits. s0: in a frame, s1: inverted, s2: bits of it to come, s3: frames found
@group(0) @binding(17) var<storage, read_write> flags: array<u32>;       // [rows, F]: 1 the word starts here, 2 inverted
@group(0) @binding(18) var<storage, read_write> segments: array<vec4<u32>>; // [rows, f]: from, length, at, flip

@compute @workgroup_size(256)
fn delimit_match(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) wg: vec3<u32>) {
    let t = grid(g, wg);
    if (t >= u.rows*u.F) { return; }
    let c = t/u.F; let j = t % u.F;
    var found = 0u;
    if (j + u.a <= state[c].held) {
        var bad = 0u;
        for (var i = 0u; i < u.a; i++) { bad += (src[t + i] & 1u) ^ table[i]; }
        if (bad <= u.c) { found = 1u; } else if (u.d != 0u && u.a - bad <= u.c) { found = 2u; }
    }
    flags[t] = found;
}

@compute @workgroup_size(1)
fn delimit_track(@builtin(global_invocation_id) g: vec3<u32>) {
    let c = g.x;
    if (c >= u.rows) { return; }
    var s = state[c];
    var at = 0u;
    var out = 0u;
    var count_ = 0u;
    loop {
        if (s.s0 != 0u) {
            let take = min(s.s2, s.held - min(at, s.held));
            if (take > 0u && count_ < u.f) {
                segments[c*u.f + count_] = vec4<u32>(at, take, out, s.s1);
                count_ += 1u;
                at += take; out += take; s.s2 -= take;
            }
            if (s.s2 > 0u) { break; }
            s.s0 = 0u;
            continue;
        }
        var j = at;
        while (j + u.a <= s.held && flags[c*u.F + j] == 0u) { j += 1u; }
        if (j + u.a > s.held) {
            if (s.held + 1u >= u.a) { at = max(at, s.held + 1u - u.a); }
            break;
        }
        if (count_ >= u.f) { break; }
        s.s1 = u32(flags[c*u.F + j] == 2u);
        s.s0 = 1u; s.s2 = u.b; s.s3 += 1u;
        at = j;
        if (u.e == 0u) { at += u.a; }
    }
    for (var i = count_; i < u.f; i++) { segments[c*u.f + i] = vec4<u32>(0u); }
    s.emit = out;
    s.drop = min(at, s.held);
    state[c] = s;
}

@compute @workgroup_size(256)
fn delimit_emit(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) wg: vec3<u32>) {
    let t = grid(g, wg);
    if (t >= u.rows*u.cap) { return; }
    let c = t/u.cap; let j = t % u.cap;
    if (j >= state[c].emit) { return; }
    for (var i = 0u; i < u.f; i++) {
        let seg = segments[c*u.f + i];
        if (j >= seg.z && j < seg.z + seg.y) { dst[t] = src[c*u.F + seg.x + j - seg.z] ^ seg.w; return; }
    }
}

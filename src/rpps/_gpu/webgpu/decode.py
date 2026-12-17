"""The decoders' operations: demap.wgsl, demap_rows.wgsl, ldpc.wgsl, bch.wgsl, osd.wgsl (the callers: rpps.symbol.kernels, rpps.code.kernels)"""
from typing import TYPE_CHECKING, Any

import numpy as np

from ... import _strings
from ...math import settings as math_settings
from .. import settings
from .core import DeviceArray, operation
from .stage import Rows_

_s = _strings.of(__name__)


class Decode:
    if TYPE_CHECKING: # (a mixin: its host class has the rest)
        def __getattr__(self, name: str) -> Any: ...
    @operation
    def demap(self, y, points, labels, maxlog, iters, floor, stride, keep=False):
        """LLRs (rows, L*bps) float32 of rows of symbols: each row's noise by `iters` EM steps over every `stride`-th
        symbol (all of them: a converged step moves less than the host's stopping tolerance). keep: leave them on the
        device (a DeviceArray, nothing submitted yet) when the rows fit one dispatch"""
        device = isinstance(y, DeviceArray)
        if not device:
            y = np.ascontiguousarray(y, dtype=np.complex64)
        n, L = y.shape
        P, bps = labels.shape
        out = None if keep else np.empty((n, L*bps), np.float32)
        Ls = len(range(0, L, stride))
        # (rows at a time: the dispatch and binding limits)
        most = max(1, min(self.max_groups*256//L, self.max_binding//(4*L*max(bps, 2))))
        if device and n > most: # (several runs: from the host after all)
            y, device = y.numpy(), False
        pts = np.ascontiguousarray(points, np.complex64)
        bits = (labels.astype(np.int64) @ (1 << np.arange(bps - 1, -1, -1))).astype(np.uint32)
        key = (pts.tobytes(), bits.tobytes())
        pb = self.constant(("demap_pts", key), lambda: pts)
        lb = self.constant(("demap_lab", key), lambda: bits)
        if keep and n > most:
            keep, out = False, np.empty((n, L*bps), np.float32)
        for a in range(0, n, most):
            x = y if device else y[a:a + most]
            m = len(x)
            u = self.uniform(P, bps, L, m, Ls, stride, int(maxlog), float(floor))
            yb = x.buffer if device else self.upload("demap_y", x)
            var, term = self.buffer("demap_var", 4*m), self.buffer("demap_term", 8*m*Ls)
            ob = self.buffer("demap_out", 4*m*L*bps)
            em = self.step("demap", "em", {0: u, 1: yb, 2: pb, 4: var, 5: term}, (m*Ls + 255)//256)
            reduce = [self.step("demap", e, {0: u, 4: var, 5: term}, m) for e in ("var0", "var1")]
            steps = []
            for i in range(iters + 1):
                steps += [em, reduce[min(i, 1)]]
            steps.append(self.step("demap", "llr", {0: u, 1: yb, 2: pb, 3: lb, 4: var, 6: ob}, (m*L + 255)//256))
            before, clear = (x.steps, x.clear + [var]) if device else ([], [var])
            if keep:
                return DeviceArray(self, ob, (n, L*bps), np.float32, before + steps, clear)
            got, = self.run(before + steps, clear=clear, reads=[(ob, np.float32, m*L*bps)])
            out[a:a + m] = got.reshape(m, -1)
        return out

    @operation
    def demap_rows(self, symbols, points, labels, maxlog=False, iters=8, floor=1e-6, em=None):
        """LLRs of symbols as Rows_, each row its own count: Rows_ of float32 (rows, cap*bps), counts*bps of each meant,
        a row's noise from its own symbols as rpps.math.demap.llr_rows (so from what this call brings), from at most
        `em` of them (None: rpps.math's setting). Nothing is submitted yet: it goes with what takes the result"""
        em = math_settings.demap.EM_SYMBOLS if em is None else em
        x = symbols.data
        rows, cap = x.shape
        P, bps = labels.shape
        if rows > self.max_groups or 4*rows*cap*bps > self.max_binding:
            raise ValueError(_s.demap_rows_rows_of_symbols_are(rows=rows, cap=cap))
        pts = np.ascontiguousarray(points, np.complex64)
        bits = (labels.astype(np.int64) @ (1 << np.arange(bps - 1, -1, -1))).astype(np.uint32)
        key = (pts.tobytes(), bits.tobytes())
        pb = self.constant(("demap_pts", key), lambda: pts)
        lb = self.constant(("demap_lab", key), lambda: bits)
        var, counts = self.buffer("demap_rows_var", 4*rows), self.buffer("demap_rows_counts", 4*rows)
        out = self.buffer("demap_rows_out", 4*rows*cap*bps)
        u = self.uniform(rows, cap, P, bps, int(maxlog), int(iters), int(em), float(floor))
        steps = list(x.steps)
        x.steps = []
        steps.append(self.step("demap_rows", "noise",
                               {0: u, 1: x.buffer, 2: pb, 4: symbols.counts, 5: var, 7: counts}, rows,
                               symbols.binds))
        steps.append(self.step("demap_rows", "llr", {0: u, 1: x.buffer, 2: pb, 3: lb, 4: symbols.counts, 5: var, 6: out},
                               self.groups(rows*cap), symbols.binds))
        return Rows_(self, DeviceArray(self, out, (rows, cap*bps), np.float32, steps, x.clear), counts)

    @operation
    def permute(self, x, index):
        """`x` (rows of float32, a DeviceArray, or complex64, either) gathered by `index` along each row, on the device"""
        x = self._rows(x)
        n, L = x.shape
        m = len(index)
        index = np.ascontiguousarray(index, np.uint32)
        ib = self.constant(("permute", index.tobytes()), lambda: index)
        pair = x.dtype.kind == "c"
        out = self.buffer("gather_out" if pair else "permute_out", x.dtype.itemsize*n*m)
        entry, src, dst = ("permute2", 4, 5) if pair else ("permute", 1, 3)
        step = self.step("permute", entry, {0: self.uniform(n, L, m), src: x.buffer, 2: ib, dst: out}, (n*m + 255)//256)
        return DeviceArray(self, out, (n, m), x.dtype, x.steps + [step], x.clear)

    @operation
    def ldpc(self, graph, llr, iters):
        """(info bits (W, K) bool, converged (W,) bool) of codewords `llr` (W, N) float32, layered min-sum. A codeword
        is frozen as soon as its parity holds; the done ones leave the working arrays as they pile up. llr may be a
        DeviceArray: it is read where it is"""
        device = isinstance(llr, DeviceArray)
        if not device:
            llr = np.ascontiguousarray(llr, dtype=np.float32)
        B, N = llr.shape
        E, M, K = len(graph.var), graph.M, len(graph.info)
        bits = np.empty((B, K), bool)
        conv = np.zeros(B, bool)
        most = max(1, min(self.max_binding//(4*max(E, N)), self.max_groups*256//max(M, N, E)))
        if device and B > most: # (more than one run of the layers: from the host after all)
            llr, device = llr.numpy(), False
        if device:
            return self._ldpc(graph, llr, iters)
        for a in range(0, B, most):
            bits[a:a + most], conv[a:a + most] = self._ldpc(graph, llr[a:a + most], iters)
        return bits, conv

    def _ldpc(self, graph, llr, iters):
        B, N = llr.shape
        E, M, K = len(graph.var), graph.M, len(graph.info)
        layers = graph.layers()
        bounds = np.cumsum([0] + [len(l) for l in layers])
        alpha = float(graph.alpha)
        u32 = lambda a: np.ascontiguousarray(a, np.uint32)
        graph_key = ("ldpc", id(graph))
        var = self.constant((graph_key, "var"), lambda: u32(graph.var))
        cstart = self.constant((graph_key, "cstart"), lambda: u32(graph.cstart))
        deg = self.constant((graph_key, "deg"), lambda: u32(graph.deg))
        rows = self.constant((graph_key, "rows"), lambda: u32(np.concatenate(layers)))
        info = self.constant((graph_key, "info"), lambda: u32(graph.info))
        self._graphs[graph_key] = graph # (kept: the constants are keyed by its id)

        def params(r0, nrows, W, dstW=0):
            return self.uniform(r0, nrows, W, M, alpha, N, K, dstW)

        small = int(graph.deg.max()) <= 32 # (a record a check, not a message an edge)
        full, totals, rs = self.buffer("ldpc_full", 4*N*B), [None, None], [None, None]
        for i in (0, 1):
            totals[i] = self.buffer(f"ldpc_total{i}", 4*N*B)
            rs[i] = self.buffer(f"ldpc_r{i}", 16*M*B if small else 4*E*B)
        done, fail = self.buffer("ldpc_done", 4*B), self.buffer("ldpc_fail", 4*B)
        words = self.buffer("ldpc_words", 4*((K + 31)//32)*B)
        device = isinstance(llr, DeviceArray)
        x = llr.buffer if device else self.upload("ldpc_x", llr)
        # (dispatches wait here for the next look, so everything between two looks is one submission)
        pending = [self.step("ldpc", "transpose", {0: params(0, 0, B), 9: x, 10: totals[0]}, (N*B + 255)//256)]
        clear = [rs[0], done, fail]
        if device: # (what makes the LLRs goes first, in the same submission)
            pending, clear = llr.steps + pending, llr.clear + clear

        def move(name, src, dst, srcW, dstW, pairs, nrows, records=False):
            pb = self.upload(name, np.ascontiguousarray(pairs, np.uint32)) # (a name each: written before any runs)
            entry, a, b = ("move_records", 15, 16) if records else ("move_columns", 9, 10)
            pending.append(self.step("ldpc", entry, {0: params(len(pairs), nrows, srcW, dstW), a: src, b: dst, 13: pb},
                                     (nrows*len(pairs) + 255)//256))

        cols = np.arange(B) # the codeword of each working column
        conv = np.zeros(B, bool)
        at, it = 0, 0 # which of the two working arrays
        while it < iters:
            W = len(cols)
            tw, rw = totals[at], rs[at]
            one = []
            for k in range(len(layers)):
                nr = int(bounds[k + 1] - bounds[k])
                one.append(self.step("ldpc", "layer_small" if small else "layer",
                                     {0: params(int(bounds[k]), nr, W), 1: tw, 14 if small else 2: rw, 3: var, 4: cstart,
                                      5: deg, 6: rows, 7: done}, (nr*W + 255)//256))
            one.append(self.step("ldpc", "parity", {0: params(0, 0, W), 1: tw, 3: var, 4: cstart, 5: deg, 7: done,
                                                    8: fail}, (M*W + 255)//256))
            one.append(self.step("ldpc", "settle", {0: params(0, 0, W), 7: done, 8: fail}, (W + 63)//64))
            n = min(settings.webgpu.LDPC_EVERY, iters - it)
            got, = self.run(pending + one*n, clear=clear, reads=[(done, np.uint32, W)])
            pending, clear = [], []
            it += n
            ok = got != 0
            conv[cols[ok]] = True
            if ok.all():
                break
            if 2*ok.sum() < W:
                continue
            keep, gone = np.nonzero(~ok)[0], np.nonzero(ok)[0]
            move("ldpc_gone", tw, full, W, B, np.stack((gone, cols[gone]), 1), N)
            kept = np.stack((keep, np.arange(len(keep))), 1)
            move("ldpc_kept", tw, totals[1 - at], W, len(keep), kept, N)
            move("ldpc_kept_r", rw, rs[1 - at], W, len(keep), kept, M if small else E, small)
            at, cols = 1 - at, cols[keep]
            clear = [done]
        move("ldpc_last", totals[at], full, len(cols), B, np.stack((np.arange(len(cols)), cols), 1), N)
        nw = (K + 31)//32
        pending.append(self.step("ldpc", "pack", {0: params(0, 0, B), 1: full, 11: info, 12: words},
                                 (nw*B + 255)//256))
        packed, = self.run(pending, reads=[(words, np.uint8, 4*nw*B)])
        packed = packed.reshape(B, 4*nw)
        return np.unpackbits(packed, axis=1, bitorder="little")[:, :K].astype(bool), conv

    @operation
    def viterbi(self, llr, pred, masks, inputs, pm0, end):
        """Input bits (W, T) of words of LLRs (W, T, n) float32 through a trellis of S <= 256 states, two branches into
        each: pred (S, 2) the states before, masks (S, 2) the code bits each branch sends (bit i: output i), inputs (S,)
        the bit that leads into a state, pm0 (S,) the starting metrics, end: the state paths end in, -1 the best"""
        llr = np.ascontiguousarray(llr, np.float32)
        W, T, n = llr.shape
        S = len(inputs)
        if not W or not T:
            return np.zeros((W, T), bool)
        tw = outw = (T + 31)//32
        branch = np.ascontiguousarray(np.concatenate((pred, masks), axis=1), np.uint32)
        first = np.ascontiguousarray(np.stack((np.minimum(pm0, 1e30), inputs), axis=1), np.float32)
        bb = self.constant(("viterbi_branch", branch.tobytes()), lambda: branch)
        fb = self.constant(("viterbi_first", first.tobytes()), lambda: first)
        most = max(1, min(self.max_binding//(4*max(tw*S, T*n)), settings.webgpu.VITERBI_STEPS//T))
        out = np.empty((W, T), bool)
        for a in range(0, W, most):
            m = len(llr[a:a + most])
            x = self.upload("viterbi_llr", llr[a:a + most])
            dec, bits = self.buffer("viterbi_dec", 4*m*tw*S), self.buffer("viterbi_bits", 4*m*outw)
            x_groups = min(m, self.max_groups)
            u = self.uniform(S, T, n, m, tw, int(end) & 0xffffffff, outw)
            step = self.step("viterbi", "decode", {0: u, 1: x, 2: bb, 3: fb, 4: dec, 5: bits},
                             (x_groups, (m + x_groups - 1)//x_groups))
            got, = self.run([step], reads=[(bits, np.uint8, 4*m*outw)])
            out[a:a + m] = np.unpackbits(got.reshape(m, 4*outw), axis=1, bitorder="little")[:, :T]
        return out

    @operation
    def osd_search(self, rows, differ, weights, pivots):
        """rpps.code.types.osd's search at order 3: the rows (W, 3; -1: none) whose sum added to the order 0 word leaves
        the least weight differing. rows (W, k, n) reduced generators, differ (W, n), weights (W, n) int64, pivots (W, k).
        The first of equals in order of weight, then rows, as the host's; but the weights are rounded to fit a word's sum
        in 32 bits, so words closer than that may be told apart otherwise"""
        W, k, n = rows.shape
        nbytes, nw = (n + 7)//8, (n + 31)//32
        w = weights >> max(0, int(weights.max(initial=0)*n).bit_length() - 32)
        # orders 0 and 1 (cheap) here; their best bounds what the GPU has to form
        base = (w*differ).sum(axis=1)
        single = base[:, None] + np.einsum("wkn,wn->wk", rows.astype(np.int64), w*(1 - 2*differ.astype(np.int64)))
        padded = np.zeros((W, 8*nbytes), np.int64)
        padded[:, :n] = w
        ones = (np.arange(256)[:, None] >> np.arange(8)) & 1
        table = (padded.reshape(W, nbytes, 8) @ ones.T).astype(np.uint32)
        def packed(bits):
            out = np.zeros((*bits.shape[:-1], 4*nw), np.uint8)
            out[..., :nbytes] = np.packbits(bits.astype(bool), axis=-1, bitorder="little")
            return out.view(np.uint32)
        i, j = np.triu_indices(k, 1)
        jobs = len(i)
        pairs = self.constant(("osd_pairs", k), lambda: np.stack((i, j), 1).astype(np.uint32))
        seed = np.minimum(base, single.min(axis=1, initial=np.iinfo(np.int64).max)).astype(np.uint32)
        inputs = [self.upload("osd_rows", packed(rows)), self.upload("osd_differ", packed(differ)),
                  self.upload("osd_table", table),
                  self.upload("osd_bound", np.take_along_axis(w, pivots, axis=1).astype(np.uint32))]
        best = self.upload("osd_best", seed)
        found = self.buffer("osd_found", 16*W*jobs)
        # (jobs at a time: a dispatch too long is stopped by a driver, and later ones are bounded by what earlier found)
        most = max(1, min(settings.webgpu.OSD_STEPS//(W*k), self.max_groups*64//W))
        pending = []
        for first in range(0, jobs, most):
            count = min(most, jobs - first)
            u = self.uniform(k, nw, nbytes, W, first, count, jobs)
            groups = (count*W + 63)//64
            pending.append(self.step("osd", "search",
                                     {0: u, 1: inputs[0], 2: inputs[1], 3: inputs[2], 4: inputs[3], 5: pairs, 6: best,
                                      7: found}, self.grid(groups)))
            if first + count < jobs:
                self.run(pending)
                pending = []
        got, = self.run(pending, reads=[(found, np.uint32, 4*W*jobs)])
        got = got.reshape(W, jobs, 4).astype(np.int64)
        costs = np.concatenate((base[:, None], single, got[:, :, 0], got[:, :, 1]), axis=1)
        at = costs.argmin(axis=1) # (the first of equals: none, one row, two, three, each in order)
        flips = np.full((W, 3), -1, np.int64)
        for b, a in enumerate(at.tolist()):
            if 1 <= a <= k:
                flips[b, 0] = a - 1
            elif a > k:
                three, job = divmod(a - 1 - k, jobs)
                flips[b, :2] = i[job], j[job]
                if three:
                    flips[b, 2] = got[b, job, 2]
        return flips

    @staticmethod
    def rs_tables(exp, log):
        """rs.wgsl's antilog and log tables from a field's: the antilogs twice over and zeros, log(0) past every sum of
        two logs, so that a product with 0 comes out 0"""
        ex = np.zeros(1021, np.uint32)
        ex[:510] = np.tile(np.asarray(exp[:255], np.uint32), 2)
        lg = np.array(log[:256], np.uint32)
        lg[0] = 510
        return ex, lg

    @operation
    def rs_decode(self, words, exp, log, nroots, fcr, prim):
        """(words corrected (W, n) uint8, errors (W,) int) of Reed-Solomon words (W, n) of GF(256) field elements, errors
        only: errors is the symbols changed, -1 where the word could not be corrected (it comes back as it was). exp,
        log: the field's tables; nroots <= 64"""
        words = np.ascontiguousarray(words, np.uint32)
        W, n = words.shape
        if not (0 < nroots <= 64 and nroots < n <= 255):
            raise ValueError(_s.rs_decode_words_of_symbols_with(n=n, nroots=nroots))
        out, errors = np.empty((W, n), np.uint8), np.empty(W, np.int64)
        e, l = self.rs_tables(exp, log)
        eb = self.constant(("rs_exp", e.tobytes()), lambda: e)
        lb = self.constant(("rs_log", l.tobytes()), lambda: l)
        most = max(1, min(self.max_groups*64, self.max_binding//(4*max(n, nroots))))
        for a in range(0, W, most):
            x = words[a:a + most]
            m = len(x)
            xb = self.upload("rs_x", x)
            yb, ab = self.buffer("rs_y", 4*m*n), self.buffer("rs_errors", 4*m)
            sb = self.buffer("rs_syn", 4*m*nroots)
            u = self.uniform(n, nroots, fcr, prim, m)
            steps = [self.step("rs", "syndromes", {0: u, 1: xb, 2: eb, 3: lb, 6: sb}, self.grid(m)),
                     self.step("rs", "decode", {0: u, 1: xb, 2: eb, 3: lb, 4: yb, 5: ab, 6: sb}, self.grid((m + 63)//64))]
            y, count = self.run(steps, reads=[(yb, np.uint32, m*n), (ab, np.int32, m)])
            out[a:a + m], errors[a:a + m] = y.reshape(m, n), count
        return out, errors

    @operation
    def bch_syndromes(self, words, exp, nroots):
        """(W, nroots) syndromes of rows of bits (W, n); exp: the field's antilog table over one period"""
        W, n = words.shape
        stride = (n + 31)//32
        packed = np.zeros((W, 4*stride), np.uint8)
        p = np.packbits(words, axis=1, bitorder="little")
        packed[:, :p.shape[1]] = p
        q = len(exp)
        alpha = np.ascontiguousarray(exp, np.uint32)
        eb = self.constant(("bch_exp", q, alpha.tobytes()), lambda: alpha)
        wb = self.upload("bch_words", packed)
        S = self.buffer("bch_S", 4*W*nroots)
        steps = [self.step("bch", "syndromes", {0: self.uniform(n, q, nroots, stride, a, W), 1: wb, 2: eb, 3: S},
                           (min(W - a, self.max_groups), nroots)) for a in range(0, W, self.max_groups)]
        got, = self.run(steps, reads=[(S, np.uint32, W*nroots)])
        return got.reshape(W, nroots).astype(np.int64)

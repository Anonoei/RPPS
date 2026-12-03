"""The decoders' operations: demap.wgsl, ldpc.wgsl, bch.wgsl (the callers: rpps.symbol.kernels, rpps.code.kernels)"""
import numpy as np


class Decode:
    LDPC_EVERY = 4 # Iterations between looks at which codewords are done (a wait for the device each look)

    def demap(self, y, points, labels, maxlog, iters, floor, stride):
        """LLRs (rows, L*bps) float32 of rows of symbols: each row's noise by `iters` EM steps over every `stride`-th
        symbol (all of them: a converged step moves less than the host's stopping tolerance)"""
        y = np.ascontiguousarray(y, dtype=np.complex64)
        n, L = y.shape
        P, bps = labels.shape
        out = np.empty((n, L*bps), np.float32)
        Ls = len(range(0, L, stride))
        # (rows at a time: the dispatch and binding limits)
        most = max(1, min(self.max_groups*256//L, self.max_binding//(4*L*max(bps, 2))))
        with self.lock:
            pts = np.ascontiguousarray(points, np.complex64)
            bits = (labels.astype(np.int64) @ (1 << np.arange(bps - 1, -1, -1))).astype(np.uint32)
            key = (pts.tobytes(), bits.tobytes())
            pb = self.constant(("demap_pts", key), lambda: pts)
            lb = self.constant(("demap_lab", key), lambda: bits)
            for a in range(0, n, most):
                x = y[a:a + most]
                m = len(x)
                u = self.uniform(P, bps, L, m, Ls, stride, int(maxlog), float(floor))
                yb = self.upload("demap_y", x)
                var, term = self.buffer("demap_var", 4*m), self.buffer("demap_term", 8*m*Ls)
                ob = self.buffer("demap_out", 4*m*L*bps)
                em = self.step("demap", "em", {0: u, 1: yb, 2: pb, 4: var, 5: term}, (m*Ls + 255)//256)
                reduce = [self.step("demap", e, {0: u, 4: var, 5: term}, m) for e in ("var0", "var1")]
                steps = []
                for i in range(iters + 1):
                    steps += [em, reduce[min(i, 1)]]
                steps.append(self.step("demap", "llr", {0: u, 1: yb, 2: pb, 3: lb, 4: var, 6: ob}, (m*L + 255)//256))
                self.run(steps, clear=[var])
                out[a:a + m] = self.read(ob, np.float32, m*L*bps).reshape(m, -1)
        return out

    def ldpc(self, graph, llr, iters):
        """(info bits (W, K) bool, converged (W,) bool) of codewords `llr` (W, N) float32, layered min-sum. A codeword
        is frozen as soon as its parity holds; the done ones leave the working arrays as they pile up"""
        llr = np.ascontiguousarray(llr, dtype=np.float32)
        B, N = llr.shape
        E, M, K = len(graph.var), graph.M, len(graph.info)
        bits = np.empty((B, K), bool)
        conv = np.zeros(B, bool)
        most = max(1, min(self.max_binding//(4*max(E, N)), self.max_groups*256//max(M, N, E)))
        for a in range(0, B, most):
            bits[a:a + most], conv[a:a + most] = self._ldpc(graph, llr[a:a + most], iters)
        return bits, conv

    def _ldpc(self, graph, llr, iters):
        B, N = llr.shape
        E, M, K = len(graph.var), graph.M, len(graph.info)
        layers = graph.layers()
        bounds = np.cumsum([0] + [len(l) for l in layers])
        alpha = float(graph.alpha)
        with self.lock:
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

            full, totals, rs = self.buffer("ldpc_full", 4*N*B), [None, None], [None, None]
            for i in (0, 1):
                totals[i] = self.buffer(f"ldpc_total{i}", 4*N*B)
                rs[i] = self.buffer(f"ldpc_r{i}", 4*E*B)
            done, fail = self.buffer("ldpc_done", 4*B), self.buffer("ldpc_fail", 4*B)
            words = self.buffer("ldpc_words", 4*((K + 31)//32)*B)
            x = self.upload("ldpc_x", llr)
            self.run([self.step("ldpc", "transpose", {0: params(0, 0, B), 9: x, 10: totals[0]}, (N*B + 255)//256)],
                     clear=[rs[0], done, fail])

            def move(src, dst, srcW, dstW, pairs, nrows):
                pb = self.upload("ldpc_pairs", np.ascontiguousarray(pairs, np.uint32))
                self.run([self.step("ldpc", "move_columns", {0: params(len(pairs), nrows, srcW, dstW), 9: src, 10: dst,
                                                             13: pb}, (nrows*len(pairs) + 255)//256)])

            cols = np.arange(B) # the codeword of each working column
            conv = np.zeros(B, bool)
            at, it = 0, 0 # which of the two working arrays
            while it < iters:
                W = len(cols)
                tw, rw = totals[at], rs[at]
                one = []
                for k in range(len(layers)):
                    nr = int(bounds[k + 1] - bounds[k])
                    one.append(self.step("ldpc", "layer", {0: params(int(bounds[k]), nr, W), 1: tw, 2: rw, 3: var, 4: cstart,
                                                           5: deg, 6: rows, 7: done}, (nr*W + 255)//256))
                one.append(self.step("ldpc", "parity", {0: params(0, 0, W), 1: tw, 3: var, 4: cstart, 5: deg, 7: done,
                                                        8: fail}, (M*W + 255)//256))
                one.append(self.step("ldpc", "settle", {0: params(0, 0, W), 7: done, 8: fail}, (W + 63)//64))
                n = min(self.LDPC_EVERY, iters - it)
                self.run(one*n)
                it += n
                ok = self.read(done, np.uint32, W) != 0
                conv[cols[ok]] = True
                if ok.all():
                    break
                if 2*ok.sum() < W:
                    continue
                keep, gone = np.nonzero(~ok)[0], np.nonzero(ok)[0]
                move(tw, full, W, B, np.stack((gone, cols[gone]), 1), N)
                kept = np.stack((keep, np.arange(len(keep))), 1)
                move(tw, totals[1 - at], W, len(keep), kept, N)
                move(rw, rs[1 - at], W, len(keep), kept, E)
                at, cols = 1 - at, cols[keep]
                self.run([], clear=[done])
            move(totals[at], full, len(cols), B, np.stack((np.arange(len(cols)), cols), 1), N)
            nw = (K + 31)//32
            self.run([self.step("ldpc", "pack", {0: params(0, 0, B), 1: full, 11: info, 12: words}, (nw*B + 255)//256)])
            packed = self.read(words, np.uint8, 4*nw*B).reshape(B, 4*nw)
        return np.unpackbits(packed, axis=1, bitorder="little")[:, :K].astype(bool), conv

    def bch_syndromes(self, words, exp, nroots):
        """(W, nroots) syndromes of rows of bits (W, n); exp: the field's antilog table over one period"""
        W, n = words.shape
        stride = (n + 31)//32
        packed = np.zeros((W, 4*stride), np.uint8)
        p = np.packbits(words, axis=1, bitorder="little")
        packed[:, :p.shape[1]] = p
        q = len(exp)
        with self.lock:
            alpha = np.ascontiguousarray(exp, np.uint32)
            eb = self.constant(("bch_exp", q, alpha.tobytes()), lambda: alpha)
            wb = self.upload("bch_words", packed)
            S = self.buffer("bch_S", 4*W*nroots)
            steps = [self.step("bch", "syndromes", {0: self.uniform(n, q, nroots, stride, a, W), 1: wb, 2: eb, 3: S},
                               (min(W - a, self.max_groups), nroots)) for a in range(0, W, self.max_groups)]
            self.run(steps)
            return self.read(S, np.uint32, W*nroots).reshape(W, nroots).astype(np.int64)

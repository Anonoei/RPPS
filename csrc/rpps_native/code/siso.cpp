// The forward-backward soft-in soft-out algorithm (rpps/code/types/trellis.py `siso`: bcjr, syndrome trellises, turbo
// codes). Generic over the code.
#include "core/common.hpp"
#include "core/parallel.hpp"
#include "core/math.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace rpps::siso_fb {

namespace {

// ---------------------------------------------------------------- SISO (forward-backward)
// logaddexp as numpy's, so the results match the Python reference (no NaN reaches here: metrics are finite or -inf)
template <bool ML>
inline double combine(double x, double y) { return ML ? (x < y ? y : x) : logaddexp(x, y); }

// Metrics less the largest, where there is one
inline void normalise(double *v, long long n) {
    double mx = v[0];
    for (long long i = 1; i < n; i++) mx = mx < v[i] ? v[i] : mx;
    if (mx > -INF)
        for (long long i = 0; i < n; i++) v[i] -= mx;
}

struct Siso {
    int P, S, M, C, m, metric;          // metric -1: x is the label metrics; 0: -|x - tab|^2; 1: x . tab
    double scale;
    const int32_t *next, *label;        // (P, S, M)
    const int32_t *pred, *pred_in;      // (P, S, M) of a regular trellis
    std::vector<int32_t> pred_label;    // (P, S, 2) of a binary regular one
    const double *tab;                  // (C, m)

    // The metric of each label at a step
    void costs(const double *x, double *cost) const {
        if (metric < 0) {
            for (long long c = 0; c < C; c++) cost[c] = x[c]*scale;
            return;
        }
        const double sign = metric == 0 ? -scale : scale;
        for (long long c = 0; c < C; c++) cost[c] = branch_sum(x, tab + static_cast<std::size_t>(c)*m, m, metric)*sign;
    }
};

// Two branches into and out of every state (a binary code), no priors, no label posteriors: the states gathered from
// their two predecessors. NS: the state count when known at compile time (the loops unroll), else 0
template <bool ML, int NS>
struct Binary {
    const Siso &tr;
    void forward(long long p, const double *cost, const double *, const double *a, double *an) const {
        const long long S = NS ? NS : tr.S;
        const int32_t *ps = tr.pred + p*S*2, *pl = tr.pred_label.data() + p*S*2;
        for (long long s = 0; s < S; s++)
            an[s] = combine<ML>(a[ps[2*s]] + cost[pl[2*s]], a[ps[2*s + 1]] + cost[pl[2*s + 1]]);
        normalise(an, S);
    }
    // b: the metrics after the step, nb: before it; a, app: the forward metrics before it and the posteriors asked for
    void backward(long long p, const double *cost, const double *, const double *b, double *nb, const double *a, double *app,
                  double *) const {
        const long long S = NS ? NS : tr.S;
        const int32_t *nx = tr.next + p*S*2, *lb = tr.label + p*S*2;
        double r0 = -INF, r1 = -INF;
        for (long long s = 0; s < S; s++) {
            const double g0 = cost[lb[2*s]], g1 = cost[lb[2*s + 1]], b0 = b[nx[2*s]], b1 = b[nx[2*s + 1]];
            if (app) {
                const double m0 = a[s] + g0 + b0, m1 = a[s] + g1 + b1;
                r0 = s ? combine<ML>(r0, m0) : m0;
                r1 = s ? combine<ML>(r1, m1) : m1;
            }
            nb[s] = combine<ML>(g0 + b0, g1 + b1);
        }
        normalise(nb, S);
        if (app) {
            app[0] = r0; app[1] = r1;
            normalise(app, 2);
        }
    }
};

// Any trellis: M branches out of each state, any number into it
template <bool ML>
struct General {
    const Siso &tr;
    void forward(long long p, const double *cost, const double *prior, const double *a, double *an) const {
        const long long S = tr.S, M = tr.M;
        const int32_t *nx = tr.next + p*S*M, *lb = tr.label + p*S*M;
        for (long long s = 0; s < S; s++) an[s] = -INF;
        for (long long s = 0; s < S; s++)
            for (long long u = 0; u < M; u++) {
                double g = cost[lb[s*M + u]];
                if (prior) g += prior[u];
                const long long d = nx[s*M + u];
                an[d] = combine<ML>(an[d], a[s] + g);
            }
        normalise(an, S);
    }
    // app (M) and lab (C): posteriors of the step, either null
    void backward(long long p, const double *cost, const double *prior, const double *b, double *nb, const double *a,
                  double *app, double *lab) const {
        const long long S = tr.S, M = tr.M;
        const int32_t *nx = tr.next + p*S*M, *lb = tr.label + p*S*M;
        if (app) for (long long u = 0; u < M; u++) app[u] = -INF;
        if (lab) for (long long c = 0; c < tr.C; c++) lab[c] = -INF;
        for (long long s = 0; s < S; s++) {
            double best = -INF;
            for (long long u = 0; u < M; u++) {
                const long long c = lb[s*M + u];
                double g = cost[c];
                if (prior) g += prior[u];
                const double nxt = b[nx[s*M + u]];
                best = combine<ML>(best, g + nxt);
                if (app) {
                    const double v = a[s] + g + nxt;
                    app[u] = combine<ML>(app[u], v);
                    if (lab) lab[c] = combine<ML>(lab[c], v);
                }
            }
            nb[s] = best;
        }
        normalise(nb, S);
        if (app) normalise(app, M);
        if (lab) normalise(lab, tr.C);
    }
};

// One word: x (T, m), prior (T, M) or null, alpha / beta (S) in and out, app (T, M), lab (T, C) or null.
// work: (T + 1) S + T C + 2 S doubles
template <typename Step>
void siso_word(const Siso &tr, const Step &step, long long T, long long wrap, const double *x, const double *prior,
               double *alpha, double *beta, double *app, double *lab, double *work) {
    const long long S = tr.S, M = tr.M, C = tr.C, m = tr.m, P = tr.P;
    double *al = work, *cost = al + (T + 1)*S, *b = cost + T*C, *nb = b + S;
    for (long long t = 0; t < T; t++) tr.costs(x + t*m, cost + t*C);
    const auto pri = [&](long long t) { return prior ? prior + t*M : nullptr; };
    std::copy(alpha, alpha + S, al);
    std::copy(beta, beta + S, b);
    if (wrap) { // A circular block: each end warmed up on the other
        for (long long t = T - wrap; t < T; t++) {
            step.forward(t % P, cost + t*C, pri(t), al, nb);
            std::copy(nb, nb + S, al);
        }
        for (long long t = wrap - 1; t >= 0; t--) {
            step.backward(t % P, cost + t*C, pri(t), b, nb, nullptr, nullptr, nullptr);
            std::copy(nb, nb + S, b);
        }
    }
    for (long long t = 0; t < T; t++) step.forward(t % P, cost + t*C, pri(t), al + t*S, al + (t + 1)*S);
    std::copy(al + T*S, al + (T + 1)*S, alpha);
    double *cur = b, *spare = nb;
    for (long long t = T - 1; t >= 0; t--) {
        step.backward(t % P, cost + t*C, pri(t), cur, spare, al + t*S, app + t*M, lab ? lab + t*C : nullptr);
        std::swap(cur, spare);
    }
    std::copy(cur, cur + S, beta);
}

py::tuple siso(carray<double> x, carray<double> tab, int metric, double scale, carray<int32_t> next, carray<int32_t> label,
               int C, carray<int32_t> pred, carray<int32_t> pred_in, carray<double> prior, carray<double> alpha0,
               carray<double> beta0, long long wrap, bool maxlog, bool labels, int threads) {
    check_shape(x, {-1, -1, -1}, "x");
    check_shape(next, {-1, -1, -1}, "next");
    const long long W = x.shape(0), T = x.shape(1);
    Siso tr{static_cast<int>(next.shape(0)), static_cast<int>(next.shape(1)), static_cast<int>(next.shape(2)), C,
            static_cast<int>(x.shape(2)), metric, scale, next.data(), nullptr, nullptr, nullptr, {}, nullptr};
    const int P = tr.P, S = tr.S, M = tr.M;
    if (P < 1 || S < 1 || M < 1 || C < 1) throw std::invalid_argument("empty trellis");
    check_shape(label, {P, S, M}, "label");
    tr.label = label.data();
    if (metric < -1 || metric > 1) throw std::invalid_argument("unknown metric");
    if (metric < 0) {
        if (tr.m != C) throw std::invalid_argument("x: one metric per label");
    } else {
        check_shape(tab, {C, tr.m}, "tab");
        tr.tab = tab.data();
    }
    for (py::ssize_t i = 0; i < next.size(); i++)
        if (next.data()[i] < 0 || next.data()[i] >= S || label.data()[i] < 0 || label.data()[i] >= C)
            throw std::invalid_argument("trellis tables out of range");
    const bool regular = pred.size() > 0;
    if (regular) {
        check_shape(pred, {P, S, M}, "pred");
        check_shape(pred_in, {P, S, M}, "pred_in");
        for (py::ssize_t i = 0; i < pred.size(); i++)
            if (pred.data()[i] < 0 || pred.data()[i] >= S || pred_in.data()[i] < 0 || pred_in.data()[i] >= M)
                throw std::invalid_argument("trellis predecessors out of range");
    }
    const bool has_prior = prior.size() > 0;
    if (has_prior) check_shape(prior, {W, T, M}, "prior");
    check_shape(alpha0, {W, S}, "alpha");
    check_shape(beta0, {W, S}, "beta");
    if (wrap < 0 || wrap > T) throw std::invalid_argument("wrap out of range");
    py::array_t<double> app({W, T, static_cast<long long>(M)});
    py::array_t<double> lab({labels ? W : 0, labels ? T : 0, static_cast<long long>(C)});
    py::array_t<double> alpha({W, static_cast<long long>(S)}), beta({W, static_cast<long long>(S)});
    std::copy(alpha0.data(), alpha0.data() + W*S, alpha.mutable_data());
    std::copy(beta0.data(), beta0.data() + W*S, beta.mutable_data());
    const bool binary = regular && M == 2 && !has_prior && !labels;
    if (binary) {
        tr.pred = pred.data();
        tr.pred_label.resize(static_cast<std::size_t>(P)*S*2);
        for (long long i = 0; i < static_cast<long long>(P)*S*2; i++) {
            const long long p = i/(S*2);
            tr.pred_label[i] = tr.label[(p*S + tr.pred[i])*2 + pred_in.data()[i]];
        }
    }
    const double *xs = x.data(), *pr = has_prior ? prior.data() : nullptr;
    double *ap = app.mutable_data(), *lp = labels ? lab.mutable_data() : nullptr;
    double *al = alpha.mutable_data(), *be = beta.mutable_data();
    {
        py::gil_scoped_release nogil;
        // Words handed out in chunks of work (about 128k max-log branches, a quarter of that log-MAP), so short ones don't
        // cost a hand-over each
        const long long per = std::max<long long>(1, (maxlog ? 1 << 17 : 1 << 15)/std::max<long long>(1, T*S*M));
        const long long chunks = (W + per - 1)/per;
        const auto run = [&](const auto &step) {
            parallel_for(chunks, threads, [&](long long k) {
                std::vector<double> work(static_cast<std::size_t>((T + 1)*S + T*C + 2*S));
                for (long long w = k*per; w < std::min(W, (k + 1)*per); w++)
                    siso_word(tr, step, T, wrap, xs + w*T*tr.m, pr ? pr + w*T*M : nullptr, al + w*S, be + w*S, ap + w*T*M,
                              lp ? lp + w*T*C : nullptr, work.data());
            });
        };
        if (binary) {
            if (maxlog) {
                if (S == 8) run(Binary<true, 8>{tr});
                else if (S == 16) run(Binary<true, 16>{tr});
                else run(Binary<true, 0>{tr});
            } else {
                run(Binary<false, 0>{tr});
            }
        } else if (maxlog) {
            run(General<true>{tr});
        } else {
            run(General<false>{tr});
        }
    }
    return py::make_tuple(app, lab, alpha, beta);
}

} // namespace

void bind(py::module_ &m) {
    m.def("siso", &siso, "siso(x (W, T, m), tab (C, m), metric, scale, next (P, S, M), label, C, pred (P, S, M) or empty, "
                         "pred_in, prior (W, T, M) or empty, alpha (W, S), beta (W, S), wrap, maxlog, labels, threads) -> "
                         "(inputs (W, T, M), labels (W, T, C), alpha (W, S), beta (W, S))",
          py::arg("x"), py::arg("tab"), py::arg("metric"), py::arg("scale"), py::arg("next"), py::arg("label"), py::arg("C"),
          py::arg("pred"), py::arg("pred_in"), py::arg("prior"), py::arg("alpha"), py::arg("beta"), py::arg("wrap"),
          py::arg("maxlog"), py::arg("labels"), py::arg("threads") = 0);
}

} // namespace rpps::siso_fb

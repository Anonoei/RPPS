// Bit-level kernels on hard bits (one bit a byte, 0 or 1; the reference loops are in rpps/math/bits.py)
//
// bit_distance: the Hamming distance to a word of up to 64 bits at every position of a bit stream, from a shift register
// and a popcount a bit: sync words, flags, markers, with errors and either polarity (L - distance).
// fir_byte_counts: for each of many tap sets, the bits through that GF(2) FIR (d[n] = y[n] ^ y[n-t]: a feedthrough
// descrambler) counted by the byte starting at every position, apart by position mod 8 (the byte alignments), and its
// ones: what a scrambler search weighs. The byte at every position of y is made once; each candidate's is then an XOR of
// shifted copies of it, and one pass of counting. Candidates on several threads.
// bit_unstuff: bit destuffing (HDLC: a 0 after `stuff` ones is dropped, `stuff` + 1 ones abort) over many spans of one
// stream in a call, each span's bits packed into bytes least significant bit first.
#include "core/common.hpp"
#include "core/parallel.hpp"

#include <algorithm>
#include <cstdint>
#include <vector>

namespace rpps::bits {

namespace {

py::array_t<int16_t> bit_distance(carray<uint8_t> bits_a, carray<uint8_t> word_a) {
    const long long n = bits_a.size(), L = word_a.size();
    if (L < 1 || L > 64) throw std::invalid_argument("bit_distance: a word of 1 to 64 bits");
    const long long m = n >= L ? n - L + 1 : 0;
    auto out = empty<int16_t>(static_cast<std::size_t>(m));
    const uint8_t *b = bits_a.data(), *w = word_a.data();
    int16_t *o = out.mutable_data();
    {
        py::gil_scoped_release nogil;
        uint64_t W = 0;
        for (long long i = 0; i < L; i++) W = (W << 1) | (w[i] & 1u);
        const uint64_t mask = L == 64 ? ~0ULL : ((1ULL << L) - 1);
        uint64_t reg = 0;
        for (long long k = 0; k < n; k++) {
            reg = ((reg << 1) | (b[k] & 1u)) & mask; // the newest bit lowest: the word's last bit
            if (k >= L - 1) o[k - L + 1] = static_cast<int16_t>(popcount64(reg ^ W));
        }
    }
    return out;
}

// For spans [starts[i], ends[i]) of bits: (status per span: 0 whole bytes, 1 aborted (stuff + 1 ones), 2 not a whole
// number of bytes; offsets (spans + 1) into the bytes; bytes: each good span's destuffed bits, least significant first)
py::tuple bit_unstuff(carray<uint8_t> bits_a, carray<int64_t> starts_a, carray<int64_t> ends_a, int stuff) {
    const long long n = bits_a.size(), S = starts_a.size();
    if (ends_a.size() != S) throw std::invalid_argument("bit_unstuff: as many ends as starts");
    if (stuff < 1) throw std::invalid_argument("bit_unstuff: stuff >= 1");
    const uint8_t *b = bits_a.data();
    const int64_t *st = starts_a.data(), *en = ends_a.data();
    auto status = empty<int8_t>(static_cast<std::size_t>(S));
    auto offsets = empty<int64_t>(static_cast<std::size_t>(S + 1));
    int8_t *s_o = status.mutable_data();
    int64_t *off = offsets.mutable_data();
    std::vector<uint8_t> bytes;
    {
        py::gil_scoped_release nogil;
        off[0] = 0;
        for (long long i = 0; i < S; i++) {
            const long long a = std::max<long long>(st[i], 0), e = std::min<long long>(en[i], n);
            const std::size_t first = bytes.size();
            uint8_t acc = 0;
            int nb = 0, ones = 0, bad = 0;
            for (long long k = a; k < e; k++) {
                const uint8_t bit = b[k] & 1u;
                if (ones == stuff) {
                    ones = 0;
                    if (!bit) continue; // the stuffed zero
                    bad = 1; // more than `stuff` ones inside a span: an abort
                    break;
                }
                acc |= static_cast<uint8_t>(bit << nb);
                if (++nb == 8) { bytes.push_back(acc); acc = 0; nb = 0; }
                ones = bit ? ones + 1 : 0;
            }
            if (!bad && nb) bad = 2;
            if (bad) bytes.resize(first);
            s_o[i] = static_cast<int8_t>(bad);
            off[i + 1] = static_cast<int64_t>(bytes.size());
        }
    }
    py::array_t<uint8_t> out(static_cast<py::ssize_t>(bytes.size()));
    if (!bytes.empty()) std::copy(bytes.begin(), bytes.end(), out.mutable_data());
    return py::make_tuple(status, offsets, out);
}

// (counts uint32 (rows, 8, 256), ones int64 (rows)) of bits through each row of taps (entries under 1 are no tap)
py::tuple fir_byte_counts(carray<uint8_t> bits_a, carray<int64_t> taps_a, int threads) {
    if (taps_a.ndim() != 2) throw std::invalid_argument("fir_byte_counts: taps (rows, taps a row)");
    const long long n = bits_a.size(), rows = taps_a.shape(0), K = taps_a.shape(1);
    if (n < 8 || n > 0xffffffffLL) throw std::invalid_argument("fir_byte_counts: 8 bits or more, under 2^32");
    const uint8_t *b = bits_a.data();
    const int64_t *taps = taps_a.data();
    long long D = 0;
    for (long long i = 0; i < rows*K; i++) {
        if (taps[i] > (1 << 20)) throw std::invalid_argument("fir_byte_counts: a tap of 2^20 or more");
        D = std::max<long long>(D, taps[i]);
    }
    py::array_t<uint32_t> counts(std::vector<py::ssize_t>{static_cast<py::ssize_t>(rows), 8, 256});
    auto ones = empty<int64_t>(static_cast<std::size_t>(rows));
    uint32_t *co = counts.mutable_data();
    int64_t *on = ones.mutable_data();
    {
        py::gil_scoped_release nogil;
        const long long L = n - 7;
        // W[D + i - t]: the byte of y starting at bit i - t (zeros before the first bit)
        std::vector<uint8_t> W(static_cast<std::size_t>(D + L));
        unsigned reg = 0;
        for (long long k = -D; k < n; k++) {
            reg = ((reg << 1) | (k >= 0 ? b[k] & 1u : 0u)) & 0xffu;
            if (k + D >= 7) W[static_cast<std::size_t>(k + D - 7)] = static_cast<uint8_t>(reg);
        }
        parallel_for(rows, threads, [&](long long r) {
            std::vector<uint8_t> d(W.begin() + D, W.begin() + D + L);
            for (long long j = 0; j < K; j++) {
                const long long t = taps[r*K + j];
                if (t < 1) continue;
                const uint8_t *s = W.data() + D - t;
                for (long long i = 0; i < L; i++) d[i] ^= s[i];
            }
            uint32_t *h = co + r*8*256;
            std::fill(h, h + 8*256, 0u);
            long long i = 0;
            for (; i + 8 <= L; i += 8) // (a table an alignment: no count waits on the one before it)
                for (int a = 0; a < 8; a++) h[a*256 + d[i + a]]++;
            for (; i < L; i++) h[(i & 7)*256 + d[i]]++;
            int64_t sum = popcount64(d[L - 1] & 0x7fu); // the last 7 bits: below the last byte's first
            for (int a = 0; a < 8; a++)
                for (int v = 128; v < 256; v++) sum += h[a*256 + v];
            on[r] = sum;
        });
    }
    return py::make_tuple(counts, ones);
}

} // namespace

void bind(py::module_ &m) {
    m.def("bit_distance", &bit_distance,
          "bit_distance(bits uint8 (0/1), word uint8 (0/1, 1..64 bits)) -> int16: the Hamming distance to the word at every position",
          py::arg("bits"), py::arg("word"));
    m.def("fir_byte_counts", &fir_byte_counts,
          "fir_byte_counts(bits uint8 (0/1), taps int64 (rows, K), threads=0) -> (counts uint32 (rows, 8, 256), ones int64): "
          "the bytes starting at each position of bits through each GF(2) FIR, by position mod 8, and its ones",
          py::arg("bits"), py::arg("taps"), py::arg("threads") = 0);
    m.def("bit_unstuff", &bit_unstuff,
          "bit_unstuff(bits uint8 (0/1), starts int64, ends int64, stuff) -> (status int8 per span: 0 ok, 1 aborted, 2 not whole bytes; "
          "offsets int64 (spans + 1); bytes uint8: each good span destuffed, least significant bit first)",
          py::arg("bits"), py::arg("starts"), py::arg("ends"), py::arg("stuff"));
}

} // namespace rpps::bits

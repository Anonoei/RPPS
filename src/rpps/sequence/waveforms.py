r"""Waveform sets: M waveforms of N complex (or real) samples, one of which a symbol picks (rp.symbol.Keying)

A definition is a set written out, or a generator of one:

    waveforms  {"type": "waveforms", "waveforms": [[1, [0, 1], {"mag": 1, "pha": 90}, ...], ...]}      written out: a sample
               is a number, [re, im] or {"mag", "pha" (degrees)}
    tones      {"type": "tones", "count": 8, "length": 8, "spacing": 1.0}        M tones, `spacing` cycles a symbol apart
               (1: orthogonal without the phase known; 0.5: orthogonal only with it), centred on 0 unless "first" (the
               first tone's cycles a symbol) says otherwise: M-ary frequency-shift keying
    cyclic     {"type": "cyclic", "length": 128, "count": 128, "step": 1}      one base sequence, entry i advanced
               cyclically by first + i*step samples ("first": 0). "shifted": "chirp" (the default: a linear chirp over the whole band, so the set is
               chirp spread spectrum's), a list of samples, or {"sequence": name} (a Zadoff-Chu, a one-row code).
               "count" defaults to length // step
    walsh      {"type": "walsh", "length": 64, "count": 64}                      rows of the Sylvester-Hadamard matrix
    phased     {"type": "phased", "chips": [[1, 1], [1, 0]], "offsets": [0, 180], "phases": [[0, 180], [0, 90, 180, 270]]}
               chip k is exp(j (offsets[k] + sum_i chips[k][i] * phi_i)), in degrees; phases[i] lists the values the
               variable phi_i takes. The set is every combination, the first variable the most significant digit of the
               entry's number (a generalised Hadamard code, as complementary code keying)
    The chip codes of rpps.sequence.code (chips, set, gold) are waveform sets too, of +-1.

Any of them may carry:

    "map": "natural" (default: entry i carries the value i), "gray" (i ^ (i >> 1): neighbouring tones or shifts differ
        in one bit), or the value of each entry as a list
    "bit_order": "msb" (default: a value's first bit sent is its most significant) or "lsb"
    "rotate": degrees added to the phase change of each symbol in turn (cycling, from the frame's first symbol), where
        the symbol's phase carries bits too (rp.symbol.Keying, `phase`)
    "rate": the chip (sample) rate in chips/s

## Correlating

`correlate(x)` gives every whole period of x against every waveform, `r[p, i] = sum_n x[p N + n] conj(w_i[n])`: a matrix
product (N M operations a symbol), or, for tones a whole number of cycles apart and for cyclic sets, the same numbers by
FFT (tones: bins of one FFT; cyclic: a circular correlation with the base, which for a chirp is dechirping up to a phase
per entry). `method` picks one ("matrix", "fft"); None takes the cheaper.
"""
import numpy as np

from ..errors import ConfigError
from ..math.fft import fft, ifft

class Waveforms:
    """A set of `count` waveforms of `length` samples each (see the module)

    waveforms: (count, length), real or complex. labels: the value each entry carries (see "map"); bit_order: "msb" or
    "lsb"; rotate: degrees per symbol, cycling; rate: samples per second if the definition gives one
    """
    def __init__(self, name, waveforms, rate=None, map="natural", bit_order="msb", rotate=()):
        w = np.atleast_2d(np.asarray(waveforms))
        if w.ndim != 2 or w.shape[0] == 0 or w.shape[1] == 0:
            raise ValueError("a waveform set is (count, length), both 1 or more")
        w = w.astype(np.complex128 if np.iscomplexobj(w) else np.float64)
        if not np.all(np.isfinite(w)):
            raise ValueError("waveforms must be finite")
        self.name = name
        self.waveforms = w
        self.energy = np.sum(np.abs(w)**2, axis=1)
        if np.any(self.energy == 0):
            raise ValueError("a waveform of no energy cannot be told from silence")
        self.rate = None if rate is None else float(rate)
        self.labels = _labels(map, len(w))
        if bit_order not in ("msb", "lsb"):
            raise ValueError(f"bit_order is msb or lsb, not {bit_order!r}")
        self.bit_order = bit_order
        self.rotate = tuple(float(v) for v in rotate)
        self._tones = None   # (mixer, bins): the FFT backend of a tone set
        self._cyclic = None  # (conj FFT of the base, lag of each entry): of a cyclic set

    @property
    def count(self):
        """Waveforms in the set"""
        return self.waveforms.shape[0]

    @property
    def length(self):
        """Samples (chips) per waveform"""
        return self.waveforms.shape[1]

    @property
    def has_fft(self):
        """Whether `correlate` has an FFT backend for this set"""
        return self._tones is not None or self._cyclic is not None

    def __len__(self):
        return self.length

    def __getitem__(self, i):
        """Waveform i (a 1-D array)"""
        return self.waveforms[i]

    def best_method(self):
        """The cheaper backend: "fft" where there is one and the set is large (measured: a matrix product wins until the
        entries outnumber about 4 log2 of the transform's length), else "matrix" """
        passes = 2 if self._cyclic is not None else 1 # (a circular correlation is a transform and one back)
        return "fft" if self.has_fft and self.count > 4*passes*max(np.log2(self.length), 1) else "matrix"

    def correlate(self, x, method=None):
        """Each whole period of x with every waveform, not normalised: (len(x) // length, count) complex128"""
        x = np.asarray(x)
        N = self.length
        if x.ndim != 1 or len(x) % N:
            raise ValueError(f"{x.shape} is not a whole number of periods of {N}")
        method = self.best_method() if method is None else method
        blocks = x.reshape(-1, N)
        if method == "matrix":
            w = self.waveforms
            return (blocks @ (w.conj().T if np.iscomplexobj(w) else w.T)).astype(np.complex128, copy=False)
        if method != "fft":
            raise ValueError(f"method is matrix or fft, not {method!r}")
        if self._tones is not None:
            mixer, bins = self._tones
            return fft(blocks*mixer, axis=1)[:, bins]
        if self._cyclic is not None:
            ref, lags = self._cyclic
            return ifft(fft(blocks, axis=1)*ref, axis=1)[:, lags]
        raise ValueError(f"{self.name}: this set has no FFT backend (tones and cyclic sets do)")

    def __repr__(self):
        return f"<{type(self).__name__} {self.name}: {self.count} x {self.length}>"

def _labels(map, count):
    i = np.arange(count)
    if isinstance(map, str):
        if map not in ("natural", "gray"):
            raise ValueError(f"map is natural, gray or a list of values, not {map!r}")
        lab = i if map == "natural" else i ^ (i >> 1)
        if map == "gray" and count & (count - 1):
            raise ValueError(f"a Gray map needs a power of two waveforms, not {count}")
        return lab
    lab = np.asarray(map, dtype=np.int64)
    if lab.shape != (count,) or not np.array_equal(np.sort(lab), i):
        raise ValueError(f"a map of {count} waveforms holds each of 0..{count - 1} once")
    return lab

# ---- generators

def tones(count, length, spacing=1.0, first=None, name="tones", **kw):
    """`count` tones of `length` samples, `spacing` cycles per symbol apart, from `first` cycles per symbol (default:
    centred on 0). kw: as Waveforms (map, bit_order, rotate, rate)"""
    count, length = int(count), int(length)
    if count < 1 or length < 1 or spacing <= 0:
        raise ValueError("tones: count and length 1 or more, spacing above 0")
    first = -(count - 1)/2*spacing if first is None else float(first)
    if (count - 1)*spacing >= length:
        raise ValueError(f"tones: {count} tones {spacing} cycles apart do not fit {length} samples (they alias)")
    f = first + spacing*np.arange(count)
    n = np.arange(length)
    s = Waveforms(name, np.exp(2j*np.pi*np.outer(f, n)/length), **kw)
    bins = spacing*np.arange(count)
    if np.allclose(bins, np.rint(bins)):
        s._tones = (np.exp(-2j*np.pi*first*n/length), np.rint(bins).astype(np.int64))
    return s

def chirp(length):
    """A linear chirp across the whole band in `length` samples, periodic: exp(j pi (n^2/length - n))"""
    n = np.arange(int(length))
    return np.exp(1j*np.pi*(n*n % (2*len(n)) - n*len(n) % (2*len(n)))/len(n))

def cyclic(base, step=1, count=None, name="cyclic", first=0, **kw):
    """Entry i is `base` advanced cyclically by first + i*step samples: base[(n + first + i*step) mod N]. count: default
    N // step. `cyclic(chirp(128))` is chirp spread spectrum's set. kw: as Waveforms"""
    base = np.asarray(base)
    if base.ndim == 1 and first:
        base = np.roll(base, -int(first))
    N, step = len(base), int(step)
    if base.ndim != 1 or N < 1 or step < 1:
        raise ValueError("cyclic: a 1-D base and a step of 1 or more")
    count = N//step if count is None else int(count)
    if count < 1 or (count - 1)*step >= N:
        raise ValueError(f"cyclic: {count} shifts of {step} in {N} samples repeat")
    shifts = step*np.arange(count)
    s = Waveforms(name, base[(np.arange(N) + shifts[:, None]) % N], **kw)
    s._cyclic = (np.conj(fft(base)), (-shifts) % N)
    return s

def walsh(length, count=None, name="walsh", **kw):
    """The first `count` rows (default all) of the Sylvester-Hadamard matrix of order `length`, a power of two: +-1"""
    N = int(length)
    if N < 1 or N & (N - 1):
        raise ValueError(f"walsh: the length is a power of two, not {N}")
    count = N if count is None else int(count)
    if not 1 <= count <= N:
        raise ValueError(f"walsh: 1..{N} rows, not {count}")
    h = np.ones((1, 1))
    while len(h) < N:
        h = np.block([[h, h], [h, -h]])
    return Waveforms(name, h[:count], **kw)

def phased(chips, phases, offsets=None, name="phased", **kw):
    """A phase code: chip k is `exp(j (offsets[k] + sum_i chips[k][i]*phi_i))` (degrees), over every combination of the
    values `phases[i]` of the variables phi_i, the first variable the most significant. kw: as Waveforms"""
    A = np.asarray(chips, dtype=np.float64)
    if A.ndim != 2 or A.shape[1] != len(phases) or any(len(p) == 0 for p in phases):
        raise ValueError("phased: chips is (length, variables), with a list of phase values for each variable")
    off = np.zeros(len(A)) if offsets is None else np.asarray(offsets, dtype=np.float64)
    if off.shape != (len(A),):
        raise ValueError(f"phased: {len(A)} offsets, one a chip")
    grid = np.meshgrid(*[np.asarray(p, dtype=np.float64) for p in phases], indexing="ij")
    phi = np.stack([g.reshape(-1) for g in grid], axis=1) # (entries, variables)
    deg = (phi @ A.T + off) % 360
    w = np.exp(1j*np.deg2rad(deg))
    quarter = deg/90
    exact = np.isclose(quarter, np.rint(quarter)) # (quadrant phases exactly: 1, j, -1, -j)
    w[exact] = np.array([1, 1j, -1, -1j])[np.rint(quarter[exact]).astype(int) % 4]
    return Waveforms(name, w, **kw)

# ---- definitions

def options(obj):
    """The keys any set definition may carry, as Waveforms takes them"""
    return {k: obj[k] for k in ("rate", "map", "bit_order", "rotate") if k in obj}

def _sample(v):
    if isinstance(v, dict):
        if "mag" in v:
            return v["mag"]*np.exp(1j*np.deg2rad(v.get("pha", 0.0)))
        return complex(v["re"], v.get("im", 0.0))
    if isinstance(v, (list, tuple)):
        return complex(*v)
    return v

def _written(name, obj):
    rows = [[_sample(v) for v in row] for row in obj["waveforms"]]
    if len({len(r) for r in rows}) != 1:
        raise ValueError("waveforms of different lengths")
    return Waveforms(name, rows, **options(obj))

def _tones(name, obj):
    return tones(obj["count"], obj["length"], obj.get("spacing", 1.0), obj.get("first"), name, **options(obj))

def _cyclic(name, obj):
    base = obj.get("shifted", "chirp") # ("base" is every definition's: the resource)
    if isinstance(base, str):
        if base != "chirp":
            raise ValueError(f"shifted is chirp, a list of samples or {{\"sequence\": name}}, not {base!r}")
        base = chirp(obj["length"])
    elif isinstance(base, dict) and "sequence" in base:
        from . import load
        s = load(base["sequence"], **base.get("args", {}))
        base = s.symbols if hasattr(s, "symbols") else s[0]
    else:
        base = np.array([_sample(v) for v in base])
    if "length" in obj and int(obj["length"]) != len(base):
        raise ValueError(f"length {obj['length']} but the base has {len(base)} samples")
    return cyclic(base, obj.get("step", 1), obj.get("count"), name, obj.get("first", 0), **options(obj))

def _walsh(name, obj):
    return walsh(obj["length"], obj.get("count"), name, **options(obj))

def _phased(name, obj):
    return phased(obj["chips"], obj["phases"], obj.get("offsets"), name, **options(obj))

def _checked(build):
    def load(name, obj):
        try:
            return build(name, obj)
        except KeyError as e:
            raise ConfigError(f"sequence {name}: a {obj['type']} set needs {e.args[0]!r}") from None
        except (ValueError, TypeError) as e:
            raise ConfigError(f"sequence {name}: {e}") from None
    return load

LOADERS = {t: _checked(f) for t, f in (("waveforms", _written), ("tones", _tones), ("cyclic", _cyclic), ("walsh", _walsh),
                                        ("phased", _phased))}

r"""A preamble made of a symbol and frequency-shifted copies of parts of it, its carriers carrying signalling

The symbol (n_fft samples, from `main` within the preamble) is sent whole; each copy repeats a stretch of it elsewhere in
the preamble, moved up `shift` carriers, so it is found by correlating the copies against their sources whatever the
channel (rpps.sync.RepeatedPreambleSync), which also gives the carrier offset's fraction of a carrier. Its carriers hold
signalling: field by field a word of a codebook, the words' bits in carrier order, differentially modulated (a 1 turns
the sign over from the carrier before, from +1) and scrambled (a 1 of the scrambling sequence turns a carrier over).

    {"base": "sequence", "type": "repeated", "n_fft": 1024, "length": 2048, "main": 542,
     "copies": [{"at": 0, "of": 0, "length": 542, "shift": 1}, ...],     preamble samples `at` on: the symbol's samples
                                                                         `of` on, turned by exp(2j pi shift t / n_fft),
                                                                         t the sample in the preamble
     "carriers": [-382, ...],                  the carriers used, signed (0: DC), in the order the bits take them
     "scramble": "recurrence/...",             one bit a carrier (none: not scrambled)
     "fields": [{"name": "kind", "at": [0, 320], "words": ["12ab...", ...]}, ...]}      a field's value picks the word
                                               (hexadecimal, the most significant bit first), put at each place of "at"
"""
import numpy as np

from ..errors import ConfigError
from ..math.fft import ifft
from .. import _strings
_s = _strings.of(__name__)

class Repeated:
    """A definition's preamble (see the module): `waveform` makes it, `decode` reads its signalling"""
    def __init__(self, n_fft, length, main, copies, carriers, fields, scramble=None, name="repeated"):
        self.name = name
        self.n_fft, self.length, self.main = int(n_fft), int(length), int(main)
        self.carriers = np.asarray(carriers, dtype=np.int64)
        N, L = self.n_fft, len(self.carriers)
        if not 0 <= self.main <= self.length - N:
            raise ValueError(_s.the_symbol_of_samples_from_does(name=name, n=N, main=main, length=length))
        self.copies = []
        for c in copies:
            at, of, n, shift = int(c["at"]), int(c["of"]), int(c["length"]), int(c.get("shift", 0))
            if not (0 <= at <= self.length - n and 0 <= of <= N - n and n > 0):
                raise ValueError(_s.copy_runs_past_the_preamble_or(name=name, c=c))
            self.copies.append((at, of, n, shift))
        if not self.copies or not L or len(np.unique(self.carriers % N)) != L:
            raise ValueError(_s.copies_and_carriers_each_used_once(name=name))
        self.scramble = np.zeros(L, np.int64) if scramble is None else np.asarray(scramble.bits(L), np.int64)
        self.fields = []
        covered = np.zeros(L, int)
        for f in fields:
            words = [str(w) for w in f["words"]]
            n = 4*len(words[0])
            if any(4*len(w) != n for w in words):
                raise ValueError(_s.field_words_of_one_length(name=name, f_name=f['name']))
            bits = np.array([[int(b) for b in format(int(w, 16), f"0{n}b")] for w in words], np.int64)
            at = [int(a) for a in f["at"]]
            for a in at:
                if not 0 <= a <= L - n:
                    raise ValueError(_s.field_at_runs_past_the_carriers(name=name, f_name=f['name'], a=a, l=L))
                covered[a:a + n] += 1
            self.fields.append((str(f["name"]), at, bits))
        if np.any(covered != 1):
            raise ValueError(_s.the_fields_fill_every_carrier_once(name=name))

    def __repr__(self):
        return f"<Repeated {self.name}: {self.length} samples, {[f[0] for f in self.fields]}>"

    @classmethod
    def load(cls, name, obj):
        from . import load
        missing = [k for k in ("n_fft", "length", "main", "copies", "carriers", "fields") if k not in obj]
        if missing:
            raise ConfigError(_s.sequence_a_repeated_preamble_needs(name=name, missing=missing))
        scramble = obj.get("scramble")
        return cls(obj["n_fft"], obj["length"], obj["main"], obj["copies"], obj["carriers"], obj["fields"],
                   None if scramble is None else load(scramble), name)

    def modulate(self, values=None):
        """The carriers' values (+1 / -1) for the fields' values (default 0)"""
        values = dict(values or {})
        unknown = sorted(set(values) - {f[0] for f in self.fields})
        if unknown:
            raise ValueError(_s.no_field(name=self.name, unknown=unknown))
        bits = np.zeros(len(self.carriers), np.int64)
        for name, at, words in self.fields:
            v = int(values.get(name, 0))
            if not 0 <= v < len(words):
                raise ValueError(_s.is_0_not(name=self.name, name_2=name, len_words=len(words) - 1, v=v))
            for a in at:
                bits[a:a + words.shape[1]] = words[v]
        return (1 - 2*((np.cumsum(bits) + self.scramble) % 2)).astype(np.float64)

    def waveform(self, values=None):
        """The preamble's samples, of unit mean power"""
        N = self.n_fft
        grid = np.zeros(N, np.complex128)
        grid[self.carriers % N] = self.modulate(values)
        a = ifft(grid)*N/np.sqrt(len(self.carriers))
        out = np.zeros(self.length, np.complex128)
        out[self.main:self.main + N] = a
        for at, of, n, shift in self.copies:
            out[at:at + n] = a[of:of + n]*np.exp(2j*np.pi*shift*np.arange(at, at + n)/N)
        return out.astype(np.complex64)

    def decode(self, spectrum, shift=0):
        """({field: value}, metric) read from the symbol's n_fft carrier values (FFT bin order) moved `shift` carriers up;
        metric: the words' agreement with the carriers' changes, 1 when every change is what the words say"""
        y = np.asarray(spectrum)[(self.carriers + shift) % self.n_fft]*(1 - 2*self.scramble)
        d = np.zeros(len(y))
        d[1:] = np.real(y[1:]*np.conj(y[:-1])) # (the first carrier's change is from a +1 nothing carries)
        out, total = {}, 0.0
        for name, at, words in self.fields:
            n = words.shape[1]
            soft = sum(d[a:a + n] for a in at)
            c = (1 - 2*words) @ soft
            out[name] = int(np.argmax(c))
            total += float(c[out[name]])
        return out, total/max(float(np.sum(np.abs(d))), 1e-30)

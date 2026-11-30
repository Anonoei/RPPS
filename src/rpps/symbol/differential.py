import numpy as np

from .modulation import Modulation
from ..base import Mod, dtype
from ..base.types import Category, Rep

class Differential(Modulation):
    """Differential phase coding of symbols: each one is sent as the phase change from the one before

        syms = bits * constellation * Differential()          # the constellation's points are phase changes
        bits = syms / Differential() / constellation

    The receiver needs no carrier phase, only that it holds over two symbols (a constant phase offset cancels). DBPSK is BPSK
    (points 1, -1: bit 1 turns the phase by 180 degrees); DQPSK is QPSK, the points on the axes for 802.11b (config/constellation/psk/qpsk_axes)
    or at 45 degrees for pi/4-DQPSK (psk/qpsk itself), whose phase moves by an odd multiple of 45 degrees every symbol.

    `lag`: the phase change is from the symbol `lag` before (default 1, the one before): `Differential(lag=n)` codes each of
    n interleaved streams on its own (n carriers of OFDM symbols sent in turn, the change from the same carrier of the
    symbol before; a symbol-pair or burst-interleaved differential). What follows of "the symbol before" is then of the
    symbol `lag` before.

    The sent symbols have unit magnitude (the phase is what is coded). The phase before the first `lag` symbols is 0, so
    those symbols of a stream decode right only when the carrier phase is too; a decoder joined mid-stream is right from
    its symbol `lag` on.
    Each received symbol is multiplied by the conjugate of the one before (the noncoherent detector): the phase change, with
    each symbol weighted by its own reliability, as the demapper's LLRs want. Dividing instead (y/prev) gives the same hard
    decisions, but a weak `prev` blows the noise up: measured DQPSK into a K=7 Viterbi decoder, BER 5e-3 dividing against
    1.6e-5 at Eb/N0 7 dB (over 2 dB). The phase cancels; the signal comes out at the input's amplitude squared, so the input
    is at unit amplitude as for any demapper (the hard decisions don't depend on it).

    `on`: False passes the symbols as they are (a header may say a layer is coherent); it can be controlled.
    """
    name = "Differential"
    CONTROLS = {"on": "live"}

    def __init__(self, lag=1, on=True):
        self.on = bool(on)
        if not isinstance(lag, (int, np.integer)) or lag < 1:
            raise ValueError(f"Differential: lag is a number of symbols, 1 or more, not {lag!r}")
        self.lag = int(lag)

    def control(self, on=None):
        if on is not None:
            self.on = bool(on)

    def takes(self, encode):
        return {Rep.SYMBOLS}

    def pos_rate(self, decode):
        return 1.0

    def encode(self, data):
        if not self.on:
            return data
        ctx = dict(data.ctx)
        x = np.asarray(data.data)
        if not len(x):
            return data.derive(x.astype(np.complex64), Category.SYMBOL, dtype.SYMBOLS, Mod, ctx)
        lag, n = self.lag, len(x)
        before = ctx.get((self, "tx"))
        before = np.zeros(lag) if before is None else before # The phases of the last `lag` symbols sent, oldest first
        step = np.angle(x.astype(np.complex128))
        step = np.concatenate((step, np.zeros((-n) % lag))).reshape(-1, lag) # Column j: the symbols lag apart
        ph = (before + np.cumsum(step, axis=0)).reshape(-1)[:n]
        ctx[(self, "tx")] = np.concatenate((before, ph % (2*np.pi)))[-lag:]
        return data.derive(np.exp(1j*ph).astype(np.complex64), Category.SYMBOL, dtype.SYMBOLS, Mod, ctx)

    def decode(self, data):
        if not self.on:
            return data
        ctx = dict(data.ctx)
        y = np.asarray(data.data).astype(np.complex128)
        if not len(y):
            return data.derive(y.astype(np.complex64), Category.SYMBOL, dtype.SYMBOLS, Mod, ctx)
        before = ctx.get((self, "rx"))
        before = np.ones(self.lag, np.complex128) if before is None else before # The last `lag` received, oldest first
        both = np.concatenate((before, y))
        prev = both[:len(y)]
        ctx[(self, "rx")] = both[-self.lag:].copy()
        return data.derive((y*np.conj(prev)).astype(np.complex64), Category.SYMBOL, dtype.SYMBOLS, Mod, ctx)

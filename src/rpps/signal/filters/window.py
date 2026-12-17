
from ... import _strings
from . import serial
from .filter import Filter, Meta
from .impl.window import s

_s = _strings.of(__name__)

class Window(Filter):
    def __init__(self, name, N=None, *args, **kwargs):
        self.N = N
        self.window = serial.window(name)
        if self.N is not None:
            self.w = self.window(self.N, *args, **kwargs)

    def __call__(self, N):
        """The window's N weights"""
        return self.window(N)

    def step(self, samples, st, meta: Meta):
        """Weight each block by the window (one window per block: N, or the block's length)"""
        if self.N is None:
            return samples * self.window(len(samples))
        if len(samples) != self.N:
            raise ValueError(_s.window_of_was_given_a_block(n=self.N, len_samples=len(samples)))
        return samples * self.w

    @staticmethod
    def s():
        """Names of the built-in windows (presets are listed by `rp.signal.filters.ls()`)"""
        return s

    @staticmethod
    def get(name):
        """The window function `name`: a built-in (see `s()`), or a preset from config/filter/window ("kaiser/a8")"""
        return serial.window(name)

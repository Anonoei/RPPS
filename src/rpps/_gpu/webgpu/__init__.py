"""The WebGPU backend (wgpu-py): `Backend` gathers the operations of the modules here, each with its .wgsl file"""
from .core import Core
from .decode import Decode
from .downconvert import Downconvert
from .fft import FFT
from .framing import Framing
from .front import Front
from .loops import Loops
from .map import Map
from .puncture import Puncture
from .region import Region
from .rows import Rows
from .stream import Stream
from .track import Track
from .wire import Wire


class Backend(Decode, Front, FFT, Region, Track, Wire, Rows, Loops, Stream, Puncture, Framing,
              Downconvert, Map, Core):
    name = "wgpu"

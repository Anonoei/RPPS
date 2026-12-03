"""The WebGPU backend (wgpu-py): `Backend` gathers the operations of the modules here, each with its .wgsl file"""
from .core import Core
from .decode import Decode
from .fft import FFT
from .front import Front


class Backend(Decode, Front, FFT, Core):
    name = "wgpu"

"""Code transform: channel bits <-> data bits

FEC encoders and decoders, interleaving, rate matching, scrambling (`code.scram`), line codes (`Line`: NRZI, Manchester,
inversion), sync markers among channel bits (`Marker`), a transmission's preamble and end word (`Surround`), check words whose parity follows the word before or takes offset
words (`Words`, definitions config/fec/words), copies sent apart combined (`Diversity`), trellis encoders that take the
symbols in turn (`Commutator`), and `Uncoded` for links with no FEC.
Each step takes either channel or data bits, because a code transform is often several steps.
"""
# Import helpers/globals
from .. import _config, base

# -----
from . import scram, types
from .alist import import_alist, read_alist
from .coding import Block, Coding, Convolutional, Interleaver, cached, mismatch, puncture_period, shared, sharing
from .commutator import Commutator
from .diversity import Diversity
from .factory import RS, Conv, Cyclic, Golay, Hamming, Repetition
from .line import Line
from .marker import Marker
from .place import Place
from .serial import find, init, load, locate, ls, names
from .surround import Surround
from .take import Take
from .types import CodeType
from .uncoded import Uncoded
from .words import Words

"""Code transform: channel bits <-> data bits

FEC encoders and decoders, interleaving, rate matching, scrambling (`code.scram`), line codes (`Line`: NRZI, Manchester,
inversion), sync markers among channel bits (`Marker`), a transmission's preamble and end word (`Surround`), check words whose parity follows the word before or takes offset
words (`Words`, definitions config/fec/words), copies sent apart combined (`Diversity`), trellis encoders that take the
symbols in turn (`Commutator`), and `Uncoded` for links with no FEC.
Each step takes either channel or data bits, because a code transform is often several steps.
"""
# Import helpers/globals
from .. import base
from .. import _config

# -----
from . import types
from .serial import ls, names, load, init, find, locate
from .types import CodeType

from .coding import Coding, Block, Convolutional, Interleaver, puncture_period, mismatch, cached, shared, sharing
from .uncoded import Uncoded
from .line import Line
from .marker import Marker
from .surround import Surround
from .take import Take
from .place import Place
from .words import Words
from .diversity import Diversity
from .commutator import Commutator

from .factory import Hamming, Repetition, RS, Conv, Cyclic, Golay
from .alist import import_alist, read_alist
from . import scram

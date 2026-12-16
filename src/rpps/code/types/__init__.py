"""Code types: the FEC encoders and decoders the definitions in config/fec and config/interleave build

A code type subclasses `rpps.code.CodeType` and defines `_decode(x, ...) -> (output, errors per codeword or
None)`, keeping nothing of the call on itself, so one loaded (cached) code decodes on several threads at once. Soft or
path outputs are methods that return them too (`app` of BCJR and turbo, `paths` of fsm), never attributes.

Trellis decoders share one description (`Trellis`) and one soft-in soft-out algorithm (`siso`, see `trellis`).

## A trellis, worked

The rate 1/2, constraint length 3 code with generators 101 and 111 (state = the last two input bits):

| State | In | Out | Next |
|---|---|---|---|
| 00 | 0 | 00 | 00 |
|    | 1 | 11 | 10 |
| 01 | 0 | 11 | 00 |
|    | 1 | 00 | 10 |
| 10 | 0 | 01 | 01 |
|    | 1 | 10 | 11 |
| 11 | 0 | 10 | 01 |
|    | 1 | 01 | 11 |

```mermaid
graph LR
    S00((00)) -- 0/00 --> T00((00))
    S00 -- 1/11 --> T10((10))
    S01((01)) -- 0/11 --> T00
    S01 -- 1/00 --> T10
    S10((10)) -- 0/01 --> T01((01))
    S10 -- 1/10 --> T11((11))
    S11((11)) -- 0/10 --> T01
    S11 -- 1/01 --> T11
```

`fsm` holds such tables for any code (`output[s][u]`, `next[s][u]`); `Trellis.feedforward` makes them from a
convolutional code's generators. `viterbi` takes the likeliest path through them, `bcjr` each bit's probability.

## Weak signals

Three decoders search for the likeliest word where the algebraic or iterative one gives up; each says how it knows a
word is not an accident of the noise (`soft`: the information density, or the message's CRC).

| Decoder | For | Search |
|---|---|---|
| `sequential` | convolutional codes of long constraint length (WSPR's K = 32) | the code tree, best path first |
| `osd` | any short binary linear code; the `ldpc` "osd" key after belief propagation | error patterns on the most reliable basis |
| `rs_soft` | Reed-Solomon (JT65) | errors-and-erasures trials picked by symbol reliabilities |

Taking decoded signals out of the samples, to decode what they cover, is `rpps.sync.cancel`.
"""
from .code_type import CodeType, REGISTRY, register
from .bchgf import bchgf
from .ira import ira_checks, ira_encode
from .conv import conv
from .interleave import forney, block_interleaver, block_shifted, rowcol
from .permutation import permutation
from .uep import uep
from .concat import concat
from .chain import chain
from .fsm import fsm
from .turbo import turbo, rsc, qpp
from .duobinary import turbo_duo
from .circular import circular_buffer
from .code_blocks import code_blocks
from .polar_rm import polar_rm
from .lifted_ldpc import lifted_ldpc
from .product import product
from .ldpc import ldpc, gallager
from .linear import linear
from .expr import expr
from .layout import arranged
from .segmented import segmented
from .cyclic import cyclic
from .syndrome import syndrome
from .repeat import repeat
from .check import check
from .rs import rs
from .rs_soft import rs_soft
from .polar import polar
from .rm import rm
from .codebook import codebook
from .viterbi import viterbi
from .sequential import sequential
from .osd import osd
from .trellis import Trellis, Posterior, siso, bit_llrs
from .mapdec import bcjr_conv, trellis

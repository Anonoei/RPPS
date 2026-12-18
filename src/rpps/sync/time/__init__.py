"""Symbol timing: where to sample, by block estimation (rpps.sync). `OerderMeyr` (the square-law line, tracked across
windows), `MatTrack` (the matched filter fused in and evaluated only at the instants, timing from its energy maximum,
tracked across windows; on a GPU too), `WordTiming` (a word that returns every segment: segment alignment too), `Mat`
(matrix matched filter, per block), `PreambleTiming` (a grid placed anew at every preamble, for frames sent whenever there
is one), `Known` when the timing is given
"""
from .known import Known
from .mat import Mat
from .matrack import MatTrack
from .om import OerderMeyr
from .preamble import PreambleTiming
from .word import WordTiming

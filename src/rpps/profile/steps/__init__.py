"""What each step of a profile builds (rpps.profile)

A step is one dict with one category key, `{"<category>": "<kind>", ...its parameters}`, in receive order. Building it
gives a Step: the operators it runs on receive and on transmit, and the representations it takes and gives on receive.

    transform steps (wave, symbol, code, link) build a transmit/receive pair: the receive side as written, the transmit
        side inverted (the profile runs transmit steps in reverse order)
    sync and signal steps run on receive only

A step names the resources it uses by their path below the resource ("additive/dvb_energy", "rrc/0p35"), so the profile
says what each is.

Sync steps name what is estimated; how is a method, chosen by `defaults` in the profile or the `sync` argument of
`rp.profile.load`, else the default here.

Every step has an id ("id", else its kind), by which a profile's `controls` name it, and says which of its parameters a
header may change and how (`controls`: {parameter: "live" | "restart"}, from its operators' CONTROLS). A parameter it
does not list cannot be controlled (see rpps.profile.control).

Each kind and method declares the keys it takes (`declare`: type, whether a step needs it, what it is), checked when a
profile loads, so a missing key or a value of the wrong type is an error naming the step. `python -m rpps steps` lists the
kinds and methods, `python -m rpps steps sync timing` what one takes, the reference page lists them all, and
`python -m rpps schema` writes a JSON Schema of profiles from them.

The kinds:

    signal   filter (a definition), lowpass / highpass / bandpass / bandstop (designed in Hz: cutoff + taps, or transition +
             atten_db), resample (up/down; taps 0: no filter), channelize (freq, width), shift (freq), conjugate (spectral inversion),
             dc_block, deemphasis, level (a threshold made zero, a gain), erase (spans muted or deleted)
    every    class: your own operator by module path, in the category it does ("class", "args"; wave: "tx_class")
    sync     timing, carrier, equalize, agc (methods), frame (a physical header's preamble, a word or a complex
             sequence, or named alternatives / a Zadoff-Chu set; before, length, segments, scale, polarity, classify), delimit (a word among bits:
             word + bits, a word sequence, or a link header's preamble; length, keep, polarity, errors), align (a repeating
             marker; or a `check`: rpps.sync.checks; stride; period and stride controlled), startstop (asynchronous characters), runs (on-off keying timed by
             its run lengths), skip (count: the first bits left out), spread (chips aligned to a spreading code's symbols), puncture, pilots, squelch, quality (Es/N0 and EVM to est), ofdm, inversion (by a header's preamble
             or a complex sequence), cpm (name: config/cpm; timing and coarse frequency), search (a pattern definition
             anywhere in time and frequency: the steps after it per detection), follow (a continuous spreading code tracked),
             tone (a pilot locked and moved to 0 Hz: freq, unit, search); timing "word" (a word every segment), equalize
             "frame" (a layout's frames, to real levels)
    wave     vsb (rolloff, pilot, sps: vestigial sideband), shape (a pulse definition; symbol pulses get a matched
             filter), stagger, fm (h + sps: FSK; deviation: analog),
             am (the envelope; alpha null keeps its mean), ssb (bw, sideband), ofdm (n_fft, n_cp),
             cpm (name: config/cpm; sps on transmit; reduce, phase, offset...: rpps.wave.CPMDemod)
    symbol   constellation (name, mapping), differential, spread (a chip sequence), keying (name: a waveform
             set a symbol picks from; phase, coherent, noise, pair), header, pilots, scramble,
             qdelay (length, delay: a rotated constellation's cyclic Q delay; both controlled, as "frame" of it and of
             interleave: a block starts here), multilevel (name: config/multilevel,
             args: data bits a frame of symbols; "name" controlled restarts it); carriers (map, args: a header may set
             "map" and "args.<key>"),
             marker (known symbols before each frame: a `word` naming symbols, or `zc` {length, root, shift}; root,
             shift, word controlled per frame), take (all but the symbols at `drop` of every `every` from the frame start,
             dropped; `value` inserted on transmit: P25's status symbols)
    code     fec (name, args: a block code, a convolutional code or check words), interleave, scramble (name, args; length: frames of that many bits from
             the first), line (invert, nrzi, nrzm, manchester, thomas), marker (a word before each frame: length, or frames by
             control), words (config/fec/words: check words with offsets or chained parity), diversity
             (unit, step, copies: copies sent apart combined), commutator (name, ways, period, advance, unit: trellis encoders
             taking the symbols in turn; marker's "restore": the word the channel does not carry, put back), take
             (every, count, first, fill: some items of every block, padding off), surround (transmit only: lead, tail: a
             preamble and an end word round the transmission), uncoded
    link     crc, frame (HDLC), header (fields, crc, fcs, payload; select: the frames with those field values; where, values: those an
             expression holds for; publish:
             "failed", "payload": rpps.link.header), packets (rpps.link.packets), delimited (rpps.link.delimited), reassemble (rpps.link.reassemble), gse
             (GSE packets of DVB-S2 data fields: protocols, each PDU a frame), compression (name: config/compression;
             packets decompressed: headers against contexts, payloads), text (name: config/alphabet; end, max, unshift:
             characters as text)
    antennas sync ports (map, ports), port_training (layouts), spatial (method mrc/zf/mmse, noise); symbol spacetime
             (name, step), layers (name, args), spatial_demap (constellation, layers, noise), carriers (map, ports);
             "per_channel": true on any step runs its single-channel operators on each channel (receive antennas, ports)
"""
from . import _core, _cpm, _search, _signal, _spatial, _sync, _transform, _try, _vestigial  # (each registers its kinds on import)
from ._core import (
                    DECODE,
                    ENCODE,
                    METHODS,
                    REGISTRY,
                    STAGE,
                    Key,
                    Step,
                    build,
                    context,
                    declare,
                    kinds,
                    methods,
                    register_step,
                    register_sync_method,
                    step_keys,
)

_core.MERGED.update(METHODS) # (a kind with methods takes its settings from defaults and overrides too)
from ._core import code_kind, timing_for, tuned, word_name
from ._describe import markdown as reference
from ._describe import text as describe
from ._sync import frame_words, split_word
from ._transform import constellation

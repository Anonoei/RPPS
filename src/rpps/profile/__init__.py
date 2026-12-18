"""Profiles: a whole signal as one config file, in receive order, both directions

    p = rp.profile.load("ieee802154/2450", sps=4)
    wave = p.tx()(rp.Data(payload))             # transmit: the transforms inverted, in reverse order
    bits = p.rx()(wave)                          # receive: every step as written
    bits = p.rx(start=rp.Rep.SYMBOLS)(symbols)   # a source that gives timed symbols: the steps before are skipped

A profile is `config/profile/<family>/<mode>.json`: operators, order, parameters. Writing one needs no code; the guide
"Profiles" walks through one, and `python -m rpps steps` lists every step kind and sync method.

## What a definition does

`rp.profile.chart("gsm/downlink")` (`python -m rpps graph`) builds a profile and shows what it needs and does: params,
sample rate and bandwidth, the steps and branches in receive order with the definitions each reads (and theirs), which
header drives which step, the messages it gives, and the definitions that extend it or name it; as a tree, a Mermaid
flowchart or an HTML page. Any definition can be charted by its path (`fec/block/rs/204_188`).

## Whether it is right

`rp.profile.check("mine/mode", loopback=True)` (`python -m rpps check`) loads every variant, lists every failed step and
unused key at once, and can transmit random data and receive it, saying how far it got.

A profile that finds nothing is run by `rp.profile.trace("mine/mode", x, Fs=...)` (`python -m rpps trace mine/mode capture.cf32
--fs ...`, or `--loopback` for its own transmission): the profile up to each step in turn, how much each gave, and the first
that gave nothing. `until="step"` keeps what that step gave (`Trace.out`).

## One list of steps, in receive order

A transform step names a pair, runs as written on receive and inverted, in reverse, on transmit; a sync step is skipped on
transmit. Profiles take `params` like any definition; `defaults` holds sync methods and loop settings. A step that loads a
definition names its kind and reference as the loaders take them: `{"code": "fec", "name": "k7_171_133/3_4"}`,
`{"symbol": "constellation", "name": "psk/qpsk"}`. The kinds are in `rpps.profile.steps`; how a wave step pairs on
receive and transmit is in `rpps.wave`.

## What else a profile can say

| Feature | Says | Where |
|---|---|---|
| Written once | `"define"` and `{"$use": name, "$with": {...}}` (fragments of steps or controls, text filled in); `"extends"` (a child inherits them and changes steps by id). Every top-level key: `python -m rpps keys profile` | `rpps._config.spliced`, guide "Definitions" |
| Other profiles' steps; framed symbols | `{"profile": name, "args": {...}}`: that profile's steps and controls stand there (a deframer after a decoder). `{"framed": {...}}`: a sync word every so many symbols as one step | `rpps.profile._compose`, guide "Profiles: framing and signaling" |
| Variants | a param's `"choices"` (each a bundle of fields: `{"param": "modulation.shape"}`), a step's `"when"`; `"from"` (`mod`, `rolloff`, `baud`, `bw`, `cf`): the measured signal picks the choice (blind search, `Decoder`) | `rpps._config.resolve`, guide "Definitions" |
| Header-driven control | `"controls"`: a header's fields drive other steps' parameters from a position on, without losing lock | `rpps.profile.control`, `rpps.base.control`, `rpps.profile.runner` |
| Load arguments, seeds | a control sets any argument of a definition a step loads (`args.<key>`, `params.<key>`), an additive scrambler's `offset` and `seed` | `rpps.profile.control`, `rpps.code.scram` |
| Overlapping frames | a frame sync's `"overlap"`: a sync word inside a frame starts a frame of its own (TDMA slots sharing a stream) | `rpps.sync.FrameSync` |
| Bursts | `{"sync": "burst"}`: the steps after it are built anew for every burst (a branch step at the end too: receive; its controls entry's `"params"`: loaded with the burst's own parameters); transmitting places bursts on one stream (`gap_s`, `at=`, `ramp_s`, `freq=`, `hop`); `carriers`: bursts on many carriers, `plan`: placed in a burst time plan (each burst's fields drive its steps, its messages carry them; transmitting, the plan places them) | `rpps.profile.burst`, `rpps.sync.Burst`, `rpps.sync.BurstTx`, `rpps.sync.Bursts`, `rpps.plan` |
| Patterns anywhere in time and frequency; spreading codes | `{"sync": "find_pattern"}`: a block per detection of a pattern definition (frequency, drift), the steps after it per detection, as bursts (their fields drive controls; messages carry them as `detection`); transmitting frames each burst with the pattern. `{"sync": "track_code"}`: a continuous code found, tracked and despread | `rpps.sync.PatternSearch`, `rpps.sync.PatternTrack`, `rpps.sequence.pattern` |
| Preambles | `{"sync": "preamble"}` after a burst step: by repetition or a waveform the profile makes from its `word`; `"attach": true` sends it on transmit | `rpps.sync.Preamble` |
| Chosen branches | `{"branch": ..., "from": "mod", "branches": {...}}`: a param picking the branch whose steps stand there | `rpps._config.chosen_branches` |
| Branches transmitted | the branch step's frame: `rp.profile.load("p25/tsdu").tx()` sends frames of {branch: bits}, placed by `take` and `select`, driven by the controls, its `known` regions (a sync step's word) where no branch reads; `"tx"` for what a receiver can't say (a plan, a modulator) | `rpps.profile.branch_tx`, `rpps.profile.branch` |
| Branches | a last `{"branch": ...}` step fans the chain out; a header in one branch drives the branches after it, `frame` makes them read whole frames, `take` only parts of each (a code split around a sync word, or the ranges a header signaled), `select` only the frames a trunk step's or an earlier branch's step's fields accept, and the branch step's own `controls` entry gives each frame's length | `rpps.profile.branch` |
| Params found at acquisition | `"detect"`: candidate values of params (an FFT size and guard) tried on the first samples, the one that checks out taken, others learned from its signaling. A blind search leaves them to it, one candidate (`rp.profile.variants`); `"identify": false` on a profile another covers keeps it out of the search. Limits: one input sample rate and `sps` for every candidate, one `controls` for all, and a `Decoder` pins a param a `"from"` measures, which is then not searched | `rpps.profile.detect` |
| Parallel region | `"parallel": "<step id>"`: the per-frame rest of the chain on threads or processes | `rpps.parallel`, `rpps.profile.parallel` |
| Messages | every frame is also a `Message` (kind, fields, payload, `crc_ok`, where it starts), from `runner.take_messages()` | `rpps.profile.message` |
| Only some kinds | `profile.kinds()`, `profile.rx(kinds={"pbch"})`: hands out only those and builds only the steps they need (`profile.needed`) | `rpps.profile.profile` |
| Captures | `"capture"`: each message kind as a packet of a link type, for Wireshark (pcapng) and interfaces, and back to transmit (`Encoder`) | `rpps.link.capture`, `rpps.source.pcap`, `rpps.source.tun`, `rpps.profile.encoder` |
| Continuous transmit | a transmitter that never stops: the profile's idle (flags) when no packet waits, each packet put into the stream (`Encoder(continuous=True)`, `ContinuousTx`, `rpps tx --continuous`) | `rpps.profile.continuous`, `rpps.profile.idle` |
| Testing a receiver | frames with fields forced or a wrong check (`fuzz.variants`, `Encoder.single`), and replies by rules to what is received (`Responder`) | `rpps.profile.fuzz`, `rpps.profile.reply` |
| Requirements | `"requires"`: `baud`, `Fs`, `bw`, `min_samples`, `input`, `from_cf` as expressions, `band` and `channels`, evaluated when asked | `rpps.profile.catalogue` (`fits`, `candidates`: what a measured signal can be), `rpps.profile.Decoder` |

**Sources that start later in the chain:** the runner skips every receive step before what the source gives
(`Source.REP`, `APPLIED`): timed symbols with the carrier on skip signal, wave and timing; a BBFRAME stream skips
everything through code.

**Messages** come from a step that knows where a frame starts and whether it checked out
(`rp.base.control.emit(meta, op, kind, fields, bits, ok, at)`: link headers, failed frames too, the HDLC frame step, the
DVB-S2 PL header, the LTE and NR channels). A run of fixed-size frames with no step of their own (TS packets after DVB-S's
RS) is cut by the runner from a step's `"message"`: `{"kind": "packet", "bits": 1504, "check": true, "fields": [...]}`
(`"bits": {"calc": "length"}`: a size the step's settings and controlled parameters say).
The runner places each message through the maps of the steps before it and hands it out once; burst and branch runners
place their children's in the outer stream.

**Only some kinds:** a branch none of whose steps is needed is not built, and a chain ends at its last needed step, so
the runner's output is that step's (DVB-S2's `pls` alone: no descrambling, LDPC or BCH). LTE's PDSCH needs the PDCCH,
which needs the PCFICH, which needs the PBCH. A kind the profile doesn't give is a ConfigError.
"""
from . import fuzz
from ._chart import Chart, chart, file_name, first_sentence, parents, split_ref
from ._check import Check, check
from ._check import send as loopback_blocks
from ._compare import Comparison, compare
from ._layout import layout
from ._schema import keys_text, schema, title
from ._trace import Trace, trace
from .catalogue import ProfileInfo, candidates, catalogue, channels, fits, info, lineage, matched, rolloffs, unreachable, variants
from .continuous import ContinuousTx
from .control import Table, table
from .decoder import Decoder
from .describe import summary
from .detect import DetectRunner
from .encoder import Encoder
from .message import Message, packets
from .parallel import Region
from .profile import Profile, load, ls
from .receive import Receiver
from .reply import Responder
from .runner import Runner
from .steps import Step
from .supervise import Supervisor

# Profiles: framing and signalling

The parts a profile is built from beyond a plain receive chain: sync words and preambles, OFDM maps, headers that
drive other steps, branches, burst plans and messages in pieces. Read [Profiles](profiles.md) first;
[Profile steps](../api/steps.md) lists every step's keys.

## A unique word before each frame

A word the modem sends ahead of each block of coded bits (a sync marker, a unique word) is a `sequence` of type word,
of any width: 100 bytes are 200 hex digits.

```json
{"type": "word", "word": "0x1acffc1d...", "bits": 800, "order": "msb"}
```

There are two places to find it, both after demodulation and before the FEC:

- **Among bits:** `{"sync": "find_word", "word": "<word>", "length": <bits after it>, "polarity": true, "errors": 40}`
  after the symbol mapping. The word is taken off on receive and put before each frame on transmit; `"keep": true` leaves
  it in the frame, and `"insert": false` is for a word some other step transmits. Without `length` a frame runs to the
  next word, or to where a header's control says. `errors` is how many of the word's bits may be wrong (`{"param": ...}`
  works too), and `polarity` matches the inverted word too. Use this when the carrier leaves no ambiguity, or only an
  inversion (BPSK).
- **Among symbols:** `{"sync": "find_word", "word": "<word>", "threshold": 0.3}` before the symbol mapping. The profile
  maps the word to symbols through its own steps, and the match measures the word's phase, so a QPSK or 8PSK carrier
  left a quarter turn off is put right by the word. Its tolerance is the normalised correlation `threshold`: random
  data correlates about 1/sqrt(symbols), 0.05 for a 400-symbol word.

How many errors to allow: as many as the word's own bit errors need, but no more than random bits could match.
`rp.sync.word_errors` gives the second bound: the most errors a match may have while random bits stay under a
false-alarm rate over the places searched. A long word can tolerate a lot:

```python
import rpps as rp
assert rp.sync.word_errors(800, 1e-9) == 314                  # 100 bytes: 314 wrong bits still can't be chance
assert rp.sync.word_errors(32, 1e-3, positions=8160) == 1     # a 32-bit ASM searched over a CCSDS frame
```

The first bound is the word's own bit errors: a rule too strict misses it. `rp.sync.solve_word` weighs both at a bit
error rate, for "at most so many bits wrong", "so many bits right in a row" and the two together, and picks the rule that
misses least; a `delimit` step takes them as `errors` and `run`
(`rpps syncword 0x1ACFFC1D --ber 0.02 --places 8160` prints the table):

```python
plan = rp.sync.solve_word(32, ber=0.02, positions=8160)
assert plan.count.errors == 1 and plan.count.miss > 0.13     # the count alone: 13% of words missed
assert plan.best == plan.joint and plan.best.miss < plan.count.miss
assert plan.best.false_alarm < 1e-3
```

For an unknown signal, `rp.analysis.framing.payload.fixed_word(bits)` finds such a word blind among demodulated bits
(bit errors and all). It gives the word, its period, and the bits each frame's copy differs by, with an `errors` to
start from. `rp.analysis.framing.frames.find(symbols)` does the same among symbols.

### The same, said once

Where the word comes every `length` symbols and everything is read with one constellation, a `framed` step stands for the
frame sync, the constellation, the delimiter and the marker, with the lengths worked out:

```json
{"framed": {"constellation": "qpsk", "word": 4175250008, "bits": 32, "length": 8160, "threshold": 0.93, "errors": 3},
 "id": "uw"}
```

`length` counts symbols, the word's included; the next step reads the frame's bits without the word. A word that is known
as symbols is written as their labels instead of `word` and `bits` (`"symbols": [7, 2, 2, 5]`). A word that may start part
way into a symbol, because the framing was laid over bits, takes `"unaligned": true`. Further keys of the frame sync go
under `"frame"` (`{"cfo": "track"}`). The steps it gives are `uw`, `uw.map`, `uw.delimit` and `uw.marker`.

## One profile after another

A deframer that reads decoded bits is a profile of its own, and follows any profile that decodes them:

```json
{"steps": [{"profile": "my/tpc34"},
           {"profile": "my/frame/e1", "id": "e1", "args": {"slot": 3}}]}
```

Each named profile's steps stand in its place, loaded with its `args`, and their controls come with them. A step id both
use becomes `e1.<id>` in the second.

## A preamble that says what follows

A frame sync can look for several words at once and say which it found. Each alternative is named, and the one that
matched is published with the frame as `word`, with its own fields, so `controls` drive the steps after it from a table,
the same way a header's fields do:

- `"words": {"bs_voice": "dmr_bs_voice", ...}`: words given as bits, mapped to symbols by the profile's own steps
  (DMR's eight sync patterns: voice or data, base station or mobile).
- `"zc": {"roots": [25, 29, 34], "length": 63, "shifts": [0]}`: a set of Zadoff-Chu sequences, published with `root`
  and `shift`. One complex sequence alone is a definition of type `zc` named by `"word"`.
- `"before": 54, "length": 132`: the frame starts that many symbols ahead of its word (a sync word in the middle of a
  burst) and is that long; `length` can be driven by a control too.
- Real levels (an FM discriminator's) stay real, and the match's phase is a polarity. `"scale": true` puts the levels
  back where the word's are; `"polarity": false` matches in phase only, for a discriminator whose sense is known, and
  is needed when alternatives are each other inverted (DMR's voice and data patterns).
- Every frame also publishes what its preamble measured: `scale`, `phase`, `cfo` (cycles a symbol, from the phase between
  the word's halves), `esn0` (the frame's symbols over the noise left after the word). `"cfo": true` takes that
  frequency off the frame; `"segments": 4` correlates the word in parts so a carrier that turns across a long word
  doesn't hide it. Offsets past about 1/L cycles a symbol are for a carrier step before.
- `"classify": ["psk/qpsk", "psk/8psk"]`: when the word does not say the modulation, each frame's symbols are scored
  against the candidates and the best published as `modulation`.

On transmit, `{"code": "insert", "zc": {"length": 63, "root": 25}}` puts known symbols before each frame (its `root`,
`shift` or `word` set per frame by a control), and strips them on receive. `{"code": "take", "every": 36,
"drop": [35]}` drops a symbol at those places of every period (P25's status symbols) and puts `value` there on transmit.

```python
--8<-- "examples/zc_modes.py"
```

One frame can hold several codes: a branch step can give each branch only its `take` (item ranges of every frame,
joined) and only the frames its `select` expression accepts, over the fields a trunk step published for that frame.
Frames are a fixed `frame` length, or start where a trunk control drives the branch step's `frame` (a frame sync's
`{"tsdu": {"frame": "frame"}}`) and run to the next. A range's end can be null (to the frame's end), and
`{"ranges": [[64, null]], "unit": 196}` keeps whole groups only: `profile/p25/tsdu` reads one to three TSBKs a frame
that way. `profile/dmr/burst` reads every burst's slot type (Golay (20,8), split around the sync word) and only the
data bursts' BPTC payload:

```json
{"branch": "burst", "frame": 264,
 "take": {"slot": [[98, 108], [156, 166]], "data": [[0, 98], [166, 264]]},
 "select": {"data": {"step": "fs", "when": "word == 'bs_data' or word == 'ms_data'"}},
 "branches": {"slot": [...], "data": [...]}}
```

## OFDM systems

An OFDM signal is a resource map (config/ofdm, `rp.symbol.load_map`; the format is in the `rpps.symbol.resource`
docstring): FFT size and prefixes, the active carriers, and which cell of which symbol is data, a pilot, a preamble,
reserved or empty, with the known cells' values. A profile names it in each step that reads it:

| Step | Does |
| --- | --- |
| `{"sync": "ofdm", "n_fft", "n_cp"}` | symbol timing and the fraction of a subcarrier of carrier offset, from the cyclic prefix |
| `{"wave": "ofdm", "map"}` | the prefix off and the FFT (`back`: the window that many samples early); transmitting, the IFFT and prefix |
| `{"sync": "ofdm", "method": "pilots", "map"}` | whole subcarriers of offset and the pilot pattern's phase |
| `{"sync": "ofdm", "method": "frame", "map"}` | before the FFT: frames found by a known symbol (a phase reference), the offset taken off |
| `{"sync": "preamble", "map", "symbols"}` | in a burst: timing (and with `repeat`, offset) from the map's preamble symbols |
| `{"sync": "equalize", "method": "pilots", "map"}` | the channel from pilots or a preamble taken off, each cell weighted by \|H\|^2 for the demapper |
| `{"symbol": "carriers", "map"}` | carrier values <-> data symbols, in time or frequency differential where the map says |

Rates a header sets are driven as any (`controls`); a burst's steps may end in branches (a header branch driving a data
branch); a scrambler whose seed is not told reads it from the zeros that open each frame (`"recover"` on a `code scramble`
step).

Several receive antennas are a block (n, antennas) ([`rpps.base`](../api/base.md), Several channels): `"per_channel":
true` runs a step on each, `{"sync": "ports", "map", "ports"}` estimates every transmit port's channel from per-port
maps, `{"symbol": "carriers"}` takes the data cells, and `{"sync": "spatial"}`, `{"symbol": "spacetime"}`,
`{"symbol": "layers"}` and `{"symbol": "spatial_demap"}` detect. A burst's preamble is found over all antennas at once
(`ieee80211n/ht_mixed` with `antennas` set reads up to four streams).

The shipped `ieee80211a/ofdm`, `dvbt/native` and `dab/mode1` (DAB+, [its sub-channel found by the
FIC](#signalling-that-places-what-follows)), transmitted and received:

```python
--8<-- "examples/ofdm_links.py"
```

## What a header can set

`"controls"` maps a header's fields to parameters of other steps, each from the position they apply to. A step lists
the parameters it takes (`name`, `length`, an additive scrambler's `offset` and `seed`...); a step that loads a
definition also takes any argument of that load as `args.<key>` (`params.<key>` for a constellation), a `"calc"`
included. A new value builds the step again from there; the same value again changes nothing.

- **Load arguments:** `{"scr": {"args.channel": "channel"}}`. The step's own `"args"` hold until a header says
  otherwise. A value the definition refuses is reported as `"refused"` and the step stays as it was.
- **A scrambler's offset:** where in its sequence a frame starts, `{"scr": {"offset": {"calc": "slot*360"}}}`.
- **A scrambler's seed:** the register's start, `{"scr": {"seed": {"calc": "(system << 12) + colour"}}}`, from any
  header before it, also one in an earlier branch. Given alone to a scrambler with frames of its own (`length`,
  `period`), it holds from the next frame; with an offset or a frame start, from there. A sequence of several
  components names the one the seed starts: `"seed_component": 1`.

```python
import numpy as np
import rpps as rp

profile = rp.profile.Profile("demo/whitened", {
    "steps": [{"code": "uncoded", "id": "frame"},
              {"code": "scramble", "id": "white", "name": "additive/ble_whiten", "args": {"channel": 37}}],
    "controls": {"frame": {"schedule": [{"channel": 38}], "drive": {"white": {"args.channel": "channel"}}}}})
bits = np.zeros(64, bool)
sent = profile.tx()(rp.Data(bits))
channel38 = rp.code.scram.load("additive/ble_whiten", channel=38)
assert np.array_equal(np.asarray(sent.data).astype(bool), channel38.encode(bits))
```

A branch can take its frames by what a header in an earlier branch read (a slot type, a link information channel that
says voice or data). With `"fresh"`, only a frame whose own header read is taken:

```json
{"branch": "slots", "frame": 180,
 "take": {"info": [[0, 30]], "voice": [[30, 180]]},
 "select": {"voice": {"step": "lich", "when": "usage == 1", "fresh": true}},
 "branches": {"info": [...], "voice": [...]}}
```

A header that is all its branch takes of a frame still drives the later branches for the rest of that frame.

## Parameters found at acquisition

An FFT size, a guard interval or a resource map shapes the whole chain, so no header can change it mid-stream.
`"detect"` finds such params once: every combination of their choices is tried on the first window of samples, the one
whose messages check out is taken, and its receiver starts at that window's first sample ([the
rules](../api/profile.md)). `"learn"` also takes params from the signalling the probe read. A param given to `load` is
not searched. `dvbt/auto`, `dvbt2/auto`, `isdbt/auto`, `dab/auto` and `drm/am` find themselves this way:

```python
import rpps as rp

rx = rp.profile.load("dvbt/auto").rx()              # mode and guard found, constellation and rate from the TPS
assert isinstance(rx, rp.profile.DetectRunner) and rx.found is None
known = rp.profile.load("dvbt/auto", mode="8k", guard="1/4", constellation="64qam", rate="2/3").rx()
assert not isinstance(known, rp.profile.DetectRunner)
```

A call of such a receiver gives a list (the outputs of the chosen chain, empty while it searches); `found` holds the
params in use.

## Signalling that places what follows

Where a header says which items are whose (a multiplex's sub-channel, a physical layer pipe), a branch's `take` names
the step that read it and works its ranges out frame by frame, `{"calc"}` expressions over that step's fields (and a
table's row, and constants under `"values"`); `"delay": 1` is signalling that describes the next frame:

```json
{"branch": "channels", "frame": {"param": "mode.items"},
 "take": {"fic": [[0, 9216]],
          "msc": {"step": "subchannel", "table": "dab/uep",
                  "ranges": [{"count": 4,
                              "range": [{"calc": "9216 + i*55296 + start*64"},
                                        {"calc": "9216 + i*55296 + (start + (size if long else cus))*64"}]}]}},
 "branches": {"fic": [...], "msc": [...]}}
```

### Transmitting frames

A branch step describes the whole frame, so it also transmits. A call sends frames, each `{branch: bits}`; the fields,
`{step id: {field: value}}`, are the headers' as sent and what the receiver's sync steps would say of the frame, which
`select` reads to know the frame's branches. `take` places each branch's items, the controls drive the steps as they do
on receive, and `known` puts in what no branch reads: DMR's sync word, `{"range": [108, 156], "sequence": {"step":
"fs"}}`, the frame sync's word for the frame. `unit` counts the frame in symbols where the receiver reads samples,
`points` sends known bits as symbols, and `transmit_only` names branches a receiver doesn't read (a repeater's CACH).
What a receiver can't say goes in `"tx"`: a plan of frames, fields worked out from the data, a modulator where the
receiver reads an approximation ([`rpps.profile.branch_tx`](../api/profile.md)):

```python
import numpy as np
import rpps as rp

tx = rp.profile.load("dmr/burst").tx()
info = bytes(range(12))
wave = tx({"slot": b"", "data": b""},
          fields={"fs": {"word": "bs_data"}, "slot_type": {"cc": 5, "dt": 3}, "info": {"info": info}}, rate=4800)
end = tx.flush()
assert wave.meta.Fs == 48000 and len(wave) + len(end) >= 132*10
```

A profile with a branch step can transmit (`rpps trace` says whether one does): `rpps tx` and `rp.profile.Encoder`
send each packet as a frame of its kind's branch (`--field fs.word=bs_data`).

A frame whose ranges are unknown or don't fit is not read, and reported (`stream.control.reports`, `"take"`). What else
signalling needs ([`rpps.profile.branch`](../api/profile.md), `rpps.profile.control`, `rpps.link.header`):

| Need | Write |
|---|---|
| signalling repeated every frame drives codes only when it changes | `"on_change": true` in the controls entry |
| each frame's length in the branch's own steps | a controls entry keyed by the branch step's id: `"items"`, `"frame"` |
| "else": the frames whose header did not read | `"publish": ["failed"]` on the header, `select` `"not ok"`, `"fresh"` |
| fields carried in the payload, once its check has passed | `"publish": ["payload"]` on the header |
| records among many (the wanted sub-channel's) | `{"link": "packets"}` to cut them, `idle` on a param or a header's `select` |
| a frame cut where its header lists, each piece checked | `{"link": "packets", "cuts": [...], "check": ...}` |
| a superframe found by its header's check word | `{"sync": "find_period", "check": {"crc", "over", "field"}, "stride"}` |
| addresses that skip the signalling cells | `"within"` in the `take`: the address space the ranges count in |
| a size from one header, a place from another | `"step"`: a list |
| the whole frame read with what its first symbols said | `"at": "frame"` in the controls entry |

`dvbt2/base` is a longer one: L1-pre places and sizes L1-post, which places the pipe and picks its interleavers,
constellation and codes. `dab/mode1` is made this way: `service` or `subch` picks the sub-channel from the FIC, and DAB+ audio super frames are
cut into access units:

```python
# docs: skip
import rpps as rp

rx = rp.profile.load("dab/mode1", service=0xC221).rx()
for block in source(65536):
    rx(block)
    for m in rx.take_messages():
        if m.kind == "au" and m.crc_ok:
            decoder.feed(m.payload)
```

## Time slots that share a stream

A frame sync with a fixed `length` passes over a sync word inside a frame. With `"overlap": true` each sync word
starts a frame of its own, so in a two-slot TDMA a frame that runs over several bursts of its slot (and the other
slot's between them) leaves the other slot's sync words to start theirs. The frames come out whole, one after another,
and `word` (with `select`) says which slot each is:

```python
import numpy as np
import rpps as rp

rng = np.random.default_rng(0)
words = {slot: np.exp(2j*np.pi*rng.integers(0, 4, 24)/4) for slot in ("one", "two")}
bursts = [np.concatenate((words[("one", "two")[i % 2]], np.exp(2j*np.pi*rng.integers(0, 4, 40)/4))) for i in range(6)]
x = rp.Data(np.concatenate(bursts).astype(np.complex64), flush=True)
frames = x + rp.sync.FrameSync(words, length=192, overlap=True, threshold=0.8)
assert len(frames) == 192*4 + 128 + 64   # a frame at every burst; the last two cut off by the end
```

## Burst time plans

A TDMA or MF-TDMA network's terminals send bursts in timeslots of a repeating plan: superframes of frames, each frame a
grid of carriers and timeslots, each slot a burst type, and which terminal has which slot. A burst step that knows the
carriers cuts each burst on its own carrier, and with a plan names its place:

- `{"sync": "burst", "carriers": [{"freq", "width", "rate"}, ...], "sps": 4}`: bursts on many carriers of one wideband
  capture, each carrier brought to baseband at `sps` samples a symbol (`rp.sync.Bursts`). Each burst's fields
  (`carrier`, `freq`, `start`) reach the steps after it; its type comes from its unique word (a frame sync with
  `words`), its length and code from a table keyed on the word.
- `"plan": "<name>"` (or `control(plan=...)`): each burst is placed in the plan (`superframe`, `frame`, `slot`,
  `tx_type`, `assignment`), and its decoded messages carry those under `fields["burst"]`. The plan's time in the capture
  (its origin) is given, or found: the bursts vote for it, and their unique words keep it there (the clock is tracked).
  `"by": "plan"` cuts every slot the plan gives, whether its energy shows or not.
- Transmitting, the plan places each burst: `tx(data, fields={"superframe", "frame", "slot"})`.
- When a burst's type changes more than a few parameters (its layout, unique word, code and lengths together), the
  burst step's controls entry loads the steps after it for each burst: `"controls": {"burst": {"params": {"waveform":
  "waveform"}}}` (`dvbrcs2/return`).

A plan (`rpps.plan`) comes from where the network keeps it:

- **Over the air.** DVB-RCS2's hub broadcasts it in its forward link: SCT, FCT2, BCT and TBTP2 tables in GSE packets,
  and the network clock (NCR). `profile/dvbrcs2/forward` reads them and `rp.plan.builder("dvbrcs2/forward")` makes the
  plan and the clock of its messages. The builder is a definition too (`config/plan/builder/dvbrcs2/forward.json`): which
  tables, how their fields map onto the plan model both ways, and how the clock references pair with frame starts.
- **A definition**, `config/plan/<family>/<name>.json`, in the same model: a standard's fixed structure, a test. A
  sequence's `hop` moves its frames from channel to channel (an expression); a
  frame's `repeat` and `every` make a train of bursts.
- **From what the senders reserve**, where each transmission says which slots its sender will use next (a
  self-organising TDMA): `b = rp.plan.builder("ais/sotdma")`, `b.feed(message, Fs)` for each message of the channel,
  and `b.plan` has the reserved slots, each under its station.
- **Learned from the bursts**, when the forward link is not heard: `rp.analysis.burst.learn_plan(bursts)` finds
  the BTU, the frame and the slots, and saves a definition (`.save(name, dir)`). A network that hops is learned as
  its dwell and a `hop` over the channels in the order it visits them.

Whether a plan, from anywhere, explains the bursts: `rp.analysis.burst.check_plan(plan, bursts)` fits its origin
and clock to them and puts each in a slot of its carrier (in a slot of its kind, another kind's, overrunning it, or
in none), and `rp.viz.bursts(None, check, fold=True)` draws a raster of superframes, one a row: a right plan keeps the
bursts inside its slots' columns, a wrong frame slants them, a wrong BTU puts them across the columns' edges.
`rp.viz.burst_timing` draws each burst's start error against time, and `rp.viz.plan_evidence` what learn_plan chose its
BTU and frame on (or, from the `NoPlan` it raises, why every period was passed over).

```python
--8<-- "examples/mftdma.py"
```

## Messages across frames

Some messages are sent in pieces, each in a frame (or a codeword) of its own. A `{"link": "reassemble"}` step joins
them: it reads each fragment's header (`fields`, or `params` a header step before it drives) and the definition says
how messages are told apart:

| A fragment says | Keys | Such as |
|---|---|---|
| first and last | `first`, `last` | begin and end flags; `end` for a fragment that closes a message without being part of it |
| that it starts one | `first`, `end`, `unit` | paging: from an address word to the next address or idle word |
| its number and how many | `index`, `segments`, `order` | numbered fragments, counting up or down; `"order": "any"` for a message sent round and round |
| the message's length | `length` | a size in the first fragment |

`channel` and `count` keep streams apart and notice losses (as `{"link": "packets"}` does), `check` is a CRC over the
joined message, `decoder` and `failed` say what a codeword the FEC could not decode does. A message comes out of
`take_messages()` at the place of its first fragment, goes into a capture as any other, and is published for a header
step after it ({"frame", "message_bits"}). A lost, repeated or misplaced fragment drops only its own message, counted in
`stream.est[<id>]`. The step needs frames from a control (`"frame"`, `"length"`) and is receive only; every key is in
[`rpps.link`](../api/link.md) (`rpps.link.reassemble`).

`pocsag/paging` is made this way: each batch a frame, its codewords the fragments.

```json
{"link": "reassemble", "id": "page", "unit": 21,
 "fields": [{"name": "flag", "bits": 1}, {"name": "code", "bits": 20}],
 "data": {"from": "1", "bits": "20*flag"},
 "first": "flag == 0", "end": "flag == 0 and code == 1003832",
 "set": {"address": "8*(code >> 2) + slot//2", "function": "code & 3"},
 "decoder": "bch/pocsag", "failed": "keep"}
```

```
python -m rpps rx pocsag/paging channel.cf32 --fs 38400 --param bit_rate=1200
```

The step on bits of your own: two numbered fragments of 40 bits in one frame, the second sent first.

```python
import numpy as np
import rpps as rp
from rpps.link.reassemble import Reassemble

join = Reassemble({"unit": 40, "fields": [{"name": "i", "bits": 4}, {"name": "n", "bits": 4}],
                   "index": "i", "segments": "n", "order": "any"})
sent = bytes([0x12]) + b"ages" + bytes([0x02]) + b"mess"
join.control(frame=0)
out = rp.Data(np.unpackbits(np.frombuffer(sent, np.uint8)).astype(bool), Fs=1e3, sps=1, flush=True) / join
assert np.packbits(out.data).tobytes() == b"messages"
```

## Characters, check words and keying

Slow telegraphy and broadcast data need few steps of their own, each generic and set by definitions:

| Step | Does | Used by |
|---|---|---|
| `{"sync": "startstop", "data": 5, "stop": 1.5, "mark": 1}` | asynchronous characters from a discriminator's levels, each on its own start edge (`rpps.sync.StartStop`) | `rtty/ita2` |
| `{"sync": "timing", "method": "runs", "unit": [0.025, 0.2]}` | on-off keying redrawn on its dot grid, the dot estimated from the run lengths (`rpps.sync.RunTiming`) | `morse/ook` |
| `{"sync": "find_period", "check": {...}}` | block boundaries found by validity: a code's parity and offset words, a constant weight, a unit repeated further on, the majority of copies (`rpps.sync.checks`) | `rds/groups`, `gps/lnav`, `sitor/b` |
| `{"code": "fec", "name": "rds"}` | check words whose parity may follow the word before, offset words in a cycle (config/fec/words, `rpps.code.words`) | `rds/groups`, `gps/lnav` |
| `{"code": "diversity", "unit": 7, "step": 2, "copies": [0, 5], "weight": 4}` | copies sent apart, combined (`rpps.code.Diversity`) | `sitor/b` |
| `{"link": "text", "name": "ita2"}` | characters by an alphabet (config/alphabet), text in messages (`rpps.link.text`) | `rtty/ita2`, `psk31/bpsk`, `morse/ook`, `sitor/b` |

```python
import rpps as rp

tx = rp.profile.load("rtty/ita2").tx()
air = tx(rp.Data(b"CQ CQ DE TEST\r\n", Fs=45.45, sps=1, flush=True))
rx = rp.profile.load("rtty/ita2").rx()
rx(rp.Data(air.data, Fs=air.Fs, flush=True))
assert [m.fields["text"] for m in rx.take_messages()] == ["CQ CQ DE TEST\r\n"]
```

A check that `align` takes may read past its period (`{"same": [35], "bits": 7}`: the character again five places on);
with a cycle (RDS's offsets A, B, C, D) the phase of the cycle is found too, and `"start": "pattern"` keeps whole
cycles, so a decoder after it counts words from its first bit. A sum of character values mod N, a message check of some
of these systems, is a `crc` definition: `{"type": "checksum", "algorithm": "sum", "width": 8, "modulus": N}`.

## Measured choices
In a profile, a param that says `"from"` takes the choice the signal measures as, and a branch step that says it takes
one branch:
```json
"params": {
  "modulation": {
    "default": "qpsk",
    "from": "mod",
    "choices": {
      "qpsk": {"constellation": "psk/qpsk"},
      "8psk": {"constellation": "psk/8psk"}
    }
  },
  "rolloff": {
    "default": "0p35",
    "from": "rolloff",
    "choices": {
      "0p35": {"pulse": "rrc/0p35"},
      "0p20": {"pulse": "rrc/0p20"}
    }
  }
},
"steps": [
  {"wave": "shape", "pulse": {"param": "rolloff.pulse"}, "sps": 4},
  {"sync": "timing"},
  {"symbol": "constellation", "name": {"param": "modulation.constellation"}},
  {
    "branch": "coding",
    "from": "baud",
    "default": "1000000",
    "branches": {
      "1000000": [{"code": "fec", "name": "k7_171_133/1_2"}],
      "2000000": [{"code": "fec", "name": "k7_171_133/3_4"}]
    }
  }
]
```

| `"from"` | Measured | A choice is compared by | Picks |
|---|---|---|---|
| `mod` | the modulation | `mod`, else `constellation` | the same constellation (`"8psk"` is `"psk/8psk"`) |
| `rolloff` | the pulse's roll-off | `rolloff`, else `pulse` (`"rrc/0p20"` is 0.20) | the nearest |
| `baud` | the symbol rate | `baud` | the nearest, within 5% |
| `bw` | the signal's width [Hz] | `bw` | the nearest, within 5% |
| `cf` | its carrier [Hz] | `cf` | the nearest, within 5% |

A choice with none of those fields is compared by its name (`"9600"`, `"0p20"`).

**A param with `"reach": true`** is a range of carrier offsets the profile searches by its own sync signals (a cell
search). A blind search that found no sync in a candidate's channel runs it again with the param as wide as the channel
leaves room about the box, at most `settings.framed.REACH`: where a signal's sync is sparse in time (an NR cell's SS/PBCH
block), the survey's box is a fragment of it and its centre is off by more than the default.

**A branch with `"from"`** is a param of the branch's name whose choices are its branches: `load(name, coding="2000000")`
sets it, and a search tries it like any other. The chosen branch's steps stand where the branch step is, so steps may
follow it and a branch may be empty. It takes `"default"` (the first branch where not said), `"identify"`, `"comment"`
and `"when"`. A [branch step without `"from"`](#signalling-that-places-what-follows) is another thing: it runs every branch and ends the chain.

**Who picks.** A blind search tries the one choice picked; where nothing matches, or that was not measured, it tries
them all. `rp.profile.Decoder` takes `bw`, `cf` and `baud` as it is given them, and measures the modulation, the roll-off
and a rate not given before it builds the receiver; where nothing matches it takes the default, as it does for a width
or carrier it is not told. A value you give always wins. `load(...).rx()` and transmitting use the defaults.
`rp.profile.matched(name, {"mod": "8psk", "rolloff": 0.23})` says what a measurement would pick.

The roll-off is read off the pulse's shape (`rp.sync.rolloff.fit_rolloff`), among the ones the profile lists. A filter
that cuts into the signal's edges removes what tells roll-offs apart: a high one then reads as a lower one.

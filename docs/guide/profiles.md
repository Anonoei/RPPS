# Profiles: a known signal

A profile is one JSON file that describes a whole signal in both directions: its steps in receive order (filters, sync,
pulse, modulation, codes, framing) and the parameters a header may change along the way. When a signal has a profile,
use it instead of chaining operators by hand: the header-driven changes (lengths, rates, modulations) are wired up.

```
python -m rpps ls profile                 # the shipped profiles
python -m rpps show profile/ble/adv       # one, with its parents applied
python -m rpps graph ble/adv              # what it needs and does, as a flow chart
python -m rpps steps                      # the step kinds and sync methods a profile can name
python -m rpps steps sync timing          # the keys a kind and its methods take
python -m rpps rx ble/adv capture.cf32 --fs 4e6 --param channel=38
python -m rpps tx ble/adv out.cf32 --rate 1e6 --random 20 --packet 20 --param channel=38 --field type=2
```

## What a profile does
`python -m rpps graph <profile>` (`rp.profile.chart`) builds a profile and charts it: the params and their choices, the
sample rate and bandwidth it needs, its steps and branches in receive order with the definitions each reads (and those
read), the frames a branch takes, which header drives which step, the messages it gives, and the definitions that extend
it or name it. `--mermaid` gives a diagram for a Markdown page, `--html FILE` a page whose definitions open on a click,
`--json` the data; `--param` charts a variant. Any definition charts by its path (`fec/block/rs/204_188`).
Every shipped profile's chart is on the site: [Shipped profiles](../profiles/index.md).
```python
import rpps as rp

c = rp.profile.chart("gsm/downlink")
print(c.text())                                     # the tree the command prints
assert c.data["requires"]["bw"] == 200e3
assert [b["name"] for b in c.data["steps"][-1]["branches"]] == ["sch", "ccch"]
diagram, page = c.mermaid(), c.html()
```

## Transmit and receive

```python
--8<-- "examples/profile_loopback.py"
```

## Testing a receiver

For equipment you own or may test: frames made wrong on purpose (`rp.profile.fuzz`), and a station that answers
(`rp.profile.Responder`, its rules in `rpps.profile.reply`).

```
python -m rpps tx zwave/r2 --device hackrf --cf 908.4M --gain 0.1 --rate 40e3 --random 12 \
    --sweep header_type=all --fuzz 200 --seed 1 --log sent.jsonl     # each frame logged before it goes out
python -m rpps reply zwave/r2 ack.json --device uhd --fs 320k --cf 908.4M --rate 40e3     # a full-duplex radio
```

```python
--8<-- "examples/testing_receivers.py"
```

A reply is sent as soon as it is made, after the whole frame (and a burst profile's `gap_s` of quiet) has arrived.
Host work is a few milliseconds; the radio's own buffering comes on top, so a standard's turnaround of microseconds
(802.15.4, BLE) is not met this way. `--delay SECONDS` (with `--device`) sends the reply at a time instead: its first
sample leaves that long after the received frame began, by pysdrlib's timed transmit (`start_tx(at=)`, on radios that
have `caps.timed_tx`; others start by the computer's clock). A delay already past sends at once and marks the line `"late"`.

Transmitting through a pysdrlib server (`--device radiohost/hackrf-0`) needs a server started with `--allow-tx` (pysdrlib 0.10.0
on: without it every radio is hosted as one that only receives).

## Checking one

```
python -m rpps check my_config/profile/mine/mode.json --loopback --bytes 200
python -m rpps check my_config/profile/mine/mode.json --air --snr 20   # the loopback over the air too, in blocks
python -m rpps show profile/mine/mode --param mod=16qam        # one variant, its params filled in
```

`rpps check` (`rp.profile.check`) takes a profile's name, any `<resource>/<name>` or a file in a config directory, and
says everything wrong at once: each failed step, each key nothing reads, in every variant the params' choices make. It
lists the steps with the representation each takes and gives, and whether the profile transmits. `--loopback`
transmits random bytes and receives them: how many items each step read (the first that read none is where it stops),
the messages and how many passed their checks, and how much of what was sent came out. It is a smoke test on a clean
signal. `--air` sends it through a pysdrlib air too (`pysdrlib.air`): after quiet of several lengths and once ending with the
signal, read in blocks of 4096 samples, with noise (`--snr`) and the transmitter off frequency (`--offset`), the
carrier drifting (`--drift`), the signal a fraction of a sample late (`--delay`; its noise is then 40 dB down unless
`--snr` says) and the sample clocks apart (`--clock`, ppm) if you ask, or through a channel stage from Python
(`air={"channel": ...}`); a run that finds less than the plain loopback is a warning, as a receiver's output must not
depend on where a signal starts or how the samples are cut. A profile says in `"loopback"` what a transmission of its own takes, which `check` then uses; yours should too:

```json
"loopback": {"params": {"centre": 0}, "bytes": 20, "frames": 3}
```

`params` are those its own output is received with (AX.25's audio `centre` is 0 for complex baseband), `bytes` (or
`bits`) and `frames` how much a send and how many, `data` what it is (`"ts"`: transport packets; `"text"`), `fields`
the header fields sent, and for frames of branches `branches` (each one's bits) and `rate`
([`rp.profile.check`](../api/profile.md)).

```python
import rpps as rp

r = rp.profile.check("ax25/afsk1200", loopback=True)
assert r.ok and r.loopback["recovered"][0] == r.loopback["recovered"][1]
```

### Where a profile loses the signal

```
python -m rpps trace mine/mode --loopback                    # what it transmits itself, read step by step
python -m rpps trace mine/mode capture.cf32 --fs 4e6 --sps 4 # a capture
python -m rpps trace mine/mode --loopback --until delimit --expect 0x475c58cc73345e72
python -m rpps trace mine/mode --loopback --set ac_wave.gate=0.2 --messages 2   # a step key for this run only; the first messages' fields
python -m rpps trace mine/mode --loopback --sweep ac_wave.search=100,200,400    # one run per value (a param or STEP.KEY), the messages each gave
```

`tools/capture.py` writes a test transmitter's samples to a file for these commands; `tools/spec_table.py` reads a table out of a standard's .docx.

`rpps trace` (`rp.profile.trace`) runs the profile up to each step in turn (a profile with branches, LTE or NR, through each branch's steps too, as `pdsch/order_d`: the branch is cut there, the others run whole) and says how much each gave, and the first that gave
nothing: look there, at what the step before it gave. `--until STEP` stops at a step (`Trace.out` is what it gave), and
`--expect` matches that step's bits against bits from the standard's sample data (a string of 0 and 1, or `0x` hexadecimal): an exact
match is a right step, and a near one names what is wrong, *shifted 1 bits*, *inverted*, *expected taken reversed* or *each byte
reversed*. Most first attempts are a bit order, a polarity or an off-by-one; this finds which.

## Writing one

[Profile steps](../api/steps.md) lists every kind and method with the keys it takes; a missing key or a value of the
wrong type is an error naming the step when the profile loads. An editor can complete and check them from a JSON Schema:
`python -m rpps schema -o .vscode/schemas/profile.schema.json` and, in VS Code's settings,

```json
"json.schemas": [{"fileMatch": ["**/config/profile/**/*.json"], "url": "./.vscode/schemas/profile.schema.json"}]
```

(`tools/builder.py -s` writes every resource's schema in a checkout, whose settings name them.)

A profile lives in `config/profile/<family>/<mode>.json` (or your own config directory: [Definitions](definitions.md)).
One list of steps, in receive order: a transform step (wave, symbol, code, link) runs as written on receive and
inverted, in reverse, on transmit; a sync step is skipped on transmit.

```json
{"comment": "IEEE 802.15.4 2.4 GHz O-QPSK", "ref": "IEEE 802.15.4-2020 12",
 "params": {"sps": {"default": 4}},
 "defaults": {"carrier": {"method": "none"}},
 "steps": [
   {"sync": "carrier"},
   {"wave": "stagger", "delay": 0.5},
   {"wave": "shape", "pulse": "halfsine/halfsine", "sps": {"param": "sps"}},
   {"sync": "timing"},
   {"symbol": "keying", "name": "ieee802154_2450", "pair": true}
 ]}
```

builds `rx = carrier + Stagger("i") + halfsine matched + timing + Keying decode` and
`tx = Keying encode + Shape(4, halfsine) + Stagger("q")`. The carrier comes before `Stagger("i")`: a phase offset mixes
I into Q while Q is half a symbol late.

- A step that loads a definition names its kind and reference as the loaders take them:
  `{"code": "conv", "name": "k7_171_133/3_4"}`, `{"code": "interleave", "name": "forney/12_17"}`,
  `{"symbol": "constellation", "name": "psk/qpsk"}`.
- Sync steps name **what** is estimated (`carrier`, `timing`, `equalize`, `frame`) and get the first-class method;
  another is chosen in `defaults`: `{"timing": {"method": "oerder_meyr", "min_symbols": 256, "gate": 0}}`.
- Known symbols are one definition, a layout (`config/layout`, or written inline): `{"sync": "carrier", "method":
  "pilots", "layout": ...}`, `{"symbol": "pilots", "layout": ...}`, and the equalizers that train on it: `equalize`
  `"ls"` with `"layout"` (and `"feedback"`), `"dfe"` before the pilot step, `"mlse"` in place of the pilot and
  constellation steps (it gives channel bits).
- Your own operator is a step by module path, in the category it does: `{"signal": "class", "class": "mypkg.Gain",
  "args": {...}}`. A `signal` or `sync` class is a `Stage` run on receive only; a `wave` class a `Stage` on receive
  and `"tx_class"` the one on transmit; a `symbol`, `code` or `link` class a `Pipe`, decoding on receive and encoding on
  transmit. A class whose `CATEGORY` is another category's is refused.
- Variants of one signal (QPSK or 16QAM, RRC 0.2 or 0.35, a step only some modes have) are params with `"choices"` and
  steps with `"when"`: [Definitions](definitions.md#variants-choices-and-when).
- `"controls"` lets a header's fields drive other steps (DVB-S2's MODCOD, 802.11b's rate): see
  [`rpps.profile.control`](../api/profile.md).
- Bursts, preambles, branches, resource grids and the parallel region are each a step or a key:
  [`rpps.profile`](../api/profile.md) lists them and where each is documented.

### From a standard to a profile

1. **Start from something that works.** `python -m rpps new profile/mine/mode --template gfsk_burst` copies a GFSK packet profile
   (bursts, discriminator, sync word, link header; `--template psk_burst` a QPSK one, `--template ook_burst` an on-off keyed remote or sensor, `--template ofdm_burst` an OFDM one with its
   own resource map `ofdm/template/ofdm_burst`; `rpps ls profile` lists `template/*`) that passes `rpps check --loopback` as it
   is: change its modulation, its sync word and its header one at a time, checking after each. Or `--from` a close profile: a child
   writes only what differs.
2. **Take the standard's sample data first.** Most standards have an appendix of worked examples (an access code, a header with its
   check bits, a whitening sequence). Write a test from each before the profile: it settles every bit order. Build the test's
   transmitter from the standard's text with `tests/support/radio_tx.py` (fields, CRCs, LFSRs, GFSK, PSK, spreading, OFDM, impairments),
   not from the profile: a profile's loopback proves it agrees with itself, not with the standard.
3. **Derive what the standard derives.** A parameter the standard works out (a sync word from an address, a code from a cell number)
   is `derive` or an expression in the profile (`gf2mod(x, g)`, the remainder of a polynomial over GF(2); `bitrev(x, n)`), not a
   pasted constant: the profile then takes the standard's own parameter.
4. **Find where it breaks.** `rpps trace`, above.
5. **Unknown values are hypotheses.** A clock, a length, a cell number you do not know: a `code try` step reads each frame under
   every hypothesis and takes the first whose check passes (`rpps.profile.search`).
   `"each": {"n": {"range": [0, 28]}}` makes them, `"calc": {"slice": "[0, 54 + 8*(1 + n)]"}` works out more values for each
   (a `slice` reads part of the frame), `"partial": true` reads the last, short frame of a burst (packets of any length), and
   `"all": true` gives every hypothesis that passes. Two that read one place give one message each only if they name a different
   `"kind"`. Transmitting, the step sends by its first hypothesis (`"tx": n` picks another).
6. **Register it.** `python tools/register.py` says what a new profile still lacks (tags, a CHANGELOG line, a roadmap row, a test that
   builds its own packets); `--fix` formats the files and writes the nav and the docs.

A new signal should need no new operator code. `examples/own_definitions.py` ([Definitions](definitions.md)) writes one
from scratch in a directory of your own.

### A unique word before each frame

A word the modem sends ahead of each block of coded bits (a sync marker, a unique word) is a `sequence` of type word,
of any width: 100 bytes are 200 hex digits.

```json
{"type": "word", "word": "0x1acffc1d...", "bits": 800, "order": "msb"}
```

There are two places to find it, both after demodulation and before the FEC:

- **Among bits:** `{"sync": "delimit", "sequence": "<word>", "length": <bits after it>, "keep": true, "polarity": true,
  "errors": 40}` after the symbol mapping, then `{"code": "marker", "sequence": "<word>", "length": ...}` to strip it.
  `errors` is how many of the word's bits may be wrong (`{"param": ...}` works too), and `polarity` matches the inverted
  word too. Use this when the carrier leaves no ambiguity, or only an inversion (BPSK).
- **Among symbols:** `{"sync": "frame", "sequence": "<word>", "threshold": 0.3}` before the symbol mapping. The profile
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

For an unknown signal, `rp.analysis.framing.payload.fixed_word(bits)` finds such a word blind among demodulated bits
(bit errors and all). It gives the word, its period, and the bits each frame's copy differs by, with an `errors` to
start from. `rp.analysis.framing.frames.find(symbols)` does the same among symbols.

### A preamble that says what follows

A frame sync can look for several words at once and say which it found. Each alternative is named, and the one that
matched is published with the frame as `word`, with its own fields, so `controls` drive the steps after it from a table,
the same way a header's fields do:

- `"sequences": {"bs_voice": "dmr_bs_voice", ...}`: words given as bits, mapped to symbols by the profile's own steps
  (DMR's eight sync patterns: voice or data, base station or mobile).
- `"zc": {"roots": [25, 29, 34], "length": 63, "shifts": [0]}`: a set of Zadoff-Chu sequences, published with `root`
  and `shift`. One complex sequence alone is a definition of type `zc` named by `"sequence"`.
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

On transmit, `{"symbol": "marker", "zc": {"length": 63, "root": 25}}` puts known symbols before each frame (its `root`,
`shift` or `sequence` set per frame by a control), and strips them on receive. `{"symbol": "puncture", "every": 36,
"at": [35]}` drops a symbol at those places of every period (P25's status symbols) and puts `value` there on transmit.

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
| `{"sync": "pilots", "map"}` | the channel from pilots or a preamble taken off, each cell weighted by \|H\|^2 for the demapper |
| `{"symbol": "carriers", "map"}` | carrier values <-> data symbols, in time or frequency differential where the map says |

Rates a header sets are driven as any (`controls`); a burst's steps may end in branches (a header branch driving a data
branch); a scrambler whose seed is not told reads it from the zeros that open each frame (`"recover"` on a `code scramble`
step).

Several receive antennas are a block (n, antennas) ([`rpps.base`](../api/base.md), Several channels): `"per_channel":
true` runs a step on each, `{"sync": "ports", "map", "ports"}` estimates every transmit port's channel from per-port
maps, `{"symbol": "port_carriers"}` takes the data cells, and `{"sync": "spatial"}`, `{"symbol": "spacetime"}`,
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

`p25/tsdu`, `dmr/burst`, `dvbs2/mis`, `dvbsh/tdm` and `dvbsh/ofdm` transmit; `rpps tx` and `rp.profile.Encoder` send
each packet as a frame of its kind's branch (`--field fs.word=bs_data`).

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
| a superframe found by its header's check word | `{"sync": "align", "check": {"crc", "over", "field"}, "stride"}` |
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
  `sequences`), its length and code from a table keyed on the word.
- `"plan": "<name>"` (or `control(plan=...)`): each burst is placed in the plan (`superframe`, `frame`, `slot`,
  `tx_type`, `assignment`), and its decoded messages carry those under `fields["burst"]`. The plan's time in the capture
  (its origin) is given, or found: the bursts vote for it, and their unique words keep it there (the clock is tracked).
  `"gate": "plan"` cuts every slot the plan gives, whether its energy shows or not.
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
- **Learned from the bursts**, when the forward link is not heard: `rp.analysis.burst.learn_plan(bursts)` finds
  the BTU, the frame and the slots, and saves a definition (`.save(name, dir)`).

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
| `{"sync": "runs", "unit": [0.025, 0.2]}` | on-off keying redrawn on its dot grid, the dot estimated from the run lengths (`rpps.sync.RunTiming`) | `morse/ook` |
| `{"sync": "align", "check": {...}}` | block boundaries found by validity: a code's parity and offset words, a constant weight, a unit repeated further on, the majority of copies (`rpps.sync.checks`) | `rds/groups`, `gps/lnav`, `sitor/b` |
| `{"code": "words", "name": "rds"}` | check words whose parity may follow the word before, offset words in a cycle (config/fec/words, `rpps.code.words`) | `rds/groups`, `gps/lnav` |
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

## Decoded messages, and only some of them

Every frame a profile receives is also a record, `rp.profile.Message`: its kind, the fields it decoded, its payload,
`crc_ok`, and where it starts in the stream (`sample`, `time`, `freq`). What a payload says goes in
`fields["payload"]` when its header or frame definition has `"payload_fields"` (AX.25 addresses, BLE AD structures),
and a step's `"message"` fields are a schema too (DVB-S's TS adaptation field and PCR): see
[Definitions](definitions.md#fields).

```python
# docs: skip
rx = rp.profile.load("adsb/mode_s").rx()
for block in src(65536):
    rx(block)
    for m in rx.take_messages():
        print(m.kind, m.crc_ok, m.fields, m.payload.hex() if m.payload else "")
```

`profile.kinds()` lists what a profile gives; `profile.rx(kinds={"pbch"})` (also `Decoder(..., kinds=)`,
`rpps rx --kinds pbch,pcfich`) hands out only those and builds only the steps they need.

A receiver also says what it is doing, when asked: `p.rx(progress=print)` calls back with an `rp.events.StreamEvent`
for each frame (`found`, or `failed` where its check failed) and for what changes in its sync (`locked`, `lost`,
`slip`) and bursts; `source(65536, progress=print)` does for samples read and dropped. The kinds are in `rpps.events`.

## What a profile needs

`"requires"` says, as expressions over the params and `baud`, what a profile needs: `baud`, `Fs`, `bw`, `min_samples`,
`input` (`"audio"` for an FM channel's audio), `from_cf` (params the carrier gives). `rp.profile.info(name, baud=...)`
and `rp.profile.catalogue()` evaluate them, for a program building a menu. `rp.profile.Decoder` uses them to bring a
selected signal to the profile: shift and decimation, an FM demodulator for audio, a resampler to `Fs`, a rate measured
when the standard leaves it open.

You write `"requires"` yourself; nothing works it out, `identify --save` included. For a profile of your own, give at
least `baud`, and (`rpps check` warns without `Fs` or `bw`):

- `Fs`: left out, the profile gets the samples at the rate the front end gives (about 3 times `bw`), and its samples a
  symbol follow from `baud`.
- `bw`: left out, the channel is `Fs` wide. With neither, the samples are taken as they are.
- `min_samples`: left out, a good message counts as "locked" for 2 s, and no search rules the profile out for a short
  recording.

They also narrow a blind search. `rp.profile.fits(name, baud=..., bw=..., Fs=..., seconds=..., input=...)` says why a
signal measured so can't be a profile, and `rp.profile.candidates(...)` lists the variants that may be. A profile whose
rate is set elsewhere, whose channel is narrower than the signal, or which takes audio, is never built:

```python
import rpps as rp
print(rp.profile.fits("ble/adv", baud=250e3))                     # its rate is 1e+06, not 250000
print(sorted({n for n, _ in rp.profile.candidates(baud=27.5e6)})) # the open-rate profiles: CCSDS, DVB-S, DVB-S2
```

## When a blind search names your profile

`rp.analysis.identify.signals` names a profile in one of four ways:

| Way | What the profile needs |
| --- | --- |
| By its code | the same constellation and codes as were found on the symbols, line codes and markers included |
| By running it | a constellation and codes that hold what was found and more, and a check of its own that passes (a link layer's CRC, a checked message). With no check it is listed as possible, never named |
| By finding its frames | a frame sync with a header's preamble, or `"requires"` fixing `baud`, `Fs` and `bw`; and a check that passes |
| By its sync word (a guess) | an FM profile of a fixed rate with a sync word of 32 bits or more, found frame after frame where none of its checks says either way (DMR voice) |

It is left out when it says `"identify": false`, when `"requires"` rules the signal out (above), or, on a signal a linear
receiver holds cleanly, when its channel is over twice the signal's width. `rp.profile.unreachable(name)` says why a
search can never name one, and `python -m rpps check my_config` says so for every profile of a directory.

What identification finds receives the signal from the same samples: `q.demod` is plain values (profile, params, offset,
and for a profile of open rate its rate and channel width; whether the spectrum is turned over), and
`rp.profile.Decoder.from_demod(q.demod, Fs)` the receiver for it (None where no profile was named).

## More than one core

A profile marks where its frame-parallel region starts; `p.rx(parallel=rp.parallel.Parallel(kind, workers=n))` runs it
in batches ([`rpps.parallel`](../api/parallel.md)).

```python
--8<-- "examples/parallel_rx.py"
```

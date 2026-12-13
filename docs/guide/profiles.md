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

## Decoded messages, and only some of them

Every frame a profile receives is also a record, `rp.profile.Message`: its kind, the fields it decoded, its payload,
`crc_ok`, and where it starts in the stream (`sample`, `time`, `freq`). What a payload says goes in
`fields["payload"]` when its header or frame definition has `"payload_fields"` (AX.25 addresses, BLE AD structures),
and a step's `"message"` fields are a schema too (DVB-S's TS adaptation field and PCR): see
[Definitions](resources.md#fields).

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
wrong type is an error naming the step when the profile loads, and `python -m rpps check` lists every mistake of a
profile at once. An editor can complete and check them as you type: `python -m rpps schema --vscode` sets up VS Code
([Editor setup](editor.md), also for other editors).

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
   {"wave": "shape", "pulse": "halfsine/halfsine"},
   {"sync": "timing"},
   {"symbol": "keying", "name": "ieee802154_2450", "pair": true}
 ]}
```

builds `rx = carrier + Stagger("i") + halfsine matched + timing + Keying decode` and
`tx = Keying encode + Shape(4, halfsine) + Stagger("q")`. The carrier comes before `Stagger("i")`: a phase offset mixes
I into Q while Q is half a symbol late.

- The `wave` steps (`shape`, `fm`, `cpm`, `vsb`) take the profile's `sps` param; a step says `"sps"` only to differ.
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
  [Framing and signalling](profile-building.md) shows each, and [`rpps.profile`](../api/profile.md) lists them.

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

## More than one core

A profile marks where its frame-parallel region starts; `p.rx(parallel=rp.parallel.Parallel(kind, workers=n))` runs it
in batches ([`rpps.parallel`](../api/parallel.md)).

```python
--8<-- "examples/parallel_rx.py"
```

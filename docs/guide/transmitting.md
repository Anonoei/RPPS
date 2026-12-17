# Transmitting a signal

Transmitting runs the receive chain the other way: data goes through the pipes (`*`), then the stages (`+`) that make
samples, and into a sink, which is a file or a radio. For a standard that ships, its profile does all of it.

Transmit only where you are allowed to: a license-free band within its limits, a licence of your own, or a cable with an
attenuator.

## With a profile

`rp.profile.Encoder` takes a packet or a block of bits at a time (from the shell, `rpps tx`:
[Receive and transmit](receive-transmit.md#transmit)):

```python
import rpps as rp

enc = rp.profile.Encoder("ble/adv", 1e6, channel=38, fields={"type": 2, "txadd": 1})
wave = enc.single(bytes(range(20)))                     # one packet, complete in itself
with rp.source.Sink("cf32", "adv.cf32") as sink:
    wave >> sink
```

`profile.tx()` is the transmitter underneath: the profile's transform steps inverted, in reverse, and none of its sync
steps. [Profiles](profiles.md#transmit-and-receive) has one against its receiver, and
[Framing and signalling](profile-building.md#transmitting-frames) covers signals whose frames have several branches.

## By hand

The same operators that decode encode. A pulse needs the symbol rate, so give the data its rates.

```python
import rpps as rp

mod = rp.symbol.load("psk/qpsk")
ecc = rp.code.Hamming(7, 4)
scr = rp.code.scram.load("v35")

msg = rp.Data(b"Hello World!", Fs=250e3, sps=1, flush=True)
syms = msg * scr * ecc * mod                            # scramble, encode, modulate
wave = syms + rp.wave.Shape(4, rp.signal.filters.load("pulse/rrc/0p35"))   # 4 samples a symbol
with rp.source.Sink("cf32", "hello.cf32") as sink:
    wave >> sink
```

`flush=True` sends what a code or a filter would otherwise hold for the next block. When the data comes in blocks, carry
the state on as you do when receiving ([Receiving](receiving.md#sources-sinks-and-carried-state)).

## Out of a radio

`rp.source.DeviceSink` is the radio as a sink (`rpps tx --device` uses it):

```python
# docs: skip
with rp.source.DeviceSink("hackrf", cf=2.426e9, Fs=wave.Fs, tx_gain=0.1) as radio:
    wave >> radio
```

- A block's rate must be the radio's: resample first, or open the sink at the block's rate.
- `tx_gain` is a fraction 0-1 of the radio's range, or decibels. Start low.
- With `bursts=True` the radio transmits only what it is given, each `write` one burst, at once or at a time (`at=`).
- Leaving the `with` block sends what is queued first; an error or Ctrl-C drops it.
- A radio on a pysdrlib server (`--device radiohost/hackrf-0`) needs the server started with `--allow-tx`: without it
  every radio is hosted as one that only receives.

## A transmitter that never stops

A radio link that is keyed once and sends flags between its frames (AX.25 over a TNC, a packet modem on a leased line) is not
a burst a packet. A profile says what its transmitter sends with no frame to send, in its `"idle"` block, and such a
transmitter sends that, with each packet put into it where the flag being sent ends. `rpps tx` reads it from the profile:
packets of an interface or a pcap go out as one stream when the profile has an idle, and as a burst each when it has none
(`--no-continuous`, or a `--gap`, keeps one that has to bursts; `--continuous` sends `--in` and `--random` data the same way):

```
rpps tx ax25/afsk1200 --device hackrf --cf 433.8M --gain 0.1 --rate 1200 --from-tap rpps0 --raw-packets
```

```python
# docs: skip
enc = rp.profile.Encoder("ax25/afsk1200", 1200.0, continuous=True)
radio.write(enc.fill(0.2))                               # keyed: TXDELAY flags, then flags
radio.write(enc.packet(pkt))                             # a frame between flags: no gap, no restart
radio.write(enc.flush())                                 # the flags a transmission ends with
```

AX.25 at 1200 baud goes out as a radio sends it: the tones as audio on an FM channel, which is what `rpps rx` reads
(`--param deviation=3000` sets the deviation, `--param center=0` sends the bare tones at baseband instead).

`rp.profile.ContinuousTx` is that against a radio, and `rpps tx` runs it; `profile.continuous()` says whether a profile is one. Packets come from an interface, a
pcap (`--from-pcap`), or the data of `--in` and `--random` (`--packet N` bytes a frame); `--idle --duration S` sends flags
alone, and a source that ends ends the run (flags to its end, `--duration` to keep on).

- **The profile says what idle is**, from its standard: `"idle": {"fill": "flag", "at": "frame"}` for HDLC and byte-stuffed
  framing (the framing's flag, its training and TXDELAY `lead` before the first frame, its idle flags after the last), and
  for a transmitter of fixed units (MPEG null packets) `"unit"`, `"warm"`, `"tail"`
  ([rpps.profile.idle](../reference/index.md)). `tx()` of such a profile is what it was; `tx(continuous=True)` is the stream.
- **Flags need no byte boundary.** A stuffed frame is any number of bits and the next flag follows on the next bit; line
  coding (NRZI), scrambling and shaping run over frames and flags as one stream, and more than one bit a symbol carries its
  leftover bits across. A framing that does its own NRZI (`hdlc_nrzi`) can't be filled: use a `line` step.
- **A packet its receiver would not read is not sent**: a frame shorter than the framing's `min_bytes` is left out, and
  counted (`left`). The pump holds only a few chunks ahead of the radio (`settings.continuous.AHEAD_S`, chunks of
  `CHUNK_S`): a packet waits for those and for the frame being sent, plus what the radio's driver holds
  (`tx_pipeline()` in pysdrlib), and the run reports it (`--report`: `latency_s`, `latency_max_s`).
- **It transmits until it ends**: `--duration`, Ctrl-C, or the end of its source. An underrun (the radio sent silence for want
  of samples) is counted. Everything that applies to transmitting at all applies for as long as it runs.

## Before it goes on the air

```
python -m rpps check ble/adv --loopback      # transmit random bytes and receive them
python -m rpps trace ble/adv --loopback      # the same, step by step
```

A loopback proves a profile agrees with itself, not with the standard: compare with the standard's sample data, or
receive it on a second radio or receiver. To test how a receiver you own takes wrong or unexpected frames, see
[Testing a receiver](profiles.md#testing-a-receiver).

Whether a transmitter never stops follows from the signal, as its receiver reads it: a signal found and cut into bursts is sent as bursts, any other is a stream. A stream's definition says what it sends with no data, an `"idle"` block that the standard gives, and without one `rpps tx --continuous` refuses and says that fact is missing. The block feeds the profile's own chain, so counters, scrambling and line coding run over idle and data alike:

```json
"idle": {"fill": "flag", "at": "frame"}                         // HDLC flags, at whatever bit a frame ended
"idle": {"unit": {"bits": 1504, "head": "0x471FFF10", "fill": 255}, "warm": 16, "tail": 16, "frame": 8}   // MPEG null packets
"idle": {"payload": "0x1FFF"}  "idle": {"zeros": 64}  "idle": {"random": 64, "seed": 1}
"idle": {"carrier": true}                                       // nothing but the bare carrier between transmissions
"idle": {"branches": {"tch": {"unit": {"bits": 260}}, "ccch": {"unit": {"bits": 184}}}}   // one feed per branch that draws items
```

A profile that ends in branches is a stream where its frames are those of a plan or counters: each frame's branches take their items from the packets waiting, else from their feed, so a packet waits at most one frame. A branch that wants items and has no feed is named in the error.

A stream profile with no `idle` is missing a fact: `rpps tx` with a packet source refuses it and says so. `--no-continuous` sends each packet on its own, and `--gap` as bursts spaced by it.

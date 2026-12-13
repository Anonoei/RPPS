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

## Before it goes on the air

```
python -m rpps check ble/adv --loopback      # transmit random bytes and receive them
python -m rpps trace ble/adv --loopback      # the same, step by step
```

A loopback proves a profile agrees with itself, not with the standard: compare with the standard's sample data, or
receive it on a second radio or receiver. To test how a receiver you own takes wrong or unexpected frames, see
[Testing a receiver](profiles.md#testing-a-receiver).

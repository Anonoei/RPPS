# Receive and transmit from the command line

Running a receiver or a transmitter needs no Python: name a profile (`python -m rpps ls profile` lists them) and a file
or a radio. [Command line](../reference/cli.md) lists every option.

Values take units: `915M`, `12.5k`, `500ms`.

## Which command

| To | Command |
|---|---|
| keep a radio's samples | `rpps record` |
| receive a signal you have a profile for | `rpps rx` |
| transmit with a profile | `rpps tx` |
| answer what you receive | `rpps reply` |
| find, identify and receive every signal of a band | `rpps monitor` |

## A radio

`--device` takes a driver (`hackrf`), one unit (`hackrf@SERIAL`), a radio on a pysdrlib server (`radiohost/hackrf-0`,
or `radiohost/` for the server to pick) or raw I/Q off the network (`tcpiq://host:port`, `udpiq://:5004`). `record` takes
the same as its first argument.

## Record

```
python -m rpps record hackrf --freq 915M --rate 8M -t 2 --gain auto -o capture.sigmf
```

A SigMF recording carries its sample rate and center frequency, so the commands below need no `--fs` or `--cf` for it.

## Receive

```
python -m rpps tx ble/adv adv.cf32 --param channel=38 --rate 1e6 --random 60 --packet 20 --field type=2   # something to read
python -m rpps rx ble/adv adv.cf32 --fs 4e6 --param channel=38 --messages
python -m rpps rx ble/adv --device hackrf --cf 2.426e9 --fs 4e6 --param channel=38 --messages
```

`--messages` prints each frame as a line of JSON, `--out` writes the bits as bytes, `--status` says how it is going.
Frames can go to [Wireshark](wireshark.md) instead. When nothing comes out, `rpps trace` shows
[where the signal is lost](profiles.md#where-a-profile-loses-the-signal).

## Transmit

Transmit only where you are allowed to ([Transmitting](transmitting.md)).

```
python -m rpps tx ble/adv --device hackrf --cf 2.426e9 --gain 0.1 --param channel=38 --rate 1e6 --random 60 --packet 20
```

`--rate` is the rate of the data at the profile's first step (bits or symbols a second), `--packet` cuts the data into
packets sent as a burst each, `--in` sends a file's bytes and `--field` sets header fields.

## Answer, and follow a band

- `rpps reply` sends a frame for each one received that a rule matches:
  [Testing a receiver](profiles.md#testing-a-receiver).
- `rpps monitor` needs no profile: [Unknown signals](unknown-signals.md) says what it writes, and
  [In a browser](ui.md) shows it live.

# RPPS
<img src="https://raw.githubusercontent.com/Anonoei/RPPS/main/docs/assets/wordmark.svg" alt="RPPS" width="330">

[![PyPI](https://img.shields.io/pypi/v/rpps)](https://pypi.org/project/rpps/)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://pypi.org/project/rpps/)
[![Tests](https://github.com/Anonoei/RPPS/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/Anonoei/RPPS/actions/workflows/tests.yml)
[![Docs](https://img.shields.io/badge/docs-anonoei.github.io%2FRPPS-blue)](https://anonoei.github.io/RPPS/)
[![License](https://img.shields.io/badge/license-GPL--3.0--or--later-blue)](https://github.com/Anonoei/RPPS/blob/main/LICENSE)

**Receive, transmit and reverse-engineer radio signals in Python, from samples to packets.**
RPPS, the RF Parameter Processor Suite, is a signal processing and generating library: it stays signal agnostic, so a
new signal is new definitions on the same operators.

- **Standards that ship:** BLE, ADS-B, DVB-S2, Wi-Fi, LTE, 5G NR, DMR and many more, each a JSON profile that says how
  to receive it and, for many, how to transmit it.
- **Signals you do not know:** `rpps monitor` finds, identifies and receives every signal in a recording or off a radio.
- **Every layer on its own:** filters, sync, modulation, FEC and framing as operators you can put together yourself.
- **Recordings or live radios:** HackRF, USRP and others through [pysdrlib](https://github.com/anonoei/pysdrlib).
- **Fast where it has to be:** C++ kernels with a Python fallback, and the GPU if you have one.
- **Without writing code:** a command line, a browser view (experimental) and Wireshark.

- [Documentation](https://anonoei.github.io/RPPS/): guides, examples and the API reference
- [PyPI](https://pypi.org/project/rpps/)
- For AI agents: [AGENTS.md](https://github.com/Anonoei/RPPS/blob/main/AGENTS.md), and
  [llms-full.txt](https://anonoei.github.io/RPPS/llms-full.txt) (the whole library in one file)

## Install
```
python3 -m pip install rpps          # rpps[viz] adds matplotlib for rp.viz
```
Definitions (codes, scramblers, modulations, whole signals) ship with the package. The per-sample loops and decoders run
in C++ with a Python fallback; from a checkout, `python -m rpps build` builds them (pybind11 and a C++17 compiler). The guides and examples ship
too: `rpps docs`. To add a definition of your own: `rpps new`, then `rpps check`.
In a container: [Docker](https://anonoei.github.io/RPPS/guide/docker/).

## Where to start
| I want to... | Go to |
|---|---|
| receive or transmit a standard that ships (BLE, ADS-B, DVB-S2, LTE, ...) | [Profiles](https://anonoei.github.io/RPPS/guide/profiles/), [the list](https://anonoei.github.io/RPPS/profiles/) |
| find what is in a capture I know nothing about | [Unknown signals](https://anonoei.github.io/RPPS/guide/unknown-signals/) |
| watch a band or a radio in a browser | [In a browser](https://anonoei.github.io/RPPS/guide/ui/) |
| receive stage by stage, or build on the library | [Receiving](https://anonoei.github.io/RPPS/guide/receiving/), [the data model](https://anonoei.github.io/RPPS/guide/data-model/) |
| describe a signal of my own, with completion in my editor | [Definitions](https://anonoei.github.io/RPPS/guide/definitions/), [Editor setup](https://anonoei.github.io/RPPS/guide/editor/) |
| see a working script | [Examples](https://anonoei.github.io/RPPS/examples/) |

## Usage
Everything is driven by operators: `*` encodes / modulates / scrambles, `/` undoes it, `+` runs a DSP stage. The data
carries its sample rate and the state of every stage from block to block.

```python
import rpps as rp

mod = rp.symbol.load("psk/qpsk")    # or rp.symbol.generate("16QAM"), rp.symbol.PSK(8), rp.symbol.APSK(32)
ecc = rp.code.Hamming(7, 4)         # or rp.code.load("block/hamming/7_4")
scr = rp.code.scram.load("v35")

msg = rp.Data(b"Hello World!")
syms = msg * scr * ecc * mod        # scramble, encode, modulate
out = syms / mod / ecc / scr        # demodulate, decode, descramble
assert out.as_bytes().hex == msg.as_bytes().hex
```

Receiving: stages added together make a pipeline, and blocks flow through it with their state carried along.
```python
# docs: skip
src = rp.source.File("ci16", "capture.cs16", Fs=100e6, cf=1.0e9)       # or rp.source.Device("hackrf", cf=..., Fs=...)
rx = (rp.signal.filters.ShiftFreq(22.3e6) + rp.signal.filters.low_pass(401, 3e6, 100e6) + rp.signal.sample.down.Decimate(8)
      + rp.sync.Acquire() + rp.sync.time.Mat() + rp.sync.phase.FFCarrier())
for out in src(16384) + rx:
    print(out.Fs, out.sps, out.det)
```

A known signal is a profile: one JSON file describing it in both directions.
```python
# docs: skip
p = rp.profile.load("ble/adv", channel=38)               # python -m rpps ls profile: the shipped ones
for pdu in rp.source.File("cf32", "ch38.cf32", Fs=4e6, cf=2426e6)(65536) + p.rx():
    print(pdu.as_bytes().hex)
tx = p.tx()                                                       # the same file transmits: a call a burst,
gap = tx(rp.Data(bytes(31), Fs=1e6, sps=1), fields={"type": 2})   # giving the samples up to its start,
wave = tx.flush()                                                 # and flush the rest
```

From the shell: `python -m rpps ls` (definitions), `python -m rpps graph ble/adv` (what a profile needs and does),
`python -m rpps steps` (what a profile can name),
`python -m rpps rx ble/adv capture.cf32 --fs 4e6 --param channel=38`.

An unknown or wide capture needs no profile: `rpps monitor` finds every signal in a recording or off a radio, identifies
each and receives it into a folder of its own (bits, messages, status; `--pcaps` adds a `packets.pcapng` each):

```
python -m rpps monitor wide.sigmf-meta --out out/                       # or --device hackrf --cf 433.92e6 --fs 2e6
python -m rpps monitor wide.cf32 --fs 4M --cf 852M --out out/ --pcap - | wireshark -k -i -    # watch them live, an interface each
python -m rpps extcap --install                                          # RPPS and RPPS monitor in Wireshark's own interface list
```

Guides: [unknown signals](https://anonoei.github.io/RPPS/guide/unknown-signals/) and
[Wireshark and interfaces](https://anonoei.github.io/RPPS/guide/wireshark/) (the extcap interfaces, a live spectrum
window with the signals found).

## In a browser
Without writing code: `rpps serve` shows what a monitor finds, and takes an unknown signal apart into a profile, step by
step or with one search (experimental; `pip install "rpps[ui]"`). [Guide](https://anonoei.github.io/RPPS/guide/ui/),
[gallery](https://anonoei.github.io/RPPS/gallery/).

![The Monitor view: spectrum, waterfall, the signals found, and one signal's messages](https://raw.githubusercontent.com/Anonoei/RPPS/main/media/ui_monitor.png)

![The Workbench: the chain of steps on the left; messages, constellation and bit raster on the right](https://raw.githubusercontent.com/Anonoei/RPPS/main/media/ui_workbench.png)

## Learn more
| | |
|---|---|
| [Guides](https://anonoei.github.io/RPPS/guide/data-model/) | the data model, receiving, profiles, definitions, unknown signals, real time, building on RPPS |
| [Examples](https://anonoei.github.io/RPPS/examples/) | one runnable, self-checking script per recommended way of doing a thing ([examples/](https://github.com/Anonoei/RPPS/tree/main/examples)) |
| [API](https://anonoei.github.io/RPPS/api/) | every package; the design (model, categories, contracts, streaming rules) is `rpps.base` |
| [projects/](https://github.com/Anonoei/RPPS/tree/main/projects) | worked receivers on real signals: FM, BLE, ADS-B, Wi-Fi, ATSC, LTE |
| [Contributing](https://anonoei.github.io/RPPS/contributing/) | setup, tests, native kernels, CI, conventions |
| [Roadmap](https://anonoei.github.io/RPPS/roadmap/) | what is built and what is not yet |

## License
Copyright (C) 2024-2026 Anonoei

RPPS is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License as
published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
It is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See [LICENSE](LICENSE) (GPL-3.0-or-later).

# Guides

Pick by what you are doing. Each guide starts with what it is for, and embeds examples that run.

| I want to... | Read |
|---|---|
| understand how data, stages and operators fit together | [The data model](data-model.md) |
| receive a signal from a file or a radio, stage by stage | [Receiving a signal](receiving.md) |
| transmit one, into a file or out of a radio | [Transmitting a signal](transmitting.md) |
| receive or transmit a standard that ships (BLE, ADS-B, DVB-S2, LTE, ...) | [Profiles](profiles.md), and [the list of them](../profiles/index.md) |
| describe a signal of my own, or change a shipped one | [Profiles](profiles.md), then [Definitions](definitions.md) |
| add sync words, OFDM, header-driven changes or burst plans to a profile | [Framing and signalling](profile-building.md) |
| look up a resource, its loader or how a code is written | [Resources](resources.md) |
| keep my definitions apart, or speed up a slow config disk | [Config directories](config.md) |
| move over from GNU Radio | [Coming from GNU Radio](gnuradio.md) |
| get completion and error underlines in my editor | [Editor setup](editor.md) |
| find out what is in a capture I know nothing about | [Unknown signals](unknown-signals.md) |
| watch a band, with every signal found, identified and received | [Unknown signals](unknown-signals.md), [In a browser](ui.md) |
| receive or transmit without writing Python | [From the command line](receive-transmit.md) |
| run a receiver live, or make one faster | [Real time](real-time.md), [Speed](speed.md) |
| watch the packets in Wireshark | [Packets: Wireshark](wireshark.md) |
| run it in a container | [Docker](docker.md) |
| use RPPS inside my own program | [Building on RPPS](integrating.md), and the [API reference](../api/index.md) |

New to the library: [the data model](data-model.md), then [receiving](receiving.md), then the guide for what you want
to do. The guides and examples also ship with the package: `python -m rpps docs` lists them, `python -m rpps docs
<name>` prints one. The [examples](../examples.md) are one self-checking script for each recommended use.

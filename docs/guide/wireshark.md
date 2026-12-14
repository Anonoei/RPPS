# Packets: Wireshark and interfaces

A profile's messages (every frame it decodes: fields, payload, whether its check passed) can be watched live in
Wireshark, each as a packet of the link type Wireshark dissects it as, with what RPPS knows of it alongside: the
profile, the message kind, the check and its verdict, the frequency, the quality, the fields. Packets go the other way
too: written to an interface (or a capture), they are sent through the profile's transmitter.

```
rpps rx ble/adv capture.cf32 --fs 4e6 --pcap - | wireshark -k -i -          # live, from a file
rpps rx ble/adv --device hackrf --cf 2.402e9 --fs 4e6 --pcap - | wireshark -k -i -    # live, from a radio
rpps rx ax25/afsk1200 audio.cf32 --fs 48e3 --pcap pipe:rpps                 # Windows: wireshark -k -i \\.\pipe\rpps
rpps rx ax25/afsk1200 audio.cf32 --fs 48e3 --tun rpps0:ax25_kiss            # Linux: onto an interface
rpps monitor wide.cf32 --fs 4M --cf 852M --out out --pcap - | wireshark -k -i -   # every signal it finds, an interface each
rpps monitor wide.cf32 --fs 4M --cf 852M --out out --pcaps                  # or a packets.pcapng in each signal's folder, as well
rpps tx ax25/afsk1200 ax25.cf32 --from-tun rpps1:ax25_kiss --rate 48e3   # what the system sends on it
tshark -r all.pcapng -Y 'frame.interface_name contains "5 853.8128"' -w one.pcapng   # one signal out of the stream
```

--8<-- "examples/wireshark_packets.py"

## From Wireshark's own interface list

`rpps extcap --install` puts a small program in Wireshark's personal extcap folder (`~/.local/lib/wireshark/extcap`,
`%APPDATA%\Wireshark\extcap`; or `--install DIR`), which runs `rpps extcap` with the Python that installed it. After a
restart or Capture > Refresh Interfaces, **RPPS** is an interface next to your network cards: its gear icon opens a
dialog (profile, capture file (a file chooser) or radio, sample rate, centre frequency, gain, message kinds, profile parameters),
Start runs `rpps rx --pcap` into the FIFO Wireshark made, and Stop ends it. No pipe to build by hand, and the
packets are the same ones.

The **Radio** list shows the radios found on this machine and on the **Radio servers** you name (`192.168.1.10`, comma
separated; the refresh button beside the list looks again): choose one, no typing. Or type one in **Radio (by name)**: a pysdrlib
driver (`hackrf`, `hackrf@SERIAL`), a radio on a server (`192.168.1.10/b210`; a server's own `tcp://host:5555` is refused: it needs the radio on it named), or raw I/Q from the network (`tcpiq://host:port`, `udpiq://:port`). A rate and frequency are written as
`16M` and `894M`, and gain a fraction, decibels (`30dB`) or `auto`.

**RPPS monitor** is the other interface: `rpps monitor` on a capture or a radio, every signal it finds identified and
received, each an interface of its own in the capture (`--pcap`, as above). Its dialog takes the capture or radio, rate,
centre frequency and gain.

The dialog has tabs: **Signal** (the profile, message kinds and parameters; `rpps` only), **Source** (the capture file, or the
radio: the list, the servers to look on, or its name), **Tuning** (sample rate, centre frequency, gain) and **Display** (the
spectrum).

Wireshark **keeps the last values of the dialog** and passes them every time, so choosing a capture file after a radio (or the
other way round) needs the other cleared first: set the **Radio** list to *(none)* and empty **Radio (by name)**, or empty the
capture file. Both set is refused, naming both. On the command line only some options can be set with `-o`
(`-o extcap.rpps_monitor.file:PATH`, `.device:` and `.spectrum:`; the interface's rate, frequency, gain and radio are the saved
ones): use the dialog.

### The spectrum, live

With the dialog's *Record the spectrum* (on by default), the capture has the interface `rpps:sweep`: four times a second one
packet with the spectrum of what is received and, for the **RPPS monitor** interface, the signals it has found. **Tools > RPPS
live spectrum** (it comes with the dissector, `rpps wireshark --install`; restart Wireshark after installing) opens a window
that shows the latest one and redraws as each arrives:

- the **spectrum** as filled bars: **x** frequency, low to high (a sweep has 4096 bins across the sample rate; the window has
  120 columns, each the strongest bin it covers), **y** the level in dB relative to full scale (a tone of amplitude 1 is 0 dB).
  Each row is drawn in eighths with block characters (U+2581 to U+2588). The scale is the peak rounded up, 60 dB down at most;
  the frequencies run under it. If your font draws them wider than a letter, rows wrap and the plot breaks up: in Edit >
  Preferences > Protocols > RPPS-SPEC, **Live spectrum style** can be *Braille* (dots, two a column) or *ASCII* (`#`), and the
  columns and rows can be changed (a window shows about 150 characters across);
- under that, the **signals RPPS has found**, each a bracket across the bins it covers with the profile it was identified as:
  `[=== dvbs2/normal ===]` is being received, `ax25/afsk1200 (waiting)` is identified but not yet received (the machine
  has no room for more), and `?` is found but not identified yet. A signal too narrow for its name has it after the bracket.

**Tools > RPPS live spectrum (zoom)** asks for a centre and a span in MHz and shows only that, down to single bins: at 16 MHz,
bins are 3.9 kHz, so a 0.5 MHz span is 120 columns of 4 kHz. Open either before or during a capture. Its packets are in the capture like any others (`frame.interface_name == "rpps:sweep"`;
`rpps.spectrum.*` fields), and saved with it.

**The log.** Beside the spectrum, `rpps:status` carries what the monitor says about each signal as packets whose Info
column reads it: `signal 5: appeared at 851.3755 MHz, 18.28 kHz wide`, `signal 5: not identified (fec: no definition fits)`,
`signal 1: p25/channel`, `signal 1 851.2506 MHz p25/channel: receiving`, `signal 5: gone`. A signal that is not identified sends no
frames, so no packets: its line here says why. The profile's **Signal log** button shows only these.

**Hiding them.** Wireshark's profiles cannot set a display filter at start, so the profile **RPPS** that `rpps wireshark
--install` writes (once, with no folder: into `~/.config/wireshark/profiles/RPPS`, `%APPDATA%\Wireshark\profiles\RPPS` on
Windows; until it has run, `wireshark -C RPPS` says the profile does not exist) dims the spectrum's packets in the list, and
has a button **Hide Spectrum** in the filter toolbar that hides them (and **Signal log**, which shows only the log). To start with them hidden:

    wireshark -C RPPS -Y '!(frame.interface_name == "rpps:sweep")' -k -i rpps-monitor

## Capture rules

A profile says how each message kind becomes a packet in `"capture"` (the rules and their transforms:
[`rpps.link.capture`](../api/link.md)); the link types are definitions, `config/linktype` (`python -m rpps ls linktype`).
The shipped profiles' rules:

| Profile | Kind | Link type | What is done |
|---|---|---|---|
| `ble/adv` | `pdu` | `ble_ll_phdr` (256) | access address before; the pseudo-header: RF channel, dewhitened, CRC checked and valid |
| `ax25/afsk1200` | `frame` | `ax25` (3) | the frame without flags or FCS |
| `ieee802154/frames` | `phr` | `ieee802_15_4` (195) | the PSDU with its FCS, which Wireshark checks |
| `ieee80211b/long` | `plcp` | `ieee802_11_radiotap` (127) | radiotap: rate (from SIGNAL), channel, FCS at the end |
| `dvbs/*` | `packet` | `mpeg2_ts` (243) | transport stream packets |
| `dvbs2/ts` | `ts` | `mpeg2_ts` (243) | user packets cut across BBFRAMEs (SYNCD, UPL), CRC-8 checked, sync byte put back, deleted null packets put back |
| `dvbs2/mpe` | `mpe` | `raw` (101) | the IP datagrams of MPE sections cut across the transport packets of a `pid` (pointer field), CRC-32 checked |
| `dvbs2/si`, `dvbs/si` | `ts`, `packet` | `mpeg2_ts` (243) | the transport packets: Wireshark reads the PSI/SI tables itself; the profile's `si` messages are the sections, read |
| `dvbs2/ule` | `ule` | `raw` (101) | the IPv4 and IPv6 PDUs of ULE SNDUs cut across the transport packets of a `pid`, CRC-32 checked |
| `ccsds/tm_packets` | `space` | exported PDU, `ccsds` | space packets cut across transfer frames per virtual channel (first header pointer) |
| `dvbs2/*`, `dvbrcs2/forward` | `bbheader` | exported PDU, `dvb-s2_modeadapt` | the BBFRAME, header and data field: Wireshark reads GSE and what it carries |
| `lte/downlink`, `nr/downlink` | `pbch`, `pdsch` | exported PDU, `lte_rrc.*` / `nr-rrc.*` | the MIB, the SIB1 transport block |

A kind without a rule goes out as Wireshark's exported PDU to its `data` dissector (Mode S, P25, DMR), its columns
saying the profile, kind and fields. A rule chooses the frame's parts (`include`: header, payload, FCS), restores what a
link type expects (bit order, a prefix, a sync byte, PPP's compressed address and protocol), adds a pseudo-header,
drops idle frames (`drop`), and names the fields for the comment. A standard framing Wireshark knows (Cisco HDLC, PPP)
is captured whole, with its link type, and Wireshark separates its header; `"linktype": "find"` finds where a known
link type starts after a header nobody describes.

## DVB service information

The tables a DVB receiver finds its way round a multiplex with (EN 300 468, ISO/IEC 13818-1) are sections on known
PIDs: `dvbs2/si` and `dvbs/si` give a message per section (kind `si`), read by `header/link/dvb_si`: its table in
`table_id.name`, its descriptors by tag, dates and times decoded, its CRC-32 checked. Its transport packets are
captured as MPEG-TS, which Wireshark reads the tables of too.

--8<-- "examples/dvb_si.py"

## Compressed links

A serial IP link compresses headers against stored contexts and payloads with a history: `{"link": "compression"}`
steps, definitions of config/compression ([`rpps.link.context`](../api/link.md), `rpps.link.payload`), after the
header that says each packet's protocol and length. A packet that can't be rebuilt (a lost one before it, a failed
check) is dropped and counted until the sender refreshes its context or resets its history.

--8<-- "examples/packet_compression.py"

## In Wireshark

Each (profile, kind) is an interface of its own (`rpps:<profile>:<kind>`). Filters:

- `frame.comment contains "FAILED"`: frames whose check failed (also `frame.packet_flags_crc_error == 1`).
- `frame.interface_name == "rpps:ble/adv:pdu"`.
- With `--pcap-rpps` (or `PcapSink(..., rpps=True)`) and RPPS's dissector, installed with the package
  (`rpps wireshark --install` copies it to Wireshark's plugins folder; or
  `wireshark -X lua_script:"$(rpps wireshark)"`), each packet carries an RPPS header shown as fields: `rpps.crc_ok == 0`, `rpps.profile == "ble/adv"`, `rpps.field == "type.name=ADV_IND"`,
  before its own dissector.
- `--pcap-clock wall` stamps packets with the time they are written instead of the stream's own.

## Interfaces (Linux)

`rp.source.Tun` is a TUN or TAP interface both ways ([`rpps.source`](../api/source.md)). A TUN is raw IP, or on Linux
another link type it is set to (AX.25 with its KISS byte, or 802.15.4 without FCS); a TAP is Ethernet. A packet
of a link type that is the interface's with transforms is converted (a link type's `"from"` in config/linktype: 802.15.4
with its FCS checked and taken off, AX.25 given its KISS byte), and back when transmitting; other packets are skipped
and counted: the pcapng stream carries any. Make the interface once, owned by you, and
RPPS opens it without root:

```
sudo ip tuntap add dev rpps0 mode tun user $USER
sudo ip link set rpps0 up          # (after RPPS set its link type: it is set while the interface is down)
```

Linux kernels patched for [CVE-2026-143197](https://nvd.nist.gov/vuln/detail/CVE-2026-143197) no longer let a TUN
take 802.15.4: use the pcapng stream there, as on Windows and macOS (a named pipe, a FIFO, stdout).

## Transmitting

`rp.profile.Encoder` undoes a capture rule (a header part gives the frame's fields; an FCS is made again) and sends each
packet as one frame or burst; `rp.source.DeviceSink` transmits with a pysdrlib radio (`rpps tx --device`).

```python
# docs: skip
enc = rp.profile.Encoder("ieee802154/frames", rate=250e3, linktype="ieee802_15_4_nofcs") # (Linux's: no FCS, made here)
with rp.source.Tun("rpps1", linktype="ieee802_15_4_nofcs") as tun, \
     rp.source.DeviceSink("hackrf", cf=2.405e9, Fs=8e6, tx_gain=0.2) as radio:
    for pkt in tun.packets():
        enc.packet(pkt) >> radio
```

Packets that cross frames go as a stream: `dvbs2/ts` transmits transport packets given back to back
(`p.tx()(rp.Data(bits, ...))`), packing them into TS-mode BBFRAMEs itself (SYNCD per frame, each sync byte the CRC-8 of
the packet before), however the stream is cut.

Without a radio, pysdrlib's simulated radios share an air (`pysdrlib.air`, pysdrlib 0.5.1):
`rp.source.DeviceSink("sim", air="lab", transmit=True, ...)` sends into it, and
`rp.source.Device("sim", air="lab", ...)` receives it, in this process or another, at its own frequency and rate (the
loop `tests/unit/profile/test_encoder.py` runs in real time). A simulated radio hears the air 0.1 s late, in blocks of
131,072 samples; for a reply loop ask for less (`Air("lab", latency=0.002, poll=0.001, lead=0.002)` and
`block_samples` of a millisecond on both radios).

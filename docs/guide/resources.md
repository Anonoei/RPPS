# Resources

A definition's folder says what it defines. Each resource below has its loader and, in the linked module's docstring,
what its definitions say; [Definition keys](../api/keys.md) lists every key. How a definition is written (names,
`extends`, variants, tags) is in [Definitions](definitions.md).

## Every resource

| Resource | Holds | Example | Load | Keys |
|---|---|---|---|---|
| `constellation` | point sets (or PSK/APSK rings) and their bit maps; shapes by name (16QAM) come from `rp.symbol.generate` | `psk/qpsk` | `rp.symbol.load("psk/qpsk")` | [symbol/constellation.py](https://github.com/Anonoei/RPPS/blob/main/src/rpps/symbol/constellation.py) |
| `pulse` | symbol and frequency pulses (`"kind"`): `rrc`, `rc`, `halfsine`, `gaussian`, `rect/symbol`, `rect/frequency`, `lrc`, `wsrc` | `rrc/0p35` | `rp.signal.filters.load("pulse/rrc/0p35")` | [signal/filters/serial.py](https://github.com/Anonoei/RPPS/blob/main/src/rpps/signal/filters/serial.py) |
| `cpm` | continuous-phase modulations (alphabet, h or several in turn, a frequency pulse, a precoder) and in `precoder/` the precoders (differential coding and maps of recent symbols) | `soqpsk/irig106`, `precoder/gsm` | `rp.wave.cpm.load("soqpsk/irig106")` | [wave/cpm/modulation.py](https://github.com/Anonoei/RPPS/blob/main/src/rpps/wave/cpm/modulation.py) |
| `filter` | FIR, IIR, windows | `fir/windowed/lowpass_0p1_60db` | `rp.signal.filters.load("fir/windowed/lowpass_0p1_60db")` | [signal/filters/serial.py](https://github.com/Anonoei/RPPS/blob/main/src/rpps/signal/filters/serial.py) |
| `sequence` | bit sequences (recurrences, Gold), chip codes (Barker, PN sets, GPS C/A), waveform sets a symbol picks from (`phased`, `tones`, `cyclic`, `walsh`, written out), fixed words (sync markers, access addresses: `word/ccsds_asm`), Zadoff-Chu sequences (`zc`: root, length, shift) and preambles of shifted repetitions (`repeated`) | `recurrence/lte_gold` | `rp.sequence.load("lte_gold", c_init=77)` | [sequence/\_\_init\_\_.py](https://github.com/Anonoei/RPPS/blob/main/src/rpps/sequence/__init__.py) |
| `scramble` | how a sequence is applied: `additive` (names a sequence), `feedthrough` (self-synchronizing) | `additive/dvb_energy` | `rp.code.scram.load("dvb_energy")` | [code/scram/serial.py](https://github.com/Anonoei/RPPS/blob/main/src/rpps/code/scram/serial.py) |
| `fec` | block and convolutional codes (LDPC from DVB-S2 tables, dense or sparse checks, or a quasi-cyclic matrix of shifts: `ldpc/ieee80211n_648_1_2`); `words/`: check words with offset words or parity over the word before (`words/rds`, `words/gps_lnav`) | `block/rs/204_188` | `rp.code.load("block/rs/204_188")` | [code/serial.py](https://github.com/Anonoei/RPPS/blob/main/src/rpps/code/serial.py) |
| `alphabet` | character codes: fixed width with shifts, constant-weight sets, variable-length prefix codes (`ita2`, `ccir476`, `varicode`, `morse`) | `ita2` | `rp.link.alphabet("ita2")` | [link/text.py](https://github.com/Anonoei/RPPS/blob/main/src/rpps/link/text.py) |
| `interleave` | block and Forney interleavers; permutations by rule (`lfsr`, `congruential`, `bit_reversed`, `polynomial`, `twist`, `concat`, `inverse`), shifted from block to block (`"shift"`); on cells through `rp.symbol.Interleave` | `forney/12_17`, `block/dvbt2_cell` | `rp.code.load("interleave/forney/12_17")` | [code/serial.py](https://github.com/Anonoei/RPPS/blob/main/src/rpps/code/serial.py), [permutation.py](https://github.com/Anonoei/RPPS/blob/main/src/rpps/code/types/permutation.py) |
| `multilevel` | multilevel coded modulations: a constellation's bit levels coded by different block codes, decoded level by level | `drm/64qam` | `rp.symbol.load_multilevel("drm/4qam", n_b=65, rates_b=["3/5"], code="block/uep/drm_fac")` | [symbol/multilevel.py](https://github.com/Anonoei/RPPS/blob/main/src/rpps/symbol/multilevel.py) |
| `crc` | CRCs (reveng's fields) | `crc32_mpeg2` | `rp.link.load("crc/crc32_mpeg2")` | [link/serial.py](https://github.com/Anonoei/RPPS/blob/main/src/rpps/link/serial.py) |
| `frame` | frame formats (HDLC) | `hdlc` | `rp.link.load("frame/hdlc")` | [link/serial.py](https://github.com/Anonoei/RPPS/blob/main/src/rpps/link/serial.py) |
| `compression` | packet compression: `"context"`, headers against stored contexts (`vj_ppp`, Van Jacobson TCP/IP); `"deflate"` and `"lzs"` payloads, alone or with a history | `vj_ppp`, `deflate_ppp` | `rp.link.load("compression/vj_ppp")` | [link/context.py](https://github.com/Anonoei/RPPS/blob/main/src/rpps/link/context.py), [payload.py](https://github.com/Anonoei/RPPS/blob/main/src/rpps/link/payload.py) |
| `header` | `physical` (known symbols, a short code carrying fields) and `link` (fields, CRC, payload length) | `physical/dvbs2_pl` | `rp.symbol.load_header("dvbs2_pl")`, `rp.link.load("header/ieee80211b_plcp")` | [symbol/frame.py](https://github.com/Anonoei/RPPS/blob/main/src/rpps/symbol/frame.py), [link/header.py](https://github.com/Anonoei/RPPS/blob/main/src/rpps/link/header.py) |
| `layout` | known symbols among a frame's data: runs at positions (once, counted, or while data follows), values as constants, lists, M-PSK phases or sequences, frames that differ in turn, the turns data symbols are sent with; read by pilot removal, the carrier phase from pilots and the equalizers | `dvbs2/pilots` | `rp.symbol.load_layout("dvbs2/pilots")` | [symbol/layout.py](https://github.com/Anonoei/RPPS/blob/main/src/rpps/symbol/layout.py) |
| `ofdm` | OFDM resource maps: FFT size, prefixes, carriers, and which cell (carrier, symbol) is data, a pilot, a preamble (training), reserved or empty, by lists or expressions over `k` and `l`, values from numbers, phases or sequences; differential cells; a gap before each frame for a preamble of another structure; read by `Carriers`, the OFDM synchronizers, the pilot equalizer and the prefix transform | `dvbt/2k` | `rp.symbol.load_map("dvbt/2k")` | [symbol/resource.py](https://github.com/Anonoei/RPPS/blob/main/src/rpps/symbol/resource.py) |
| `spacetime` | space-time and space-frequency block codes: an orthogonal design matrix (slots by transmit ports) of the symbols and their conjugates | `alamouti` | `rp.symbol.load_spacetime("alamouti")` | [symbol/spacetime.py](https://github.com/Anonoei/RPPS/blob/main/src/rpps/symbol/spacetime.py) |
| `layers` | layer mapping: how many spatial layers, and which takes each group of symbols | `round_robin` | `rp.symbol.load_layers("round_robin", layers=2)` | [symbol/layers.py](https://github.com/Anonoei/RPPS/blob/main/src/rpps/symbol/layers.py) |
| `table` | rows of parameters looked up by header fields | `dvbs2/modcod` | `rp.profile.table("dvbs2/modcod")` | [profile/control.py](https://github.com/Anonoei/RPPS/blob/main/src/rpps/profile/control.py) |
| `plan` | burst time plans: superframes, frames, timeslots, burst types, assignments, hopping (DVB-RCS2's model); in `builder/`, what makes one from a forward link's tables | `demo/mftdma`, `builder/dvbrcs2/forward` | `rp.plan.load("demo/mftdma")`, `rp.plan.builder("dvbrcs2/forward")` | [plan/\_\_init\_\_.py](https://github.com/Anonoei/RPPS/blob/main/src/rpps/plan/__init__.py) |
| `profile` | whole signals | `dvbs2/normal` | `rp.profile.load("dvbs2/normal")` | [profile/steps/](https://github.com/Anonoei/RPPS/tree/main/src/rpps/profile/steps), `controls`: [profile/control.py](https://github.com/Anonoei/RPPS/blob/main/src/rpps/profile/control.py) |
| `encapsulation` | PDUs in variable-length packets that fill frames, fragmented where they don't fit (GSE) | `gse` | `rp.link.load_encapsulation("gse")` | [link/encapsulation.py](https://github.com/Anonoei/RPPS/blob/main/src/rpps/link/encapsulation.py) |
| `beacon` | a repeated primary and secondary synchronization signal: the OFDM map they are in, the hypotheses and the identity they add up to | `lte` | `rp.sync.load_beacon("lte")` | [sync/beacon.py](https://github.com/Anonoei/RPPS/blob/main/src/rpps/sync/beacon.py) |
| `linktype` | pcap link types (`dlt`), the Linux interface type (`arphrd`), Wireshark's dissector, a `signature` to find one in a frame, `from`: another link type with transforms (802.15.4 with FCS from without) | `ieee802_15_4` | `rp.link.linktype("ieee802_15_4")` | [link/capture.py](https://github.com/Anonoei/RPPS/blob/main/src/rpps/link/capture.py) |
| `filename` | how recordings are named, so a raw file's name gives its sample rate, centre frequency or format: a regular expression with groups `Fs`, `cf`, `fmt`, and a `scale` where the name is not in Hz | `gqrx` | `rp.source.formats.recorded(path)` | [source/formats.py](https://github.com/Anonoei/RPPS/blob/main/src/rpps/source/formats.py) |
| `system` | named radio systems by what blind tools measure (`"features"`: modulation, baud, roll-off, frame, bands...; the `"profile"` that decodes one), what `rp.analysis.catalogue.match` scores against | `satellite/dvbs2` | `rp.analysis.catalogue.systems()` | [analysis/catalogue.py](https://github.com/Anonoei/RPPS/blob/main/src/rpps/analysis/catalogue.py) |

`python -m rpps ls` lists what is available (`python -m rpps ls sequence scramble` for some).

A definition names the others it uses by name: an additive scrambler its sequence (`"sequence": {"name": "lte_gold", "args":
{"c_init": {"expr": "..."}}}`), a frame sync a header, a profile everything. So one sequence serves a scrambler, a spreader,
a preamble search and a phase scrambler alike.

## Fields
What a frame's bits say is a list of fields ([`rpps.link.fields`](../api/link.md)), in link headers (`"fields"`), in
headers' and frames' `"payload_fields"` (a message's `fields["payload"]`) and in a profile step's `"message"`:
```json
"payload_fields": [
  {"name": "addresses", "until": "ext == 1", "fields": [
    {"name": "call", "type": "text", "bytes": 6, "shift": 1},
    {"name": "ssid", "from": 51, "bits": 4}, {"name": "ext", "bits": 1}]},
  {"name": "control", "bits": 8},
  {"name": "pid", "bits": 8, "if": "(control & 1) == 0", "enum": {"240": "no layer 3"}}]
```
- A field is an unsigned integer (`bits`, an expression over the fields before it too), `signed`, scaled (`scale`,
  `offset`), with its own bit `order` and `enum` names (`pid.name`); or `"type": "bytes"` / `"text"` (`bytes`,
  `reverse`, `shift`).
- `"if"` reads it only where an expression over the fields before holds, decided frame by frame (a definition's `"when"`
  is decided at load, over its params); `"from"` reads it at a bit position.
- A field with `"fields"` is a group: a dict, or a list with `"repeat"` (a count, an expression, or `"*"`: to the end) or
  `"until"` (an expression over each element). Expressions see `left`, the bits not yet read.
- A link header whose fields are conditional or sized by expressions is read as it comes, however the bits are cut.
- `frame/ax25` (addresses, control, PID), `header/ble_adv` (PDU type names, AdvA, AD structures) and `dvbs/qpsk` (the TS
  adaptation field and PCR) are written this way.

## Codes bit by bit
A block code whose standard writes its parity bits as equations, puts its bits in its own order or inverts some of them
is still a definition. Any block code (`fec/block`) takes, after its own keys:

- `"append": [[14, 15]]`: check bits after the codeword, each the XOR of the codeword bits listed (P25's NID: BCH (63,16)
  and a 64th bit that is S1 xor S0 of the DUID, `bch/p25_nid`). `"extend": true` is the overall parity bit.
- `"shorten"`: message bits fixed to 0 and not sent (a count: the first ones, `{"tail": 3}`: the last ones, or a list); `"puncture"`: codeword
  positions not sent (a list, or `{"tail": 512}`, `{"head": 512}`: that many at an end), which the decoder takes as erasures (`ldpc/ccsds_ar4ja_1024_1_2` drops its last 512). A code that
  gives one of these a meaning of its own keeps it (`rs` punctures symbols, `cyclic` shortens in its matrices).
- A convolutional code takes `"feedback": i` (generator i is the input itself: the code is recursive and systematic, as the other
  generators divided by it) and `"pad": {"to": 16, "bits": [...]}` (after its `"termination": "zero"` tail, the first bits of the pattern
  that make the frame's input a multiple of 16: `conv/ieee802154g_rsc`).
- `"layout"`: where each bit left is sent, a list of positions or `{"message": [...], "parity": "rest"}`.
- `"xor"`: a pattern on the word sent (a number of n bits, or a list), for inverted or masked parity.
- `concat` (codes side by side): `{"code": "block/repeat/3", "times": 18}` is that code eighteen times in turn, `{"uncoded": 40}` bits as
  they are (Bluetooth's header sent three times, then its payload plain).
- `"pad"`: a count of 0 bits sent after the word, which decoding drops unread: a codeword filled up to the size its frame
  wants.

Decoding undoes them in reverse; an appended bit the decision disagrees with counts as one more error, and a word past
what the code corrects is a failure. A `linear` code can give its parity bits as the message bits each one XORs, the way
standards write them:

```json
{"type": "linear", "n": 7, "k": 4, "parity": [[0, 1, 3], [0, 2, 3], [1, 2, 3]],
 "layout": {"message": [2, 4, 5, 6], "parity": "rest"}}
```

A short code given only as what each bit is, `"type": "expr"`, writes one expression per codeword bit over the message
bits `m0..` (and the bits before it, `c0..`), with `^ & | ~`. One that is linear (or linear and inverted) loads as a
linear code in its own layout and decodes on its syndrome trellis, soft; any other decodes against its whole codebook
(k up to 16):

```json
{"type": "expr", "k": 4, "bits": ["m0 ^ m1 ^ m3", "m0 ^ m2 ^ m3 ^ 1", "m0", "m1 ^ m2 ^ m3", "m1", "m2", "m3"]}
```

A trellis code (`fsm`) with a `length` (message bits a codeword) is one codeword per block, each started and flushed on
its own: `trellis/p25_1_2` takes 96 bits to 196.

A `turbo` definition's keys say its layout: three streams (LTE), `"outputs"` multiplexed bit time by bit time (CCSDS),
or `"inputs"` for a duo-binary circular code, whose trellis takes the message a couple of bits at a time: the
constituent's polynomials, the second encoder's couple order (`"interleave"`, and `"swap"` where it takes a couple as
(B, A)), puncturing patterns of each parity and the order sent. `turbo/dvbrcs` (`couples`, `rate`, `order`) and
`turbo/dvbrcs2` (a waveform's `couples`, `p`, `q`, `y`, `w`) are written this way.

The three-stream layout says where its 12 tail bits go in `"tail"` (three lists of four `"<output>:<step>"`) and takes its
interleaver as `"interleave"`, a definition, or `"qpp"` / `"qpp_table"`: `turbo/lte` is the example.

A code that is several codes in turn is a `chain` (`block/chain/lte_turbo_block`: turbo coding, then rate matching), and
a rate matching that skips known zeros (filler) says so in `"known"` (`ratematch/lte_turbo`'s `F`). A transport block of
several code blocks is `code_blocks` over such a code: `segmented/lte_transport` and `segmented/nr_transport` work out
the blocks' sizes, filler and bits sent from the block's size in expressions.

## Differential modulation
There is no DPSK definition: a differential step chains with a plain constellation, whose points are then the phase
changes. pi/4-DQPSK is `psk/qpsk` after `{"symbol": "differential"}`; 802.11b DQPSK is `psk/qpsk_axes`; DBPSK is
`psk/bpsk`. Bit-level differential coding (NRZ-M, NRZ-I) is `{"code": "line"}`.

## Constellation labellings
A standard that labels a shipped point set its own way adds a named map to that set, not a file:
`{"map": [0, 2, 3, 1], "comment": "DVB-S2"}` in `psk/qpsk.json` is `rp.symbol.load("psk/qpsk", "dvb-s2")` (it is one of
QPSK's turned maps, which then lists as `R090 Grey Inverted (DVB-S2)`). A map that labels the set turned says by how
much, `"rotate"` in degrees, and uses the points turned while it is chosen: DVB-S2 8PSK is
`{"map": [...], "rotate": -22.5, "comment": "DVB-S2"}` on `psk/8psk`, its points at k*45 degrees. Such a map is in the
constellation's `turned`, not its `maps` (the ones a receiver that does not know the phase tries).

The blind tools try turned maps too. `identify.symbols` searches `blind_maps`: `maps`, then every turn and inversion of each
turned map (`R045 DVB-S2`), on symbols a carrier put on the points as defined; the profile it writes names the turned
map (`"mapping": "DVB-S2"`) and its correction turns the symbols onto those points. Behind a known word the phase is
absolute, so `FrameSync(classify=[...])` scores each candidate's turned point sets as well and publishes the one that fits
as `mapping` next to `modulation`, for a control to drive the constellation step with both.
A map can carry `"tags"` of its own (`{"map": [0, 2, 3, 1], "comment": "DVB-S2", "tags": ["dvb-s2"]}`): `rp.tagged`
lists it as `psk/qpsk (DVB-S2)`, the loaded map has them as `mapping.tags`, and a tag selection matches them. The file
itself stays untagged: QPSK is still a generic set, whatever standards label it.

A shape whose sizes follow another setting takes that setting as a choice param: `apsk/dvbs2_16apsk` and
`dvbs2_32apsk` extend `apsk/16apsk` and `apsk/32apsk`, drop their free radii (`"gamma": null`) and take the code
`rate`, whose choice sets them (`{"param": "rate.gamma"}`),
`rp.symbol.load("apsk/dvbs2_16apsk", rate="3/4")`. A profile step or a table row gives them as `"params"`:
`{"symbol": "constellation", "name": "apsk/dvbs2_16apsk", "params": {"rate": "3/4"}}`, and a header drives
`{"name": ..., "mapping": ..., "params": ...}` (`config/table/dvbs2/modcod.json`).

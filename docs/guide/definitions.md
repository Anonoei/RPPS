# Definitions

Codes, scramblers, constellations, pulses, filters, sequences, headers, tables, profiles and systems are JSON, not code: a new
instance is a new file, a new kind is a new loader. Definitions are organized by **resource** (what they define, not
which package loads them), one folder each: `config/<resource>/[<group>/]<name>.json`. The folder a file is in picks the
loader within the resource (its "base", below) and its `type` the implementation; the keys each accepts are in the
docstring of the module linked.

- **Search order:** `rp.add_config_path(dir)` and `$RPPS_CONFIG`, then the shipped `config/` (`rpps/config` in a wheel).
  Your directory is searched first, so it can also override shipped definitions. Each directory has a name
  ([below](#named-config-paths)).
- **Loading:** `rp.load("<resource>/<name>", **params)` loads any definition; each package has its own loader too
  (table below). `params` with `{"param": ...}` and `{"expr": ...}` values are evaluated at load.
- **Listing:** `python -m rpps ls [<resource> ...]`, `python -m rpps show <resource>/<ref>`, `rp.tagged("dvb-s2")`.
- **No aliases:** one name per definition, one reference per loader.

```
python -m rpps ls                     # everything shipped
python -m rpps ls sequence scramble   # some resources
```

## Your own signal, in your own directory

```python
--8<-- "examples/own_definitions.py"
```

## Your first definition
These guides and the examples come with the package: `python -m rpps docs` lists them, `python -m rpps docs profiles`
prints one, and `python -m rpps docs --copy rpps-docs` writes them all out.

`rpps new` writes a starting file where it belongs, in your own directory (`--dir`; by default the first of
`$RPPS_CONFIG`, else `./my_config`).

Most are a variant of one that exists, so start there and write only what differs:

```
python -m rpps new profile/mine/qpsk --from dvbs/qpsk      # a child ("extends"), checked as it is written
python -m rpps new profile/mine/pkt --template gfsk_burst|psk_burst|ofdm_burst|ook_burst  # a copy of a working packet profile, to change step by step
python -m rpps show profile/dvbs/qpsk                      # what it has, to change
python -m rpps check my_config/profile/mine/qpsk.json --loopback
```

For one of a new kind, it writes the required keys as `null` and says what each is:

```
python -m rpps keys fec/block                              # the kinds there are
python -m rpps new fec/block/mine --type rs                # n, k to fill in
python -m rpps check my_config/fec/block/mine.json
```

Then use it by name: `export RPPS_CONFIG=my_config`, or `rp.add_config_path("my_config")`.

## Named config paths
Keep what belongs together in a directory of its own (the signals of an HF station, of a VHF one) and give it a name.
A directory's name is the one given, else its folder's; the shipped one is `builtin`.

```
export RPPS_CONFIG="my-hf=/cfg/hf:my-vhf=/cfg/vhf"     # ";" between them on Windows
python -m rpps ls --path my-hf                         # what a lookup finds in it
RPPS_SELECT_PATHS=my-hf python -m rpps identify capture.cf32 --fs 2e6
```
```python
# docs: skip
rp.add_config_path("/cfg/hf", name="my-hf")
rp.select_paths(["my-hf"])                             # None: every directory again
rp.config_paths()                                      # [(name, directory)], highest priority first
```

One program can run finders side by side, each with its own selection:

```python
# docs: skip
with rp.selecting(paths=["my-hf"]):                       # this thread or task, for the code within
    hf = rp.analysis.identify.signals(hf_capture)
vhf = rp.analysis.identify.signals(vhf_capture, paths=["my-vhf"])  # or for one call
rx = front + rp.sync.AcquireFEC(paths=["my-vhf"])         # or a stage's own, as long as it runs
```

`select_paths` narrows only what is searched, by `identify` and the survey (`blind=False` too): they try the definitions of the selected directories **and whatever those
use** from any other, so a profile of yours that names a shipped K=7 code, a header's table and a pulse brings them, and
what they use in turn, along. Everything still loads by name. Select `builtin` too for the broad searches (any CRC, any
convolutional code, every constellation): a selection that uses none leaves a blind search nothing of that kind to try.
With `select_tags`, a definition must pass both. A file that overrides a shipped name belongs to the directory a lookup
finds it in. `save` (and `--dest`) takes a path's name for its directory.

To profile a capture against your own definitions alone, give the directory itself:
`rp.analysis.identify.signals(source, paths=["my_config"])`, or `rpps identify capture.cf32 --fs 2e6 --config my_config --only`.
What your definitions use from the shipped ones is still found. `python -m rpps check my_config` checks every file of
the directory, and `python -m rpps fmt my_config` rewrites old keys.

## Reading the config once
Every lookup checks the config's files, so an edit is used at once. That is cheap on an SSD and slow on a hard disk or a
network share, where a first load can take a minute. `rp.config_cache` takes the config as it is and looks at its files no more:

```python
# docs: skip
rp.config_cache(True)               # memory only: each definition is read, resolved and built once per process
rp.config_cache(True, disk=True)    # and the config tree is kept as one local file, which the next process reads in one go
rp.config_cache(True)               # again: read the files afresh (after a change)
rp.config_cache(False)              # check every time again (the default)
```
```
export RPPS_CONFIG_CACHE=1          # memory only, from the environment ("disk" for both)
python -m rpps cache                # build the snapshot (and the bytecode): used from then on
python -m rpps cache status         # is it there, and does it match the files? (exit 1 if not)
python -m rpps cache clear          # stop using it
```

- **Memory only** drops the repeated checks: loading every shipped profile again takes 0.27 s of CPU, not 1.3 s; over a
  network share a repeat load of six profiles went from 3.5 s to 0.02 s.
- **On disk** drops the first read too. The snapshot is one JSON file in a local cache directory (`~/.cache/rpps`;
  `RPPS_CACHE_DIR` moves it) with the text of every definition file of the directories searched. A first profile from a share took
  50 s; from the snapshot, 0.3 s. Building it reads the tree once, 32 files at a time.
- **It follows the directories searched.** Each set of directories (yours, named or not, with or without `builtin`) has its
  own snapshot, so `add_config_path`, `use_shipped(False)`, `select_paths` and `select_tags` work as without it. With
  `builtin` off only the shipped `tags.json` is kept of its tree.
- **Edits are not seen** until a refresh: a file changed, added or removed outside RPPS reads as it did first
  (`python -m rpps cache status` lists them). What `save` writes is seen. Leave it off while writing definitions.

Within one search (`rp.analysis.identify.signals`) the config is taken as first read in the same way.

## Only your definitions, or only some standards
The shipped definitions are many, and the blind tools (survey, identify, the catalogue) try every one that fits.
Where most of those signals never appear, that time buys nothing. Besides [selected paths](#named-config-paths), two
switches narrow it:

- **Only your directories**: `RPPS_CONFIG=/my/config RPPS_CONFIG_SHIPPED=0`, or in code
  `rp.add_config_path("/my/config"); rp.use_shipped(False)`. Nothing shipped is found or tried. Copy in what you use
  (`python -m rpps show <ref>` prints a definition): a profile's codes, tables, pulses and headers, and what any of
  them `extends`. Code that loads a shipped definition by name (the NR grid's polar and LDPC codes, LTE's tables)
  needs it in your directory too. The shipped `tags.json` is still read, so your files can use its tags.
- **Only some standards, in searches**: `RPPS_SELECT_TAGS=dvb-s2,lte`, or `rp.select_tags(["dvb-s2", "lte"])`
  (`rp.select_tags(None)` for all again). Searches (`profile` with `blind=False` too) then try only the definitions tagged with one of them, plus
  the untagged generic ones (a CRC-32, the K=7 code, QPSK). Everything still loads by name.

`python -m rpps ls` says when either is on; `python -m rpps ls --blind` lists what the blind tools try.

## Resources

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
| `linktype` | pcap link types (`dlt`), the Linux interface type (`arphrd`), Wireshark's dissector, a `signature` to find one in a frame, `from`: another link type with transforms (802.15.4 with FCS from without) | `ieee802_15_4` | `rp.link.linktype("ieee802_15_4")` | [link/capture.py](https://github.com/Anonoei/RPPS/blob/main/src/rpps/link/capture.py) |
| `system` | named radio systems by what blind tools measure (`"features"`: modulation, baud, roll-off, frame, bands...; the `"profile"` that decodes one), what `rp.analysis.catalogue.match` scores against | `satellite/dvbs2` | `rp.analysis.catalogue.systems()` | [analysis/catalogue.py](https://github.com/Anonoei/RPPS/blob/main/src/rpps/analysis/catalogue.py) |

`python -m rpps ls` lists what is available (`python -m rpps ls sequence scramble` for some).

A definition names the others it uses by name: an additive scrambler its sequence (`"sequence": {"name": "lte_gold", "args":
{"c_init": {"expr": "..."}}}`), a frame sync a header, a profile everything. So one sequence serves a scrambler, a spreader,
a preamble search and a phase scrambler alike.

## Names
A definition is referenced by its path below the category, without `.json`, case-insensitive: `rs/204_188`, `k7_171_133/3_4`.
- The folders say what it is, so the filename holds only the parameters. A group folder is the structure of the thing (`rs`, `ldpc`, `k7_171_133`); the standard goes in `ref` / `comment`. A definition only one standard has is named with it (`uep/gsm_sch`, `block/dvbt2_demux`), flat in its structure's folder; `ofdm`, `layout`, `table`, `plan` and `profile`, whose definitions belong to a system, are grouped by it (`ofdm/dvbt/2k`, `profile/<family>/`).
- A bare name (`204_188`) works while exactly one file has it; otherwise the error lists the choices.
- Definitions that use others (profiles above all) write the path, so the reader sees what each is: `"additive/dvb_energy"`
  (a sequence XOR'd in: it must start on a frame boundary), `"feedthrough/ieee80211b"` (self-synchronizing: each channel
  error comes out once per tap), `"rs/204_188"`. Bare names are for typing at a prompt: `rp.code.scram.load("v35")`.
- Other names are not kept: what used to be an alias (`dvbs.3_4_7`, `adsb`) is a tag now, see below.

## Parents and children
A definition can be another one with a few keys changed: `"extends"` names it, in the same resource (looked up below the
child's own category first, so `"extends": "rs/p25"` in fec/block works). The child holds only what differs:
```json
{"extends": "apsk/16apsk", "comment": "16APSK with the outer ring at 2.85 times the inner",
 "params": {"gamma": 2.85}}
```
- Dicts merge key by key, lists and values replace, `null` deletes a key the parent has.
- A child profile changes single steps with `"steps"` as a dict, by step id (its `"id"`, else its kind: `"timing"`):
  `{"shape": {"pulse": "rrc/0p20"}, "carrier": null, "+after:timing": [{"sync": "agc"}], "+end": [...]}` merges into a
  step, takes one out and puts steps in (`+before:<id>`, `+after:<id>`, `+start`, `+end`). Two steps with the same id
  can't be patched until they have `"id"`s; a list still replaces them all.
- `comment` and `ref` are each file's own; `tags` add to the parent's; `params` merge by name, and a bare value pins the
  parent's default (`"params": {"code": "k7_171_133/3_4"}`).
- `"abstract": true` marks a parent that is not a definition on its own (a family's shared fields: the mother codes
  `conv/k7_171_133`..., `ldpc/dvbs2_64800`, `bch/dvbs2_normal`, `rs/p25`). `ls` hides it (`python -m rpps ls --all` shows it) and loading it is an error.
- Chains are fine; a loop, or a parent in another resource, is an error.
- `python -m rpps show <resource>/<ref>` prints a definition with its parents applied.

**Param or child?** A choice made when loading (samples per symbol, a cell id, which punctured rate a DVB-S receiver
runs) is a param; one that changes several steps together is a param with choices (below). A variant a standard or a
table names (16APSK for rate 3/4, the code of MODCOD 7) is a child, so the name keeps working. A child that overrides
most of its parent is probably not one.

### Children as rows
Children that each change a few values are rows of their parent, `"variants"`: the first column the name (a file next
to the parent's would have), the others the keys a child file would write, a dotted one a key inside a dict
(`params.gamma`). Each row loads, lists, tags and is extended exactly as that child file would:
```json
"variants": {
  "columns": ["name", "n", "k", "t", "comment"],
  "rows": [
    ["dvbs2_1_2", 32400, 32208, 12, "DVB-S2 normal frame outer BCH, LDPC rate 1/2"],
    ["dvbs2_1_3", 21600, 21408, 12, "DVB-S2 normal frame outer BCH, LDPC rate 1/3"]
  ]
}
```
`fec/block/bch/dvbs2_1_2` is a row of `bch/dvbs2_normal.json`; `python -m rpps show` says so. A row's name can't also
be a file, `comment` and `ref` are each row's own, and `null` in a column leaves the key out (the parent's too). Small
definitions of one kind are kept as one such table; one with large values (an LDPC table) reads better as a file of its
own.

Families written this way: the CRCs (`crc/catalogue.json`), sync words (`sequence/word/sync_words.json`), recurrences,
additive scramblers, RRC and Gaussian pulses, RS and cyclic codes, link types and space-time designs, `constellation/psk`
(QPSK, 8PSK as rings; `qpsk_axes` a child file), `bch/dvbs2_normal` and `dvbs2_short` (a row per rate), `turbo/ccsds`,
`rs/p25*`, `interleave/block/dvbs2_8psk_210`, `profile/dvbs/qpsk` (the rate a `code` param, a row per rate). Child files:
`fec/conv/<mother>/` (every rate of a mother code, the unpunctured 1/n too, adding its `puncture`) and
`fec/block/ldpc` (a file per rate).

### A standard's labelling is a map, its sizes a choice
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

## Written once: "define" and "$use"
Where one definition says the same thing several times (three layers with the same steps, a resource map's arguments at
every OFDM step), `"define"` names the value and `{"$use": name}` puts it where it is needed:
```json
{"define": {"grid": {"map": "dvbt/2k", "args": {"cp": 64}},
            "layer": [{"symbol": "carriers", "id": "cells_{x}", "$use": "grid"},
                      {"code": "conv", "id": "viterbi_{x}", "name": "k7_171_133/1_2"}]},
 "steps": [{"wave": "ofdm", "$use": "grid"},
           {"$use": "layer", "$with": {"x": "a"}},
           {"$use": "layer", "$with": {"x": "b"}}]}
```
- In an object, the value must be an object: the object's other keys go over its keys (`null` takes one out).
- In a list, a value that is a list puts its items there.
- `"$with"` fills each `{x}` in the value's strings and keys (a string that is `{x}` alone takes the value whatever its
  type), so step ids stay distinct: controls name steps by id.
- `"$use"` may be a list of names, or of `{"$use": name, "$with": {...}}`, merged in order (a profile's `"controls"`
  built from one entry a branch). A defined value may use others, and `"when"` beside `"$use"` applies to what it gives.
- A child may use its parent's values and define its own; redefining one changes what the child writes, not what the
  parent already has.
- `python -m rpps show` prints a definition with the values put in place.

A number or expression worked out from the parameters and said several times is a `"derive"` instead (below).

## Variants: choices and "when"
A param can list its `"choices"`, each a bundle of fields that one choice sets together; a step names a field as
`{"param": "modulation.shape"}` (or `modulation.shape` in an expression), and a list item with `"when"` is kept only
where its expression holds:
```json
"params": {"modulation": {"default": "qpsk", "choices": {"qpsk": {"shape": "QPSK", "threshold": 0.6},
                                                         "16qam": {"shape": "16QAM", "threshold": 0.85}}},
           "fec": {"default": "hamming", "choices": ["hamming", "none"]}},
"steps": [..., {"symbol": "constellation", "shape": {"param": "modulation.shape"}}, ...,
          {"code": "block", "name": "hamming/7_4", "when": "fec == 'hamming'"}]
```
- A value that is not one of the choices is an error naming them; `"choices": [...]` (a list) only checks the value.
- A choice matches its key or the key's text (`0.2` is `"0.2"`: JSON keys are strings).
- Expressions take string literals, so `"when": "modulation == '16qam'"` and `"expr": "... if fec == 'none' else ..."` work.
- A child's `choices` replace its parent's, so a child can narrow them. A mode a standard names stays a child that pins
  the default (`dvbs/qpsk_1_2`), so the name keeps working.
- Blind analysis (`rp.analysis.identify`, `rpps identify`, the survey's framed profiles) tries every variant the choices
  make (`rp.profile.variants(name)`, the defaults first) and names the one that fits with its params
  (`demo/variants (modulation=16qam, rolloff=0.2)`); `"identify": false` on a param (a payload size) keeps it at its default.
- A profile's param can say what measurement picks it, with `"from"` (see [Measured choices](#measured-choices)).
- Expressions join strings with `+` (`{"expr": "'k7_171_133/' + rate"}`) and take `min`, `max`, `abs`, `len`, `ceil`,
  `floor`, `round`, `log2`, `popcount`, `gf2mod(x, g)` (the remainder of polynomial `x` by `g` over GF(2), the
  parity of a block code) `bitrev(x, n)` (the low `n` bits reversed), `prn16(x, key, rounds)` (a channel selection's generator: each round reverses the bits of both bytes of `x`, then `17 x + key` mod 2^16), and `row(table, key)` (a table's row by its key, the key left out; `column(table, name)` is a column).
- A param with a `"table"` (`{"default": 3, "table": "dvbrcs2/waveforms"}`) picks a row of it: its columns fill the
  other params that were not given and default to `null`.
- A param may say its `"type"` (`int`, `float`, `str`, `bool`), `"min"` and `"max"`: `rpps rx -p sps=fast` is then an
  error when the profile loads, not a failure in a step.
- `rp.profile.info(name, **params)` evaluates `requires` with the chosen bundle (`"bw": "(1 + rolloff)*baud"`) and lists
  each param's choices.

A check that is not one CRC is a `"composite"` crc definition: CRC parts over transformed views of the message
(`nibble_swap`, `reverse_bits`, `reverse_bytes`, `invert`, `xor`, `skip`, `take`, and your own through
`rp.link.check.register`), concatenated or XORed. A part with `"previous": true` also covers the earlier parts' fields as
sent, its transforms applied to message and fields together. It goes wherever a CRC does: an HDLC frame's `fcs`, a link header's `crc` or
`fcs` ([`rpps.link`](../api/link.md)).

```python
--8<-- "examples/profile_variants.py"
```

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
      "1000000": [{"code": "conv", "name": "k7_171_133/1_2"}],
      "2000000": [{"code": "conv", "name": "k7_171_133/3_4"}]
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
and `"when"`. A [branch step without `"from"`](profiles.md) is another thing: it runs every branch and ends the chain.

**Who picks.** A blind search tries the one choice picked; where nothing matches, or that was not measured, it tries
them all. `rp.profile.Decoder` takes `bw`, `cf` and `baud` as it is given them, and measures the modulation, the roll-off
and a rate not given before it builds the receiver; where nothing matches it takes the default, as it does for a width
or carrier it is not told. A value you give always wins. `load(...).rx()` and transmitting use the defaults.
`rp.profile.matched(name, {"mod": "8psk", "rolloff": 0.23})` says what a measurement would pick.

The roll-off is read off the pulse's shape (`rp.sync.rolloff.fit_rolloff`), among the ones the profile lists. A filter
that cuts into the signal's edges removes what tells roll-offs apart: a high one then reads as a lower one.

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

## Tags
`"tags": ["dvb-s2"]` says which standards or systems use a definition. The folders say what a thing is; tags say who uses
it; `ref` cites the clause. Tags come from [tags.json](https://github.com/Anonoei/RPPS/blob/main/config/tags.json) (a tag not listed there fails the tests), and children
inherit their parent's. Put the most specific tag on a definition (`ieee-802.11ax`, `dvb-s2`): tags.json says which
**umbrellas** a tag is `in` (`"in": ["wifi", "short-range"]`), so `wifi`, `dvb`, `aviation`, `amateur`, `satellite`... stand for
everything under them. A tag earns its place by grouping several definitions or by narrowing a blind search; a single
scrambler is better untagged (the blind tools then always try it).
```
python -m rpps ls --tags              # the tags as a tree, how many definitions each stands for
python -m rpps ls --tag dvb-s2        # constellations, codes, interleavers, header, table and profile of DVB-S2
python -m rpps ls --tag aviation      # everything of every aviation system; --tag dme,gbas: either
python -m rpps identify cap.cf32 --tags wifi,lte     # try only these (and the untagged generic ones)
rp.tagged("ccsds")                    # {resource: [refs]}
```

A definition made up to show a feature (a demo profile, a docs example, a test word) carries `"tags": ["example"]`,
as its children then do. It loads by name and `ls` lists it, but the blind tools never try it: `identify`, the survey's
framed profiles, `identify.bits`, the catalogue and the CRC, scrambler, convolutional code and PSK searches all list with
`blind=True` (`rp.profile.ls(blind=True)`, `rp.code.names("conv", blind=True)`...). Keep the shipped
`profile/demo/`, `plan/demo/`, `table/demo/` and `demo_*` definitions that way, so they cost a blind search nothing.

## Differential modulation
There is no DPSK definition: a differential step chains with a plain constellation, whose points are then the phase
changes. pi/4-DQPSK is `psk/qpsk` after `{"symbol": "differential"}`; 802.11b DQPSK is `psk/qpsk_axes`; DBPSK is
`psk/bpsk`. Bit-level differential coding (NRZ-M, NRZ-I) is `{"code": "line"}`.

## File header
The folder a file is in says what it is, so the file doesn't: its "base" (the loader) is the first folder below the
resource when that folder is one of the resource's loaders (`fec/block/`, `fec/conv/`, `filter/fir/`, `filter/iir/`,
`filter/window/`, `plan/builder/`), else the resource itself (`crc/`, `profile/<family>/`, `sequence/word/`). A file
that writes `"base"` is refused; a definition made in code (`rp.code.init(name, obj)`, `_config.load_obj`) has no folder
and says its `"base"`, which `rp.save` and the importers leave out of the file they write.

Every file starts with `extends` and `abstract` where it has them, then `type` (the implementation, where there are
several), `comment`, and optionally `ref` (the spec) and `tags`. `python -m rpps fmt` puts files in the canonical style
(`--check` only lists differences): whatever fits in 120 columns on one line, so a profile reads one step a line.

A `comment` (any comment, at any depth) too long for its line is a list of lines, joined by spaces when the definition
is read; `fmt` cuts a long one where a sentence or clause ends:
```json
"comment": [
  "DVB-S2, normal (64800 bits) and short (16200) FECFRAMEs, QPSK, 8PSK, 16APSK and 32APSK, MODCOD by MODCOD (VCM,",
  "ACM): each PLHEADER's PLS sets the PL scrambling length, pilots, constellation, ..."
]
```

Every shipped definition has a `comment` (a system its `title`), and one with tags a `ref`, its own or a parent's.

## What a definition takes
Each kind of definition declares its keys, by resource, folder and `type`: a missing required one or a value of the wrong
type is an error naming the definition when it loads.

```
python -m rpps keys fec/block rs        # a Reed-Solomon code's keys; `rpps keys` lists the resources
python -m rpps schema --vscode                   # every resource's JSON Schema and VS Code's setting for them
python -m rpps schema crc -o crc.schema.json     # one, for another editor ([Editor setup](editor.md))
```

[Definition keys](../api/keys.md) lists them all. A definition of your own kind declares its keys where you register
its loader:

```python
# docs: skip
rp._config.declare_definition("gain", {"k": "float! the gain"})
```

## Keys nothing reads
A key that nothing reads is reported when the definition or profile loads, as an `rp.errors.ConfigWarning` naming it:
a misspelling (`"cutof"`), or a setting the method it names does not take (a loop's `"alpha"` on a block estimator).
For a profile that covers its own keys, every step's, its `defaults` (a kind with no step to take them is reported
too) and the `sync` settings given to `rp.profile.load`. When `sync` replaces a step's method, that step's own settings
were for the method it named, and are not reported. A loader that designs something later (a filter once the stream's
rate is known) takes the keys it will use when it loads, so they count. The tests turn the warning into an error.

## Adding
`python -m rpps trace <profile>` shows where a profile loses a signal, `python -m rpps fmt <file>` formats one file, and
`python tools/register.py` lists what a new profile still lacks (tags, CHANGELOG, roadmap, tests).
`python -m rpps check <ref or file>` says everything wrong with one ([Profiles: Checking one](profiles.md#checking-one)).

- **A definition**: `rpps new` ([above](#your-first-definition)), or drop a JSON in the right folder. A variant of one that exists: a child that `extends` it. A tag it needs: add it to [tags.json](https://github.com/Anonoei/RPPS/blob/main/config/tags.json).
- **Your own**: keep a folder laid out like this one and call `rp.add_config_path(dir)` or set `$RPPS_CONFIG`. It is searched first, so it can also override shipped definitions.
- **A category**: add the folder (named as the category: the folder says the loader) and `_config.register_domain("<domain>").register("<category>", loader)`, where `loader(name, obj)` builds the object (reading, through `obj`, every key it uses: what it never reads is reported).
- **A resource**: `_config.register_domain("<name>", {"<base>": loader})`; `_config.ls / find / load` then work on it. [link/serial.py](https://github.com/Anonoei/RPPS/blob/main/src/rpps/link/serial.py) is the smallest example.

## Bringing in existing data
Definitions never point at other files. Convert instead; the result is a normal definition:
```python
# docs: skip
rp.signal.filters.import_fir("taps.f32", dtype="f32", name="my_lp", dest="mine")     # also .txt/.csv, .npy/.npz, C/Python arrays, Xilinx .coe
rp.signal.filters.import_iir("sections.npy", form="sos", name="my_iir", dest="mine") # form: sos | ba | zpk
rp.code.import_alist("code.alist", "mine", dest="mine")                     # LDPC, MacKay alist
rp.add_config_path("mine")
```
Without `name` they return the dict. Arrays in memory go through `fir_def`, `sos_def`, `ba_def`, `zpk_def`. An existing file is only replaced with `overwrite=True`.

## Coming from GNU Radio
| GNU Radio | Here |
|---|---|
| `fec` LDPC `.alist` | `import_alist` |
| `digital.crc`, reveng entries | `crc`: reveng's fields; `check` is verified on load |
| `additive_scrambler`, CCSDS, DVB | `sequence/recurrence` (the register as a recurrence: `taps`, `init`) and `scramble/additive` naming it (`frame` = restart structure, `period`) |
| `scrambler_bb`, G3RUH, V.35 | `scramble/feedthrough` (`register`: fibonacci, galois_left or galois_right; `poly` = the polynomial's exponents, 1 + x^14 + x^17 is [14, 17], as the standards write it; `seed`). A recurrence's `taps` are positions in its window instead, from 0 |
| `cc_encoder_def(polys, k, rate)` | `rp.code.Conv(...)`, or the mother code `conv/k<K>_<g1>_<g2>` and its punctured rates `conv/k<K>_<g1>_<g2>/<rate>`; generators are bit lists (`0o171` is `[1,1,1,1,0,0,1]`), the first bit multiplying the current input |
| `firdes.low_pass(gain, Fs, cutoff, transition, window)` | `fir` `windowed`: `cutoff`, `transition`, `atten_db`, `units: "hz"`, `gain` |
| `firdes.root_raised_cosine` | `pulse/rrc/<alpha>` |
| `fir_filter_ccf` | `fir` `taps` (complex: `taps_imag`) |
| `iir_filter_ffd(fftaps, fbtaps)` | `ba_def(fftaps, fbtaps, convention="gnuradio")`. Default `oldstyle=True` adds the feedback terms, so `a = [1, -fbtaps[1:]]`; `oldstyle=False` is scipy's |
| `single_pole_iir_filter_ff` | `iir` `single_pole` |
| `differential_encoder_bb`, NRZI, Manchester | profile step `{"code": "line", "name": "nrzm" \| "nrzi" \| "manchester" \| "thomas" \| "invert"}` (`rp.code.Line`) |
| `correlate_access_code`, sync words | `sequence/word` plus `{"sync": "delimit", "sequence": ...}` to find it and `{"code": "marker", "sequence": ...}` to attach / strip it |
| `conjugate_cc` (spectral inversion) | `{"signal": "conjugate"}`; or a constellation map "inverted" at the symbol level |
| `freq_xlating_fir_filter` + decimation | `{"signal": "channelize", "freq": ..., "width": ...}` (designed from the stream's rate) |
| `rational_resampler` | `{"signal": "resample", "up": ..., "down": ...}` |
| `quadrature_demod` / `frequency_modulator` | `{"wave": "fm", "h": ..., "sps": ...}` (FSK, GFSK, GMSK) or `{"wave": "fm", "deviation": ...}` (analog) |
| `am_demod`, `ssb` | `{"wave": "am"}`, `{"wave": "ssb", "bw": ..., "sideband": ...}` |
| `hdlc_framer` / `hdlc_deframer` | `frame/hdlc` and `{"link": "frame", "name": "hdlc"}` (streaming, any block cut) |
| `packet_headergenerator` + CRC trailer | `header/link` with `fields`, `payload` and `fcs` (a CRC over header and payload after the payload) |

Anything GNU Radio builds from parameters can be built without a file: `rp.code.Hamming/RS/Repetition/Conv`, or `rp.code.init(name, dict)`.
Not expressible yet: a frequency-hopping schedule.

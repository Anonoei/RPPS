# Definitions

Codes, scramblers, constellations, pulses, filters, sequences, headers, tables, profiles and systems are JSON, not code: a new
instance is a new file, a new kind is a new loader. Definitions are organized by **resource** (what they define, not
which package loads them), one folder each: `config/<resource>/[<group>/]<name>.json`. The folder a file is in picks the
loader within the resource (its "base", below) and its `type` the implementation; the keys each accepts are in the
docstring of its module ([Resources](resources.md)).

- **Search order:** `rp.add_config_path(dir)` and `$RPPS_CONFIG`, then the shipped `config/` (`rpps/config` in a wheel).
  Your directory is searched first, so it can also override shipped definitions. Each directory has a name
  ([Config directories](config.md#named-config-paths)).
- **Loading:** `rp.load("<resource>/<name>", **params)` loads any definition; each package has its own loader too
  ([Resources](resources.md)). `params` with `{"param": ...}` and `{"expr": ...}` values are evaluated at load.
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

## Names
A definition is referenced by its path below the category, without `.json`, case-insensitive: `rs/204_188`, `k7_171_133/3_4`.
- The folders say what it is, so the filename holds only the parameters. A group folder is the structure of the thing (`rs`, `ldpc`, `k7_171_133`); the standard goes in `ref` / `comment`. A definition only one standard has is named with it (`uep/gsm_sch`, `block/dvbt2_demux`), flat in its structure's folder; `ofdm`, `layout`, `table`, `plan` and `profile`, whose definitions belong to a system, are grouped by it (`ofdm/dvbt/2k`, `profile/<family>/`).
- A bare name (`204_188`) works while exactly one file has it; otherwise the error lists the choices.
- Definitions that use others (profiles above all) write the path, so the reader sees what each is: `"additive/dvb_energy"`
  (a sequence XOR'd in: it must start on a frame boundary), `"feedthrough/ieee80211b"` (self-synchronizing: each channel
  error comes out once per tap), `"rs/204_188"`. Bare names are for typing at a prompt: `rp.code.scram.load("v35")`.
- A definition has one name, with no aliases: a shorthand people search for (`dvbs.3_4_7`, `adsb`) is a tag, see below.

## File header
The folder a file is in says what it is, so the file doesn't: its "base" (the loader) is the first folder below the
resource when that folder is one of the resource's loaders (`fec/block/`, `fec/conv/`, `filter/fir/`, `filter/iir/`,
`filter/window/`, `plan/builder/`), else the resource itself (`crc/`, `profile/<family>/`, `sequence/word/`). A file
that writes `"base"` is refused; a definition made in code (`rp.code.init(name, obj)`, `_config.load_obj`) has no folder
and says its `"base"`, which saving a search's result and the importers leave out of the file they write.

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
table names (a DVB-S punctured rate, the code of MODCOD 7) is a child, so the name keeps working. A child that overrides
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

## Written once: "define" and "$use"
Where one definition says the same thing several times (three layers with the same steps, a resource map's arguments at
every OFDM step), `"define"` names the value and `{"$use": name}` puts it where it is needed:
```json
{"define": {"grid": {"map": "dvbt/2k", "args": {"cp": 64}},
            "layer": [{"symbol": "carriers", "id": "cells_{x}", "$use": "grid"},
                      {"code": "fec", "id": "viterbi_{x}", "name": "k7_171_133/1_2"}]},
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

A number or expression worked out from the parameters and said several times is a `"derive"` instead (`python -m rpps keys profile`).

## Variants: choices and "when"
A param can list its `"choices"`, each a bundle of fields that one choice sets together; a step names a field as
`{"param": "modulation.shape"}` (or `modulation.shape` in an expression), and a list item with `"when"` is kept only
where its expression holds:
```json
"params": {"modulation": {"default": "qpsk", "choices": {"qpsk": {"shape": "QPSK", "threshold": 0.6},
                                                         "16qam": {"shape": "16QAM", "threshold": 0.85}}},
           "fec": {"default": "hamming", "choices": ["hamming", "none"]}},
"steps": [..., {"symbol": "constellation", "shape": {"param": "modulation.shape"}}, ...,
          {"code": "fec", "name": "hamming/7_4", "when": "fec == 'hamming'"}]
```
- A value that is not one of the choices is an error naming them; `"choices": [...]` (a list) only checks the value.
- A choice matches its key or the key's text (`0.2` is `"0.2"`: JSON keys are strings).
- Expressions take string literals, so `"when": "modulation == '16qam'"` and `"expr": "... if fec == 'none' else ..."` work.
- A child's `choices` replace its parent's, so a child can narrow them. A mode a standard names stays a child that pins
  the default (`dvbs/qpsk_1_2`), so the name keeps working.
- Blind analysis (`rp.analysis.identify`, `rpps identify`, the survey's framed profiles) tries every variant the choices
  make (`rp.profile.variants(name)`, the defaults first) and names the one that fits with its params
  (`demo/variants (modulation=16qam, rolloff=0.2)`); `"identify": false` on a param (a payload size) keeps it at its default.
- A profile's param can say what measurement picks it, with `"from"` (see [Measured choices](profile-building.md#measured-choices)).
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

## Links
`"link"` says what a profile's link is by design. Tags say which standard a definition belongs to; the link says what
kind of thing it is, across standards:
```json
"link": {"access": "mf-tdma", "role": "return", "topology": "star", "adaptation": "per-burst", "duplex": "fdd",
         "hopping": "none", "pairs": ["dvbrcs2/forward"]}
```

| Field | Says | Values |
|---|---|---|
| `access` | how transmitters share the spectrum and time | `scpc`, `fdma`, `tdm`, `ofdma`, `tdma` (with `mf-tdma`, `stdma`), `random` (with `csma`), `cdma` |
| `role` | which end is transmitting (not uplink and downlink, which aviation and satellites use differently) | `forward`, `return`, `peer` |
| `topology` | who talks to whom | `point-to-point`, `broadcast`, `star`, `mesh` |
| `adaptation` | how often the modulation and coding can change | `fixed`, `per-frame`, `per-burst` |
| `duplex` | how the two directions share | `one-way`, `simplex`, `tdd`, `fdd` |
| `hopping` | whether a transmitter changes frequency as it goes | `none`, `per-packet`, `in-packet` |
| `pairs` | the profiles of the other direction | profile names |

It describes the direction the profile receives. A field is a value or a list of them (DVB-S2 is `["tdm", "scpc"]`), and a
child changes its parent's one field at a time. A system has its profile's link, with its own `"link"` over it. The values
and what each means are in [link.json](https://github.com/Anonoei/RPPS/blob/main/config/link.json), and a `link.json` in
your own config directory adds to them. A value finds those within it: `access=tdma` lists `mf-tdma` profiles too.
```
python -m rpps ls --links                              # the fields, their values, how many profiles have each
python -m rpps ls --link access=tdma --link role=return  # both must hold; access=scpc,tdm: either
python -m rpps ls --link topology=broadcast --tag aviation
rp.linked(access="tdma", role="return")                # {"profile": [names], "system": [names]}
rp.profile.info("dvbrcs2/return").link                 # {"access": ["mf-tdma"], ...}
```

Some of it is used: `rpps monitor` receives both directions of a DECT channel from `pairs` and `"duplex": "tdd"`, follows a
`per-packet` hopper onto its other channels, and holds a signal for as long as its `access` suggests. Code goes by the
properties link.json gives each value (`tdd`'s `"other": "same-channel"`, `per-packet`'s `"retunes": "between-packets"`), so
a value your own link.json adds gets the same treatment by saying the same.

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

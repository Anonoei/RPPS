"""The step kinds and their keys as text (`python -m rpps steps sync timing`) and as Markdown (the reference page)"""
from ._core import REGISTRY, METHODS, KEYS, METHOD_KEYS

COMMON_HELP = ('Every step also takes "id" (what controls call it; its kind otherwise), "comment", "per_channel" (run on '
               'each antenna\'s channel), "message" (cut its output into messages) and, in a definition, "when".')

# What the kinds and methods whose builder has no docstring do (one builder serves several)
ABOUT = {
    "signal dc_block": "The constant offset of the samples taken out",
    "signal decimate": "The samples low-passed and kept one in `factor`",
    "signal deemphasis": "FM audio's de-emphasis: a first-order low-pass",
    "signal filter": "The samples through a filter definition (config/filter), or taps given",
    "sync agc": "The samples brought to a steady level; `method` says how the level is followed",
    "sync carrier": "Frequency and phase offset estimated and taken off the symbols; `method` says from what",
    "sync carrier method ff": "Feed-forward M-th power phase estimate over a window of symbols",
    "sync carrier method none": "No carrier recovery: it is off already, or no estimator fits",
    "sync cpm": "Frequency and symbol timing of a continuous-phase modulation, on samples",
    "sync equalize": "The channel taken off; `method` says what the taps come from: the symbols, known symbols or pilots",
    "sync equalize method cma": "Constant modulus equalizer, a per-symbol loop (second class)",
    "sync ofdm": "Where OFDM symbols and frames start, and the carrier offset; `method` says what they are found by",
    "sync squelch": "Silence while there is no signal; `method` says what is measured",
    "sync timing": "Symbol timing: samples in, one value a symbol out; `method` says how the instants are found",
    "wave am": "The envelope of the samples (amplitude modulation, on-off keying)",
    "wave cpm": "A continuous-phase modulation (config/cpm): modulated on transmit, demodulated to soft bits on receive",
    "wave fm": "Frequency modulation: FSK with `h` and `sps`, or analog with `deviation`",
    "wave ofdm": "OFDM: symbols of subcarriers to samples with their cyclic prefix, and back",
    "wave shape": "Pulse shaping on transmit, the matched filter on receive",
    "wave ssb": "Single sideband to audio",
    "wave stagger": "Q sent `delay` symbols after I (offset QPSK)",
    "symbol carriers": "The data cells of an OFDM resource map, taken out of and put into its symbols",
    "symbol constellation": "Bits to constellation points on transmit, points to soft bits on receive",
    "symbol dft": "Transform precoding: each block of data symbols through a DFT (SC-FDMA)",
    "symbol differential": "Information in the phase change from the symbol `lag` before",
    "symbol header": "A physical header of known and coded symbols before each frame",
    "symbol keying": "Each symbol picks a waveform of a set (orthogonal codes, CCK), with an optional keyed phase",
    "symbol multilevel": "Multilevel coded modulation: a code on each bit level, decoded stage by stage",
    "symbol pilots": "Known symbols among the data at the places a layout says, inserted and taken out",
    "symbol puncture": "Symbols sent between the data at fixed places, dropped on receive",
    "symbol qdelay": "The cyclic Q delay of a rotated constellation",
    "symbol spread": "Direct-sequence spreading by a chip sequence, and despreading",
    "code block": "A block code definition (config/fec/block): encoded and decoded",
    "code conv": "A convolutional code definition (config/fec/conv): encoded, and decoded from soft bits",
    "code diversity": "Copies of the data sent apart in time, combined on receive",
    "code interleave": "An interleaver, of bits (config/fec/interleave) or of symbols (config/interleave)",
    "code line": "A line code: inversion, NRZI, NRZ-M, Manchester and the like",
    "code uncoded": "No code: soft bits decided as they are",
    "code words": "Short check words with their offsets or chained parity (config/fec/words)",
    "link compression": "Packets decompressed against contexts or a payload history, and compressed on transmit",
    "link crc": "Frames checked by a CRC definition (config/crc), and given theirs on transmit",
    "link encapsulation": "PDUs carried in packets that fill frames (GSE)",
    "link framing": "Frames that delimit themselves in the bits, by a definition (config/frame: HDLC flags and stuffing)",
    "link header": "A header definition: its fields read and checked, its payload passed on, its fields free to drive other steps",
    "link packets": "Packets that cross frame boundaries, put back together",
    "link reassemble": "Messages split over several frames, put back together by their sequence fields",
    "link split": "Records behind checked delimiters inside a frame (an aggregate's subframes)",
    "link text": "Characters read and written by an alphabet definition (config/alphabet)",
}

def _about(builder, title):
    return " ".join((builder.__doc__ or ABOUT.get(title, "")).split())

def sections(category, kind=None, method=None):
    """[(title, what it does, {key: Key} or None where not declared)] of a category's kinds, a sync kind's methods after
    it. KeyError, naming what there is, for a category, kind or method there is not"""
    from ... import _config
    from ...errors import ConfigError
    def need(name, have, what):
        if name not in have:
            raise ConfigError(f"no {what} {name!r}{_config.suggest(name, have)} (have {', '.join(sorted(have))})")
    need(category, REGISTRY, "step category")
    if kind is not None:
        need(kind, REGISTRY[category], f"{category} step")
    out = []
    for k in [kind] if kind is not None else sorted(REGISTRY[category]):
        methods = METHODS.get(k, {}) if category == "sync" else {}
        if method is not None:
            need(method, methods, f"{k} method")
        else:
            out.append((f"{category} {k}", _about(REGISTRY[category][k], f"{category} {k}"), KEYS.get((category, k))))
        for m in [method] if method is not None else sorted(methods):
            keys = METHOD_KEYS.get((k, m))
            if method is not None and keys is not None:
                keys = {**KEYS.get((category, k), {}), **keys}
            out.append((f"{category} {k} method {m}", _about(methods[m], f"{category} {k} method {m}"), keys))
    return out

def _rows(keys):
    return [(name, key.type + (f" ({', '.join(key.choices)})" if key.choices else ""), "required" if key.required else "",
             key.help) for name, key in keys.items()]

def text(category, kind=None, method=None, width=100):
    """What `rpps steps <category> [kind [method]]` prints"""
    import textwrap
    out = []
    for title, about, keys in sections(category, kind, method):
        out.append(title)
        if about:
            out += textwrap.wrap(about, width, initial_indent="  ", subsequent_indent="  ")
        if keys is None:
            out.append("  (keys not declared)")
        elif keys:
            facts = {k: v for k, v in keys.items() if not v.tune}
            rows = _rows(facts) + _rows({k: v for k, v in keys.items() if v.tune})
            n, t = max(len(r[0]) for r in rows), max(len(r[1]) for r in rows)
            for i, (name, type_, need, help_) in enumerate(rows):
                if i == len(facts):
                    out.append('  tuning, which may be grouped as "tune": {...}')
                lead = f"    {name:<{n}}  {type_:<{t}}  "
                said = " ".join(x for x in (need and "(required)", help_) if x)
                out += textwrap.wrap(said, max(width, len(lead) + 40), initial_indent=lead,
                                     subsequent_indent=" "*len(lead)) or [lead.rstrip()]
        out.append("")
    return "\n".join(out + textwrap.wrap(COMMON_HELP, width)) + "\n"

def markdown():
    """The reference page of every step kind and sync method"""
    cell = lambda s: str(s).replace("|", "\\|").replace("<", "&lt;").replace("[", "\\[") # ("[a] [b]" is a link)
    out = ["# Profile steps", "",
           'A profile step is `{"<category>": "<kind>", ...}`, in receive order ([`rpps.profile.steps`](profile.md)). These '
           "are the kinds and sync methods and the keys they take; a key left out, or null, leaves the operator's default. "
           "`python -m rpps steps <category> <kind>` prints the same.", "", COMMON_HELP.replace("<", "&lt;"), ""]
    for category in REGISTRY:
        out += [f"## {category}", ""]
        for title, about, keys in sections(category):
            out += [f"### {title}", ""]
            if about:
                out += [cell(about), ""]
            for head, part in ((None, {k: v for k, v in (keys or {}).items() if not v.tune}),
                               ('Tuning, which may be grouped as `"tune": {...}`:', {k: v for k, v in (keys or {}).items() if v.tune})):
                if part:
                    out += [head, ""] if head else []
                    out += ["| Key | Type | | |", "|---|---|---|---|"]
                    out += [f"| `{n}` | {cell(t)} | {need} | {cell(h)} |" for n, t, need, h in _rows(part)]
                    out.append("")
    return "\n".join(out)

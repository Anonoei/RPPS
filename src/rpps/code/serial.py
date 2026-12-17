"""Code definitions, two resources: config/fec/<kind>/<family>/<name>.json (`rp.code.load("block/rs/204_188")`) and
config/interleave/<type>/<name>.json (`rp.code.load("interleave/forney/12_17")`)

Folders are kind (`base`), then the structure of the code; the standard goes in `ref`/`comment`. Names are parameters.

    block       {"base": "block", "type": ..., "decoder": optional type to decode with instead}
                  any block code also takes, as sent (rpps.code.types.layout): "append": check bits after the codeword,
                  each the XOR of the codeword bits listed ([[14, 15]]); "extend": an overall parity bit; "shorten":
                  message bits fixed to 0 and not sent (a count: the first ones, or a list; not rs: its "n", "k");
                  "puncture": codeword positions not sent, erasures to the decoder (a list; rs: symbols, its own); "repeat":
                  codeword positions sent once more, combined by the decoder; "send": instead of these, the codeword position of each
                  bit sent, in order (or a permutation of them, part of every block kept);
                  "layout": the sent position of each bit left, or {"message": [...], "parity": [...] | "rest"}; "xor": a
                  pattern on the sent word (inverted parity, a coset); "pad": 0 bits after the word, dropped unread
                  ({"bits": 8, "value": 1}: ones)
      linear      "n", "k" and "p": parity block rows (one per message bit)    or    "parity": one list per parity bit of the
                  message bits it XORs, as standards write P0 = I0 + I1 + I3    or    "g": generator rows, "h": check
                  rows; "extend" (decoded on its syndrome "trellis" when small)
      expr        "k", "bits": an expression per codeword bit over m0.. (and c0.., the bits before), ^ & | ~: loaded as a
                  linear code (in its arrangement) when affine, else decoded from its 2^k codebook (k <= 16), "t"
      cyclic      "n", "k", "poly": generator polynomial as a number, bit i = x^i (polynomial order: "0xb" is x^3 + x + 1;
                  a convolutional or turbo generator is the other way round, its first or most significant bit the
                  current input), "extend": overall parity bit, "shorten": leading
                  message bits dropped, "t": errors to correct (default from d_min); decoded by "syndrome" table
      repeat      "count": 3
      check       "crc": a config/crc name, "k": message bits a block; the check follows them. Detects only: a block that
                  fails comes out marked failed (rpps.code.types.check)
      segmented   one payload over several codewords of "code", each shortened, punctured and repeated to fit: "words",
                  "length" (payload bits), "coded" (bits sent), and the orders "shorten", "puncture", "repeat"
                  (rpps.code.types.segmented)
      fsm         trellis code as a state machine: "k", "n", "next", "output" tables, "start", "end", "tail",
                  "symbols": {"bits", "levels"} to decode amplitudes (P25 trellis, ATSC 8VSB) or {"bits", "points"}: [re, im]
                  pairs to decode constellation symbols (trellis-coded modulation)
      turbo       turbo code in three streams (LTE): "length", "g0", "g1", "constraint" 4, "interleave" (a definition) or "qpp" or
                  "qpp_table", "tail": three lists of four "<output>:<step>", "iters", "scale"; or multiplexed
                  bit time by bit time (CCSDS): "g0", "forward": {"1": g1, ...}, "interleave" (a definition), "outputs",
                  "tail": the tail bits in the order sent, "<output>:<step>" (default: "outputs" go on over the tail); or
                  duo-binary and circular (DVB-RCS, RCS2): "g0", "forward": {"Y": g, "W": g}, "inputs": the adders A and B
                  enter, "interleave" (the second encoder's couple order), "swap", "puncture": {"Y": pattern, ...},
                  "outputs": groups of "A", "B", "Ya", "Yb", ... in the order sent
      polar       "n", "k", "frozen": [...] or "order": "pw" | "bhattacharyya" (+ "design_db"), "list": paths (1: SC),
                  "crc": a CRC definition for CRC-aided list decoding
      rm          Reed-Muller RM("r", "m")
      sequential  a long convolutional code as a block: "constraint", "generator" (as conv), "length" message bits,
                  "termination": "zero" | "truncated", "invert", "nodes" (search budget per message bit), "bias",
                  "margin"; the same decoder serves a conv definition ("decoder": "sequential")
      rs_soft     rs decoded soft ("decoder": "rs_soft" on an rs definition, or the type): "trials", "chase", "factor",
                  "margin", "seed"
      osd         ordered statistics decoding of any binary linear code ("decoder": "osd"), "osd": {"order": 1..3,
                  "crc", "pad", "margin"}; ldpc's also "feed"
      code_blocks  a message segmented into code blocks, each a word with its own check (rpps.code.types.code_blocks)
      chain       codes in series, each taking the last one's codeword (a turbo code, then its rate matching): "parts",
                  "filler" known zeros before the message (rpps.code.types.chain)
      circular_buffer  rate matching: streams through sub-block interleavers into a circular buffer read from "start" for
                  "out" bits (rpps.code.types.circular)
      uep         one terminated convolutional codeword punctured part by part (unequal error protection): "constraint",
                  "generator", "patterns": {name: puncture rows}, "parts": [{"coded": bits, "puncture": name}], "tail":
                  rows the tail may be punctured with (rpps.code.types.uep)
      product     block product code: "rows", "cols" (block definitions) or "axes" (two or more), "reserved", "lead",
                  "shorten", "iters" (DMR BPTC);
                  "chase": p decodes it soft as a turbo product code (Chase-Pyndiah)
      rs          "n", "k", "m": 8, "poly": field polynomial, "fcr": 0, "prim": 1, "puncture": codeword positions not
                  sent (negative from the end; decoded as erasures), "basis": "dual" + "beta" (CCSDS: 117),
                  "zero_fill": symbols of virtual zero fill after the message (VDL Mode 2, GBAS)
    Every block decoder leaves `errors` per codeword after a decode: bits (RS: symbols) corrected, -1 for a failure.
      bch         "n", "k", "t", "m": 16, "poly": "0x1002D"
      ldpc        "n" and the checks as "checks" (positions per check), "h" (dense rows), "table" + "k" + "group" (+ "m1": ATSC 3.0 type A, two-part parity; DVB-S2 address
                  table), "shifts" + "z" (quasi-cyclic: a matrix of shifts of the z x z identity, -1 a zero block, a list
                  [s1, s2] the sum mod 2 of several: 802.11n, 802.16e, CCSDS; "zeros": positions fixed to 0 and "extra": more
                  checks, for a matrix of less rank than rows)
                  or "gallager": {...}; optional "k" + "systematic": "head" | "tail" | [positions], "iters": 50, "alpha": 0.8,
                  "schedule": "layered" | "flooding", "osd" (an order or {...} as above): decode with ordered
                  statistics what belief propagation does not
    words       {"k": data bits of a word, "poly" | "parity", "invert", "offsets", "burst", "solve"}: a stream of check words whose
                  parity may depend on the word before, offset words in a cycle (rpps.code.words)
    conv        {"base": "conv", "constraint": K, "generator": den rows of K bits, "puncture": den rows, "decoder": "viterbi"}
                  one set of keys for the encoder and its decoder ("viterbi", or "bcjr": soft output; also "maxlog",
                  "hard_llr", "termination", "invert", "lead": the first bits sent as they are, a rate one code after a type field; "feedback": the number of the
                  generator that is the input itself, so a recursive systematic code (the feedforward code of the other generators
                  runs on the input divided by it); "pad": {"to": N, "bits": [...]}, after the tail the first bits of the pattern
                  that make the frame's input a multiple of N). A mother code is a file (fec/conv/k7_171_133.json); its punctured
                  rates extend it with their "puncture" (fec/conv/k7_171_133/3_4.json)
    interleave  {"base": "interleave", "type": "forney", "I": 12, "M": 17, "symbol": 8}   or "delays": [d0, d1, ...]
                  in place of "I" and "M": each branch's delay in its own symbols
                  "trim": true: the deinterleaver drops its start-up; a number: that many symbols
                {"base": "interleave", "type": "block", "perm": [...] or {"each": "<i>", "n": N}, "map": "from" | "to", "symbol": 1}
                {"base": "interleave", "type": "block", "length": D, "cols": 32, "col_perm": [...], "fill": "front"}
                a "perm" (or "shift", a cyclic shift added per block, with "period") may be a rule: {"kind": "lfsr" |
                "congruential" | "bit_reversed" | "polynomial" | "twist" | "concat", ...} (rpps.code.types.permutation);
                a block "perm" or row-column form also takes "pad": [bits] after each interleaved block, dropped unread
    Any value can be a load-time parameter: "params": {"ncbps": null}, then {"param": "ncbps"} or {"expr": "..."}.

A reference is the path below config/fec or config/interleave with the kind first: "block/rs/204_188", "conv/k7_171_133/3_4",
"interleave/forney/12_17". A bare name ("204_188") works while one definition of any kind has it.

Decoding only runs from a definition loaded here; `analysis.result.Guess.save` turns a guessed structure into one,
`rp.code.import_alist` an LDPC alist file. CRC and framing are in rpps.link.
"""
from pathlib import Path


from .. import _config
from ..errors import ConfigError
from . import coding
from .words import Words
from . import types as types
from .. import _strings
_s = _strings.of(__name__)

KINDS = ("block", "conv", "interleave", "words")
_LOADERS = {"block": coding.Block, "conv": coding.Convolutional, "interleave": coding.Interleaver, "words": Words}
# ---- the keys these definitions take (rpps._config.Key), checked when one loads

_ANY = {"append": "list check bits after the word", "extend": "bool an overall parity bit", "shorten": "int|dict|list message bits not sent (a count, head/tail, or a list)",
    "puncture": "list|dict|int codeword positions not sent", "layout": "list|dict where each bit is sent", "xor": "int|list a pattern on the word",
    "pad": "int|dict 0 bits after the word ({\"bits\", \"value\": 1}: ones)", "decoder": "str which decoder", "repeat": "int|list bits sent again", "send": "dict|list what is sent",
    "fill": "list transmitting: the bits completing a frame's last codeword, repeated (zeros without it)"}
def _fec(type_, keys):
    _config.declare_definition("fec", {**_ANY, **keys}, type_, "block")
_N = {"n": "int! codeword bits", "k": "int! message bits"}

_fec("bch", {**_N, "m": "int the field GF(2^m)", "poly": "str|int its polynomial", "t": "int! errors corrected"})
_fec("cyclic", {**_N, "poly": "str|int! the generator", "t": "int errors corrected"})
_fec("linear", {"n": "int codeword bits", "k": "int message bits", "g": "list generator rows", "h": "list check rows",
    "p": "list parity part", "parity": "list each parity bit's message bits", "t": "int errors", "poly": "str|int",
    "osd": "dict ordered statistics (with \"decoder\": \"osd\")"})
_fec("repeat", {"count": "int! copies"})
_fec("check", {"crc": "str|dict! the check (a config/crc name)", "k": "int! message bits a block"})
_fec("rm", {"m": "int! variables", "r": "int! order"})
_fec("codebook", {"words": "list! the code word of each message value (strings of bits)"})
_fec("rs", {**_N, "m": "int bits a symbol", "poly": "str|int the field", "fcr": "int first root", "prim": "int root spacing",
    "basis": "str{conventional,dual} the symbols' basis", "beta": "int the dual basis' element",
    "zero_fill": "int symbols of virtual zero fill after the message, not sent"})
_fec("rs_soft", {**_N, "m": "int bits a symbol", "poly": "str|int the field", "fcr": "int first root", "prim": "int root spacing",
    "basis": "str the symbols' basis", "beta": "int", "chase": "int unreliable symbols tried", "factor": "float",
    "margin": "float", "seed": "int", "trials": "int decodes tried"})
_fec("ldpc", {"n": "int codeword bits", "k": "int message bits", "table": "list parity addresses", "group": "int bits a group", "m1": "int bits of the first parity part (two-part parity)",
    "checks": "list each check's bits", "h": "list dense checks", "shifts": "list quasi-cyclic shifts", "z": "int their size", "zeros": "list codeword positions fixed to 0", "extra": "list more checks: positions and [first, past the last] ranges",
    "gallager": "dict a random construction", "alpha": "float min-sum scaling", "iters": "int iterations",
    "osd": "dict ordered statistics", "check": "str a CRC", "schedule": "str{layered,flooding}",
    "systematic": "str where the message is"})
_fec("lifted_ldpc", {"sets": "list! the lifting sizes of each set", "columns": "int! the graph's columns",
    "systematic": "int! its systematic columns", "z": "int lifting size", "e": "int! bits sent", "graph": "list! the graph", "k0": "list! each redundancy version's start",
    "kp": "int! message and CRC bits", "kb": "int! columns Z is picked for", "ncb": "int circular buffer", "lbrm": "int TBS_LBRM (Ncb from it)", "blocks": "int code blocks C of the transport block", "qm": "int bits a symbol",
    "rv": "int redundancy version", "iters": "int", "alpha": "float", "check": "str a CRC", "schedule": "str"})
_fec("polar_rm", {"E": "int! bits sent", "K": "int! message and CRC bits", "crc": "str the CRC", "nmax": "int largest N as 2^nmax",
    "list": "int list size", "interleave": "bool", "bil": "bool", "mask": "int CRC mask", "free": "bool the mask is read, not known", "ones": "int ones before",
    "pc": "int parity-check bits", "pcwm": "int of them at minimum row weight", "tables": "dict! the sequence, interleaver and subblock tables"})
_fec("polar", {**_N, "order": "str the bit order's sequence", "crc": "str a CRC", "list": "int list size",
    "design_db": "float design SNR", "frozen": "list frozen bits"})
_fec("product", {"rows": "str the rows' code", "cols": "str the columns' code", "axes": "list instead of them: a code an axis, contiguous first", "shorten": "int bits at the start of the array, not sent", "iters": "int", "chase": "int", "lead": "int",
    "reserved": "int", "offset": "str hex, the word's coset"})
_fec("concat", {"parts": "list! codes in turn ({\"code\": ..., \"times\": n} or {\"uncoded\": bits})"})
_fec("chain", {"parts": "list! codes, each taking the last's codeword", "filler": "int known zeros before the message"})
_fec("segmented", {"code": "str! the code", "words": "int! codewords", "length": "int! bits", "coded": "int coded bits"})
_fec("code_blocks", {"code": "str! each block's code", "length": "int! message bits", "args": "dict every block's",
    "per_block": "dict! each block's own: a list per argument", "check": "str a CRC on each block"})
_fec("circular_buffer", {"length": "int! bits of each stream", "out": "int! bits sent", "streams": "int streams of the input",
    "input": "str{interleaved,serial} how they arrive", "columns": "int the sub-block interleaver's",
    "orders": "list each stream's column order", "offsets": "list each stream's step past it",
    "collect": "list the buffer's groups of streams", "start": "int where reading starts",
    "size": "int the soft buffer", "qm": "int bits a symbol", "known": "dict streams' first bits that are known zeros"})
_fec("fsm", {**_N, "next": "list|str! next states", "output": "list|str! outputs", "start": "int", "end": "int", "length": "int message bits",
    "tail": "int", "symbols": "dict"})
_fec("sequential", {"constraint": "int! length", "generator": "list! polynomials", "length": "int! message bits", "bias": "float",
    "margin": "float", "nodes": "int", "invert": "list", "termination": "str"})
_fec("turbo", {"constraint": "int length", "g0": "list|str feedback polynomial", "g1": "list|str parity polynomial",
    "length": "int! message bits", "interleave": "str|dict|list the permutation", "inputs": "list", "outputs": "int|list",
    "iters": "int", "maxlog": "bool", "scale": "float|bool", "tail": "str|list", "qpp": "list", "qpp_table": "dict",
    "forward": "dict|list", "swap": "int|bool|list"})
_fec("uep", {"constraint": "int! length", "generator": "list! polynomials", "parts": "list! each part's pattern",
    "patterns": "dict named patterns", "tail": "list|str", "termination": "str"})
_config.declare_definition("fec", {"constraint": "int! length", "generator": "list! polynomials", "puncture": "list the pattern",
    "invert": "list outputs inverted", "termination": "str how it ends", "lead": "int bits sent as they are before the code starts",
    "feedback": "int the generator that is the input again (a recursive systematic code)",
    "pad": "dict {to, bits} the frame's input padded to a multiple, after its tail", "decoder": "str", "decode": "str", "encode": "str"}, None, "conv")
_config.declare_definition("fec", {"k": "int! message bits", "offsets": "list offset words", "parity": "list parity bits", "poly": "str|int",
    "burst": "int bursts corrected", "invert": "str which bits",
    "solve": "dict data bits set to zero parity bits, transmitting"}, None, "words")

FEC = _config.register_domain("fec", {"block": coding.Block.load, "conv": coding.Convolutional.load, "words": Words.load})

_config.declare_definition("interleave", {"perm": "list|dict the permutation", "rows": "int", "cols": "int", "row_perm": "list|dict", "col_perm": "list|dict",
    "map": "str{from,to} which way perm reads", "length": "int", "symbol": "int items a unit (bits)", "fill": "str",
    "of_symbols": "bool the units are of constellation symbols, and the step takes symbols too", "used": "int units given of a block, the rest sent empty",
    "pad": "int|list", "period": "int", "shift": "dict from block to block"}, "block")
_config.declare_definition("interleave", {"I": "int branches", "M": "int a branch's delay step", "delays": "list each branch's delay",
    "symbol": "int bits an item", "trim": "bool|int take off the delay",
    "fill": "str{random} what the interleaver's delay lines start with (left out: zeros)"}, "forney")

INTERLEAVE = _config.register_domain("interleave", {"interleave": coding.Interleaver.load})

def _domain(kind):
    return "interleave" if kind == "interleave" else "fec"

def root() -> Path:
    """Directory holding the coding definitions"""
    return _config.find_config("fec")

def ls(path=None, blind=False):
    """List available FEC definitions by family: {"block/rs": [names], "conv/dvbs": [names], ...}

    blind: only what the blind tools try (rp._config.ls): no definitions tagged "example", and only the selected tags (rp.select_tags)"""
    return {**_config.ls("fec", path, blind=blind),
            **{f"interleave/{k}" if k != "interleave" else k: v for k, v in _config.ls("interleave", path, blind=blind).items()}}

def names(kind: str, sub=None, path=None, blind=False):
    """References of the definitions of a kind ("block", "conv", "interleave"), as `load(kind, ref)` takes them ("rs/204_188"), across families or just one

    blind: only what the blind tools try (rp._config.ls): no definitions tagged "example", and only the selected tags (rp.select_tags)"""
    out = []
    for key, v in ls(path, blind).items():
        k, _, family = key.partition("/")
        if k == kind and (sub is None or family == sub):
            out += [f"{family}/{n}" if family else n for n in v]
    return sorted(out)

def init(name: str, obj: dict, decoder=None) -> coding.Coding:
    """Initialize coding. decoder: a decoder type to use instead of the definition's (see `coding.Block.load`)"""
    base = str(obj["base"]).lower()
    if base not in _LOADERS:
        raise ConfigError(_s.unknown_coding_base_in_have(obj_get_base=obj.get('base'), name=name, sorted_loaders=sorted(_LOADERS)))
    return _LOADERS[base].load(name, obj, decoder)

def _find(kind, rest, path):
    dom = _domain(kind)
    file, parts = _config.locate(dom, rest, None if dom == "interleave" else kind, path)
    if file is None:
        return None, None
    return file, "/".join(parts if dom == "interleave" else parts[1:])

def locate(ref: str, path=None):
    """(file, kind, name) of a definition: `ref` is "<kind>/<path below it>" ("block/rs/204_188", "interleave/forney/12_17"), or
    a bare name one definition of any kind has. name is the path below the kind ("rs/204_188"): what the loaded code is called"""
    ref = str(ref).strip("/")
    kind, _, rest = ref.partition("/")
    if kind in KINDS and rest:
        file, name = _find(kind, rest, path)
        hits = [(file, kind, name)] if file is not None else []
    else:
        hits = [(f, k, n) for k in KINDS for f, n in [_find(k, ref, path)] if f is not None]
    if len(hits) > 1:
        raise ConfigError(_s.is_ambiguous(ref=ref, f_k_n=[f'{k}/{n}' for _, k, n in hits]))
    if not hits:
        have = [f"{k}/{n}" for k, names in ls(path).items() for n in names]
        raise FileNotFoundError(_s.no_code_definition_give_kind_name(ref=ref, kinds=KINDS, config_suggest_ref=_config.suggest(ref, have)))
    return hits[0]

def mother(generator, constraint=None):
    """The configured mother code (fec/conv/<mother>.json) with these generators, as "k7_171_133", or None: what a found
    punctured code extends"""
    from .types.conv import generators_of
    want = generators_of({"generator": generator, "constraint": constraint}).astype(int).tolist()
    for root in _config.layers("fec"):
        for f in sorted((root / "conv").glob("*.json")):
            obj = _config.read_raw(f)
            if "generator" in obj and generators_of(obj).astype(int).tolist() == want:
                return f.stem
    return None

def find(ref: str, path=None) -> Path:
    """File of a definition (see `locate`)"""
    return locate(ref, path)[0]

def permutation(ref):
    """The permutation an "interleave" key of a code's definition names: a definition's name (config/interleave), or {"name",
    "args"}; anything else (a list of indices) as it is"""
    if not isinstance(ref, (str, dict)):
        return ref
    name, args = (ref, {}) if isinstance(ref, str) else (ref["name"], ref.get("args", {}))
    return load(f"interleave/{name}", **args).encoder.src

def load(ref: str, path=None, decoder=None, **params) -> coding.Coding:
    """Load a code: `load("block/rs/204_188")`, `load("conv/k7_171_133/3_4")`, `load("interleave/forney/12_17")`
    (config/fec/<kind>/..., config/interleave/...; or below `path` instead of the shipped config)

    decoder: decode with another type than the definition's: "bcjr" or "viterbi" for conv, "trellis" for linear block codes
    params: values of the definition's "params" (`load("interleave/block/ieee80211a_ofdm", ncbps=96, nbpsc=2)`)
    """
    file, kind, name = locate(ref, path)
    return init(name, _config.resolve_file(file, params, f"{kind}/{name}"), decoder)

"""Link definitions, one resource each: config/crc, config/frame, config/header/link and config/compression;
`rp.link.load("crc/crc32_mpeg2")`

    crc    {"base": "crc", "type": "crc", "width": 16, "poly": "0x1021", "init": "0x0", "xorout": "0x0",
            "refin": false, "refout": false,       the reveng catalogue fields (numbers or hex strings)
            "check": "0x29b1"}                      optional: the CRC of b"123456789", verified on load
           width is 1 to 64 bits; encode / decode / syndrome work on bit streams of any length (see `crc`)
           {"base": "crc", "type": "composite",     a check from CRC parts over transformed views of the message
            "parts": [{"crc": "crc8_smbus"}, {"crc": "crc8_smbus", "input": ["nibble_swap"]}],
            "combine": "concat"}                    (or "xor"); goes wherever a crc does (see `rpps.link.check`)
           {"base": "crc", "type": "checksum",      a sum, ones' complement (Internet), Fletcher, Adler or XOR checksum
            "algorithm": "internet", ...}           (see `rpps.link.checksum`); goes wherever a crc does
    frame  {"base": "frame", "type": "hdlc", "flag": "0x7E", "stuff": 5, "nrzi": false,
            "fcs": "crc16_x25",                     the name of a crc definition
            "min_bytes": 4,
            "order": "lsb"}                         how each byte is sent: "lsb" (default) or "msb" first, the FCS's too
           {"base": "frame", "type": "bytes",       byte stuffing (SLIP, KISS, asynchronous PPP; see `bytestuff`)
            "flag": "0xC0", "escape": "0xDB",
            "escapes": {"0xC0": "0xDC", "0xDB": "0xDD"},   what follows the escape for each byte, or "xor": "0x20" for
            "fcs": null, "refin": false}                   the bytes in "escaped"; an optional fcs; refin: LSB first
    header {"base": "header", "type": "link", "fields": [...], "crc": ..., "payload": "..."}   fields, CRC and payload length of a
            frame's header, driven and published through a profile (see rpps.link.header)
    compression {"type": "context", ...}            header compression against stored contexts (see `rpps.link.context`),
            {"type": "deflate" | "lzs", ...}        or payload compression (see `rpps.link.payload`)
"""
from pathlib import Path

from .. import _config
from ..errors import ConfigError
from .encap import CRC, Frame
from .compression import Compression
from .. import _strings
_s = _strings.of(__name__)

KINDS = ("crc", "frame", "header", "compression")

# ---- the keys these definitions take (rpps._config.Key), checked when one loads

_CRC = {"width": "int bits", "poly": "int|str polynomial", "init": "int|str", "xorout": "int|str", "check": "int|str the check value",
    "refin": "bool", "refout": "bool", "pad": "int", "reject_zero": "bool fail an all zero frame",
    "keep": "int the check is the register's most significant bits, this many"}

_config.declare_definition("crc", {**_CRC, "width": "int! bits", "poly": "int|str! polynomial"})
_config.declare_definition("crc", {**_CRC, "width": "int! bits", "poly": "int|str! polynomial"}, "crc")
_config.declare_definition("crc", {"width": "int bits", "algorithm": "str the checksum", "check": "int|str", "endian": "str", "modulus": "int",
    "negate": "bool", "word": "int bits a word", "xorout": "int|str", "refin": "bool", "order": "str", "digits": "str{hex} the value sent as ASCII hex digits",
    "taps": "list parity: message bit positions per check bit", "poly": "int|str lfsr: the generator",
    "key": "int|str lfsr: the key register's start", "shift": "str{right,left} lfsr: which way it shifts"}, "checksum")
_config.declare_definition("crc", {"parts": "list! checks over views of the message", "combine": "str concatenated or XORed", "width": "int",
    "check": "int|str", "xorout": "int|str"}, "composite")


_FRAME = {"flag": "str|int the flag", "min_bytes": "int the shortest frame", "fcs": "str|dict its check",
    "payload_fields": "list fields read of the payload"}

_config.declare_definition("frame", {**_FRAME, "fcs": "str|dict! its check", "stuff": "int ones before a stuffed 0", "nrzi": "bool", "order": "str{msb,lsb}",
    "training": "str bits sent before a transmission's flags (a modem's run-in)", "idle": "int flags either side of the frames",
    "burst": "dict the frames in a burst with its length and Reed-Solomon (rpps.link.counted)"}, "hdlc")
_config.declare_definition("frame", {**_FRAME, "escape": "str|int the escape byte", "escaped": "list", "escapes": "dict", "xor": "str|int", "refin": "bool"}, "bytes")


_COMPRESS = {"compressed": "str", "count": "str", "length": "str|int", "first": "int", "history": "bool keep a history", "modulo": "int", "raw": "dict",
    "reset": "str", "tail": "str", "tx": "dict", "check": "dict", "fields": "list"}

_config.declare_definition("compression", {**_COMPRESS, "wrap": "str the stream's wrapper", "end": "bool", "flush": "str", "level": "int", "max": "int",
    "given": "str", "window": "int"}, "deflate")
_config.declare_definition("compression", {**_COMPRESS, "given": "str", "max": "int"}, "lzs")
_config.declare_definition("compression", {"codes": "dict!", "contexts": "int|dict!", "header": "list!", "length": "str|int!", "types": "dict!", "update": "list",
    "verify": "list", "valid": "str", "lost": "str", "lead": "dict", "given": "dict", "tx": "dict"}, "context")

DOMAINS = {"crc": _config.register_domain("crc", {"crc": CRC.load}), "frame": _config.register_domain("frame", {"frame": Frame.load}),
           "compression": _config.register_domain("compression", {"compression": Compression.load})}

def _header(name, obj):
    """A header definition: "physical" (known symbols and a short code: rp.symbol.Header) or "link" (fields, CRC, payload length)"""
    t = obj.get("type")
    if t == "physical":
        from ..symbol.frame import Header as PhysicalHeader
        return PhysicalHeader.load(name, obj)
    if t == "link":
        from .header import Header as LinkHeader
        return LinkHeader.load(name, obj)
    raise ConfigError(_s.one_of(what=f"header {name}: type", choices=('physical', 'link'), got=t))


_config.declare_definition("header", {"fields": "list! the header's fields", "crc": "str|dict its CRC", "fcs": "str|dict a check over the frame",
    "framed": "bool fixed frames", "groups": "dict", "length": "int", "order": "str{msb,lsb}", "payload": "str|int|dict its length",
    "payload_fields": "list", "payload_order": "str", "preamble": "dict known bits before", "postamble": "dict transmitting, known bits after the FCS",
    "whiten": "str|dict a sequence XORed onto the payload alone", "failed": "str drop or keep: a payload the code under it failed", "valid": "str an expression over the fields: where it fails the header failed", "payload_valid": "str an expression over the fields and the payload's: where it fails the frame failed",
    "with": "dict numbers `valid` may use", "blocks": "dict the payload as blocks of data bytes each with a CRC ({\"crc\", \"bytes\"})",
    "trailer": "int transmitting, zero bits after the frame (a tail; a `pad_to` control pads on to a multiple)"}, "link")
_config.declare_definition("header", {"code": "dict! the short code", "constellation": "str! its points", "fields": "list! the fields", "known": "dict known symbols",
    "cycle": "int", "max_errors": "int", "phase": "int", "rotate": "int|float", "turn": "dict"}, "physical")

HEADERS = _config.register_domain("header", {"header": _header}) # One resource for both kinds, whichever package is imported first

def root() -> Path:
    """Directory holding the encapsulation definitions"""
    return _config.find_config("crc")

def ls(path=None, blind=False):
    """List available definitions: {category: [names]}

    blind: only what the blind tools try (rp._config.ls): no definitions tagged "example", and only the selected tags (rp.select_tags)"""
    return {k: sorted(n for names in _config.ls(k, path, blind=blind).items() if k != "header" or names[0] == "link" for n in names[1])
            for k in KINDS}

def load(ref: str, path=None, **params):
    """Load a link definition by "<kind>/<name>": `load("crc/crc32_mpeg2")`, `load("frame/hdlc")`, `load("header/ble_adv")`
    (config/<kind>/<name>.json; a link header is config/header/link/<name>.json), or below `path`. kind: crc | frame | header |
    compression.
    A bare name works while one definition of those kinds has it"""
    ref = str(ref).strip("/")
    kind, _, rest = ref.partition("/")
    kinds = [kind] if kind in KINDS and rest else list(KINDS)
    rest = rest if kind in KINDS and rest else ref
    hits = [(k, *_config.locate(k, rest, "link" if k == "header" else None, path)) for k in kinds]
    hits = [h for h in hits if h[1] is not None]
    if len(hits) > 1:
        raise ConfigError(_s.is_ambiguous(ref=ref, f_k_rest=[f'{k}/{rest}' for k, _, _ in hits]))
    if not hits:
        have = [f"{kind}/{n}" for kind, names in ls(path).items() for n in names]
        raise FileNotFoundError(_s.no_link_definition_give_kind_name(ref=ref, kinds=KINDS, config_hint_ref=_config.hint(ref.partition('/')[0], ref, have)))
    k, file, parts = hits[0]
    build = lambda: _config.load_obj(k, parts[-1], _config.resolve_file(file, params, f"{k}/{rest}"))
    return _config.shared(k, file, params, build) if k in ("header", "crc", "frame") else build() # (a search shares its headers, CRCs and frames: `_config.shared`)

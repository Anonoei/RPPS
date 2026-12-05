"""What every shipped kind of definition takes (`rpps._config.declare_definition`): each key's type, whether the
definition needs it, and what it is. Defaults are the loaders' own. `python -m rpps keys <resource> [<type>]` prints
them. Data only: rpps._config reads it when a definition is first loaded"""
from ._config import declare_definition as declare

def _of(domain, keys, *types, base=None):
    for t in types or (None,):
        declare(domain, keys, t, base)

# ---- symbols and waves

_of("constellation", {"points": "list the points (or rings)", "rings": "list rings of points (PSK, APSK)",
                      "rotate": "float degrees every point is turned", "maps": "list bit maps",
                      "normalize": "bool unit mean power"})
_of("cpm", {"alphabet": "int symbols' levels", "h": "float|str|list modulation index, or several in turn",
            "pulse": "str! the frequency pulse (config/pulse)", "precoder": "str the precoder", "reduce": "int|any a reduced receiver",
            "mapping": "any the symbols' bit map"}, "cpm", None, base="cpm")
_of("cpm", {"alphabet": "int levels in", "stages": "list! the precoder's steps"}, "precoder", base="precoder")
_of("pulse", {k: "float the pulse's parameter" for k in ("beta", "bt", "b", "rho", "t1", "t2", "span", "gain")}
    | {"sps": "int samples a symbol", "taps": "list written out"}, "*")
_of("alphabet", {"bits": "int! bits a character", "codes": "dict! characters by code", "shifts": "dict shift characters",
                 "fold": "str case characters are folded to", "start": "str the shift it starts in"}, "fixed")
_of("alphabet", {"codes": "dict! characters by code", "separator": "int|str the gap between them", "gap": "dict longer gaps",
                 "fold": "str case folding"}, "prefix")
_of("multilevel", {"constellation": "str! the point set", "levels": "list! each level's code", "cells": "int cells",
                   "iterations": "int decoding passes", "order": "list|str the levels' order"})
_of("spacetime", {"matrix": "list! slots by ports, of symbols and conjugates", "normalize": "bool unit power"})
_of("layers", {"layers": "int! spatial layers", "group": "int symbols a turn", "pattern": "list which layer takes each"})
_of("layout", {"data": "int data symbols a frame", "runs": "list known symbols' runs", "frames": "list layouts taken in turn",
               "value": "float|list what runs without values hold", "scramble": "dict the data's turns"})
_of("ofdm", {"n_fft": "int! FFT size", "cp": "int! cyclic prefix", "carriers": "dict|list! the carriers used",
             "cells": "list pilots, preambles, reserved cells", "null": "list empty carriers", "cps": "list each symbol's prefix",
             "frame": "int symbols a frame", "frames": "int|list frames that differ", "head": "int symbols before",
             "period": "int a pattern's period", "differential": "str differential cells", "gap": "dict a gap before a frame",
             "turn": "str the cells' turn"})

# ---- sequences and scramblers

_SET = {"rate": "float chips a second", "rotate": "float|list degrees", "map": "str|list how values become symbols",
        "bit_order": "str{msb,lsb} a symbol's bits", "one": "int|float the value of a 1"}
_of("sequence", {"sequences": "list! recurrences", "skip": "int bits left out at the start"}, "recurrence")
_of("sequence", {"root": "int! the root", "length": "int! the length", "shift": "int cyclically advanced by",
                 "drop": "int an element left out"}, "zc")
_of("sequence", {"length": "int! values", "symbols": "str! the expression", "parts": "dict binary sequences the expression uses",
                 "values": "dict the numbers it uses", "let": "dict names worked out in order"}, "compose")
_of("beacon", {"scs": "float! the subcarrier spacing [Hz]", "map": "str! the OFDM map the signals are in",
               "layouts": "dict! the places the pair can be in: the map's arguments", "primary": "dict! hyp, values, args",
               "secondary": "dict! hyp, values, args", "n_ffts": "list the FFT sizes it takes", "identity": "str the hypotheses' sum",
               "search": "dict the primary's search: fft, band", "fields": "dict the published fields' names",
               "period": "float seconds the primary repeats in, where the map does not hold it",
               "track": "str{period,slots} cut into periods, or into slots through a Doppler",
               "slot": "dict a slot's symbols and prefixes (tracking in slots)", "patterns": "dict where the candidate blocks start",
               "auto": "dict the pattern of each numerology",
               "frame": "dict a frame's timing: subframe [s], subframes, half (tracking in slots)",
               "confirm": "dict how a profile's read of a block is run and read: values, needs, result",
               "defaults": "dict what a stage searches with where it is not told: span, resolution, acquire, lose, gate"})
_of("sequence", {"word": "int|str! the word", "bits": "int its length", "order": "str{msb,lsb} bit order"}, "word")
_of("sequence", {**_SET, "chips": "str|list! the chips"}, "chips")
_of("sequence", {**_SET, "sequences": "list! the waveforms"}, "set")
_of("sequence", {**_SET, "chips": "list! the code", "phases": "list! the phases", "offsets": "list the offsets"}, "phased")
_of("sequence", {**_SET, "count": "int! waveforms", "first": "int the first", "spacing": "int|float apart",
                 "length": "int chips"}, "tones")
_of("sequence", {**_SET, "first": "int the first", "length": "int chips", "shifted": "str|list shifted copies",
                 "step": "int|float a shift", "count": "int how many"}, "cyclic")
_of("sequence", {**_SET, "sequences": "list! the codes", "select": "dict the code of each value", "length": "int! chips"}, "gold")
_of("sequence", {"segments": "list! the pattern's parts", "unit": "int|float samples or chips a unit", "rate": "float units a second",
                 "data": "list where data goes", "guard": "dict guard bands", "length": "float units a frame",
                 "period": "int it repeats", "present": "float share present"}, "pattern")
_of("sequence", {"carriers": "list! the carriers", "copies": "list! the shifted repetitions", "fields": "list what it signals",
                 "length": "int! samples", "main": "int the main part", "n_fft": "int! FFT size", "scramble": "str its scrambler"},
    "repeated")
_of("scramble", {"sequence": "str|dict! the sequence XOR'd in", "frame": "dict restarts by frame", "period": "int bits it repeats",
                 "recover": "any recover the seed", "seed_component": "int which sequence a seed seeds",
                 "pass": "list positions of the period the sequence leaves as they are", "offset": "int where in the sequence it starts"}, "additive")
_of("scramble", {"poly": "list! the polynomial's exponents", "register": "str!{fibonacci,galois_left,galois_right} the register",
                 "seed": "list|int|str! its start"}, "feedthrough")

# ---- filters

_of("filter", {}, "*", base="window") # (a window's settings are its "params")
_F = {"units": "str{fs,hz} of its frequencies", "gain": "float gain", "fs": "float the rate it was designed at"}
_of("filter", {**_F, "taps": "list! the taps", "taps_imag": "list their imaginary parts", "normalize": "str \"dc\": unit gain at 0"},
    "taps", base="fir")
_of("filter", {**_F, "pass": "str! lowpass, highpass, bandpass or bandstop", "cutoff": "float|list the cutoff",
               "taps": "int length", "window": "str|dict the window", "transition": "float transition width",
               "atten_db": "float stopband attenuation", "normalize": "str \"dc\": unit gain at 0"}, "windowed", base="fir")
_of("filter", {**_F, "taps": "int! length", "bands": "list! band edges", "desired": "list! each band's gain",
               "weight": "list weights", "response": "str the response type", "normalize": "str"}, "remez", base="fir")
_of("filter", {**_F, "sos": "list second order sections"}, "sos", base="iir")
_of("filter", {**_F, "b": "list feedforward", "a": "list feedback"}, "ba", base="iir")
_of("filter", {**_F, "z": "list zeros", "p": "list poles", "k": "float gain"}, "zpk", base="iir")
for _t in ("butter", "cheby1", "cheby2"):
    _of("filter", {**_F, "order": "int order", "pass": "str which pass", "cutoff": "float|list cutoff",
                   "ripple_db": "float passband ripple", "atten_db": "float stopband attenuation"}, _t, base="iir")
_of("filter", {**_F, "shape": "str which biquad", "f0": "float frequency", "q": "float quality", "gain_db": "float gain"},
    "biquad", base="iir")
_of("filter", {**_F, "alpha": "float the pole"}, "single_pole", base="iir")

# ---- codes

_ANY = {"append": "list check bits after the word", "extend": "bool an overall parity bit", "shorten": "int|list message bits not sent",
        "puncture": "list|dict|int codeword positions not sent", "layout": "list|dict where each bit is sent", "xor": "int|list a pattern on the word",
        "pad": "int 0 bits after the word", "decoder": "str which decoder", "repeat": "int|list bits sent again", "send": "dict|list what is sent"}

def _fec(type_, keys):
    _of("fec", {**_ANY, **keys}, type_, base="block")

_N = {"n": "int! codeword bits", "k": "int! message bits"}
_fec("bch", {**_N, "m": "int the field GF(2^m)", "poly": "str|int its polynomial", "t": "int! errors corrected"})
_fec("cyclic", {**_N, "poly": "str|int! the generator", "t": "int errors corrected"})
_fec("linear", {"n": "int codeword bits", "k": "int message bits", "g": "list generator rows", "h": "list check rows",
                "p": "list parity part", "parity": "list each parity bit's message bits", "t": "int errors", "poly": "str|int",
                "osd": "dict ordered statistics (with \"decoder\": \"osd\")"})
_fec("repeat", {"count": "int! copies"})
_fec("rm", {"m": "int! variables", "r": "int! order"})
_fec("rs", {**_N, "m": "int bits a symbol", "poly": "str|int the field", "fcr": "int first root", "prim": "int root spacing",
            "basis": "str{conventional,dual} the symbols' basis", "beta": "int the dual basis' element"})
_fec("rs_soft", {**_N, "m": "int bits a symbol", "poly": "str|int the field", "fcr": "int first root", "prim": "int root spacing",
                 "basis": "str the symbols' basis", "beta": "int", "chase": "int unreliable symbols tried", "factor": "float",
                 "margin": "float", "seed": "int", "trials": "int decodes tried"})
_fec("ldpc", {"n": "int codeword bits", "k": "int message bits", "table": "list parity addresses", "group": "int bits a group",
              "checks": "list each check's bits", "h": "list dense checks", "shifts": "list quasi-cyclic shifts", "z": "int their size",
              "gallager": "dict a random construction", "alpha": "float min-sum scaling", "iters": "int iterations",
              "osd": "dict ordered statistics", "check": "str a CRC", "schedule": "str{layered,flooding}",
              "systematic": "str where the message is"})
_fec("nr_ldpc", {"sets": "list! the lifting sizes of each set", "columns": "int! the graph's columns",
                 "systematic": "int! its systematic columns", "z": "int lifting size", "e": "int! bits sent", "graph": "list! the graph", "k0": "list! each redundancy version's start",
                 "kp": "int! message and CRC bits", "kb": "int! columns Z is picked for", "ncb": "int circular buffer", "qm": "int bits a symbol",
                 "rv": "int redundancy version", "iters": "int", "alpha": "float", "check": "str a CRC", "schedule": "str"})
_fec("nr_polar", {"E": "int! bits sent", "K": "int! message and CRC bits", "crc": "str the CRC", "nmax": "int largest N as 2^nmax",
                  "list": "int list size", "interleave": "bool", "bil": "bool", "mask": "int CRC mask", "ones": "int ones before"})
_fec("polar", {**_N, "order": "str the bit order's sequence", "crc": "str a CRC", "list": "int list size",
               "design_db": "float design SNR", "frozen": "list frozen bits"})
_fec("product", {"rows": "str! the rows' code", "cols": "str! the columns' code", "iters": "int", "chase": "int", "lead": "int",
                 "reserved": "int", "offset": "str hex, the word's coset"})
_fec("concat", {"parts": "list! codes in turn"})
_fec("segmented", {"code": "str! the code", "words": "int! codewords", "length": "int! bits", "coded": "int coded bits"})
_fec("code_blocks", {"code": "str! each block's code", "length": "int! message bits", "args": "dict every block's",
                     "per_block": "dict! each block's own: a list per argument", "check": "str a CRC on each block"})
_fec("circular_buffer", {"length": "int! bits of each stream", "out": "int! bits sent", "streams": "int streams of the input",
                         "input": "str{interleaved,serial} how they arrive", "columns": "int the sub-block interleaver's",
                         "orders": "list each stream's column order", "offsets": "list each stream's step past it",
                         "collect": "list the buffer's groups of streams", "start": "int where reading starts",
                         "size": "int the soft buffer", "qm": "int bits a symbol"})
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
_of("fec", {"constraint": "int! length", "generator": "list! polynomials", "puncture": "list the pattern",
            "invert": "list outputs inverted", "termination": "str how it ends", "decoder": "str", "decode": "str", "encode": "str"},
    base="conv")
_of("fec", {"k": "int! message bits", "offsets": "list offset words", "parity": "list parity bits", "poly": "str|int",
            "burst": "int bursts corrected", "invert": "str which bits"}, base="words")
_of("interleave", {"perm": "list|dict the permutation", "rows": "int", "cols": "int", "row_perm": "list|dict", "col_perm": "list|dict",
                   "map": "str{from,to} which way perm reads", "length": "int", "symbol": "int bits an item", "fill": "str",
                   "pad": "int|list", "period": "int", "shift": "dict from block to block"}, "block")
_of("interleave", {"I": "int branches", "M": "int a branch's delay step", "delays": "list each branch's delay",
                   "symbol": "int bits an item", "trim": "bool|int take off the delay"}, "forney")

# ---- link, tables and the rest

_CRC = {"width": "int bits", "poly": "int|str polynomial", "init": "int|str", "xorout": "int|str", "check": "int|str the check value",
        "refin": "bool", "refout": "bool", "pad": "int", "reject_zero": "bool fail an all zero frame"}
_of("crc", {**_CRC, "width": "int! bits", "poly": "int|str! polynomial"}, None, "crc")
_of("crc", {"width": "int bits", "algorithm": "str the checksum", "check": "int|str", "endian": "str", "modulus": "int",
            "negate": "bool", "word": "int bits a word", "xorout": "int|str", "refin": "bool", "order": "str"}, "checksum")
_of("crc", {"parts": "list! checks over views of the message", "combine": "str concatenated or XORed", "width": "int",
            "check": "int|str", "xorout": "int|str"}, "composite")
_FRAME = {"flag": "str|int the flag", "min_bytes": "int the shortest frame", "fcs": "str|dict its check",
          "payload_fields": "list fields read of the payload"}
_of("frame", {**_FRAME, "fcs": "str|dict! its check", "stuff": "int ones before a stuffed 0", "nrzi": "bool", "order": "str{msb,lsb}"}, "hdlc")
_of("frame", {**_FRAME, "escape": "str|int the escape byte", "escaped": "list", "escapes": "dict", "xor": "str|int", "refin": "bool"},
    "bytes")
_of("header", {"fields": "list! the header's fields", "crc": "str|dict its CRC", "fcs": "str|dict a check over the frame",
               "framed": "bool fixed frames", "groups": "dict", "length": "int", "order": "str{msb,lsb}", "payload": "str|int|dict its length",
               "payload_fields": "list", "payload_order": "str", "preamble": "dict known bits before"}, "link")
_of("header", {"code": "dict! the short code", "constellation": "str! its points", "fields": "list! the fields", "known": "dict known symbols",
               "cycle": "int", "max_errors": "int", "phase": "int", "rotate": "int|float", "turn": "dict"}, "physical")
_COMPRESS = {"compressed": "str", "count": "str", "length": "str|int", "first": "int", "history": "bool keep a history", "modulo": "int", "raw": "dict",
             "reset": "str", "tail": "str", "tx": "dict", "check": "dict", "fields": "list"}
_of("compression", {**_COMPRESS, "wrap": "str the stream's wrapper", "end": "bool", "flush": "str", "level": "int", "max": "int",
                    "given": "str", "window": "int"}, "deflate")
_of("compression", {**_COMPRESS, "given": "str", "max": "int"}, "lzs")
_of("compression", {"codes": "dict!", "contexts": "int|dict!", "header": "list!", "length": "str|int!", "types": "dict!", "update": "list",
                    "verify": "list", "valid": "str", "lost": "str", "given": "dict", "tx": "dict"}, "context")
_of("encapsulation", {"header": "list! every packet's fields", "padding": "str! the padding's header", "length": "str! the length field",
                     "first": "str! a PDU starts", "last": "str! it ends", "id": "dict! the fragments' number", "total": "dict! the PDU's bytes",
                     "fields": "list! the PDU's own fields", "check": "str a fragmented PDU's CRC", "tx": "dict the header's fields to send"})
_of("linktype", {"dlt": "int! pcap link type", "arphrd": "int Linux interface type", "dissector": "str Wireshark's",
                 "fcs": "str its check", "from": "dict made of another link type", "proto": "str", "signature": "dict how to know one"})
_of("table", {"columns": "list! the columns", "rows": "list! the rows", "key": "str|list the columns looked up", "only": "dict"})
_of("system", {"title": "str its name", "features": "dict what is measured", "profile": "str the profile that decodes it"})
_of("plan", {"clock": "float|int ticks a second", "frame_types": "dict", "sequences": "dict", "tx_types": "dict",
             "assignments": "list|dict"}, base="plan")
_of("plan", {"clock": "float|int", "reference": "dict", "sections": "dict", "tables": "dict"}, base="builder")
_of("plan", {"rules": "list! what each frame holds", "counters": "dict from the frame number k",
             "values": "dict what the expressions read besides"}, base="periodic")

"""P25 phase 1 calls to audio, from the messages of the p25/tsdu profile: an extension of RPPS, outside the library

    python projects/p25_dmr/p25_calls.py data/p25.cf32 --fs 4M --cf 852.7M --freq 853.575M --seconds 90 --wav out/ --pcap calls.pcap

The profile (`p25/tsdu`, or `p25/channel`) frames and checks what a voice channel sends and gives it as messages: `nid` (which data unit),
`lc` (an LDU1's link control: talkgroup, source unit), `ess` (an LDU2's encryption sync: message indicator, algorithm, key; checked by its
Reed-Solomon code, a failed one is published failed) and `voice` (the nine IMBE frames of the unit, as received). Which to keep is the
profile's `kinds`: `rx(kinds={"nid", "lc", "ess"})` reads the calls without the voice. This module is what the library leaves out: it decides
whether a call is in the clear, and decodes its frames to audio with the vocoder here (`imbe.py`, TIA-102.BABA).

**Encrypted calls are never decoded**, and no key is used or tried. A voice frame is decoded only after an encryption sync that passed its
Reed-Solomon code has said 0x80 (unencrypted) for its pair of units: an LDU1 waits for the LDU2 after it, so audio comes one unit (180 ms)
late. An LDU2 that fails its check lets the call's earlier verdict stand for `INHERIT` pairs when it was clear, and else nothing is decoded; a
call that was found encrypted stays so until its link control names another call or a terminator ends it. What is not decoded is silence.

    calls = Calls()
    for m in messages:                 # of rx.take_messages(), in order
        calls.feed(m)
    for segment in calls.finish():     # {"tg", "src", "algid", "kid", "clear", "why", "start", "pcm" (8 kS/s, floats in 16-bit units)}
        ...
"""
import argparse
import struct
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1])); import _paths  # noqa: E402,F401
import capture_file  # noqa: E402
from quantities import mhz, seconds  # noqa: E402

import numpy as np

import rpps as rp
import imbe

INHERIT = 2    # pairs a clear verdict carries over when the encryption sync that would renew it fails its check
CLEAR = 0x80   # the algorithm ID of an unencrypted call (TIA-102.BAAA-A 5.4)
RATE = 8000
ALGO = {0x80: "unencrypted", 0x81: "DES-OFB", 0x83: "3DES", 0x84: "AES-256", 0x85: "AES-128", 0x9F: "DES-XL", 0xAA: "ADP (RC4)"}
LDU1, LDU2 = 5, 10
TERMINATORS = (3, 15) # TDU, TDULC: the call is over


def units(messages):
    """The messages of a profile grouped by data unit: [{"duid", "sample", "time", "lc", "ess", "voice"}] in stream order. A part that failed its
    check is None (nothing read from it is believed); `voice` is the 1296 bits of the nine frames, as 9 arrays of 144 bits"""
    out = []
    for m in sorted(messages, key=lambda m: m.sample):
        if m.kind == "nid":
            out.append({"duid": m.fields.get("duid"), "sample": m.sample, "time": m.time, "nid_ok": m.crc_ok is not False,
                        "lc": None, "ess": None, "voice": None})
        elif out and m.kind in ("lc", "ess", "voice"):
            u = out[-1]
            if m.kind == "voice":
                bits = np.unpackbits(np.frombuffer(m.payload, np.uint8))[:1296]
                u["voice"] = bits.reshape(9, 144)
            elif m.crc_ok is not False:
                u[m.kind] = m.fields
    return out


class Calls:
    """Decide and decode, unit by unit (see the module)"""

    def __init__(self, inherit=INHERIT):
        self.inherit = inherit
        self.dec = imbe.Decoder()
        self.pending, self.call, self.clear, self.since = [], None, None, 0
        self.segments, self.seg = [], None
        self._unit_at = 0

    def feed(self, m):
        """One message of the profile, in order (`nid` starts a unit)"""
        self._buf = getattr(self, "_buf", [])
        if m.kind == "nid" and self._buf:
            self._take(units(self._buf))
            self._buf = []
        self._buf.append(m)

    def finish(self):
        """What is left, and the calls: the segments (a run of units of one call and one verdict)"""
        if getattr(self, "_buf", None):
            self._take(units(self._buf))
            self._buf = []
        self._resolve(*self._verdict(None))
        self._end()
        return self.segments

    def _take(self, units_):
        for u in units_:
            duid = u["duid"]
            if duid == LDU1 and u["voice"] is not None:
                if self.pending:
                    self._resolve(*self._verdict(None))
                lc = u["lc"]
                if lc is not None and lc["lcf"] == 0:
                    args = bytes(lc["args"])
                    call = (int.from_bytes(args[2:4], "big"), int.from_bytes(args[4:7], "big"))
                    if self.call is not None and call != self.call:
                        self._end()
                        self.clear = None
                    self.call = call
                self.pending = [u]
            elif duid == LDU2 and u["voice"] is not None:
                self._resolve(*self._verdict(u["ess"]), extra=u)
            elif duid in TERMINATORS:
                self._resolve(*self._verdict(None))
                self._end()
                self.call, self.clear = None, None

    def _verdict(self, ess):
        """(clear, why, ess) for the units waiting: from a checked encryption sync, else what the call said before"""
        if ess is not None:
            clear = ess["algid"] == CLEAR and self.clear is not False # (encrypted stays so until another call)
            self.clear, self.since = clear, 0
            return clear, ("clear" if clear else f"encrypted: {ALGO.get(ess['algid'], hex(ess['algid']))}"), ess
        self.since += 1
        if self.clear is True and self.since <= self.inherit:
            return True, "clear (earlier check)", None
        return False, "encrypted" if self.clear is False else "unchecked", None

    def _resolve(self, clear, why, ess, extra=None):
        us = self.pending + ([extra] if extra is not None else [])
        self.pending = []
        for u in us:
            seg = self._segment(clear, why, ess, u)
            if clear:
                pcm = np.concatenate([self.dec.decode(f) for f in u["voice"]])
            else:
                pcm = np.zeros(len(u["voice"])*imbe.N)
                self.dec = imbe.Decoder() # (what follows is predicted from nothing)
            seg["pcm"].append(pcm)

    def _segment(self, clear, why, ess, u):
        tg, src = self.call if self.call else (None, None)
        if self.seg is None or (self.seg["tg"], self.seg["src"], self.seg["clear"]) != (tg, src, clear):
            self._end()
            self.seg = {"tg": tg, "src": src, "clear": clear, "why": why, "start": u["time"] if u["time"] is not None else u["sample"],
                        "algid": None if ess is None else ess["algid"], "kid": None if ess is None else ess["kid"], "pcm": []}
        elif ess is not None and self.seg["algid"] is None:
            self.seg["algid"], self.seg["kid"] = ess["algid"], ess["kid"]
        return self.seg

    def _end(self):
        if self.seg is not None:
            self.seg["pcm"] = np.concatenate(self.seg["pcm"]) if self.seg["pcm"] else np.zeros(0)
            self.segments.append(self.seg)
            self.seg = None


# ---- output: a WAV a call, and RTP (G.711 mu-law, 8 kHz) in a pcap that Wireshark plays (Telephony, RTP, RTP Streams, Play Streams)

def mulaw(pcm):
    """G.711 mu-law bytes of floats in 16-bit units"""
    x = np.clip(np.asarray(pcm, float), -32768, 32767)
    sign = (x < 0).astype(np.int32)
    mag = np.minimum(np.abs(x).astype(np.int32) + 132, 32767)
    exp = np.floor(np.log2(mag)).astype(np.int32) - 7
    mant = (mag >> (exp + 3)) & 0x0F
    return (~((sign << 7) | (exp << 4) | mant) & 0xFF).astype(np.uint8)


def write_pcap(path, segments, tg_port=5004):
    """Each decoded segment as one RTP stream (PCMU, 20 ms packets) over UDP / IPv4 / Ethernet in a classic pcap; ports distinguish the calls"""
    out = [struct.pack("<IHHiIII", 0xA1B2C3D4, 2, 4, 0, 0, 65535, 1)]
    for k, seg in enumerate(s for s in segments if s["clear"] and len(s["pcm"])):
        data = mulaw(seg["pcm"])
        ssrc, port = 0x25000000 + k, tg_port + 2*k
        t0 = float(seg["start"]) if isinstance(seg["start"], float) else 0.0
        for i in range(0, len(data) - 159, 160):
            rtp = struct.pack(">BBHII", 0x80, 0, (i//160) & 0xFFFF, i, ssrc) + data[i:i + 160].tobytes()
            udp = struct.pack(">HHHH", port, port, 8 + len(rtp), 0) + rtp
            ip = struct.pack(">BBHHHBBH4s4s", 0x45, 0, 20 + len(udp), 0, 0, 64, 17, 0, bytes([10, 25, 0, 1 + k % 250]), bytes([10, 25, 0, 254]))
            s = sum(struct.unpack(">10H", ip)); s = (s & 0xFFFF) + (s >> 16); ip = ip[:10] + struct.pack(">H", ~s & 0xFFFF) + ip[12:]
            frame = bytes(6) + bytes([2, 0, 0, 0, 0, 1]) + b"\x08\x00" + ip + udp
            t = t0 + i/RATE
            out.append(struct.pack("<IIII", int(t), int((t % 1)*1e6), len(frame), len(frame)) + frame)
    Path(path).write_bytes(b"".join(out))


def write_wavs(folder, segments):
    """A WAV file for each decoded call (levelled to a peak of 24000: the vocoder's output is in 16-bit units, quiet calls are very low)"""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for k, seg in enumerate(s for s in segments if s["clear"] and len(s["pcm"])):
        y = seg["pcm"]
        y = y*(24000/max(np.abs(y).max(), 1.0))
        path = folder/f"call_{k + 1:03d}_tg{seg['tg']}_src{seg['src']}.wav"
        rp.source.write_wav(path, y.astype(np.int16), RATE)
        paths.append(path)
    return paths


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file")
    ap.add_argument("--fs", type=mhz, required=True, help="[samples/s, as 8M]")
    ap.add_argument("--cf", type=mhz, required=True, help="[Hz, as 409M]")
    ap.add_argument("--freq", type=mhz, required=True)
    ap.add_argument("--seconds", type=seconds, default=20.0)
    ap.add_argument("--profile", default="p25/tsdu", help="the profile (p25/tsdu: one voice channel; p25/channel follows a phase change)")
    ap.add_argument("--wav", metavar="DIR", help="a WAV file for each clear call, here")
    ap.add_argument("--pcap", metavar="FILE", help="the clear calls as RTP (PCMU) in a pcap, to play in Wireshark")
    a = ap.parse_args(argv)
    fs = a.fs*1e6
    x = capture_file.load(a.file, a.seconds, fs)
    dec = rp.profile.Decoder(a.profile, fs, offset=(a.freq - a.cf)*1e6, cf=a.cf*1e6)
    calls = Calls()
    block = int(fs)
    for i in range(0, len(x), block):
        for m in dec.feed(x[i:i + block]):
            calls.feed(m)
    for m in dec.close():
        calls.feed(m)
    segments = calls.finish()
    if not segments:
        print("no voice units (LDU1 / LDU2) on this channel")
        return
    for k, s in enumerate(segments):
        what = f"{len(s['pcm'])/RATE:.1f} s, talkgroup {s['tg']}, source {s['src']}, algorithm {ALGO.get(s['algid'], s['algid'])}, key {s['kid']}"
        print(f"call {k + 1}: {what}: {s['why']}" + ("" if s["clear"] else "  -> not decoded"))
    if a.wav:
        for p in write_wavs(a.wav, segments):
            print("wrote", p)
    if a.pcap:
        write_pcap(a.pcap, segments)
        print("wrote", a.pcap)


if __name__ == "__main__":
    main()

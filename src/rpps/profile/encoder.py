"""Packets to samples through a profile's transmitter: what a capture rule gives on receive, sent back out

    enc = rp.profile.Encoder("ieee802154/2450", rate=250e3)
    for pkt in rp.source.Tun("rpps1", linktype="ieee802_15_4_nofcs").packets():   # what the system sends
        enc.packet(pkt) >> radio                                                   # (rp.source.DeviceSink)
    enc.flush() >> radio

A packet is the bytes a profile's capture rule (rpps.link.capture) makes of a message kind: the rule is undone (its
transforms in reverse), its included parts split back: a header part read into the fields of the frame (the header's
own schema), an FCS part dropped (the transmitter makes it), the payload sent with those fields over the profile's
defaults and the Encoder's. Each packet is one frame (a burst profile: one burst, placed by its burst step).
`bits(...)` sends bits as they are (`rpps tx` does), `gap` seconds of silence after each.

A profile that says what a transmitter sends with no frame to send (its "idle", rpps.profile.idle) can send continuously,
`Encoder(..., continuous=True)`: one stream that never stops, the frames of the packets put into it where a flag or unit ends,
`fill(seconds)` what it sends while none is waiting, `flush()` its end:

    enc = rp.profile.Encoder("ax25/afsk1200", rate=1200, continuous=True)
    radio.write(enc.fill(0.05))                         # key up: TXDELAY flags, then flags
    radio.write(enc.packet(pkt))                        # a frame, with no gap and no restart around it
    radio.write(enc.fill(0.05))                         # flags again
    radio.write(enc.flush())                            # the flags that end a transmission

`rp.profile.ContinuousTx` runs that against a radio.

A profile that takes an FM channel's audio (AX.25) says the deviation it is sent with (`requires` "fm"), and the Encoder
gives that channel, as the Decoder takes it: the transmitter's tones at the profile's `center` as audio, FM modulated.

A profile that ends in branches (rpps.profile.branch_tx) sends each packet as a frame of the branch that gives its kind.
Its fields are {step id: {field: value}}, a bare field being that kind's step's; a branch code that spans frames gives a
frame's samples once the packets after it fill it, the rest with `flush()`.
"""
import numpy as np
from pysdrlib import units

from .. import _strings
from .._sentinel import SENTINEL
from ..errors import ConfigError

_s = _strings.of(__name__)

class Encoder:
    """A profile's transmitter, a packet (or a block of bits) at a time (see module)

    profile: a Profile or a name (params: its parameters); rate: the data's rate at the transmitter's first step (bits or
    symbols a second); kind: the message kind whose capture rule a packet follows (default: the one rule the profile has
    that captures, else its only kind); fields: the fields of every frame, over the profile's (a packet's own header over
    these). gap: seconds of silence after each packet or block (a profile without a burst step); hop, rate_out: a burst
    profile's carrier offsets cycled burst by burst and its output rate. linktype: the packets' link type when it isn't the
    rule's but one it converts from (802.15.4 without FCS off a Linux interface: the FCS is made). continuous: one stream
    that never stops (see the module): no gap, and nothing is flushed between packets. count: packets sent; Fs: the output's
    rate"""
    def __init__(self, profile, data_rate=SENTINEL, /, kind=None, fields=None, gap=None, hop=None, rate_out=None,
                 linktype=None, continuous=False, **params):
        if data_rate is SENTINEL: # (given by name; given first, a `rate` keyword is free for a profile's own param: a code rate)
            if "rate" not in params:
                raise TypeError(_s.encoder_give_the_data_rate())
            data_rate = params.pop("rate")
        rate = data_rate
        from .branch_tx import BranchTxRunner
        from .burst import BurstTxRunner
        from .profile import Profile, load
        self.profile = profile if isinstance(profile, Profile) else load(profile, **params)
        self.rate, self.fields, self.gap = float(rate), dict(fields or {}), gap
        self.tx = self.profile.tx(continuous=bool(continuous))
        self.bursts = isinstance(self.tx, BurstTxRunner)
        self.branches = isinstance(self.tx, BranchTxRunner)
        if self.branches and gap is not None:
            raise ConfigError(_s.ends_in_branches_whose_frames_come(profile_name=self.profile.name))
        if self.bursts:
            bt = self.tx.burst_tx
            if gap is not None:
                bt.gap_s = gap
            if hop:
                bt.hop = [float(f) for f in hop]
            if rate_out:
                bt.Fs = rate_out
            bt.reset()
        elif hop or rate_out:
            raise ConfigError(_s.has_no_burst_step_hop_and(profile_name=self.profile.name))
        self.continuous = bool(continuous)
        if self.continuous:
            if not self.profile.continuous():
                why = ("it is a burst signal: its bursts are placed by the burst step" if self.bursts else
                       "its frames are given, not those of a plan or counters" if self.branches and not self.profile.stream() else
                       "it is a stream that never stops, and its definition does not say what it sends with no data "
                       "(an \"idle\" block, rpps.profile.idle): that fact is missing")
                raise ConfigError(_s.continuous_transmit(profile_name=self.profile.name, why=why))
            if gap is not None:
                raise ConfigError(_s.continuous_transmit_has_no_gap_what(profile_name=self.profile.name))
            if hasattr(self.tx, "strict"):
                self.tx.strict = True # (a frame its receiver would not read, a bad packet, is refused: ValueError)
        self.kind, self.linktype = kind, linktype
        self._rule = self._op = None
        self.stream, self.Fs, self.count = None, None, 0
        self._fm = self._fm_of()
        self._fm_at = (0, 0.0) # (samples sent: the audio's place; the FM phase they ended at)

    def _fm_of(self):
        """(deviation, audio center) [Hz] of the FM channel the profile's audio is sent on; None: sent as it is"""
        p = self.profile
        req = p.obj.get("requires") or {}
        if "fm" not in req or self.bursts or self.branches:
            return None
        from .catalogue import requirements
        dev = requirements(req, p.params, name=f"profile/{p.name}")["fm"]
        return (dev, float(p.params.get("center", 0.0))) if dev else None

    def _air(self, o):
        """The samples of a runner's output as they are sent: an FM channel's audio modulated onto it"""
        x = np.asarray(o.data, dtype=np.complex64)
        if self._fm is None or not len(x):
            return x
        dev, center = self._fm
        Fs = float(o.Fs)
        if Fs < 2*(dev + center):
            raise ConfigError(_s.encoder_fm_needs_a_rate(profile_name=self.profile.name, fs=units.format(Fs, "S/s"), need=units.format(2*(dev + center), "S/s")))
        at, phase = self._fm_at
        t = at + np.arange(len(x), dtype=np.int64)
        audio = np.real(x*np.exp(2j*np.pi*np.remainder(t*(center/Fs), 1.0)))
        ph = phase + np.cumsum((2*np.pi*dev/Fs)*audio)
        self._fm_at = (at + len(x), float(np.remainder(ph[-1], 2*np.pi)))
        return np.exp(1j*ph).astype(np.complex64)

    # ---- bits

    def bits(self, bits, fields=None, last=False, override=None, spoil=False):
        """The samples of these bits (bool, MSB first; or bytes) sent as one frame, or burst (a profile that ends in
        branches: those of the frames that are full by now)

        override, spoil: a frame made wrong on purpose (rpps.profile.fuzz): `override` is {header field: value} sent as
        it is, the fields the header works out (a length) too; spoil sends a wrong check"""
        if override or spoil:
            return self._forced(dict(override or {}), spoil, lambda: self.bits(bits, fields, last))
        import rpps as rp

        from .branch_tx import BranchTxRunner
        if isinstance(bits, (bytes, bytearray)):
            bits = np.unpackbits(np.frombuffer(bytes(bits), np.uint8)).astype(bool)
        f = {**self.fields, **(fields or {})} or None
        if self.continuous and self.branches: # (a packet waits for the next idle frame with room for it: at most one frame)
            item = np.asarray(bits, bool) if not fields else {"payload": np.asarray(bits, bool), "fields": dict(fields)}
            self.tx.queue(item, self._branch()[0] if len(self.tx.fills) != 1 else None)
            self.count += 1
            return self._out(None)
        if self.continuous: # (one stream: no flush, no gap, a stream that is only ended by `flush()`)
            o = self.tx(rp.Data(np.asarray(bits, bool), Fs=self.rate, sps=1, flush=last), fields=f, flush=last)
            self.count += 1
            return self._out(o)
        if self.branches:
            branch, step = self._branch()
            nested = {k: v for k, v in (f or {}).items() if isinstance(v, (dict, list))}
            if flat := {k: v for k, v in (f or {}).items() if k not in nested}:
                nested[step] = {**flat, **nested.get(step, {})}
            o = self.tx({branch: np.asarray(bits, bool)}, fields=nested, rate=self.rate, flush=last)
            x = np.asarray(o.data, dtype=np.complex64)
        elif self.bursts:
            run = self.tx.make_post()
            if isinstance(run, BranchTxRunner): # (a burst that is a frame of branches: the packet is its one branch's)
                if len(run.chains) != 1:
                    raise ConfigError(_s.its_bursts_have_the_branches_send(profile_name=self.profile.name, sorted_run_chains=sorted(run.chains)))
                o = self.tx([{next(iter(run.chains)): np.asarray(bits, bool)}], fields=[f], rate=self.rate, flush=last)
            else:
                o = self.tx(rp.Data(np.asarray(bits, bool), Fs=self.rate, sps=1), fields=f, flush=last)
            x = np.asarray(o.data, dtype=np.complex64)
        else:
            d = rp.Data(np.asarray(bits, bool), Fs=self.rate, sps=1, stream=self.stream, flush=True)
            self.stream = d.stream
            o = self.tx(d, fields=f)
            x = self._air(o)
            if self.gap:
                x = np.concatenate((x, np.zeros(int(round(self.gap*o.Fs)), np.complex64)))
        self.Fs = o.Fs
        self.count += 1
        return rp.Data(x, Fs=o.Fs)

    def nested(self):
        """Whether frames are made of branches, their fields {step: {field: value}} (a profile that ends in them, or whose bursts do)"""
        from .branch_tx import BranchTxRunner
        return self.branches or self.bursts and isinstance(self.tx.make_post(), BranchTxRunner)

    def _out(self, o):
        """A runner's output as samples (nothing: none)"""
        import rpps as rp
        if o is None:
            return rp.Data(np.zeros(0, np.complex64), Fs=self.Fs or 1.0)
        self.Fs = o.Fs
        return rp.Data(self._air(o), Fs=o.Fs, sps=o.sps)

    def units(self, seconds):
        """How many of the profile's idle units (a flag, an MPEG packet) last `seconds` at the data rate, at least one"""
        return self.tx.pace(seconds, self.rate)

    def fill(self, seconds=None, units=None):
        """What a continuous transmitter sends while it has no packet: `units` of the profile's idle (a flag), or as many as
        last `seconds` (at least one). The first call of a stream starts it (the training and TXDELAY first)"""
        if not self.continuous:
            raise ConfigError(_s.fill_is_for_encoder_continuous_true(profile_name=self.profile.name))
        if (seconds is None) == (units is None):
            raise ValueError(_s.fill_seconds_or_units_one_of())
        n = int(units) if units is not None else self.units(seconds)
        return self._out(self.tx.fill(n, rate=self.rate))

    def single(self, bits, fields=None, override=None, spoil=False):
        """One frame or burst complete in itself, from a transmitter started anew: what a reply or a test sends, nothing
        held back for the next one"""
        if self.continuous:
            raise ConfigError(_s.continuous_transmit_is_one_stream_no(profile_name=self.profile.name))
        if self.bursts:
            self.tx.burst_tx.reset()
        else:
            self.tx, self.stream, self._fm_at = self.profile.tx(), None, (0, 0.0)
        out = self.bits(bits, fields, last=True, override=override, spoil=spoil)
        if self.bursts:
            self.tx.burst_tx.reset()
        return out

    def header(self):
        """The link header the frames are built with (rpps.link.header.Header)"""
        from ..link.header import Header
        found = [op for _, op in self.tx.ops if isinstance(op, Header)]
        if len(found) > 1:
            name = getattr(self.rule()[1], "name", None)
            found = [op for op in found if op.name == name] or found
        if not found:
            raise ConfigError(_s.sends_no_link_header_no_fields(profile_name=self.profile.name))
        return found[0]

    def _forced(self, override, spoil, send):
        """send() with the header of the transmitter made to send a wrong frame"""
        if self.branches:
            raise ConfigError(_s.ends_in_branches_its_headers_can(profile_name=self.profile.name))
        name = self.header().name
        set_ = []
        def force(run):
            for _, op in run.ops:
                if getattr(op, "name", None) == name and hasattr(op, "override"):
                    op.override, op.spoil = override, spoil
                    set_.append(op)
            return run
        make = None
        if self.bursts: # (each burst gets a runner of its own)
            make = self.tx.make_post
            self.tx.make_post = lambda *a: force(make(*a))
        else:
            force(self.tx)
        try:
            return send()
        finally:
            if make is not None:
                self.tx.make_post = make
            for op in set_:
                op.override, op.spoil = {}, False

    def flush(self):
        """A burst or branch profile: the samples not given yet (the stream ends); otherwise nothing"""
        import rpps as rp
        if self.continuous and self.branches: # (packets still queued go out in frames, then the end's drain)
            parts = []
            while self.tx.queued():
                parts.append(self.tx.fill(1, rate=self.rate))
            parts.append(self.tx.flush())
            return self._out(rp.Data(np.concatenate([np.asarray(o.data) for o in parts if o is not None]), Fs=parts[0].Fs))
        if self.continuous: # (the flags a transmission ends with, and the stream ends)
            return self._out(self.tx.flush())
        if not (self.bursts or self.branches):
            return rp.Data(np.zeros(0, np.complex64), Fs=self.Fs or 1.0)
        o = self.tx.flush()
        return rp.Data(np.asarray(o.data, dtype=np.complex64), Fs=o.Fs)

    def _branch(self):
        """(the branch that gives the packets' kind, the step that emits it)"""
        self.rule()
        sid = self.profile.kinds()[self.kind]
        for name, c in self.tx.chains.items():
            if any(st.id == sid for st in c.steps):
                return name, sid
        raise ConfigError(_s.encoder_kind_is_not_a_branch(profile_name=self.profile.name, kind=self.kind))

    # ---- packets

    def rule(self):
        """(the capture rule a packet follows, the step that emits its kind)"""
        if self._rule is None:
            p = self.profile
            kinds = p.kinds()
            kind = self.kind
            if kind is None:
                ruled = [k for k, r in p.capture.rules.items() if r is not False]
                kind = ruled[0] if len(ruled) == 1 else (next(iter(kinds)) if len(kinds) == 1 else None)
                if kind is None:
                    raise ConfigError(_s.encoder_which_kind_s_packets_kind(p_name=p.name, sorted_kinds=sorted(kinds)))
            if kind not in kinds:
                raise ConfigError(_s.encoder_no_message_kind_gives(p_name=p.name, kind=kind, sorted_kinds=sorted(kinds)))
            r = p.capture.rule(kind)
            if r is False:
                raise ConfigError(_s.encoder_kind_is_not_captured_capture(p_name=p.name, kind=kind))
            sid = kinds[kind]
            st = next(st for st in p.flat(p.steps) if st.id == sid)
            self._rule, self._op, self.kind = r, (st.obj if st.obj is not None else (st.rx[-1][1] if st.rx else None)), kind
        return self._rule, self._op

    def unpacket(self, data, linktype=None):
        """(payload bits, fields) of a packet (of `linktype`: the Encoder's, else the rule's): the capture rule undone,
        its parts split"""
        rule, op = self.rule()
        lt = linktype if linktype is not None else self.linktype
        if lt is not None and rule.linktype is not None:
            from ..link.capture import convert
            data = convert(data, lt, rule.linktype) # (packets of a link type the rule's is made from)
        body, fields = rule.unpacket(data)
        bits = np.unpackbits(np.frombuffer(body, np.uint8)).astype(bool)
        parts = list(rule.include)
        if "fcs" in parts:
            if parts[-1] != "fcs":
                raise ConfigError(_s.encoder_an_included_fcs_is_sent(profile_name=self.profile.name))
            n = _fcs_bits(op)
            bits = bits[:len(bits) - n]
            parts.pop()
        if parts and parts[0] == "header":
            from ..link.header import Header
            if not isinstance(op, Header):
                raise ConfigError(_s.encoder_kind_has_no_header_step(profile_name=self.profile.name, kind=self.kind))
            sent = op.wire_order(bits, op.order == "lsb") # (its own inverse: as sent)
            n = op.need(sent[:op.header_bits or len(sent)])
            values, ok = op.parse(sent[:n])
            if not ok:
                raise ValueError(_s.encoder_the_packet_s_header_fails(profile_name=self.profile.name))
            computed = {f["name"] for f in op.fields if "tx" in f}
            fields.update({k: v for k, v in values.items() if k in op.values and k not in computed})
            bits = bits[n:]
            parts.pop(0)
        if parts != ["payload"]:
            raise ConfigError(_s.encoder_a_packet_of_parts_can(profile_name=self.profile.name, rule_include=rule.include))
        return bits, fields

    def packet(self, data, fields=None, last=False, linktype=None):
        """The samples of one packet (bytes of the capture rule's link type, or of `linktype`), as one frame or burst"""
        bits, f = self.unpacket(data, linktype)
        return self.bits(bits, {**f, **(fields or {})}, last)

def _fcs_bits(op):
    if op is None:
        return 0
    if hasattr(op, "fcs_bits"):
        return int(op.fcs_bits)
    coder = getattr(op, "encoder", None)
    fcs = getattr(coder, "fcs", None)
    return int(fcs.width) if fcs is not None else 0

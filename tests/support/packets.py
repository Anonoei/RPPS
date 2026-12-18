"""Feeding packet operators (rpps.link.compression) as a profile's runner does"""
import numpy as np

import rpps as rp


def bits(p):
    return np.unpackbits(np.frombuffer(bytes(p), np.uint8)).astype(bool)

def feed(op, sent, decode=True, rng=None, framed=False, failed=()):
    """Each (packet bytes, controls) through op: ([(bytes out, what was published of it)], [(message fields, crc_ok)],
    est). framed: each packet started by control(frame=, length=) and fed in blocks cut at random (rng), empty ones
    too. failed: the packets a decoder before could not decode"""
    stream, ctx, out, messages, pos = None, {}, [], [], 0
    for k, (p, controls) in enumerate(sent):
        x = bits(p)
        if framed:
            op.control(frame=k, length=len(x), **controls)
        elif controls:
            op.control(**controls)
        i, buf = 0, []
        while True:
            n = len(x) - i if rng is None else min(int(rng.integers(0, 90)), len(x) - i)
            last = i + n >= len(x)
            d = rp.Data(x[i:i + n], Fs=1e3, sps=1, stream=stream, ctx=ctx, flush=last and k == len(sent) - 1)
            stream = d.stream
            d.meta.pos = pos + i
            if k in failed:
                d.failed = np.ones(n, bool)
            y = d / op if decode else d * op
            ctx = {key: v for key, v in y.ctx.items() if not isinstance(key, str)}
            buf.append(np.asarray(y.data, bool))
            if stream.control is not None:
                got = [pub for _, pub, *_ in stream.control.published]
                if got:
                    y_all = np.concatenate(buf)
                    for pub in got:
                        n_bits = pub["packet_bits"]
                        out.append((np.packbits(y_all[len(y_all) - n_bits:]).tobytes(), pub))
                messages += [(m[2], m[4]) for m in stream.control.messages]
                stream.control.published, stream.control.anchors, stream.control.messages = [], [], []
            i += n
            if last:
                break
        pos += len(x)
    name = op.name if decode else f"{op.name}.tx"
    return out, messages, stream.est.get(name, {}) if stream is not None else {}

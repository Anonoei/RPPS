"""Blocks of a stream cut and put together again, with what goes along with their items (rpps.profile.runner)"""
import numpy as np

from ..base import dtype
from ..base.rpps import FLUSH, failed_of, join_weights


def _one_width(parts):
    """Channel estimates of differing port counts (a control changed it within a block), as wide as the widest to be one
    array: the ports a part has not got are NaN, and `_own_ports` takes them off where the block is cut again"""
    width = max(c.shape[-1] for c in parts)
    if all(c.shape[-1] == width for c in parts):
        return parts
    return [c if c.shape[-1] == width else
            np.concatenate((c, np.full((*c.shape[:-1], width - c.shape[-1]), np.nan, c.dtype)), axis=-1) for c in parts]

def _own_ports(c):
    """A piece of a channel estimate without the trailing ports `_one_width` filled in for all of it"""
    if c.ndim < 2 or not len(c) or not np.isnan(c[(0,)*(c.ndim - 1) + (-1,)]):
        return c
    width = c.shape[-1]
    while width > 1 and np.isnan(c[..., width - 1]).all():
        width -= 1
    return c[..., :width]

def cut(data, a, b, ctx, flush):
    """Items a..b of a block, as a block of the same stream at its own position"""
    meta = data.meta.fork()
    meta.pos = data.meta.pos + a
    c = dict(ctx)
    c[FLUSH] = bool(flush)
    out = type(data)(np.asarray(data.data)[a:b], data.CAT, data.DT, c, meta, data.REP)
    f = failed_of(data)
    out.failed = None if f is None else f[a:b]
    out.weights = None if data.weights is None else data.weights[a:b]
    out.csi = None if data.csi is None else _own_ports(data.csi[a:b])
    return out

def join(outs):
    """Consecutive blocks of one stream as one"""
    if len(outs) == 1:
        return outs[0]
    last = outs[-1]
    forms = {o.DT for o in outs if len(o)}
    if dtype.LLR in forms and len(forms) > 1: # Frames decoded to bits and frames passed on as LLRs (a code switched
        # off by a header): all LLRs, a decided bit as sure as the surest soft one, so neither reads as the other
        soft = [np.asarray(o.data, dtype=dtype.LLR.dtype) for o in outs if len(o) and o.DT == dtype.LLR]
        sure = max(1.0, max(float(np.abs(a).max()) for a in soft if len(a)))
        arrs = [np.asarray(o.data, dtype=dtype.LLR.dtype) if o.DT == dtype.LLR
                else np.where(np.asarray(o.bits()).astype(bool), -sure, sure).astype(dtype.LLR.dtype) for o in outs if len(o)]
        last = next(o for o in reversed(outs) if len(o) and o.DT == dtype.LLR)
    else:
        arrs = [np.asarray(o.data) for o in outs if len(o)]
    arr = np.concatenate(arrs) if arrs else np.asarray(last.data)
    meta = last.meta.fork()
    meta.pos = outs[0].meta.pos
    out = type(last)(arr, last.CAT, last.DT, dict(last.ctx), meta, last.REP)
    if any(failed_of(o) is not None for o in outs if len(o)):
        out.failed = np.concatenate([failed_of(o) if failed_of(o) is not None else np.zeros(len(o), bool) for o in outs if len(o)])
    out.weights = join_weights([(o.weights, len(o)) for o in outs if len(o)])
    known = [o.csi for o in outs if len(o)]
    if known and all(c is not None for c in known):
        out.csi = np.concatenate(_one_width(known))
    return out

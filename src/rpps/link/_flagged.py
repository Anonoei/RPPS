"""What byte stuffing and HDLC share: frames between flags, read from a stream that arrives in pieces"""
from typing import TYPE_CHECKING, Any

import numpy as np


class FlaggedStream:
    """A code whose frames lie between flags, to decode as bits arrive. The class gives `consumed(bits)` (how many bits are
    done with: up to the last flag, whose frame may still be open), `decode`, `frames_at` and `closing`, the bits a frame's
    closing flag takes after `consumed`"""
    if TYPE_CHECKING: # (a mixin: its host class has the rest)
        def __getattr__(self, name: str) -> Any: ...
    closing = 8

    def decode_stream(self, bits, held, frames=None):
        """Decode `held` (what the last call kept) and `bits` together: (data bits of the good frames, what to hold).
        frames: a list to append every frame found to, as `frames_at` gives them (index in held + bits)"""
        buf = np.concatenate((np.asarray(held, dtype=np.uint8), np.asarray(bits, dtype=np.uint8)))
        used = self.consumed(buf)
        part = buf[:used + self.closing] # the flag at `used` closes the frames before it
        out = self.decode(part) if used else np.zeros(0, bool)
        if frames is not None and used:
            frames += self.frames_at(part)[0]
        # Frames between the flags before `used` are out; the flag at `used` opens the next one (decode found no frame after it)
        return out, buf[used:]

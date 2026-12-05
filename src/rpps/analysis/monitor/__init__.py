"""A stream followed: its signals surveyed as it goes, identified in the background, and received

    with rp.analysis.Monitor(Fs, "out", cf=cf, live=True) as mon:   # `rpps monitor`
        for block in device(65536):
            mon.feed(block.data)

Which file does what: `monitor` (the stream, the survey into the signals file), `ask` (what each signal is),
`receive` (which are received), `pace` (how many a radio's host keeps up with), `tracks` (what is held of a signal),
`backlog` (the samples held).

**Found.** The survey is a spectrum.boxes.Finder over about half a second, stepped once a look
(settings.monitor.PERIOD). A signal seen stays while the survey finds it or its band is above the floor (KEEP_DB), and
is gone after `hold` seconds without either; one that returns has its id back (REMEMBER, for one with no answer yet). A
wider box on a carrier's centre is its skirt, not a signal (SKIRT, CENTRED).

**Identified.** One there for `capture` seconds, found in most looks of the last `capture` (PRESENT: not one only held
since a momentary box), is identified from the samples held, in processes of their own (`jobs`), again after a while if
no profile was found (RETRY, TRIES). Profiles already received are tried on it first, and each one learned later, in
one more process, a signal at a time: one that reads it takes it (TRIAL_GOOD). A failed trial is repeated (the signal
may have been quiet).

**Received.** Each signal with a profile has a receiver (rp.profile.Receiver), which starts from a little before where
the signal was first seen (LEAD), as far back as the samples are held, and stops when it is gone. One that gives nothing
good for `stale` seconds is identified again (its mode may have changed).

**Which, when not all can be.** No more than `max_signals` are received. A radio's receivers run below its stream, and
identify below them (NICE, settings.receive.NICE); while receivers lose samples anyway, one fewer is received (PACE,
BEHIND), and one is let back after they have kept up (RESUME). The order is the signals file's `priority` (the higher
first, 0 where not given), then those running, then the strongest.

**The file.** out/signals.json (rp.analysis.SignalFile) is the state, and is read again when it is edited: `skip` leaves
a signal alone, a `demod` written by hand is used and never replaced. Beside it each signal's folder, as `rpps rx`
writes.

live=False (a file): `feed` waits for what it asks identify, so nothing is missed and the machine's speed changes
nothing. live=True: it does not wait, and a receiver that is behind loses blocks. Processes start by forkserver where there
is one, else spawn (a script needs its `if __name__ == "__main__"` guard).
"""
from .monitor import Monitor

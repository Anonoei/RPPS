"""A stream followed: its signals surveyed as it goes, identified in the background, and received

    with rp.analysis.Monitor(Fs, "out", cf=cf, live=True) as mon:   # `rpps monitor`
        for block in device(65536).threaded(drop=True):   # (reading apart from the processing)
            mon.feed(block.data)

Which file does what: `monitor` (the stream, the survey into the signals file), `ask` (what each signal is),
`receive` (which are received), `pace` (how many a radio's host keeps up with), `tracks` (what is held of a signal),
`backlog` (the samples held), `spectrum` (the stream's, in a file for a display).

**Found.** The survey is a boxes.Finder over about half a second, stepped once a look
(settings.monitor.PERIOD). A signal seen stays while the survey finds it or its band is above the floor (KEEP_DB), and
is gone after `hold` seconds without either (not given: HOLD, and once it has a profile what its link's access says,
HOLD_BY: a second for one that is always on, longer for bursts and push-to-talk); one that returns has its id back (REMEMBER, for one with no answer yet). A
wider box on a carrier's center is its skirt, not a signal (SKIRT, CENTERED). Every id is kept for the run: a bursting
carrier has one, however long it is quiet, and a box in pieces is not as many signals (rp.analysis.SignalFile.update).

**Fixed channels.** A profile that is always on the same carriers ("requires" channels: BLE advertising, ADS-B, AIS)
is tried on each the stream holds, from its first CHANNEL_CAPTURE seconds and every CHANNEL_RETRY while nothing is
received there, whatever the survey has boxed: a check that passes there makes the channel one signal, received.

**Identified.** One there for `capture` seconds, found in most looks of the last `capture` (PRESENT: not one only held
since a momentary box), is identified from the samples held, in processes of their own (`jobs`). So is one that comes
and goes, from its second burst on, once a whole one (BURST_SNR, BURST_LEAST) is held. One no profile was found for is identified
again (RETRY apart, TRIES times) only with something new to see: the last read nothing of it, or it is RETRY_DB
stronger now. What overlaps a signal left unnamed waits for what does not. Profiles already received are tried on it first, and each one learned later, in
one more process, a signal at a time: one that reads it takes it (TRIAL_GOOD). A failed trial is repeated (the signal
may have been quiet). A box inside the channel of a running receiver is a piece of its signal, and is not
identified while that runs.

**By the profile's link** (rp.links). The profiles of a received one's other direction ("pairs") are tried on new
signals too, and where both directions share a channel (tdd, simplex) on that channel while it is received: one that
reads is a signal of its own (`"pair"` in the file, the id it is beside), there while the first is. A profile that hops
between packets is tried on a new signal after one short burst, and a check passed is enough (HOP_GOOD); its channels
are one signal in the file's `groups()`, as are the carriers of an MF-TDMA network. One whose time plan comes from its
other direction says which plan builder reads it ("identified"'s `plan`).

**Received.** Each signal with a profile has a receiver (rp.profile.Receiver), which starts from a little before where
the signal was first seen (LEAD), as far back as the samples are held, and stops when it is gone. One that gives nothing
good for `stale` seconds is identified again (its mode may have changed).

**Any rate, to 100 MS/s.** Reading is a thread of its own (`rpps monitor`: QUEUE seconds ahead, then a radio's blocks are
dropped and counted, not waited for), blocks are BLOCK seconds long. The survey (in a thread too) reads the newest
SURVEY_SAMPLES samples of each look and holds the frames of several; its FFT size follows BIN_HZ up to MAX_NFFT (32768 points
at 100 MS/s, 3 kHz bins). Identify is given each signal cut out of the backlog (`channels.narrow`: one FFT bank pass for
all asked at a time, in a thread; the signal at baseband, at its own rate, `shift` putting the answer back where the
stream has it). Receivers are cut from the stream by one polyphase bank of the Receiver's
(rpps.profile.shared, in a thread of its own: channels SPACING apart, a signal's put together in its own process), and are
given what came before their signal was identified up to BACKLOG_SAMPLES (a bank of their own over it).

**Which, when not all can be.** No more than `max_signals` are received. A radio's receivers run below its stream, and
identify below them (NICE, settings.receive.NICE); while receivers lose samples anyway, one fewer is received (PACE,
BEHIND), and one is let back after they have kept up (RESUME). The order is the signals file's `priority` (the higher
first, 0 where not given), then those running, then the strongest.

**Stopped.** A file's monitor closes when everything is identified and read. A radio's, or an interrupted one, stops at
once: the identify processes end whatever they are at, and the receivers leave unread what waits for them (STOP seconds
to give out what their decoders hold).

**The file.** out/signals.json (rp.analysis.SignalFile) is the state, and is read again when it is edited: `skip` leaves
a signal alone, a `demod` written by hand is used and never replaced. Beside it each signal's folder, as `rpps rx`
writes.

live=False (a file): `feed` waits for what it asks identify, so nothing is missed and the machine's speed changes
nothing. live=True: it does not wait, and a receiver that is behind loses blocks. Processes start by forkserver where there
is one, else spawn (a script needs its `if __name__ == "__main__"` guard).
"""
from .monitor import Monitor

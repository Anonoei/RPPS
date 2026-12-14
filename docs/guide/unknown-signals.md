# Unknown signals

`rp.analysis` stands outside the data path: it says what a capture holds and what each signal is, so a receiver (often a
profile) can be built for it. `survey(source)` finds the signals in a capture: where, how wide, how strong, roughly what
symbol rate. `identify.signals(source)` takes each one through the receive chain step by step and says which steps process it,
which profile decodes it, and what is still unsolved.

```python
--8<-- "examples/unknown_signal.py"
```

## From the shell

```
python -m rpps identify capture.cf32 --fs 2e6              # raw samples (--fmt, --cf), .npy with --fs, or SigMF
python -m rpps identify capture.cf32 --fs 2e6 --table      # a line a signal, redrawn in place
python -m rpps identify capture.sigmf-meta --out results/  # each signal written as it finishes; a rerun skips those done
python -m rpps identify capture.cf32 --fs 2e6 --config my_config --only   # try your own definitions alone
python -m rpps identify --device hackrf --cf 433.92e6 --fs 2e6 --capture 2 # a radio: captured, then identified
python -m rpps survey capture.cf32 --fs 2e6 --watch                       # the signals as they come and go
python -m rpps survey --device hackrf --cf 433.92e6 --fs 2e6 --watch      # ... on a radio (Ctrl-C stops)
python -m rpps identify symbols.npy --mod qpsk                            # which code timed symbols carry
python -m rpps identify symbols.cs16 --fmt ci16 --as symbols            # ... in any sample format
```

It lists the signals, shows what it is trying with the share done and the time left, prints each profile as it
finishes, then a summary table. With `--table` a signal is one line (its frequency and status, in columns when there are
many) and the steps aren't printed: `--out` or `--json` keeps them. `-v` adds each step's notes, `--signals 0,3` or `--freq` picks signals, `--timing` says
what took longest. `identify` takes a capture, a symbol file or a bit file, going by what it
is given (`--as signals|symbols|bits` says it); `survey` only finds the signals. On a live radio see
[examples/live_profile.py](https://github.com/Anonoei/RPPS/blob/main/examples/live_profile.py).

The commands share their options where they apply: `--config DIR` (your definitions), `--only` and `--tags` (search
those alone), `--effort`, `--json FILE` (a line a result) and `--quiet`. `rx` and `tx` take `--status` for a line of
counts as they work. `survey`, `identify` and `rx` read raw samples, `.npy` and SigMF recordings alike.

## The signals file

One JSON file for what a capture holds and how to receive it:

```
python -m rpps survey capture.sigmf-data -o signals.json   # where each signal is
python -m rpps identify signals.json                       # how to receive each: fills in "demod"
```

`identify` writes the file after every signal and leaves a signal that already has `demod` alone, so an interrupted run
carries on and your edits stay (`--redo` does them again, `--signals 2,3` picks by id, `--out DIR` keeps each signal's
report). Set `"skip": true` on a signal to leave it out. A later `survey -o` of the same source keeps ids, `demod` and
`skip`. `-` pipes it: `rpps survey capture.cf32 --fs 8e6 -o - | rpps identify -`.

`rp.analysis.SignalFile` reads it: its docstring gives the format and how to receive from it.

Then receive every signal at once, each in a process of its own (`rp.profile.Receiver`):

```
python -m rpps rx signals.json --out out/ --pcap all.pcapng
```

`out/<id>_<MHz>_<profile>/` holds each signal's `bits.bin` and `messages.jsonl`, `out/status.jsonl` what was added,
removed, failed and counted (with `--device`, also the radio's own `status()` whenever it changes: tuning, clock
lock, temperature, sensors); the pcapng has an interface per signal. Edit the file while it runs: a signal added, or
given another `demod`, starts there, one removed or skipped stops. The source is the file's (a radio that outruns a
signal loses its blocks, counted in its status), or give a capture or `--device`. With `--gpu`, signals of one profile
are received together on a GPU where they can be ([speed](speed.md#signals-of-one-capture)); `--explain` says which.

## Following a stream

One command surveys, identifies and receives, and keeps doing so (`rp.analysis.Monitor`):

```
python -m rpps monitor capture.sigmf-meta --out out/ --pcap all.pcapng
python -m rpps monitor --device hackrf --cf 433.92e6 --fs 2e6 --out out/
```

A signal there for `--capture` seconds, found in most looks of it (`settings.monitor.PRESENT`), is identified in the
background and received from where it appeared. One gone for `--hold` seconds (not found, and its band back down at the
floor, `settings.monitor.KEEP_DB`) stops, and takes up again when it returns; one that gives nothing good for `--stale`
seconds is identified again. A signal without a profile gets those already received, as each is first received, and
takes one that reads it (`settings.monitor.TRIAL_GOOD`) without waiting for identify. One no profile was found for is tried again while it stays (`settings.monitor.TRIES`,
`RETRY`). Bursts that no shipped profile names are described by the sync word they share or repeat and their time
plan. `out/signals.json` is the state: set `"skip"` or write a `demod` while it runs, and a later run on the same
folder starts from what it holds. A file is read only as fast as identification allows; a radio is not waited for. Each
signal's `"received"` counts what came of it; at the end the monitor prints them a channel a line
(`rp.analysis.SignalFile.load(path).summary()`).

When a radio's host can't keep up with everything (a receiver loses samples), the monitor
receives fewer, and lets them back once it has kept up (`settings.monitor.PACE`, `BEHIND`, `RESUME`). Say which
matter with `"priority"` on a signal in `out/signals.json`, at any time: the higher are identified and received first
and given up last (0 where not given). The same order decides under `--max`.

The stream is read in a thread of its own, so a radio is never waiting for the processing (up to 100 MS/s); the end of a
run says how many samples were lost, if any. Each signal is cut out of the stream for identify and for its receiver, so
what a process gets is the signal's own few hundred kilosamples a second. A receiver is given what came before its
signal was identified only up to `settings.monitor.BACKLOG_SAMPLES` (a second of 100 MS/s is 800 MB): a wide stream's
receivers start nearer to now. The survey reads at most `SURVEY_SAMPLES` of each look, which at 100 MS/s a signal that is on only
briefly can fall between; one that is on most of the time is found as at any rate.

## Reading a profile

A profile is numbered steps. A step is **found** (a definition covers it), a **guess** (`?`: a blind find), or
**unsolved** (`!`), which ends the list with what it might be. `profile ...` in the first line names what receives it.

| Unsolved at | What it means | What to try |
| --- | --- | --- |
| acquire | no symbol rate stood out | a longer capture; it may not be a linear modulation, or be noise |
| fec, "no definition fits" | symbols are good, no code is known on them | the blind tools (on by default); your own code definitions |
| fec, "the symbol rate is doubtful" | the lock is poor | a stronger or cleaner capture; check the box's width |
| payload | the outer code decodes, what is inside is unknown | it may be scrambled or encrypted data |
| budget | `--budget` ran out | give it more |

A raised noise floor or a bare carrier is "solved" but has no data (`p.carries_data` is False).

## How long a capture must be

The blind tools start on at least 65536 symbols (`rpps.analysis.settings.streams.MIN_SYMBOLS`): 0.26 s at 250 kBd,
2.6 s at 25 kBd. A shorter one says so in the unsolved step. A profile that verifies on fewer is not held to that.

## Progress, and results as they come

`progress` is called with each [`rp.analysis.SignalEvent`](integrating.md): what was found and tried, `percent`,
`remaining` (an estimate), and each profile on a `done` event, before the slowest signal is finished.
`progress=print` shows it all.

## Speed

| Option | Effect |
| --- | --- |
| `jobs=8` | signals at once, each in a process (the shell does this by default) |
| `signals=`, `freq=` | only these |
| `seconds=` | how much of the capture each signal is run over |
| `blind=False` | no blind searches or other readings of a signal: only the definitions are tried |
| `budget=` | seconds of work a signal, then it is left unfinished |

Where the config is on slow storage, see [Reading the config once](config.md#reading-the-config-once).

## Your own definitions

```python
--8<-- "examples/own_profile.py"
```

What a profile needs for a search to name it is in
[Profiles](profiles.md#when-a-blind-search-names-your-profile).

## Boxes on the signals

`survey` is the box on each signal alone: edges, SNR over what the signal stands on, and
when it is on. Its false boxes are set by a false-alarm rate (`pfa`), not a threshold in dB. `Finder` does the same
block by block for a display, keeping each signal's id; with about a second of frames held, an update costs a few
milliseconds and its boxes hardly change from one to the next. A signal it no longer finds stays, `stale`, for its
`hold`.

```python
--8<-- "examples/finding_signals.py"
```

How it works (the floor, the detector, the levels it reads signals at) is in
[`rpps.analysis.survey`](../api/analysis.md).

## Bursts

A capture of short transmissions (a meter network, a hopper, LoRa, a remote control) is many bursts of few systems.
`rpps bursts capture.sigmf` lists them in three steps: `find` reads every burst at every frequency in one pass, `group`
puts the bursts of one system together (one width, one channel grid, one burst at a time: a hopper's channels, its
dwell), and `trial` says what a group is: FSK with its rate and tones, on-off keying, a linear modulation read by
`burst.demodulate`, LoRa chirps (bandwidth, spreading factor, sync word), the leading bits the bursts share, and the
shipped profile that reads them. A profile names a group when a check passes on most of its bursts, or (a profile whose
frames carry none) a frame is found in most of them.

```python
--8<-- "examples/bursts.py"
```

A signal narrower than the frame's bins (Sigfox is 100 Hz wide) needs a longer frame: `rpps bursts --nfft 4096`, about
1 / width. The finder's floor is each bin's level in its quiet frames, so a burst longer than a few segments (a LoRa
frame of 180 ms) stays one burst, and a carrier that comes on and stays is a burst for `settings.burst.STUCK` seconds,
then the floor. This stands beside the survey's burst times and `hopping.track`, which read one signal; it is for
a whole capture. How it works is in [`rpps.analysis.burst`](../api/analysis.md).

## The blind tools

Each blind tool states its statistic and chance level, so "nothing found" is an answer. Which tool answers which question
(symbol rate, constellation, FSK index, OFDM pilots, convolutional and block codes, scramblers, interleavers, frame
markers) is tabled in [`rpps.analysis`](../api/analysis.md), and `rp.sync.AcquireFEC` finds a configured code on a live
stream.

## Keeping what was found

What they find can be saved as a definition (`Guess.save`, and `save` on what `identify.symbols` found: a profile), in a config
directory of yours (the first added with `rp.add_config_path` or `$RPPS_CONFIG`, or the one given), never over a file
unless asked. From the shell:

```
python -m rpps identify bits.bin --as bits --save mine --dest my_config # definitions guess/mine, and a profile guess/mine
python -m rpps identify capture.cf32 --fs 2e6 --save mine --dest my_config   # profiles of the signals no shipped one decodes
```

The profile starts where each layer's words do (`{"sync": "skip", "count": n}`, an inversion, a byte's bits turned
round, a deinterleaver), and for framed symbols finds the frames by their unique word. A unique word places the frames,
not the payload's turn on the constellation, so `identify.bits_framed` tries each turn and the
saved word is turned to match. An additive scrambler is saved with its sequence, and gets a profile when its start is
known: the sequence runs on through the constant stretches it shows in, or restarts with each frame of framed symbols.
Where a layer cannot be run, no profile is written, and why is said.

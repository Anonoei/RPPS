# Unknown signals

`rp.analysis` stands outside the data path: it says what a capture holds and what each signal is, so a receiver (often a
profile) can be built for it. `survey(source)` finds the signals in a capture: where, how wide, how strong, roughly what
symbol rate. `profile(source)` takes each one through the receive chain step by step and says which steps process it,
which profile decodes it, and what is still unsolved.

```python
--8<-- "examples/unknown_signal.py"
```

## From the shell

```
python -m rpps profile capture.cf32 --fs 2e6              # raw samples (--fmt, --cf), .npy with --fs, or SigMF
python -m rpps profile capture.cf32 --fs 2e6 --table      # a line a signal, redrawn in place
python -m rpps profile capture.sigmf-meta --out results/  # each signal written as it finishes; a rerun skips those done
python -m rpps profile capture.cf32 --fs 2e6 --config my_config --only   # try your own definitions alone
python -m rpps profile --device hackrf --cf 433.92e6 --fs 2e6 --capture 2 # a radio: captured, then profiled
python -m rpps survey capture.cf32 --fs 2e6 --watch                       # the signals as they come and go
python -m rpps survey --device hackrf --cf 433.92e6 --fs 2e6 --watch      # ... on a radio (Ctrl-C stops)
python -m rpps identify symbols.npy --mod qpsk                            # which code timed symbols carry
```

It lists the signals, shows what it is trying with the share done and the time left, prints each profile as it
finishes, then a summary table. With `--table` a signal is one line (its frequency and status, in columns when there are
many) and the steps aren't printed: `--out` or `--json` keeps them. `-v` adds each step's notes, `--signals 0,3` or `--freq` picks signals, `--timing` says
what took longest. ``python -m rpps survey`, `identify` and `solve` do one part alone; on a live radio see
[examples/live_profile.py](https://github.com/Anonoei/RPPS/blob/main/examples/live_profile.py).

The commands share their options where they apply: `--config DIR` (your definitions), `--only` and `--tags` (search
those alone), `--effort`, `--json FILE` (a line a result) and `--quiet`. `rx` and `tx` take `--status` for a line of
counts as they work. `survey`, `profile` and `rx` read raw samples, `.npy` and SigMF recordings alike.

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
| `device=True` | the channel bank on a GPU ([Device kernels](../contributing.md#device-kernels-gpu)) |

Where the config is on slow storage, see [Reading the config once](definitions.md#reading-the-config-once).

## Your own definitions

```python
--8<-- "examples/own_profile.py"
```

What a profile needs for a search to name it is in
[Profiles](profiles.md#when-a-blind-search-names-your-profile).

## Boxes on the signals

`find_signals` (which `survey` runs) is the box on each signal alone: edges, SNR over what the signal stands on, and
when it is on. Its false boxes are set by a false-alarm rate (`pfa`), not a threshold in dB. `Finder` does the same
block by block for a display, keeping each signal's id; with about a second of frames held, an update costs a few
milliseconds and its boxes hardly change from one to the next. A signal it no longer finds stays, `stale`, for its
`hold`.

```python
--8<-- "examples/finding_signals.py"
```

How it works (the floor, the detector, the levels it reads signals at) is in
[`rpps.analysis.spectrum.find`](../api/analysis.md).

## The blind tools

Each blind tool states its statistic and chance level, so "nothing found" is an answer. Which tool answers which question
(symbol rate, constellation, FSK index, OFDM pilots, convolutional and block codes, scramblers, interleavers, frame
markers) is tabled in [`rpps.analysis`](../api/analysis.md), and `rp.sync.AcquireFEC` finds a configured code on a live
stream.

## Keeping what was found

What they find can be saved as a definition (`Guess.save`, and `save` on what `identify` found: a profile), in a config
directory of yours (the first added with `rp.add_config_path` or `$RPPS_CONFIG`, or the one given), never over a file
unless asked. From the shell:

```
python -m rpps solve bits.bin --save mine --dest my_config      # definitions guess/mine, and a profile guess/mine
python -m rpps profile capture.cf32 --fs 2e6 --save mine --dest my_config   # profiles of the signals no shipped one decodes
```

The profile starts where each layer's words do (`{"sync": "skip", "count": n}`, an inversion, a byte's bits turned
round, a deinterleaver), and for framed symbols finds the frames by their unique word. A unique word places the frames,
not the payload's turn on the constellation, so `solve` tries each turn (`rp.analysis.identify.solve_framed`) and the
saved word is turned to match. An additive scrambler is saved with its sequence, and gets a profile when its start is
known: the sequence runs on through the constant stretches it shows in, or restarts with each frame of framed symbols.
Where a layer cannot be run, `solve` writes no profile and says why.

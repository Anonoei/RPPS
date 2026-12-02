# Unknown signals

`rp.analysis` stands outside the data path: it says what a capture holds and what each signal is, so a receiver (often a
profile) can be built for it. `survey(source)` finds the signals in a capture: where, how wide, how strong, roughly what
symbol rate. `profile(source)` takes each one through the receive chain step by step and says which steps process it,
which profile decodes it, and what is still unsolved.

```python
--8<-- "examples/unknown_signal.py"
```

From the shell: `python -m rpps survey capture.cf32 --fs ...`, `python -m rpps profile ...`, `python -m rpps solve ...`
(`-h` on each). On a live radio: [examples/live_profile.py](https://github.com/Anonoei/RPPS/blob/main/examples/live_profile.py).

The blind tools start on at least 65536 symbols (`rpps.analysis.settings.streams.MIN_SYMBOLS`), so give a capture long
enough to hold them; a profile that verifies on fewer is not held to that. On a wide capture with many signals,
`rp.analysis.profile(source, jobs=8)` works on several at once, and `device=True` runs the channel bank on a GPU
([Device kernels](../contributing.md#device-kernels-gpu)). Where the config is on slow storage, see
[Reading the config once](definitions.md#reading-the-config-once).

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

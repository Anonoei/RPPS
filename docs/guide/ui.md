# In a browser

`rpps serve` does two things in a browser: the **Monitor** view runs `rpps monitor` or shows what one writes, while it
runs or after, and the **Workbench** takes I/Q samples, symbols or bits apart into a profile, from a file, a stream or a
signal a monitor found. It is **experimental**: the page and what it takes
may change, and it is not part of the stable API. It needs one more package:

```
pip install "rpps[ui]"
```

More pictures of it are in the [gallery](https://anonoei.github.io/RPPS/gallery/).

## A monitor's signals

```
rpps monitor --device hackrf --cf 2414M --fs 20M --out run/     # in one shell
rpps serve run/                                                 # in another
```

![The Monitor view: spectrum, waterfall, the signals found, and one signal's messages](https://raw.githubusercontent.com/Anonoei/RPPS/main/media/ui_monitor.png)

Open the address it prints. **▾ Source** folds the source and runs away, leaving Start and Stop. The page has:

- the **spectrum** now (mean, and peaks faint), about ten times a second, the signals there boxed and numbered on it.
  It needs `rpps monitor --spectrum`, which a run started from the page has. **max hold** and **min hold** keep the
  highest and lowest each frequency has been, **box hold** keeps the boxes of signals now gone (dashed), and
  ticking max or min hold begins it again, and **Clear holds** begins both and drops the held boxes;
- a **map** of the signals, frequency across and time down, the newest at the top: green received, blue identified,
  grey not (yet). With a spectrum it is a waterfall, its times marked down the left, each signal outlined: it grows to the **Waterfall**
  span chosen (30 s unless you say, up to a minute) and then rolls;
- a **table**, those received first, with what each is (or why it is unknown) and its message counts;
- for the signal chosen, its **messages** as they come, a click showing all of one (red: its check failed).

It only reads the folder, so it can be a copy from another machine.

**Coming back.** The address keeps the view and its settings (`?view=monitor&run=...&signal=3`, a stream's `device`,
`cf`, `rate`, `gain`), so a reload or a bookmark shows them again. Opening a link starts nothing: no radio, no run. In
the workbench the recording and the steps on it are kept too, and offered back with **Restore**.

**Running one from the page.** Above the map, under **New run**, choose what to monitor (a stream, a recording made here, or the file open
in the workbench), then **Start**. It runs as `rpps monitor` in a process of its own, into `--work` (default
`rpps_work`); the line under the controls is what it says, and **Stop** ends it in order. It keeps running when the page
is closed, and ends with `rpps serve`. **Show run** brings up an earlier one.

**Taking a signal apart.** A run started here keeps each signal's own samples (`rpps monitor --keep`, in
`captures/` of its folder: the newest 4 million, of 500 signals at most). Choose a signal and press **Open in
workbench**. A monitor started in a shell does the same with `--keep`.

## Taking samples apart (the workbench)

```
rpps serve                                          # then "Choose a file…", or drop a file on the page
rpps serve capture.cf32 --fs 4M --dest my_config    # or give it one
```

![The Workbench: the chain of steps on the left; messages, constellation and spectrum on the right](https://raw.githubusercontent.com/Anonoei/RPPS/main/media/ui_workbench.png)

The file may hold:

| It holds | Taken so when | |
|---|---|---|
| I/Q samples | a SigMF recording, a name that says a sample format (`.cf32`, `.cs16`, `.cu8` ...), or `--fs`, `--fmt` | raw, `.npy` or SigMF (choose both its files) |
| symbols, one complex value a symbol | a complex `.npy` | or `--as symbols` for a raw file |
| bits | anything else | one a byte, packed (first bit the most significant) or `.npy` |

The first card, **Source**, is where the signal comes from: a **File**, a **Stream** or a **Recording**, each with its
own settings (✎ opens them again). For a file, say what it holds yourself with **Holds** (or `--as`). Up to 2^21 samples or symbols are looked
at a time, from the start of the file until you pick another part (below); of bits, the first 2^23.

**From a stream.** Choose **Stream** and what kind it is:

- **Radio or server**: a pysdrlib radio or stream. The list holds what is attached to the serving machine, the streams
  published in its shared memory (`shm@NAME`), and the radios of pysdrlib servers on the network that announce
  themselves; name one that doesn't under **Also ask** (`host` or `host:port`). Click one, or type its target
  (`hackrf`, `HOST/hackrf-0`, `sim`).
- **TCP I/Q**: raw samples from a sender at an address and port, or, with the address empty, one that connects to the
  port. Say how the samples are laid out and at what rate.
- **UDP I/Q**: raw samples in datagrams sent to a port.

Frequency and sample rate are written with their units: `433.92M`, `1.09 GHz`, `250k`, `2.4 MS/s`. Left empty they are
the radio's own. Any sample rate will do: pysdrlib's DDC makes those the radio has not. Press Enter to watch.

**Gain** is yours to choose; a radio picked from the page starts on `auto`. `rpps monitor --gain` takes the same words.

| gain | what it does | use it when |
|---|---|---|
| `auto` | searched once at the start (a tenth of a second a step): the least gain with about the best SNR | most bands |
| `auto-clip` | searched once: the highest gain that doesn't clip | you want the signal high in the converter's range |
| `track`, `track-clip` | the same two, searched again on a retune, on clipping and when the noise floor moves | the band changes over a long run |
| `agc` | the radio's own loop (RTL-SDR, B210, bladeRF) | rarely: it moves with every burst |
| a level, decibels | what you say | you know the right one |
| as the radio has it | nothing | another program sets it |

**DC leakage** (`--lo-offset auto`): a radio puts a spike, and a skirt round it, at the frequency it is tuned to, which
reads as a signal there. **moved out** tunes the radio off to the side and shifts the samples back, so the spike falls
outside what you see. The radio must have room to run faster (more USB and CPU): an RTL-SDR at 2.4 MS/s has none, and a
radio on a server needs a server that can.

Where signals come and go, a search stays 6 dB under clipping. A search skips a moment of the stream. With `track` or
`track-clip`, after one strong burst the gain stays low until the floor moves or you retune. When the gain does change,
the monitor starts its noise floor again.

Then:

- **Watch live**: the newest samples (**Live window**, 0.5 s unless you say) run through your steps, again and again,
  and the views follow. A setting changed is taken up at once, and a double-click on the spectrum or waterfall tunes a
  radio there. **❚❚ Freeze** stops on what is shown and keeps it as a
  recording; a search, a cut or a change of rate freezes by itself, as they need samples that stay.
- **Record** (**Record length**): a SigMF file in `--work`, which opens as any file does. **↻ Again** takes a new
  stretch of the same stream and runs the steps you have on it, to see whether they hold on what comes next.

**Recording** opens an earlier one.

**Boxing the signals.** A box marks a signal: its band and, on a waterfall, its time. There are two ways to get them:

- **Draw one.** Drag across a signal on a spectrum (the band), or round it on a waterfall or the **whole file** view
  (the band and the time; a box as tall as the plot keeps all of the time).
- **Survey**, above the views, boxes every signal in the spectra and waterfalls shown (what `rp.analysis.survey` finds:
  on a waterfall, over the time each is on). **keep surveying** does it again each time what is shown changes, as a live
  view does. The sidelobes of a strong signal can come out as signals of their own.

The boxes are numbered, drawn on every view of those samples and listed under the views with their frequency, width,
time, SNR and symbol rate. A new survey takes the place of the last one's boxes and leaves the ones you drew. **✕** (or a
right-click on a box's label) removes one, **Clear** all of them.

**Cutting one out.** Click a box's label, or **Cut out** in the list. Its time becomes the part of the file that is read,
and its band a shift to the centre and a resampling to eight times the box's width (`analysis.Region`), as steps after
the layer it is on (those that came after it are replaced). A box a survey found is cut with a tenth more on each side;
one you drew, as drawn, so draw round all of the signal. One wider than an eighth of the sample rate leaves the band
alone, and a search lists each signal in it. The other boxes stay in the list: cut the next one when you are done with
this one. **↶ Undo** takes a cut back. The part of the file can also be typed, in seconds, with ✎ on the source card.

Behind a low-pass or channelize step, **Survey** and **Search** look only inside what it passed. For a file filtered
before it got here there is no step to tell by: cut the band out first, or in a script pass
`rp.analysis.survey(x, Fs, band=(-100e3, 100e3))`.

The left pane is the profile being made: the source, then a card a step, each saying what it gave: samples, symbols,
bits or messages (a decoder also how many of its words it could read, the check that a step is right). Click a card to
see its layer, ✎ to change its settings (on the source: also the sample rate and the samples a symbol), ✕ to take it out, and
drag one onto another to reorder.

A step's settings (✎) are named in words, with what each is for beneath it, and apply as you change them. **↶ Undo**
and **↷ Redo** (Ctrl+Z, Ctrl+Shift+Z) take back any change of the chain, a whole **Search all** at once.

**Start from a profile** (under **Profile**, below the chain) puts a shipped profile's chain (or one of yours) on the file, to see how far it gets: the first
card that gives nothing is where to look. A capture at another rate than the profile expects is resampled first;
symbols or bits start at the first step that takes them. A step that only runs together with those after it says so.

The views follow what a layer is: spectrum, waterfall, I/Q against time and constellation for samples and symbols;
raster, hex and messages for bits. **Add view** puts several up at once, stacked or side by side, each following the
layer you choose or kept on one (the file against what a step made of it). A raster's row is as many bits as you set:
set it to a frame's length and the constant columns line up, which the strip above marks.

**Search all** builds the chain for you: it searches the last layer, adds what it finds, and searches again until there
is nothing more. Where there are several readings (several signals, several turns of the symbols) it tries them and keeps
the chain whose checks pass, else the one that got furthest. It takes up to a minute; check what it added, a search can
be wrong.

While a search or any other slow change runs, the page says what it is trying and for how long, with **Cancel**. A
cancelled **Search all** keeps what it had found (**Undo** takes it back); any other cancelled change is not made. The
footer says which RPPS is serving and whether the page is connected; when it is not, a banner says so and the page
tries again by itself. Meanwhile what is on it can still be looked through (signals and their messages, layers and views
you had opened); what needs the server is greyed.

**Rotating symbols.** On the constellation of a layer of symbols, drag the plot (it settles on a multiple of 45° close
by), or use ↶ 90°, ↷ 90° and the angle. The rotation is a step in the chain, and the layers after it follow: with a view
on the bits or messages beside it, you see which turn is right. Each point is marked with the bits it becomes, by the
demap step ahead (any turn before it counted in) or the constellation you choose in the same bar.

**Invert spectrum**, on the plots of samples and symbols, conjugates them (I and Q swapped, as a lower-sideband mixer
gives them), again as a step. A search of symbols tries inverted turns when no upright one shows a code or framing.

**+ Add next step** has both ways of finding one step:

- **A search** of what the last layer is (`rpps.analysis.identify`), each result with the steps it adds:
    - of samples, **Identify signals** (set the sample rate first): FSK of two or four tones and on-off keyed signals,
      continuous, in bursts or hopping, with the steps to their bits; else each linear modulation's rate, and the shift,
      matched filter, timing and carrier recovery that give its symbols; and OFDM, to the values of its carriers (found
      when the samples are at about the signal's own rate). Bursts come out one message each; **Line up** starts each at
      the word they all hold, so **Read the messages** can compare them;
    - of symbols, **Look for a code**: a known code and its steps, or, where there is none, what the bits show when the
      symbols are demapped at each turn the constellation can't tell apart;
    - of bits, **Search these bits**: Reed-Solomon, block codes, scramblers, HDLC, each "strong" or "weak", and, where
      none of those explains them, fixed-length frames (**Cut into frames**);
    - of messages, **Read the messages**: their types, fields and check, shown as a report (see Packets below).
- **Pick one**: type to filter every step and definition that works on the layer (`rs 204`, `hdlc`, `timing`).

**Preview** (on a search's result, in a step's settings, or **try** beside a step in the list) runs it without adding
it: the views show what it gives, and its dashed card has **Add** and **Discard**. Where a search names a shipped
profile, **Open** *profile* puts that profile's whole chain on the signal.

**Packets.** Once frames are cut, **Read the messages** shows which bits are constant, which count, which are random,
and which CRC or checksum they carry. Where a check ends them, **Check** adds a header step that verifies it and names
the leading fields; both definitions are saved with the profile. The sync word found is the longest constant stretch,
which a payload's constant text can be: if no check turns up, **Cut here** offers the other constant fields as the
frame's start (**Search all** tries them), or edit the word with ✎.

All of the looking and searching is the library's: `rpps.analysis.chain.Chain` does the same from a script (`search`,
`apply`, `build` for **Search all**, `save`).

**Save**, under **Profile**, writes an ordinary profile into `--dest` (default: the first of `$RPPS_CONFIG`, else `my_config`),
with any definition a search guessed, and says how to run it with `rpps rx`:

```
rpps rx mine/downlink capture.cf32 --fs 4M --config my_config --messages     # made from samples
rpps rx mine/rs symbols.npy --as symbols --config my_config --out data.bin   # from symbols, one complex value each
rpps rx mine/packets frames.bin --as bits --config my_config --messages      # from bits, one a byte or packed
```

### Files to practise on

These have layers you know, so you can check what you find:

```python
--8<-- "examples/workbench_files.py"
```

Running the script with a folder writes them there. The first is I/Q samples of text in HDLC frames:

```
python examples/workbench_files.py practice/
rpps serve practice/qpsk_hdlc.cf32 --fs 4M --dest my_config
```

1. Press **Search all**. The chain it builds goes from the samples to the messages: a shift, a matched filter, timing
   and carrier recovery, a turn of the constellation, the demapper, the descrambler and the HDLC deframer. The line
   under it says how many messages have a good check.
2. Click a card to look at its layer. **Add view** and the list beside each view's kind keep one view on a layer: the
   messages, the constellation after **Recover carrier** and the file's spectrum, as pictured above.
3. Name it under **Profile** (`mine/downlink`), press **Save**, and run it with the `rpps rx` line it gives.

## A signal nobody has named

A monitor says what it can of a signal it has no profile for ("unknown: demodulate: FM, FSK or CPM"). To go on from
there:

1. Choose it in the table and press **Open in workbench** (its samples are kept by a run started from the page, or by
   `rpps monitor --keep`).
2. Press **Search all**. For a keyed remote this finds the shift, a low-pass, the bursts, the demodulator, the symbol
   timing and the demapper: the bits of each burst.
3. In a **raster** view, set the row to one burst's length (here 492 bits in 3 bursts: 164). The preamble, the sync
   word and whatever else repeats line up; the strip above the rows marks the constant columns.

![An unknown remote's bursts in the Workbench: its bits as a raster, a burst a row, and as hex](https://raw.githubusercontent.com/Anonoei/RPPS/main/media/ui_unknown.png)

From there **Read the messages** compares the bursts for fields, counters and checks; it has more to go on the more
bursts there are, so **Record** or keep a longer stretch if three are not enough.

## Bursts, time plans and frequency plans

The **Bursts** tab is the workbench with the bursts added: the same file, steps, views and boxes, with a map of every
burst above the views and the systems they make above the steps. It is for what comes and goes: TDMA, hoppers, remotes.
It looks through the whole file (its first minute), at every frequency at once.

![The Bursts tab: every burst on time against frequency, a hopper's channels, and its bursts folded on its 120 ms frame](https://raw.githubusercontent.com/Anonoei/RPPS/main/media/ui_bursts.png)

1. Open a file, then press **Find bursts**. Each burst is drawn on time (across) against frequency
   (up): the wheel zooms the time (with Shift, the frequency), a drag moves, a click says what one burst is, and a
   double-click cuts it out, as a box does.
2. The bursts are sorted into **systems**: those of one width, on one grid of channels. Choosing one lists its channels
   (its frequency plan) and how many bursts each holds. Grey bursts are the radio's own (its leakage at the centre, the
   band edges, a strong burst's keying) and are in no system.
3. **Time plan** learns when its bursts come: the unit (slot) they are timed in, the frame that repeats, and its slots.
   Under **Folded on the frame**, the bursts are folded on it, a row a channel, with the slots boxed; the line under it gives the channels
   in the frame's time order (a hopper's sequence). The line beside **Fold every** says how many bursts the plan
   explains: check it. Type another length (or **÷2**, **×2**) to see for yourself whether the bursts line up.
4. **Demodulate** puts the system's receive steps in place of the chain's. For FSK and on-off keying that is all the way
   to bits. For anything else it is one step, **Find bursts**, which cuts every burst out of every channel of the system:
   then **Search** (or **+ Add next step**) as on any file, and each step runs on each burst. At the end of the chain a
   burst is a message. **↶ Undo** takes it back.
5. **What is it?** demodulates some of its bursts and says their modulation and rate, or the shipped profile that reads
   them.
6. **Save** writes the plan into `--dest`, as `plan/guess/<name>`, which `rp.plan.load("guess/<name>")` reads.

The same from a script is `rp.analysis.burst`: `find`, `.groups()`, `learn_plan`, `check_plan`, `trial`,
and a trial's `symbol_steps` and `cut_steps`. Carriers whose
bands touch can be seen as one wide burst where they send at once.

## From another machine

The server listens on this machine alone. To reach one on another, forward its port over ssh and open the address it
printed:

```
ssh -L 8350:127.0.0.1:8350 user@host rpps serve run/
```

`--host 0.0.0.0` listens on every address instead. **There is no password** and the connection is not encrypted: anyone
who can reach the port sees what was decoded off the air, can open files and save profiles, and can use the radios this
machine reaches (record from them, run monitors on them; it never transmits), and can have it connect to a host and
port, or listen on a port, for raw samples. Only on a network you trust. (Other web pages in your own browser are kept out: the server answers its own page, by an address of its own.)

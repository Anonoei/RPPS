# In a browser

`rpps serve` does two things in a browser: it shows what a monitor writes, while it runs or after, and it takes a file
of I/Q samples, symbols or bits apart into a profile (the workbench). It is **experimental**: the page and what it takes
may change, and it is not part of the stable API. It needs one more package:

```
pip install "rpps[ui]"
```

## A monitor's signals

```
rpps monitor --device hackrf --cf 2414M --fs 20M --out run/     # in one shell
rpps serve run/                                                 # in another
```

Open the address it prints. The page has:

- a **map** of the signals, frequency across and time down, the newest at the bottom: green received, blue identified,
  grey not (yet);
- a **table**, those received first, with what each is (or why it is unknown) and its message counts;
- for the signal chosen, its **messages** as they come, a click showing all of one (red: its check failed).

It only reads the folder, so it can be a copy from another machine.

## Taking a file apart (the workbench)

```
rpps serve                                          # then "Open file…", or drop a file on the page
rpps serve capture.cf32 --fs 4M --dest my_config    # or give it one
```

The file may hold:

| It holds | Taken so when | |
|---|---|---|
| I/Q samples | a SigMF recording, a name that says a sample format (`.cf32`, `.cs16`, `.cu8` ...), or `--fs`, `--fmt` | raw, `.npy` or SigMF (choose both its files) |
| symbols, one complex value a symbol | a complex `.npy` | or `--as symbols` for a raw file |
| bits | anything else | one a byte, packed (first bit the most significant) or `.npy` |

Say what it holds yourself with the list beside **Open file…** (or `--as`). Up to 2^21 samples or symbols are looked
at a time, from the start of the file until you pick another part (below); of bits, the first 2^23.

**Picking a signal and a time.** On a waterfall of samples, drag a box round what you want and press **Cut this out**.
Its time becomes the part of the file that is read, and its band a shift to the centre and a resampling to eight times
the box's width (`analysis.Region`), as steps after the layer shown (those that came after it are replaced).
Draw the box round all of the signal; one wider than an eighth of the sample rate leaves the band alone, and a search
lists each signal in it. The **whole file** view is the waterfall of the entire
recording, however long, with the part in use marked: pick from anywhere in it. A box as tall as the plot keeps the
time, one as wide keeps the band. **↶ Undo** takes it back. The part can also be typed, in seconds, with ✎ on the
input card.

The left pane is the profile being made: the input, then a card a step, each saying what it gave: samples, symbols,
bits or messages (a decoder also how many of its words it could read, the check that a step is right). Click a card to
see its layer, ✎ to change its settings (on the input: the sample rate and the samples a symbol), ✕ to take it out, and
drag one onto another to reorder.

A step's settings (✎) are named in words, with what each is for beneath it, and apply as you change them. **↶ Undo**
and **↷ Redo** (Ctrl+Z, Ctrl+Shift+Z) take back any change of the chain, a whole **Search all** at once.

**Start from a profile** puts a shipped profile's chain (or one of yours) on the file, to see how far it gets: the first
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
tries again by itself.

**Rotating symbols.** On the constellation of a layer of symbols, drag the plot (it settles on a multiple of 45° close
by), or use ↶ 90°, ↷ 90° and the angle. The rotation is a step in the chain, and the layers after it follow: with a view
on the bits or messages beside it, you see which turn is right. Each point is marked with the bits it becomes, by the
demap step ahead (any turn before it counted in) or the constellation you choose in the same bar.

**Invert spectrum**, on the plots of samples and symbols, conjugates them (I and Q swapped, as a lower-sideband mixer
gives them), again as a step. A search of symbols tries inverted turns when no upright one shows a code or framing.

**+ Add next step** has both ways of finding one step:

- **A search** of what the last layer is (`rpps.analysis.identify`), each result with the steps it adds:
    - of samples, **Identify signals** (set the sample rate first): two-tone FSK and on-off keyed signals, continuous or
      in bursts, with the steps to their bits; else each linear modulation's rate, and the shift, matched filter, timing
      and carrier recovery that give its symbols. Bursts come out one message each; **Line up** starts each at the word
      they all hold, so **Read the messages** can compare them;
    - of symbols, **Look for a code**: a known code and its steps, or, where there is none, what the bits show when the
      symbols are demapped at each turn the constellation can't tell apart;
    - of bits, **Search these bits**: Reed-Solomon, block codes, scramblers, HDLC, each "strong" or "weak", and, where
      none of those explains them, fixed-length frames (**Cut into frames**);
    - of messages, **Read the messages**: their types, fields and check, shown as a report (see Packets below).
- **Pick one**: type to filter every step and definition that works on the layer (`rs 204`, `hdlc`, `timing`).

**Packets.** Once frames are cut, **Read the messages** shows which bits are constant, which count, which are random,
and which CRC or checksum they carry. Where a check ends them, **Check** adds a header step that verifies it and names
the leading fields; both definitions are saved with the profile. The sync word found is the longest constant stretch,
which a payload's constant text can be: if no check turns up, **Cut here** offers the other constant fields as the
frame's start (**Search all** tries them), or edit the word with ✎.

All of the looking and searching is the library's: `rpps.analysis.chain.Chain` does the same from a script (`search`,
`apply`, `build` for **Search all**, `save`).

**Save**, at the top, writes an ordinary profile into `--dest` (default: the first of `$RPPS_CONFIG`, else `my_config`),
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

## From another machine

The server listens on this machine alone. To reach one on another, forward its port over ssh and open the address it
printed:

```
ssh -L 8350:127.0.0.1:8350 user@host rpps serve run/
```

`--host 0.0.0.0` listens on every address instead. **There is no password** and the connection is not encrypted: anyone
who can reach the port sees what was decoded off the air, and can open files and save profiles. Only on a network you
trust. (Other web pages in your own browser are kept out: the server answers its own page, by an address of its own.)

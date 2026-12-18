# In a browser

`rpps serve` does two things in a browser: the **Monitor** view is where the radios are: it runs `rpps monitor` or shows
what one writes, while it runs or after, and records a stream. The **Workbench** takes I/Q samples, symbols or bits apart
into a profile, from a file, a recording or a signal a monitor found. It is **experimental**: the page and what it takes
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

Open the address it prints. It also says what it shows and logs what happens (browsers, runs, radios looked for, refusals, faults with their traceback); `--log DEBUG` says more, `--log-file FILE` keeps it.

The column on the left is the run and what it can be told: its state with **Start**, **Pause** and **Stop**, then the
radio's own controls while it runs, the **Source** a run is started from, and the **Runs** there are. The rest of the
page is the run you are looking at, named at its top:

- the **spectrum** now (mean, and peaks faint), about ten times a second, the signals there boxed and numbered on it.
  It needs `rpps monitor --spectrum`, which a run started from the page has. **max hold** and **min hold** keep the
  highest and lowest each frequency has been, **box hold** keeps the boxes of signals now gone (dashed), and
  ticking max or min hold begins it again, and **Clear holds** begins both and drops the held boxes;
- a **map** of the signals, frequency across and time down, the newest at the top: green received, blue identified,
  gray not (yet). With a spectrum it is a waterfall, its times marked down the left, each signal outlined: it grows to the **Waterfall**
  span chosen (30 s unless you say, up to a minute) and then rolls;
- a **table**, those received first, with what each is (or why it is unknown) and its message counts;
- for the signal chosen, its **messages** as they come, a click showing all of one (red: its check failed). Filter them
  by words, show the failed only, or **Pause** to read while a run goes.

The wheel over the spectrum or map zooms the frequencies (shift: along them; double click: all of them), and both say
what is under the pointer. The table takes the keyboard: arrows to move, Enter to choose.

**A file.** Under **Source**, **File**: **Choose a file…** sends one from your computer (a large one only in part), and,
where the server was started with `--files DIR` (repeatable), **Open from server…** takes one from those folders, whole.
**Holds** says what is in it, or is left to the name and content. **Start** monitors a file of I/Q samples; of symbols or
bits (before or after FEC, HDLC or other framing) it searches for the codes and frames, in the Workbench.

```
rpps serve --files ~/captures
```

**Keeping what was received.** Under **Runs**, for the one looked at: every signal's packets as one **pcap** for Wireshark (an interface a
signal), all **messages** (a JSON object a line) and `signals.json`. Beside a chosen signal: its own pcap, messages and,
where they were kept, **samples** (a SigMF recording, zipped). Packets are made from the run's `messages.jsonl` by each
profile's capture rules, so an earlier run gives them too.

It only reads the folder, so it can be a copy from another machine.

**Coming back.** The address keeps the view and its settings (`?view=monitor&run=...&signal=3`, a stream's `device`,
`cf`, `rate`, `gain`), so a reload or a bookmark shows them again. Opening a link starts nothing: no radio, no run. In
the workbench the recording and the steps on it are kept too, and offered back with **Restore**.

**Running one from the page.** Under **Source**, choose what to monitor (a **Stream**, a **Recording** made here, or a
**File**, which the workbench opens too), then **Start**. It runs as `rpps monitor` in a process of its own, into `--work` (default
`rpps_work`). It keeps running when the page is closed, and ends with `rpps serve`.

While it runs:

- **Pause** holds it with the radio still open, so **Resume** goes on at once; what the radio hears meanwhile is not
  taken in. **Stop** ends it in order.
- **Radio** lists what the radio can be set to (gain and its stages, gain tracking, filter, antenna, reference error,
  clock, bias tee, DC correction: what `pysdrlib` says it has), and a change applies at once.
- A change under **Source** that needs a new run (another radio, frequency or rate) is said, with **Restart with
  these** and **Revert**. A gain changed there applies at once.
- **Runs** lists the one going and the earlier ones: each **Start** makes one, saved as it goes, listed with its
  frequency, how long it read and how many signals it found (one stopped before it read anything says so). Click one, then **Load** shows it (**Back to the running run**
  returns), **Copy settings** puts what it read, and how (the radio and its tuning, the file or the recording), into
  **Source**, **Rename** gives it a name (its folder keeps the dated one), and ticking the boxes beside runs (shift-click: a range, **all**) lets one **Delete** take them and all they hold
  away (not the one running). A run from a shell has no settings kept, and a file sent from a browser is there to copy only
  while it stays open.

**From a stream.** The form reads top to bottom: **Type**, **Server**, **Device** and the radios found, then **Tuning**
(frequency, sample rate) and **Receiver** (gain, level, decibels, DC leakage). Choose what kind it is:

- **Radio or server**: a pysdrlib radio or stream. The list holds what is attached to the serving machine, the streams
  published in its shared memory (`shm@NAME`), and the radios of pysdrlib servers on the network that announce
  themselves, as they come and go; name one that doesn't under **Server** (`host` or `host:port`, several separated by commas). The list follows radios as they
  are plugged in and out, here and on the servers; **Look again** looks at once. Click one, or type its target (`hackrf`, `HOST/hackrf-0`, `sim`); with servers named and
  Device left empty, the radio of theirs nearest the frequency and sample rate is chosen.
- **TCP I/Q**: raw samples from a sender at an address and port, or, with the address empty, one that connects to the
  port. Say how the samples are laid out and at what rate.
- **UDP I/Q**: raw samples in datagrams sent to a port.

Frequency and sample rate are written with their units: `433.92M`, `1.09 GHz`, `250k`, `2.4 MS/s`. Left empty they are
the radio's own, but a run needs the sample rate. Any will do: pysdrlib's DDC makes those the radio has not.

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

**Recording a stream.** **Record** (**Record length**) writes what the stream gives to a SigMF file in `--work`, without
monitoring it. It is then listed under **Recording**: **Start** monitors it, and **Open in Workbench** takes it apart.

**Taking a signal apart.** A run started here keeps each signal's own samples (`rpps monitor --keep`, in
`captures/` of its folder: the newest 4 million, of 500 signals at most). Choose a signal and press **Open in
Workbench**; it opens with a note of what the Monitor made of it (and **Back to the Monitor**). A monitor started in a shell does the same with `--keep`.

**Drag** across the waterfall for a box of your own (its band, and the time): **Open in Workbench** cuts that part of the
file the run read out in the Workbench (a run of a radio has no file to cut). **Right-click** a signal in the table for open in the Workbench, try again and copy the frequency; a step of the Workbench's chain for edit, move and remove; a box for cut out, cut out and search, measure and delete.

**The signal table** numbers each signal as its box on the map is, and can be sorted by any column (click its head: again
reverses it, a third time goes back to the best first), filtered by what you type (number, frequency, answer) and by
**Show**, including **identified or received**; signals nothing was read from are dimmed. A chosen signal's panel shows the spectrum round it and says
in words what the Monitor made of it, or why not and what to try; on a run going, **Try again** has the Monitor identify a
signal it read nothing of once more now (`rpps monitor --control`: `{"retry": id}`).

A run just started says so and how long it has been (a radio can take 20 s to open). As it goes, a row of chips gives
the source's state: samples read and the rate they come at, the peak level, the gain, samples lost, and overload or an
unlocked radio where there is one. A run that fails, or gives nothing new for a few seconds, says so.

## Taking samples apart (the workbench)

```
rpps serve                                          # then "Choose a file…", or drop a file on the page
rpps serve capture.cf32 --fs 4M --dest my_config    # or give it one
```

![The Workbench: the chain of steps on the left; messages, constellation and bit raster on the right](https://raw.githubusercontent.com/Anonoei/RPPS/main/media/ui_workbench.png)

The file may hold:

| It holds | Taken so when | |
|---|---|---|
| I/Q samples | a SigMF recording, a name that says a sample format (`.cf32`, `.cs16`, `.cu8` ...), or `--fs`, `--fmt` | raw, `.npy` or SigMF (choose both its files) |
| symbols, one complex value a symbol | a complex `.npy` | or `--as symbols` for a raw file |
| bits | anything else | one a byte, packed (first bit the most significant) or `.npy` |

The first card, **Source**, is where the signal comes from: a **File** or a **Recording** (✎ opens it again). For a
file, say what it holds yourself with **Holds** (or `--as`). Up to 2^21 samples or symbols are looked at a time, from the
start of the file until you pick another part (below); of bits, the first 2^23. The workbench opens no radio: what comes
off one reaches it as a recording, or as a signal's samples (**Open in Workbench**, in the Monitor).

**Boxing the signals.** A box marks a signal: its band and, on a waterfall, its time. There are two ways to get them:

- **Draw one.** Drag across a signal on a spectrum (the band), or round it on a waterfall or the **whole file** view
  (the band and the time; a box as tall as the plot keeps all of the time).
- **Type one.** **Add signal…** (above the views), **Continuous**: its center, width and, if it comes and goes, from
  when to when. It is a box as if drawn. You will not know them exactly: draw a rough box round the signal, choose it
  under **Find it in** and press **Find**, and the survey's signal in it fills them in.
- **Survey**, above the views, boxes every signal in the spectra and waterfalls shown (what `rp.analysis.survey` finds:
  on a waterfall, over the time each is on). **keep surveying** does it again each time what is shown changes. The sidelobes of a strong signal can come out as signals of their own.

The boxes are numbered, drawn on every view of those samples and listed under the views with their frequency, width,
time, SNR and symbol rate. A new survey takes the place of the last one's boxes and leaves the ones you drew. **✕** (or a
right-click on a box's label) removes one, **Clear** all of them.

**Cutting one out.** Click a box's label, or **Cut out** in the list. Its time becomes the part of the file that is read,
and its band a shift to the center and a resampling to eight times the box's width (`analysis.Region`), as steps after
the layer it is on (those that came after it are replaced). A box a survey found is cut with a tenth more on each side;
one you drew, as drawn, so draw round all of the signal. One wider than an eighth of the sample rate leaves the band
alone, and a search lists each signal in it. The other boxes stay in the list: cut the next one when you are done with
this one. **↶ Undo** takes a cut back. The part of the file can also be typed, in seconds, with ✎ on the source card.

Behind a low-pass or channelize step, **Survey** and **Search** look only inside what it passed. For a file filtered
before it got here there is no step to tell by: cut the band out first, or in a script pass
`rp.analysis.survey(x, Fs, band=(-100e3, 100e3))`.

The left pane is the profile being made, in a band for each stage it goes through, each its own color: **Samples**
(filter, shift, demodulate), **Symbols** (timing, carrier, demap), **Bits** (decode, descramble, deframe) and **Messages**
(fields, checks, packets), with the stages still to come dimmed under the last. The strip over the next-step panel shows the
same stages with how many steps each has; a click goes to its band. The profile being made: the source, then a card a step, each saying what it gave: samples, symbols,
bits or messages (a decoder also how many of its words it could read, the check that a step is right). Click a card to
see its layer, **Edit** to change its settings (on the source: ✎, also the sample rate and the samples a symbol), **Remove** to take it out,
and drag one onto another to reorder. Older steps shrink to a line. A badge says how a step came: **auto** (a search added it, with a
`comment` saying so that a saved profile keeps; a comment of your own is left), **picked**, **profile** or **edited** (these
last three for as long as the page is open).

A step's settings (**Edit**) are named in words, with its unit beside it (a frequency is said in kHz or MHz), what each is for
beneath it and **default** to take a setting back; the rest are under **More settings**. They apply as you change them. **↶ Undo**
and **↷ Redo** (Ctrl+Z, Ctrl+Shift+Z) take back any change of the chain, a whole **Search and add** at once.

**Start from a profile** (under **Profile**, below the chain) puts a shipped profile's chain (or one of yours) on the file, to see how far it gets: the first
card that gives nothing is where to look. A capture at another rate than the profile expects is resampled first;
symbols or bits start at the first step that takes them. A step that only runs together with those after it says so.

**Looking closer.** On a spectrum or waterfall the wheel zooms the frequencies (shift: along them), with ctrl a
waterfall's time; **Whole** or a double click shows all again. Every plot says what is under the pointer. On I/Q or the
slicer, drag a span to read its length, and set **÷** to the symbols it holds for their rate (the slicer can take it as
its samples a bit).

**Following a selection.** A span dragged on a trace, bits dragged on a raster, bytes in hex, a field in the table or a
message clicked is marked where it is in every other layer, and the views not showing it move to it: which samples a bit
came from, and which bits a stretch of signal gave. It is as close as the filters' reach; in bursts, after a step that
takes bits out (deframing), a place inside a burst is only proportional. **Esc** drops it.

**Downloads.** The chosen layer's card gives what it holds: **bits**, **messages**, **pcap**, **samples** (all, or the
selection). **Download profile** (under **Profile**) zips the profile and the definitions it guessed; a recording of the
work folder downloads from the source card.

The views follow what a layer is: spectrum, waterfall, I/Q against time and constellation for samples and symbols;
raster, hex and messages for bits. **Add view** puts several up at once, stacked or side by side, each following the
layer you choose or kept on one (the file against what a step made of it). A raster's row is as many bits as you set:
set it to a frame's length and the constant columns line up, which the strip above marks.

**Search and add** (under **✦ Automatic**) builds the chain for you: it searches the last layer, adds what it finds, and searches again until there
is nothing more. Where there are several readings (several signals, several turns of the symbols) it tries them and keeps
the chain whose checks pass, else the one that got furthest. It takes up to a minute; check what it added, a search can
be wrong.

While a search or any other slow change runs, the page says what it is trying and for how long, with **Cancel**. A
canceled **Search and add** keeps what it had found (**Undo** takes it back); any other canceled change is not made. The
footer says which RPPS is serving and whether the page is connected; when it is not, a banner says so and the page
tries again by itself. Meanwhile what is on it can still be looked through (signals and their messages, layers and views
you had opened); what needs the server is grayed.

**Rotating symbols.** On the constellation of a layer of symbols, drag the plot (it settles on a multiple of 45° close
by), or use ↶ 90°, ↷ 90° and the angle. The rotation is a step in the chain, and the layers after it follow: with a view
on the bits or messages beside it, you see which turn is right. Each point is marked with the bits it becomes, by the
demap step ahead (any turn before it counted in) or the constellation you choose in the same bar.

**Invert spectrum**, on the plots of samples and symbols, conjugates them (I and Q swapped, as a lower-sideband mixer
gives them), again as a step. A search of symbols tries inverted turns when no upright one shows a code or framing.

**+ Add next step** opens one panel under the chain (it stays in view, and open as steps are added), with the layers a
chain goes through above it (Samples → Symbols → Bits → Messages, the one the chain is at marked) and three blocks, by who
does the work:

- **✦ Automatic**: **Search and add** (above).
- **☰ Options**: **Look for options** searches what the last layer is (`rpps.analysis.identify`) and lists the results,
  each with the steps it adds and **Add**, **Preview**; nothing is added until you choose:
    - of samples, it looks for the signals here and the steps to their symbols (set the sample rate first): FSK of two or four tones and on-off keyed signals,
      continuous, in bursts or hopping, with the steps to their bits; else each linear modulation's rate, and the shift,
      matched filter, timing and carrier recovery that give its symbols; and OFDM, to the values of its carriers (found
      when the samples are at about the signal's own rate). Bursts come out one message each; **Line up** starts each at
      the word they all hold, so **Read the messages** can compare them;
    - of symbols, a known code and its steps, or, where there is none, what the bits show when the
      symbols are demapped at each turn the constellation can't tell apart;
    - of bits, Reed-Solomon, block codes, scramblers, HDLC, each "strong" or "weak", and, where
      none of those explains them, fixed-length frames (**Cut into frames**);
    - of messages, their types, fields and check, shown as a report (see Packets below).
- **✎ Pick a step**: **Usually next** lists the steps the shipped profiles most often put after the last one, then every
  step and definition that works on the layer by stage; each has a sentence on what it does. Type to filter (`rs 204`,
  `hdlc`, `timing`; the sentences are searched too). A step that takes settings opens its form. **Not for this layer**
  lists the steps that need another kind of layer, and which (steps only a transmitter takes are left out).

**Preview** (on a search's result, in a step's settings, or **Preview** beside a step in the list) runs it without adding
it: the views show what it gives, and its dashed card has **Add** and **Discard**. Where a search names a shipped
profile, **Open** *profile* puts that profile's whole chain on the signal.

**Packets.** Once frames are cut, **Read the messages** shows which bits are constant, which count, which are random,
and which CRC or checksum they carry. Where a check ends them, **Check** adds a header step that verifies it and names
the leading fields; both definitions are saved with the profile. The sync word found is the longest constant stretch,
which a payload's constant text can be: if no check turns up, **Cut here** offers the other constant fields as the
frame's start (**Search and add** tries them), or edit the word with **Edit**.

All of the looking and searching is the library's: `rpps.analysis.chain.Chain` does the same from a script (`search`,
`apply`, `build` for **Search and add**, `save`).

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

1. Press **Search and add**. The chain it builds goes from the samples to the messages: a shift, a matched filter, timing
   and carrier recovery, a turn of the constellation, the demapper, the descrambler and the HDLC deframer. The line
   under it says how many messages have a good check.
2. Click a card to look at its layer. **Add view** and the list beside each view's kind keep one view on a layer: the
   messages, the constellation after **Recover carrier** and the file's spectrum, as pictured above.
3. Name it under **Profile** (`mine/downlink`), press **Save**, and run it with the `rpps rx` line it gives.

## By hand

What the page gives for a signal the searches do not read, the way URH does. Each is a step of the chain, so it is kept
in the profile you save and repeated on another capture. From a script: the example below.

**The slicer** (a view of samples, beside spectrum and I/Q): the layer drawn as a trace, with a threshold, the bits and
where each is decided. Of complex samples the trace is **amplitude**, **frequency** or **phase** (the one that opens the
eye the most is chosen), or **differential**: the cosine of how far the phase turned over one bit, with the carrier's
offset taken out, for DPSK (+1 the phase held, -1 it flipped; **Slice ▸** adds each symbol against the one before, turned
back by the offset, then *Demap*); of real samples (after an FM or AM demodulator) it is as it is.

- **per bit** (samples a bit), **first at** (where the first is decided) and **threshold** (above it a bit is 1) start
  as estimates from the signal: where the eye is most open, and half way between the two levels. Type any of them, or
  drag the dashed line (the threshold) up or down; **Auto** estimates all three again. The ticks and digits move with them.
- **Demodulate ▸** (complex samples) adds the AM or FM demodulator for the mode chosen: FM with the modulation index its
  two tones give. The next layer is real, and can be sliced.
- **Slice ▸** adds the steps that read the bits as drawn: *Level* (the threshold made zero), *Recover timing*
  with a fixed grid (the bit length, which may be a fraction of a sample, and the first instant) and *Demap*. The bits are
  the next layer. Of complex samples it adds the demodulator of the mode drawn first (amplitude or frequency), so
  **Demodulate ▸** is only for looking at the real signal. The first instant is placed by where the signal crosses the
  threshold, over all of it, where bits are too square to have an eye.

**Spans.** Drag across an I/Q or slicer trace to pick a span (its first and last sample are shown). **Mute** sets it to zero,
**Delete** takes it out, **Keep only** takes out all but it: *Erase* steps (`signal erase`) placed in front of the steps
that follow, which are run again. A span's positions are those of the samples the step is given, so another capture
is erased at the same places: use it for a glitch, another transmitter's burst or the silence before the signal. Mutes
and deletes made at one place join those there. When you cut out another time of the file (or set where to read from),
the spans move with the material they were drawn on; one that is then before the part looked at is dropped.

**The table** (a view of bits, and of messages): a row each, as many bits as the number beside it says (or a message),
as bits, hex and text. A byte under the pointer lights in all three; click a bit and shift-click another to pick
bits (their value in every row is shown beside it).

- Click a row's number to make it the **reference**: bits that differ from it are red. **only what differs** leaves just the
  columns where any row differs, which is what a counter, an address or a check looks like among constant ones.
- With bits picked, give them a name and say what they are (address, length, counter, checksum, data, constant, id,
  flags) and press **Name bits**. **Read by names ▸** adds a *Read header* step that reads each row by them: a header
  definition saved with the profile, the messages given with those fields. The frames are cut out first (*Find frames*, or
  bits already in rows of the length shown). Bits between the fields are named `bits_<first>`, those after the last are
  the payload. **Clear** forgets the names, the reference and the bits picked.
- **Suggest fields** names them for you, from what changes between the rows: constants, counters, ids, lengths, a few
  values (flags), the CRC or checksum the rows carry (a *checksum* field, which of the shipped CRCs or sums it is is said
  beside the button) and the rest as data. They are the same names you would give: rename or drop any, then **Read by
  names ▸**. **Is it a check?** takes the bits picked as the check field and tries every CRC and checksum on the rows with
  it: if one explains them, they are named a *checksum* (the fields they overlap give way), else it says so. With names,
  each row also shows what its fields say (counters, lengths, ids and flags in decimal, the rest in hex). Channel bits (the demap's) are said to be data bits for
  the header (a *Uncoded* step goes first). Save the profile and the **Generator** lists its fields to set, on a chain that
  goes from samples to bits (the modulation and framing of what you took apart are then what it transmits).

```python
--8<-- "examples/by_hand.py"
```

## The generator

The **Generator** tab makes the samples of a message as a transmitter sends it, what `rpps tx` does.

**Chain.** Name a profile and its steps are listed as transmitted: data goes in at the first, samples come out of the
last. Change their settings, move them, take them out or add others (**Revert** puts the profile's back), or leave the
profile empty and build a chain of your own.

**Message.** The data (text, hex or random bytes) and the header fields to set, the rest being the profile's own. Under
**Several frames**: the frame repeated, a gap, **Sweep a field** (`src=edges`, `seq=0..15`, `payload_bytes=1..8`: a frame
for each value, `rp.profile.fuzz`; separated by `;`), and frames made wrong at random. **Make** writes a recording into the
work folder; **Open in Workbench** looks at it there (spectrum, waterfall, constellation) and runs a receive chain on it, to
check the chain receives what it sends.

Some profiles take more than one message: several kinds of frame (DMR, M17, P25), a plan of channels, whole packets or
a fixed number of bits. Data **the profile's test data** makes the transmission its definition checks itself with (what
`rpps check --loopback` receives), for any profile that transmits; a long one is cut to what the page keeps.

**Packets from a TAP interface** (Linux): **Start** makes the interface (or opens one made before: `ip tuntap add dev
rpps0 mode tap user $USER`) and sends each Ethernet frame the system puts on it, through the chain, as a burst of its
own (a profile with an idle: see below). It runs as `rpps tx --from-tap` in a process of its own until **Stop**. A frame carries the whole packet as its
data, or what the profile's capture rule takes of it; one too long for a frame is left out, and counted. Everything the
system sends on the interface goes on air, its own chatter too, and nothing is received. A profile that says what its transmitter sends with no data (AX.25's flags) keeps the carrier up: its idle goes out whenever no packet is waiting and each packet is put into that stream (`rpps tx`, [Transmitting](transmitting.md#a-transmitter-that-never-stops)), and the radio then transmits until **Stop**. The line says how long the last packet waited, and any packets dropped or underruns.

```
ip addr add 10.99.0.1/24 dev rpps0      # then whatever sends to 10.99.0.0/24 is transmitted
```

It does not transmit unless started so. With `--host 0.0.0.0` too, anyone who reaches the page can transmit:

```
rpps serve --allow-tx
```

Then a **Send** box takes a radio (as any stream: a driver, or `HOST/b210-0`), a frequency, a transmit gain (a
fraction 0-1 or decibels) and how many times, all said: nothing is assumed. A recording made since the server began
can be sent, once you tick that you may transmit it on that frequency. Transmit only where you may, at a level you have
checked into a cable or a dummy load first.

## What a profile does

**Profiles** lists every profile there is, the shipped ones and your own, in a tree by what its link is: how the
spectrum is shared (`access`), which end transmits (`role`), then the family. Each of the three levels can be changed
to any other field of the link (`duplex`, `topology`, `hopping`, `adaptation`), to the standard or to nothing. The box
above the tree finds profiles by name, description, standard or tag (`gmsk maritime`). A profile that is used more than
one way is under each.

A profile has these tabs:

- **Overview**: what it is, its link with what each value means, the frequencies and rates it needs, its parameters, and
  the definitions it uses and is used by (a CRC, a sync word, a code: each opens).
- **Chain**: the receiver drawn in receive order, a box a step, with the steps that work on the same data (samples,
  symbols, channel bits, data bits) in a band that names it. A branch is a frame for each of its branches, with the
  condition that picks it and the items it gets. A step that another sets says *set*: choose either to see the dashed
  lines between them, or tick *every control line* to see them all. **−**, **+** and **Fit** (or Ctrl and the wheel, or a
  pinch) zoom the chart and a drag moves it. Select a step, or move between them with the arrow keys, for its settings,
  what sets it and what it sets, the definitions it reads (open one to see it: a constellation drawn, a sync word with its
  autocorrelation, a header's fields) and, for the step that gives messages, the frame laid out among its bits. After
  **Try it** has run, each box says what it gave and the first that gave nothing is marked. **List** is the same chain
  as cards, as `rpps graph family/mode` prints it, and is what a screen reader walks. **Graph** or **List** is kept in
  the browser. `rpps graph --html` writes the same flow chart as a page.
- **Try it**: transmits the profile's own test data, or text or hex you type, with the noise, frames and header fields
  you choose, and runs its receiver on that: what each step gave, the first that gave nothing if one did, and the
  messages that came out, marked where they are what you sent.
- **Sources** (**Source** where a definition extends and reads nothing): the definition as written, then every file it
  extends and every definition it reads, to read together. *With what it extends* shows what the profile comes to once
  its parents are merged, and where each key is from; the box finds a word in all the files.

![The Profiles view: DVB-S2's receiver as a flow chart, its header step selected with the definitions it reads](https://raw.githubusercontent.com/Anonoei/RPPS/main/media/ui_profiles.png)

**Compare…** puts another profile beside it as a diff: their steps with each one's settings, their link, needs and
parameters, or the two definitions as written.
**New from this…** makes a profile of your own, in `--dest`, that extends it. From there it also opens in the Generator,
or in the Workbench on the file open.

**Definitions**, above the tree, browses what profiles are made of: constellations, codes, checks, sync words, pulses.
Kind and Folder (with counts) filter it, or show it as one flat list. Every definition has a picture: a constellation is
drawn, a sync word comes with its autocorrelation, a pulse with its taps and eye, a code with its generator matrix, weights
or trellis, a header or frame with its fields to scale, an OFDM mode with its carriers and pilots.

**Generate behavior charts** (on a definition, or on a profile) runs it to draw what it does: a code's or constellation's
errors against Eb/N0 or Es/N0, a pulse's, a scrambler's, a frame's, a beacon's, and a profile's own loopback through falling
noise. They take up to about a minute, say how far they are, can be cancelled, and are kept in the browser (**Run again**
makes them anew). Move over a chart to read its lines; a log axis can be turned off and on. **Compare…** in Definitions sets two
definitions of a kind side by side with their pictures lined up and their lines on one chart.

Every command that loads definitions takes `--config DIR` (repeatable) and `--no-shipped` (search only those directories
and `$RPPS_CONFIG`'s); `rpps serve` passes them on to the runs the page starts.

## The Workbench's plots

A view's bar says what it shows: the plot, then the step it is of, in that stage's color. Press the plot's name for all
of them, each with a sketch; one the chain can't show yet says what it needs (*needs symbols: add Recover timing*).

- A view **follows** the step chosen on the left, where that step has the plot; **pinned**, it stays where it is. Choosing
  a plot that belongs on one step (an eye, EVM, bursts) pins it there, and a step dragged from the chain onto a view pins
  that view to it.
- **Before | after** puts the same plot of the step before beside it.
- **Layouts** sets four views up for a job: a bursty signal, a PSK check, finding the framing, a new recording.

A view's first menu says what it draws of its layer. Besides the spectrum, waterfall, constellation, raster and hex:

| To find out | On | View |
|---|---|---|
| Whether it is AM, PSK or FSK | samples | amplitude, phase or frequency / time; analog demod |
| Whether the timing and filter are right | samples | eye diagram |
| The symbol rate or carrier offset | samples | rate and carrier lines; cyclic spectrum |
| Whether something weak or intermittent is under a signal | samples | persistence |
| Where an OFDM signal's pilots, data and empty carriers are | samples | OFDM resource grid |
| How long a frame is | samples, bits | autocorrelation (click a peak to lay the bits out that wide) |
| Whether a sync word is there, and how far apart | symbols, bits | sync word search |
| Which bits are header fields, counters or scrambled | bits | bits by column |
| Whether it is bad everywhere or loses lock | symbols | EVM / time; soft values |
| Whether there is multipath | symbols | impulse response |
| Who transmits when | samples | bursts; message timeline on messages |
| What a hopper's channels and dwell are | samples | frequency hops |
| What a TDMA network's frame looks like | samples | burst time plan, folded at the period found or one you type; burst statistics |

A view's own settings are over its plot, and pointing at it reads the axes. The computations are
`rpps.analysis.figures`, for a script or a notebook.

Time is shared between them (**link time** turns that off): zooming to a stretch in one zooms the others, and the time
under the pointer is marked in the others and on the waterfalls. Right-click a plot to drop markers, which show the time
between them, to set From there, to select the stretch between two markers or a burst, or to read only that part of the
file. Monitor's **Plots** button shows persistence and the burst plots of the run.

On these plots, drag a box to zoom into it, scroll to zoom along x (with Shift, along y), and double-click or press Fit
to see all of it again. Shift-drag measures: the distance along each axis, and for a time its frequency. A name in a
plot's legend hides that line, and PNG saves the plot as a picture.

## Getting around

- Panels resize by the edge between them, and a sidebar collapses by the button on that edge or by dragging it shut.
  A double click on the edge gives the usual size back.
- The Workbench's views are laid out like an editor's: drag one by its **⠿** to the edge of another to split it, or to
  its middle to change places, drag the lines between them to resize, and **⤢** fills the space with one. The layout is
  kept.
- **Ctrl+K**, or **Search…** in the toolbar, goes to a profile, a definition, a recording or an earlier run by name.
- **About** on a signal the Monitor has identified, beside a profile the Workbench found or has named, and in the
  Generator opens that profile's page as a panel beside what you are doing. **Open as a page** takes it to Profiles.
- **What could this be?** (or **Why this profile?**) on a signal compares it as measured with every profile: those that
  fit, and why the nearest of the others do not.
- **View frame** on a message, in the Monitor, the Workbench or a profile's **Try it**, draws the frame's bits with each
  field colored where it was read from. Point at a field to light its bits, or at a bit to light its field. In a
  program it is `rp.profile.layout(message)`.

## A signal nobody has named

A monitor says what it can of a signal it has no profile for ("unknown: demodulate: FM, FSK or CPM"). To go on from
there:

1. Choose it in the table and press **Open in Workbench** (its samples are kept by a run started from the page, or by
   `rpps monitor --keep`).
2. Press **Search and add**. For a keyed remote this finds the shift, a low-pass, the bursts, the demodulator, the symbol
   timing and the demapper: the bits of each burst.
3. In a **raster** view, set the row to one burst's length (here 514 bits in 3 bursts: 171). The preamble, the sync
   word and whatever else repeats line up; the strip above the rows marks the constant columns.

![An unknown remote's bursts in the Workbench: each burst's bits as a message, as a raster, a burst a row, and as hex](https://raw.githubusercontent.com/Anonoei/RPPS/main/media/ui_unknown.png)

From there **Read the messages** compares the bursts for fields, counters and checks; it has more to go on the more
bursts there are, so record (in the Monitor) or keep a longer stretch if three are not enough.

## Bursts, time plans and frequency plans

The bursts are part of the **Workbench**, not a page of their own: **Find bursts** (in the toolbar, beside **Survey**)
looks through the open file (its first minute), at every frequency at once. It is for what comes and goes: TDMA,
hoppers, remotes. What it finds is one list under the views, **Burst systems**, a row for each; Survey's boxes and
the bursts you marked sit above it in the same place.

![The burst systems of the Workbench: each with its time plan, what it is and its demodulator, under a map of every burst on time against frequency, a hopper's channels and its bursts folded on its 120 ms frame](https://raw.githubusercontent.com/Anonoei/RPPS/main/media/ui_bursts.png)

0. To say what the bursts are yourself, press **Add signal…** and choose **Bursts**. Draw a box round them first (or give a
   center and width), choose it under **Find it in** and press **Find**: it measures the bursts in the box and fills in the rest, which you can change.
   The form asks for the first channel's center, the
   width, how many channels and their spacing, how long each burst lasts, how often one comes (start to start) and when the
   first does. **hops** puts the bursts one after another on the channels in turn; without it every channel has one that
   often. The system is listed (marked *set by hand*) with those found, and **Time plan**, **What is it?** and
   **Demodulate** work on it: the bursts are cut where you said, so say when they come. **Find bursts** keeps them.
1. Open a file, then press **Find bursts**. The bursts are sorted into **systems**: those of one width, on one grid
   of channels. Choosing one lists its channels (its frequency plan) and how many bursts each holds. Gray bursts are the
   radio's own (its leakage at the center, the band edges, a strong burst's keying) and are in no system.
2. Under the list, the **Burst map** draws each burst on time (across) against frequency (up): the wheel zooms the
   time (with Shift, the frequency), a drag moves, a click says what one burst is, and a double-click cuts it out, as
   a box does.
3. **Time plan** learns when its bursts come: the unit (slot) they are timed in, the frame that repeats, and its slots.
   Under **Folded on the frame**, the bursts are folded on it, a row a channel, with the slots boxed; the line under it gives the channels
   in the frame's time order (a hopper's sequence). The line beside **Fold every** says how many bursts the plan
   explains: check it. Type another length (or **÷2**, **×2**) to see for yourself whether the bursts line up.
4. **Demodulate** opens the system's receive steps as a **second chain**, a tab above the steps beside the file's own,
   so your steps stay as they were. For FSK and on-off keying the chain goes all the way
   to bits. For anything else it is one step, **Find bursts**, which cuts every burst out of every channel of the system:
   then **Look for options** (or **+ Add next step**) as on any file, and each step runs on each burst. At the end of the chain a
   burst is a message. The tab's **✕** closes it, and **↶ Undo** takes back a step of the one shown.
5. **What is it?** demodulates some of its bursts and says their modulation and rate, or the shipped profile that reads
   them.
6. **Save** writes the plan into `--dest`, as `plan/guess/<name>`, which `rp.plan.load("guess/<name>")` reads.

The same from a script is `rp.analysis.burst`: `find`, `.groups()`, `learn_plan`, `check_plan`, `trial`,
and a trial's `symbol_steps` and `cut_steps`. Carriers whose
bands touch can be seen as one wide burst where they send at once.

## The page itself

- The views are tabs: **←** and **→** move between them. A segment (File, Stream, Recording) says which is chosen to screen readers.
- A file dragged over the page shows where it will go (the Workbench); drop it anywhere.
- **Delete**, **Rename** and the check before the Workbench's file is replaced ask in the page, and Delete says how much goes (the
  runs and their size).
- When the server is gone the banner says when it was last there and when the page tries again; **Try now** does it at once.
  What is on the page can still be looked through.
- The Monitor's holds, boxes, waterfall length and filter are kept in the browser (the address, if it says them, wins).
- Widths in the signal table read in Hz, kHz or MHz by the widest.

## From another machine

The server listens on this machine alone. To reach one on another, forward its port over ssh and open the address it
printed:

```
ssh -L 8350:127.0.0.1:8350 user@host rpps serve run/
```

`--host 0.0.0.0` listens on every address instead. **There is no password** and the connection is not encrypted: anyone
who can reach the port sees what was decoded off the air, can open files and save profiles, and can use the radios this
machine reaches (record from them, run monitors on them; it transmits only with `--allow-tx`), and can have it connect to a host and
port, or listen on a port, for raw samples. Only on a network you trust. (Other web pages in your own browser are kept out: the server answers its own page, by an address of its own.)

## Behind a proxy

The page uses addresses relative to itself, and the server finds its files, its websocket and its downloads by the end of
the path, so a reverse proxy can put it under any path (`https://example.com/long/url/rpps/`) or on a sub-domain, whether
or not it strips the path before passing the request on. Open it with the trailing slash (a path without one is sent to it).
The proxy must pass the websocket (`ws`, under the page's address) on, with its `Upgrade` headers.

The server answers only to addresses of its own, and to the page it served (the request's `Host` and `Origin`). Tell it the
one the proxy is reached by, or let it answer to any:

- `--allow-host example.com` (repeatable) names an address the proxy is reached by;
- `--allow-all` takes any `Host`, which leaves who may reach it to the proxy: it has no password and no encryption of its own.
  A page's `Origin` must still be its own `Host`, so the proxy must pass `Host` on (`proxy_set_header Host $host`): that keeps
  other web pages in the browser out, which a proxy's login does not (the browser sends its cookies to it). With `--allow-all`
  a name pointed at the proxy's machine by someone else is answered: **a web site you visit can reach the server by DNS
  rebinding**, which `--allow-host` does not allow. So keep it for a network you trust: with `--allow-tx` such a site
  could transmit.

For nginx:

```
location /long/url/rpps/ {
    proxy_pass http://127.0.0.1:8350/;
    proxy_http_version 1.1;
    proxy_set_header Upgrade $http_upgrade;
    proxy_set_header Connection "upgrade";
    proxy_set_header Host $host;
    proxy_read_timeout 1h;
}
```

with `rpps serve --allow-host example.com`.

## As a service

To have it running on a machine that holds the radios, install it as a systemd service, as pysdrlib's server is:

```
rpps serve /srv/runs --work /var/lib/rpps --install-service         # at boot, as you (asks for sudo)
systemctl daemon-reload && systemctl enable --now rpps              # what it prints to do next
journalctl -u rpps -f                                               # its log
rpps serve --install-service --user                                 # or when you log in, with no sudo
```

The unit runs `python -m rpps serve` with the options it was given, their paths made full, from your home (where the default
`rpps_work` then is), starts again after a failure, and may use half the machine's memory (`--memory-max 4G`;
`infinity` for no limit). A system service runs as the user who ran sudo, so it opens the radios that user may open
(pysdrlib's `udev --install`). It is for Linux with systemd; elsewhere start `rpps serve` from a task of your own.

The options can be a TOML file instead, their names without the dashes, which the unit reads at each start (change it, then
`systemctl restart rpps`); what is typed on the command line wins over the file (`--settings FILE` names it):

```toml
# /etc/rpps/serve.toml
path = "/srv/runs"
host = "0.0.0.0"
work = "/var/lib/rpps"
```

```
rpps serve --settings /etc/rpps/serve.toml --install-service
```

The page has no password (see above): `--host 0.0.0.0` is for a network you trust, and with `--allow-tx` anyone on it can
transmit.

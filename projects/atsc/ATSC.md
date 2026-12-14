# ATSC 8VSB: method notes

How the receiver here works, and the checks that show each assumption is right. The library profile for the same chain is
`atsc/8vsb`; this project's streaming receiver is its own.

## Parameters

Symbol rate 4.5e6 * 684/286 = 10.7622 MBd; pilot 309.44 kHz above the channel's lower edge; roll-off 0.1152; segment 832
symbols (4 sync + 828 data = 207 bytes); field 313 segments (1 field sync + 312 data); RS(207,187) t = 10, GF(256) 0x11D,
roots alpha^0..alpha^19; convolutional byte interleaver B = 52, M = 4, restarted each field.

Standard: [A/53 part 2](https://www.atsc.org/wp-content/uploads/2015/03/a_53-Part-2-2011.pdf), section 5.2.

## Checking a decoder

A decoder with several unverified assumptions fails with "0 good codewords", which says nothing about which is wrong. For
each assumption, find a statistic that is at chance when it is wrong and near certain when it is right, and test it
alone. Reed-Solomon is the final judge: a codeword is valid by chance with probability about 3e-7.

`atsc_diag.py <check> --soft <cache>` runs one check (write the cache with `atsc_decode.py --save-soft`):

- `relation`: the 4-state code satisfies `Z0[n] = Z0[n-2] xor Z1[n-1]`, about 91% on hard decisions and 50% for any
  other. It settles the code and the level to bit mapping (k = 4*Z2 + 2*Z1 + Z0, level = 2k - 7).
- `levels`: gain and offset. Fit them to the data's eight clusters; the sync symbols are left biased by an equalizer.
- `edges`: errors gathered at segment edges mean the encoder streams are paired wrongly across segments.
- `rotation`: the 12 encoders advance through all 832 symbol slots of a segment, sync included, so data symbol t of data
  segment s belongs to encoder (4s + 8 + t) % 12 (A/53 5.2.4).
- `layout`: how bytes are assembled, which differs from the trellis pairing: a byte stays with its encoder when its four
  symbols cross a segment boundary. A count of corrected bytes that is high but not near the limit points to an error
  here, not to noise.
- `rs-errors`: where the corrected bytes sat in the received stream, by position, interleaver branch and encoder.
- `randomizer`: keystream xor observed byte is one constant at every packet start. It is a Galois register read in
  parallel and shifted once per byte (A/53 figure 5.3).
- `viterbi-selftest`: the decoder against its own encoder and added noise.

"Slicer error rate" (the share of values far from every level) is not a symbol error rate. Judge signal quality by the
segment-sync SNR and the Reed-Solomon yield: a decision-directed equalizer's MER can read well on a signal that decodes
nothing.

## The streaming receiver (`atsc_rx.py`)

`atsc_probe.recover()` estimates everything from the capture it is given. `atsc_rx` estimates once and then tracks:

- **One complex sample per symbol.** `rp.signal.sample.FractionalPolyphase` mixes, filters and resamples in one pass. A
  complex 64-tap symbol-spaced equalizer then does the work of the 96-tap real T/2 one.
- **Acquire once.** Pilot (FFT), clock (drift of the segment syncs), segment and field sync, equalizer from the known
  symbols, then decision-directed passes.
- **Track every 4 fields** (about 97 ms): carrier phase, equalizer re-solved on the region's decisions with little memory
  (the channel moves), trellis, de-interleaver with its history carried, Reed-Solomon, derandomizer.
- **Symbol clock** from the segment syncs of the unequalized signal: an equalizer absorbs a fractional delay, so its
  output can't steer the clock.

Three threads overlap, since every heavy call releases the GIL. Set `OMP_NUM_THREADS` to about 3 for the equalizer's
matrix products. The queue between the front end and the region thread is short, so clock corrections arrive in time; the
decode queue is not dropped from, since a lost region breaks the de-interleaver's history.

`atsc_live.py`, the older chunked version, re-estimates each 2 s chunk, runs below real time, and numbers every field from
its time so that overlapping chunks join.

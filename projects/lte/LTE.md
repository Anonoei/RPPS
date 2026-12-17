# LTE downlink: method notes

How the programs here find a cell and read its broadcast information, and the checks that show each step is right.
`lte_sib.py` and `lte_scan.py` receive through the profile `lte/downlink` (FDD and TDD, every port count, DCI 1A and 1C,
several cells on a carrier); its definitions are in `config/ofdm/lte` and `config/table/lte`. `lte_cell.py` and
`lte_pbch.py` are the first two steps written out on their own.

Standards (3GPP, free from `3gpp.org/ftp/Specs/archive/36_series/`): TS 36.211 (physical channels), 36.212 (coding),
36.213 (PDSCH procedures), 36.331 (RRC), 36.101 table 5.7.3-1 (EARFCN to frequency). Text extracted from the .docx files
keeps the tables of numbers and loses the equations; to read a formula, convert to PDF
(`soffice --headless --convert-to pdf`) and render the page (`pdftoppm -png`).

## Cell search

1. **PSS** (36.211 6.11.1): three Zadoff-Chu roots 25, 29, 34, 62 subcarriers around DC, in the last OFDM symbol of slots
   0 and 10. Correlate at 1.92 MS/s over a grid of frequency offsets and fold on 5 ms. The offset has to be searched: a
   16 ppm clock error at 750 MHz is 12 kHz, nearly a whole subcarrier. 5 kHz steps are enough.
2. **PSS timing** at the full rate, each occurrence near where the last predicted it, then a line fit: its slope is the
   sample-clock error.
3. **Cyclic prefix** for the fractional-subcarrier offset: the phase of the prefix's correlation with the symbol's end is
   2 pi df N / fs. The prefix pins timing only modulo one symbol, so use the PSS for timing.
4. **SSS** (6.11.2): two interleaved m-sequences give N_ID1 and the half-frame. Equalize it with the PSS's channel
   estimate and correlate with all 168 x 2 hypotheses. It is coherent across two symbols, so the frequency offset must
   already be right to about 100 Hz.

A PSS correlation always returns a best cell ID, noise included. `lte_scan.py` counts a cell only when the SSS agrees
across at least half of the PSS occurrences and the MIB's CRC passes.

## PBCH and MIB

- Slot 1, symbols 0-3, the central 72 subcarriers; one of four quarters of a 40 ms period per frame, each decodable alone.
- The resource elements of all four ports' reference signals are skipped, whatever is transmitted.
- The CRC mask gives the number of antenna ports (1, 2 or 4).
- A passing CRC does not prove the equalizer: a 4-port signal demodulated as 1 or 2 ports can still pass, because the
  code repeats heavily. `-Re(sum z^4) / sum |z|^4` of the equalized symbols is near 1 only for the right port count.

## Control channels, SIB1 and SI messages

PCFICH gives the number of control symbols; the PDCCH is decoded blind in the common search space for the SI-RNTI;
DCI 1A or 1C gives the allocation; PDSCH is turbo decoded, checked by CRC-24A and decoded as ASN.1.

- The redundancy version a DCI gives for SIB1 follows from the frame number, which makes it an independent check.
- SIB1's allocation changes from one transmission to the next: read every DCI.
- SI messages are QPSK whatever the MCS says (36.213 7.1.7.1).
- A DCI can be found at two aggregation levels (the rate-matched bits repeat): remove duplicates by their bits.
- SIB1's `schedulingInfoList` gives each SI message's period and window (36.331 5.2.3). Capture 5 s or more to see all
  of a cell's messages; some repeat every 1.28 to 5.12 s.
- `lte_rrc.py build` expands 3GPP's parameterized `SetupRelease {X}`, which asn1tools can't compile.

## Scanning and load

`lte_scan.py --scan` sweeps the bands, finds plateaus as wide as an LTE carrier, then tunes the gain, captures and reads
each. Captures are centered off the carrier so the radio's DC spike misses the PSS and SSS. A 20 MHz carrier is 30.72 MS/s;
a 20 MS/s radio captures it and resamples by 192/125, with the outer resource blocks attenuated.

`--traffic` measures load: a resource block is active in a subframe when its data power is over 0.12 times the reference
signal power. The 6 central blocks and those around the DC spike are left out. Only grants to the public RNTIs (system
information and paging) are counted.

## What it does not decode

PSS, SSS, PBCH and system information are broadcast control information that every phone reads to attach. Paging records,
which carry subscriber identifiers, and data to individual users are not decoded.

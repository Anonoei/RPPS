"""Tuning values of rpps.source, one class a module"""

class source: # rpps.source.source
    AUTO_SECONDS = 0.1     # Of the radio read at each step of a gain search ("auto", "auto-clip"): bursts a tenth of a
                           # second apart are then in it (pysdrlib's own 65536 samples are 27 ms at 2.4 MS/s)
    LO_SHARE = 0.6         # lo_offset="auto": the LO this much of the sample rate off (over half: DC leaves the band)
    OVERLOAD = 1e-3        # This share of a converter's samples at full scale is an overload (`stream.overload`)

class pcap: # rpps.source.pcap
    BLOCK_BYTES = 1 << 26  # The longest packet or block read from a capture: a longer length is damage (Wireshark takes
                           # 256 KiB a packet; a pcapng block of options or names may be larger)

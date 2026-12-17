"""A radio's blocks are timed in the clock a transmission is started by, so a reply can be timed from what was received"""
import dataclasses
import time

import pysdrlib

import rpps as rp


def test_a_radio_without_a_clock_dates_blocks_as_a_transmission_is_started():
    sdr = pysdrlib.device("sim", transmit=True, realtime=False)
    sdr.open()
    read = sdr._stream_block
    def unstamped(*a): # (the sim stamps its blocks, as a USRP does; most radios don't)
        x, m = read(*a)
        return x, dataclasses.replace(m, hw_time=None)
    sdr._stream_block = unstamped
    try:
        before = time.time()
        blk = next(iter(rp.source.Device(sdr, cf=100e6, Fs=1e6)(1024)))
        assert before - 5 < blk.meta.time_of(0) < time.time() + 5
        sdr.start_tx(at=blk.meta.time_of(0) + 5.0) # (refused, as already past, were it any other clock)
        sdr.stop_tx()
    finally:
        sdr.close()

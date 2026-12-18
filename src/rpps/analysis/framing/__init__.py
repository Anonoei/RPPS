"""How the stream is cut: frames, payloads, telemetry, the CRC or checksum frames carry, what each bit of a header is, frames behind
a sync marker and the scrambled block code inside them (marked); and whether decoded bits are as random as a cipher's
output"""
from . import bits, checksum, compression, crc, fields, frames, marked, messages, payload, randomness, replica, segments, telemetry

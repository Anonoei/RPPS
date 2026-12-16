"""IP over an HDLC link with compressed headers and payloads, from definitions alone

    python examples/packet_compression.py

A serial IP link: PPP packets in HDLC frames, TCP/IP headers compressed against stored contexts (Van Jacobson,
compression/vj_ppp), each frame's address, control and protocol read by a link header that says what follows. The
header and profile are definitions written here: the frame step's frames drive the header, whose protocol field and
payload length drive the compression step (and, transmitting, the compression step names each packet's protocol to
the header). Then payload compression on its own (compression/deflate_ppp), and what a lost packet does.
"""
import json
import tempfile
from pathlib import Path

import numpy as np

import rpps as rp

HEADER = {"type": "link", "tags": ["example"], "framed": True,
          "fields": [{"name": "address", "bits": 8, "default": 255}, {"name": "control", "bits": 8, "default": 3},
                     {"name": "protocol", "bits": 16, "default": 33}]}
PROFILE = {
    "tags": ["example"],
    "steps": [{"link": "framing", "id": "frame", "name": "hdlc"},        # ("order": "msb" in a frame definition
              {"link": "header", "id": "ppp", "name": "example_ppp"},  #  for links that send bytes that way)
              {"link": "compression", "id": "ip", "name": "vj_ppp"}],
    "controls": {
        "frame": {"on": "rx", "drive": {"ppp": {"frame": "frame", "length": "frame_bits"}}},
        "ppp": {"on": "rx", "drive": {"ip": {"frame": "bits", "length": "bits", "ppp": "protocol"}}},
        "ip": {"on": "tx", "drive": {"ppp": {"protocol": "ppp"}}}}}

def checksum(data):
    return rp.link.load("crc/internet16").encoder.compute(data + bytes(len(data) % 2)).to_bytes(2, "big")

def datagram(k, text):
    """A TCP/IPv4 datagram: the k-th of one connection typing `text`"""
    src, dst = bytes([10, 0, 0, 1]), bytes([10, 0, 0, 2])
    tcp = bytearray((1000).to_bytes(2, "big") + (23).to_bytes(2, "big") + (len(text)*k).to_bytes(4, "big")
                    + (1).to_bytes(4, "big") + b"\x50\x18\x10\x00\0\0\0\0" + text)
    tcp[16:18] = checksum(src + dst + b"\0\6" + len(tcp).to_bytes(2, "big") + bytes(tcp))
    ip = bytearray(b"\x45\0" + (20 + len(tcp)).to_bytes(2, "big") + k.to_bytes(2, "big") + b"\x40\0\x40\6\0\0" + src + dst)
    ip[10:12] = checksum(bytes(ip))
    return bytes(ip + tcp)

def main():
    with tempfile.TemporaryDirectory() as tmp:
        for path, obj in (("header/link/example_ppp", HEADER), ("profile/demo/example_ppp", PROFILE)):
            file = Path(tmp)/f"{path}.json"
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text(json.dumps(obj))
        rp.add_config_path(tmp)
        link = rp.profile.load("demo/example_ppp")

        sent = [datagram(k, b"ls -l\r\n") for k in range(20)]
        tx, line, stream = link.tx(), [], None
        for k, packet in enumerate(sent):                       # a packet a call: one frame each
            d = rp.Data(packet, stream=stream, flush=k == len(sent) - 1)
            stream = d.stream
            line.append(np.asarray((tx(d)).data))
        line = np.concatenate(line)
        print(f"{sum(map(len, sent))} bytes of datagrams in {len(line)//8} bytes of HDLC")
        assert len(line)//8 < sum(map(len, sent))*0.6           # (idle flags and all)

        rx, got, stream = link.rx(), [], None
        for i in range(0, len(line), 333):                      # any block size
            d = rp.Data(line[i:i + 333], stream=stream, flush=i + 333 >= len(line))
            stream = d.stream
            rx(d)
            got += [m.payload for m in rx.take_messages() if m.kind == "ip" and m.crc_ok is not False]
        assert got == sent

    # One packet an operator call, the state carried in the data's ctx
    compress, decompress = rp.link.load("compression/deflate_ppp"), rp.link.load("compression/deflate_ppp")
    packets = [b"\x00\x21" + datagram(k, b"the same words again and again " * 4) for k in range(8)]
    back, tx_state, rx_state = [], rp.Data(b""), rp.Data(b"")
    for k, packet in enumerate(packets):
        tx_state = rp.Data(packet, ctx=tx_state.ctx, stream=tx_state.stream) * compress
        if k == 3:
            continue                                            # lost on the way
        wire = rp.Data(np.asarray(tx_state.data), ctx=rx_state.ctx, stream=rx_state.stream)
        rx_state = wire / decompress
        if len(rx_state.data):
            back.append(np.packbits(np.asarray(rx_state.data)).tobytes())
    est = rx_state.stream.est["deflate_ppp"]
    print(f"payload compression: {len(back)} of {len(packets)} packets, dropped {est['dropped']} (the history is lost "
          "until the sender resets it)")
    assert back == [p[1:] for p in packets[:3]] and est["dropped.sequence"] >= 1 # (its protocol comes back in a byte)

if __name__ == "__main__":
    main()

"""A product code with an offset (a coset): the fixed word is a hex string in the definition"""
import json

import numpy as np

import rpps as rp


def test_a_product_code_with_an_offset_loads_and_decodes(tmp_path, config_layer):
    d = tmp_path/"fec"/"block"/"product"
    d.mkdir(parents=True)
    obj = {"type": "product", "rows": "hamming/dmr_15_11", "cols": "hamming/dmr_13_9", "offset": "ff"*25} # 200 bits for 195
    (d/"coset.json").write_text(json.dumps(obj))
    plain = {k: v for k, v in obj.items() if k != "offset"}
    (d/"plain.json").write_text(json.dumps(plain))
    config_layer(tmp_path)
    code = rp.load("fec/block/product/coset")
    bits = np.random.default_rng(0).integers(0, 2, 99*3).astype(np.uint8)
    sent = np.asarray(code.encoder.encode(bits), np.uint8)
    base = np.asarray(rp.load("fec/block/product/plain").encoder.encode(bits), np.uint8)
    assert np.array_equal(sent, base ^ 1)
    assert np.array_equal(np.asarray(code.decoder.decode(sent), np.uint8), bits)

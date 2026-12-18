"""Strings of the math package (rpps._strings)"""

# ---- math/aes.py

aes_key_of_16_24_or = "AES key of 16, 24 or 32 bytes, not {len_key}"
aes_block_of_16_bytes = "AES block of 16 bytes"
a_counter_block_of_16_bytes = "a counter block of 16 bytes"
ccm_a_nonce_of_7_to = "CCM: a nonce of 7 to 13 bytes and a tag of 4 to 16 bytes (even)"

# ---- math/cyclic.py

erasures_need_a_non_binary_code = "Erasures need a non-binary code (Reed-Solomon)"

# ---- math/demap.py

weights_or_not = "weights: {shape} or {shape_2}, not {w_shape}"
weights_are_finite_and_0_or = "weights are finite and 0 or more"

# ---- math/fft.py

fft_out_must_be_a_writable = (
    "fft: out must be a writable C-order {dtype} array of shape {shape}, not {out_dtype} of {out_shape}"
)

# ---- math/gf.py

gf_2_the_field_polynomial_is = "GF(2^{m}): the field polynomial {poly:#x} is not of degree {m}"

# ---- math/gf2.py

p_must_be_shape = "p must be shape ({k},{d})!"
need_g_or_h = "Need G or H"

# ---- math/interp.py

upsampled_u_must_divide = "upsampled: u {u} must divide {phases}"
taps_is_4_or_an_even = "taps is 4 or an even number up to {reach}, not {taps}"

# ---- math/rolling.py

percentile_filter_takes_a_1_d = "percentile_filter takes a 1-D array"
percentile_must_be_within_0 = "percentile must be within 0..100"

# ---- math/spectral.py

need_at_least_samples = "Need at least {nfft} samples"

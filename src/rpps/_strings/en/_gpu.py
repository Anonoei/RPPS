"""Strings of the _gpu package (rpps._strings)"""

# ---- _gpu/webgpu/core.py

rows_of_bytes_into_rows_of = "rows of {m} bytes into rows of {n}: {type_stage_name}s of other settings"

# ---- _gpu/webgpu/decode.py

demap_rows_rows_of_symbols_are = "demap_rows: {rows} rows of {cap} symbols are more than this device binds"
rs_decode_words_of_symbols_with = "rs_decode: words of {n} symbols with {nroots} parity are not for this kernel"

# ---- _gpu/webgpu/downconvert.py

downconvert_1_to_samples_not = "downconvert: 1 to {block} samples, not {n}"
downconvert_samples_held_room_for = "downconvert: {left} samples held, room for {room}"

# ---- _gpu/webgpu/framing.py

rows_of_bits_are_more_than = "{type_name}: {rows} rows of {incap} bits are more than this device binds"
align_rows_periods_of_pattern_positions = (
    "align_rows: {acquire} periods of {l} pattern positions are not for this kernel"
)
rs_rows_words_of_symbols_with = "rs_rows: words of {n} symbols with {n_k} parity are not for this kernel"
gather_rows_places_of_a_block = "gather_rows: places of a block of {block}"
delimit_rows_a_word_of_up = "delimit_rows: a word of up to 64 bits and frames no shorter, not {n} and {total}"

# ---- _gpu/webgpu/loops.py

timing_rows_an_integer_4_or = (
    "timing_rows: an integer 4 or more samples a symbol, windows of whole symbols, not {sps} and {window}"
)
timing_rows_a_grid_of = "timing_rows: a grid of 3 to 64 phases, not {mat}"
carrier_rows_rows_of_symbols_are = "carrier_rows: {rows} rows of {incap} symbols are more than this device binds"

# ---- _gpu/webgpu/puncture.py

puncture_rows_states_hypotheses_windows_of = (
    "puncture_rows: {s} states, {h} hypotheses, windows of {n} are not for this kernel"
)
puncture_rows_a_push_of_values = "puncture_rows: a push of {incap} values is over the {check} windows between checks"
puncture_rows_an_output_of_does = "puncture_rows: an output of {outcap} does not keep up with {incap} values a push"
puncture_rows_the_trials_of_rows = "puncture_rows: the trials of {rows} rows are more than this device binds"

# ---- _gpu/webgpu/rows.py

fir_stream_2_to_taps_not = "fir_stream: 2 to {most_taps} taps, not {len_h}"
fir_stream_1_sample_or_more = "fir_stream: 1 sample or more a row"
lag_stream_1_sample_or_more = "lag_stream: 1 sample or more a row"
periodic_search_periods_of_pattern_positions = (
    "periodic_search: {periods} periods of {l} pattern positions of {unit}-bit units are not for this kernel"
)

# ---- _gpu/webgpu/stage.py

rows_of_items_at_most_not = "{type_name}: {rows} rows of {incap} items at most, not {rows_n}"
rows_of_samples_at_most_not = "{type_name}: {rows} rows of {most_or_any} samples at most, not {rows_n}"

# ---- _gpu/webgpu/stream.py

viterbi_rows_up_to_256_states = "viterbi_rows: up to 256 states, not {s}"
viterbi_rows_rows_of_values_are = "viterbi_rows: {rows} rows of {incap} values are more than this device binds"

# ---- _gpu/webgpu/wire.py

from_wire_no_bit_values_of = "from_wire: no {bits}-bit values of kind {kind!r}"
from_wire_rows_of_samples_of = (
    "from_wire: {rows} rows of {n} samples of {size} bytes are {total_size} bytes, not {len_raw}"
)
from_wire_samples_are_more_than = "from_wire: {total} samples are more than this device binds at once"

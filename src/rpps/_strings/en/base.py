"""Strings of the base package (rpps._strings)"""

# ---- base/data.py

processes_not = "{stage} processes {names}, not {rep} ({name}/{dt})"
gave_weights_for_items = "{stage} gave {len_meta_weights} weights for {len_out} items"
gave_channel_estimates_for_items = "{stage} gave {len_meta_csi} channel estimates for {len_out} items"
cannot_get_bits_of_mod = "Cannot get bits of Mod {rep}/{dt}!"
cannot_convert_mod_to_analog = "Cannot convert Mod {rep}/{dt} to Analog!"
cannot_convert_mod_to_digital = "Cannot convert Mod {rep}/{dt} to Digital!"
cannot_be_shown_in_binary = "({rep}/{dt}) {data_dtype} cannot be shown in binary"
cannot_be_shown_in_hex = "({rep}/{dt}) {data_dtype} cannot be shown in hex"
cannot_get_bytes = "({rep}/{dt}) {data_dtype} cannot get bytes"
cannot_get_bits = "({rep}/{dt}) {data_dtype} cannot get bits"
cannot_convert_to = "Cannot convert {type_data} {data_shape} {data_dtype} to {cls_name}"
data_cannot_convert_to = "Cannot convert {type_data} to {cls_name}"
cannot_convert = "Cannot convert {type_data} {data_shape} {data_dtype}"
data_cannot_convert = "Cannot convert {type_data}"
s_not = "{op} {encodes_if_encode} {names}, not {data_rep} ({data_name}/{data_dt})"

# ---- base/frequency.py

invalid_frequency_use_a_number_with = (
    "Invalid frequency {freq!r}: use a number with a unit (433.92M, 2.4GHz, 10k) or scientific notation (1e6)"
)

# ---- base/rows.py

rows_not = "{rows} rows, not {len_x}"
rows_on_the_device_go_in = "rows on the device go in step: every row the same length"

# ---- base/rpps.py

needs_the_channel_of_each_item = (
    "{v_key}: needs the channel of each item, Data.csi (rp.sync.PortEstimator, PortTraining)"
)
a_tee_needs_at_least_one = "a Tee needs at least one branch: Tee(name=stage, ...)"
perchannel_needs_an_operator = "PerChannel needs an operator"
takes_a_block_of_n_items = "{value} takes a block of (n, {want}) items and channels, not {x_shape}"
channels_after_in_the_same_stream = "{value}: {c} channels after {len_subs} in the same stream"
the_channels_gave_different_numbers_of = "{value}: the channels gave different numbers of items"

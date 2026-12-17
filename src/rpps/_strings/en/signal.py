"""Strings of the signal package (rpps._strings)"""

# ---- signal/channel.py

give_exactly_one_of_snr_db = "Give exactly one of snr_db, esn0_db, ebn0_db"
watterson_delays_are_whole_samples = "Watterson: delays are whole samples, 0 or more"

# ---- signal/condition.py

erase_is_not_a_span_of = "erase: {list_span} is not a span of positions"

# ---- signal/fftbank.py

fftbank_no_channels_or_give_n = "FFTBank: no channels (or give n, and add them)"

# ---- signal/filters/convert.py

is_not_a_number = "{where}: {t!r} is not a number"
inf_or_nan_in_the_coefficients = "{where}: inf or nan in the coefficients"
no_array_literal_or_found = "no array literal ({{...}} or [...]) found"
unbalanced_brackets_in_the_array_literal = "unbalanced brackets in the array literal"
radix_coe_files_are_not_supported = "{name}: radix {radix} .coe files are not supported (only decimal)"
no_coefdata_coefficient_vector_in_the = "{name}: no coefdata / coefficient_vector in the .coe file"
is_bytes_that_is_not_a = "{path_name} is {path_stat_st_size} bytes: that is not a coefficient file"
unknown_file_type_say_fmt_one = "{path_name}: unknown file type, say fmt= one of text, npy, npz, raw, source, coe"
unknown_format = "unknown format {fmt!r}"
a_raw_file_has_no_header = (
    "{path_name}: a raw file has no header, say dtype= (f32, f64, cf32, i16t... or a numpy dtype)"
)
dtype_one_of_or_a_numpy = "dtype {dtype!r}: one of {sorted_dtypes}, or a numpy dtype with its byte order (\"<i2\")"
bytes_is_not_a_whole_number = "{path_name}: {path_stat_st_size} bytes is not a whole number of {dtype} values"
holds_say_key = "{path_name} holds {names}: say key="
has_no_array_only = "{path_name} has no array {v_key!r}, only {names}"
taps_must_be_a_non_empty = "taps must be a non-empty 1-D list, got shape {t_shape}"
taps_contain_inf_or_nan = "taps contain inf or nan"
has_rows_taps_are_one_list = (
    "{path_path_name} has {len_rows} rows: taps are one list (an sos or ba table is for import_iir)"
)
form_ba_needs_two_rows_b = "form='ba' needs two rows (b then a), {path_name} has {len_rows}"
form_zpk_needs_three_rows_zeros = (
    "form='zpk' needs three rows (zeros, poles, then one gain), {path_name} has {len_r_for}"
)
holds_form_needs = "{path_path_name} holds {sorted_arrays}: form={form!r} needs {names}"

# ---- signal/filters/convolve.py

convolve_takes_1_d_signals = "convolve takes 1-D signals"
correlationbank_one_template_at_least_none = "CorrelationBank: one template at least, none empty"
correlationbank_an_offset_0_for_each = "CorrelationBank: an offset >= 0 for each template"

# ---- signal/filters/iir.py

sos_is_a_list_of_rows = "sos is a list of rows [b0 b1 b2 a0 a1 a2], got shape {sos_shape}"
a_section_has_a0 = "a section has a0 = 0"
unstable_iir_a_pole_has_radius = "unstable IIR: a pole has radius {max_abs_poles:.6g}"
complex_roots_must_come_in_conjugate = "complex roots must come in conjugate pairs"
zeros_and_poles_the_filter_would = "{len_z} zeros and {len_p} poles: the filter would not be causal"
a_0_must_not_be = "a[0] must not be 0"
all_numerator_coefficients_are = "all numerator coefficients are 0"
unknown_design = "unknown design {kind!r}"
order_must_be_a_whole_number = "order must be a whole number from 1 to 40, not {order}"
cheby1_needs_ripple_db = "cheby1 needs ripple_db > 0"
cheby2_needs_atten_db = "cheby2 needs atten_db > 0"
a_needs = "a {v_pass} needs {low_high_if}"
cutoff_must_lie_in_0 = "cutoff must lie in (0, 0.5) of the sample rate, and low < high: {cutoff}"
alpha_must_be_in_0 = "alpha must be in (0, 1], not {alpha}"
f0_must_lie_in_0 = "f0 must lie in (0, 0.5) of the sample rate, not {f0}"
q_must_be_positive = "q must be positive"

# ---- signal/filters/impl/designer.py

no_filter_shape_have = "no filter shape {name!r} (have {join_shapes})"

# ---- signal/filters/impl/remez.py

remez_needs_at_least_3_taps = "remez: needs at least 3 taps"
remez_bands_is_a_list_of = "remez: bands is a list of (low, high) edges, an even count"
remez_desired_needs_one_value_per = "remez: desired needs one value per band ({nb}), not {desired_size}"
remez_weight_needs_one_value_per = "remez: weight needs one value per band ({nb}), not {weight_size}"
remez_bands_must_rise_within = "remez: bands must rise within [0, fs/2]"
remez_weights_must_be_positive = "remez: weights must be positive"
remez_too_many_taps_for_the = "remez: too many taps for the width of the bands"
remez_failure_to_converge_lost_extremals = (
    "remez: failure to converge (lost extremals): the ripple is below what float64 resolves, try a wider "
    "transition band or fewer taps"
)
remez_no_convergence_in_iterations = "remez: no convergence in {maxiter} iterations"

# ---- signal/filters/serial.py

no_window_not_a_preset_and = "No window {name!r}: not a preset ({sorted_config_ls}) and not built in ({windows_s})"
is_in_hz_the_sample_rate = "{v_key} is in Hz: the sample rate is needed (taps(Fs=...), or run it on a stream)"
taps_must_be_a_list_of = "{name}: taps must be a list of numbers"
taps_imag_has_values_for_taps = "{name}: taps_imag has {im_size} values for {h_size} taps"
needs_taps_with_an_optional_window = (
    "{name}: needs `taps` (with an optional window), or `transition` and `atten_db` (Kaiser window)"
)
a_needs_an_odd_number_of = "{name}: a {kind} needs an odd number of taps, not {n}"
a_remez_design_needs = "{name}: a remez design needs `{k}`"
units_must_be_fs_fractions_of = "{name}: units must be fs (fractions of the sample rate) or hz"
unknown_fir_type_have = "{name}: unknown fir type {t!r}, have {list_fir_types}"
each_is_a_number_or_a = "{name}: each {v_key} is a number or a [re, im] pair"
unknown_iir_type_have = "{name}: unknown iir type {t!r}, have {list_iir_types}"
a_definition_needs = "{name}: a {t} definition needs `{k}`"
shaping_one_of = "{name}: {what}, one of {list_shaping_types}"
inverse_sinc_is_for_an_rrc = "{name}: inverse_sinc is for an rrc or rc pulse"
a_pulse_needs = "{name}: a {t} pulse needs `{k}`"
needs_the_samples_per_symbol_sps = (
    "{name}: needs the samples per symbol (`sps` in the definition, or a stream that has it)"
)
give_kind_family_name_kind_one = "{ref}: give <kind>/<family>/<name>, kind one of {kinds}"

# ---- signal/filters/shaping.py

a_half_sine_pulse_needs_at = "A half-sine pulse needs at least 2 samples per symbol, got {sps}"
pulse_type_has_no_finite_frequency = "pulse type {t!r} has no finite frequency pulse: one of {list_frequency_types}"

# ---- signal/filters/window.py

window_of_was_given_a_block = "Window of {n} was given a block of {len_samples}"

# ---- signal/pfbank.py

pfbank_channels_a_power_of_two = "PFBank: channels a power of two, 4 or more, not {channels}"
pfsynthesis_of_channels = "PFSynthesis: {span} of {channels} channels"

# ---- signal/sample/down.py

resample_ratio_must_be_positive = "Resample ratio must be positive"
kind_must_be_linear_or_cubic = "kind must be linear or cubic"

# ---- signal/sample/fractional.py

taps_must_be_even_and_at = "taps must be even and at least 2"
cutoff_must_be_in_0 = "cutoff must be in (0, 0.5] cycles per input sample"
ratio_must_be_positive = "ratio must be positive"

# ---- signal/sample/resample.py

unknown_window_use_kaiser_beta_a = (
    "unknown window {window!r}: use ('kaiser', beta), a function of the length, or the taps themselves"
)
up_and_down_must_be_positive = "up and down must be positive whole numbers"
resample_poly_takes_a_1_d = "resample_poly takes a 1-D array"
order_transfer_function_converting_to_sections = (
    "order {n} transfer function: converting to sections loses accuracy, give sos or zpk instead"
)
was_designed_for_fs_but_the = "{name} was designed for Fs={fs} but the stream has Fs={meta_fs}"

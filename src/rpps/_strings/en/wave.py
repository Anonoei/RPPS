"""Strings of the wave package (rpps._strings)"""

# ---- wave/analog.py

sideband_must_be_usb_or_lsb = "sideband must be usb or lsb"
samples_nothing_to_demodulate = "{len_x} samples: nothing to demodulate"

# ---- wave/cpm/modulation.py

a_stage_is_differential_or_map = "{name}: a stage is {{\"differential\": {{...}}}} or {{\"map\": {{...}}}}, not {s!r}"
a_stage_takes_no = "{name}: a {kind} stage takes no {extra}"
differential_needs_lag_1_and_a = "{name}: differential needs lag >= 1 and a non-empty invert"
a_map_of_memory_has_rows = "{name}: a map of memory {mem} has rows of {m_mem} values"
a_map_another_stage_follows_gives = "{name}: a map another stage follows gives symbols 0 .. {m}"
cpm_a_precoder_s_type_is = "cpm {name}: a precoder's type is \"precoder\""
no_in_config = "{what}: no {ref!r} in config/{resource}"
the_alphabet_is_a_power_of = "{name}: the alphabet is a power of 2, not {m}"
h_is_a_fraction_1 = "{name}: h is a fraction (\"1/2\", 0.7) or a list of them, not {h!r}"
a_modulation_index_is_above = "{name}: a modulation index is above 0, not {h!r}"
pulse_is_not_a_finite_frequency = (
    "{name}: pulse {pulse_name} is not a finite frequency pulse ({join_shaping_frequency_types})"
)
pulse_lacks = "{name}: pulse {pulse_name} lacks {exc}"
a_precoder_of_symbols_for_an = "{name}: a precoder of {precoder_m} symbols for an alphabet of {m}"
reduce_is_1_symbols_not = "{name}: reduce is 1 .. {l} symbols, not {reduce}"
cpm_type_cpm_a_precoder_goes = "cpm {name}: type \"cpm\" (a precoder goes in cpm/precoder)"
cpm_needs_a_pulse = "cpm {name}: needs a `pulse`"
cpm_whole_samples_a_symbol_not = "CPM: whole samples a symbol, not {sps} (resample afterward)"

# ---- wave/cpm/stages.py

cpm_symbols_are_a_binary_modulation = "CPM: symbols are a binary modulation's +1 (a 0) and -1 (a 1), not of {mod_name}"
cpm_takes_bits = "CPM takes bits"
cpmdemod_a_whole_number_of_samples = (
    "CPMDemod: a whole number of samples a symbol, 2 or more, not {meta_sps:g} (rp.sync.CPMSync gives it, or "
    "resample)"
)

# ---- wave/cpm/trellis.py

cpm_receiver_1_symbols_of_the = "CPM receiver: 1 .. {mod_l} symbols of the pulse, not {lr}"
cpm_receiver_2_samples_a_symbol = "CPM receiver: 2 samples a symbol or more, not {ns}"
cpm_receiver_of_symbols_shifts_by = (
    "CPM receiver: {lr} of {mod_l} symbols shifts by half a symbol: an even number of samples a symbol"
)
cpm_receiver_of_more_than_states = "CPM receiver of {mod_name}: more than {settings_trellis_max_states} states: reduce"

# ---- wave/fm.py

fm_needs_samples_per_symbol = (
    "FM needs samples per symbol >= 1, got {meta_sps}: set sps on the stream or upsample first"
)

# ---- wave/ofdm.py

ofdm_covers_go_with_the_first = "OFDM: covers go with the first symbols' own prefixes (cps)"
ofdm_symbol_s_cover_is_samples = "OFDM: symbol {j}'s cover is {c_len_c} samples, the symbol {n_fft_cps_j}"
ofdm_a_gap_of_0_or = "OFDM: a gap of 0 or more samples before each frame (`frame`)"
ofdmrx_a_carrier_phase_needs_the = "OFDMRx: a carrier phase needs the carrier_period (samples) it is counted in"
ofdmrx_back_is_within_the_prefix = "OFDMRx: back is within the prefix, 0..{n_cp}"
ofdmrx_decode_frames_frames_of_one = "OFDMRx.decode_frames: frames of one length"
ofdmrx_frames_no_gap_and_a = "OFDMRx.frames: no gap, and a carrier phase only with the runs' positions"
ofdmrx_frames_symbols_do_not_repeat = "OFDMRx.frames: {nsym} symbols do not repeat the prefixes' pattern"
ofdmrx_frames_symbols_are_samples_not = "OFDMRx.frames: {nsym} symbols are {starts_n} samples, not {samples_shape}"

# ---- wave/stagger.py

stagger_of_symbol_s_needs_close = (
    "Stagger of {delay} symbol(s) needs close to a whole number of samples (within {settings_stagger_error:g} "
    "symbol): {n:g} at {meta_sps:g} samples/symbol"
)
stagger_needs_a_complex_signal_i = "Stagger needs a complex signal (I and Q)"

# ---- wave/vestigial.py

vsb_rolloff_in_0_1_span = "VSB: rolloff in (0, 1], span 1 or more"
vsb_transmitting_takes_a_whole_number = (
    "VSB: transmitting takes a whole number of samples a symbol, 2 or more, not {sps:g} (resample what it gives)"
)
vsbmatched_rolloff_in_0_1_span = "VSBMatched: rolloff in (0, 1], span 1 or more"
vsbmatched_at_least_1_2_samples = "VSBMatched: at least 1.2 samples a symbol, not {sps:g} (set sps, or resample)"

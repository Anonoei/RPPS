"""Strings of the analysis package (rpps._strings)"""

# ---- analysis/burst/demod.py

no_burst_long_enough_to_tell = "no burst long enough to tell the modulation: give mod"
no_burst_long_enough_to_measure = "no burst long enough to measure the rate: give baud"

# ---- analysis/burst/inventory.py

find_an_array_needs_fs = "find: an array needs Fs"

# ---- analysis/burst/plan.py

learn_plan_a_few_bursts_at = "learn_plan: a few bursts at least"
learn_plan_the_bursts_start_together = "learn_plan: the bursts start together"
learn_plan_the_bursts_starts_sit = "learn_plan: the bursts' starts sit on no grid (give `quantum`)"
check_plan_no_bursts = "check_plan: no bursts"

# ---- analysis/burst/trials.py

trial_an_array_or_a_source = "trial: an array, or a source that can read again (rp.source.File, SigMF)"

# ---- analysis/catalogue.py

system_no_features_has = "system/{name}: no features {sorted_unknown} (has {sorted_weights})"

# ---- analysis/chain.py

is_not_a_name_letters_digits = "{name!r} is not a name: letters, digits and _, not starting with a digit"
two_fields_are_called = "two fields are called {name}"
is_none_of = "{kind!r} is none of {join_labels}"
ends_at_bit_the_frames_are = "{name} ends at bit {start_bits}: the frames are {length} bits long"
no_field_named = "no field named"
have_no_other_part = "{kind} have no other part"
kind = "kind {kind!r}: {join_inputs}"
need_their_rate_fs = "{kind} need their rate, Fs"
the_chain_starts_from_not = "the chain starts from {input_kind}, not {record_kind}"
the_step_before_it_fails = "the step before it fails"
trace_a_layer_and_a_span = "trace: a layer, and a span of its items"
trace_no_such_message = "trace: no such message"
only_samples_are_cut_out = "only samples are cut out"
after_bursts_are_cut_a_time = "after bursts are cut a time can't be picked: pick it on the input"
the_record_holds_s_take_samples = (
    "the record holds {i_total_i:g} s: take {settings_chain_shortest} samples or more of it"
)
only_samples_or_symbols_are_erased = "only samples or symbols are erased"
no_span_to_erase = "no span to erase"
a_span_is_from_a_position = "a span is from a position to a later one"
fields_are_named_in_messages_cut = "fields are named in messages cut out, or in bits with the length of a frame"
frames_it_takes_4_to_tell = "{len_rows} frames: it takes 4 to tell fields from chance"
how_many_bits_long_are_the = "how many bits long are the frames?"
fields_are_named_in_bits_or = "fields are named in bits, or in messages cut out of them"
only_samples_and_symbols_are_inverted = "only samples and symbols are inverted"
only_symbols_are_turned = "only symbols are turned"
has_no_step_that_takes = "{ref} has no step that takes {kind}"
does_not_run_on_this_file = "{ref} does not run on this file: {error}"
no_step = "no step {k}"
the_last_layer_is_empty_there = "the last layer is empty: there is nothing to search"
no_step_to_preview = "no step to preview"
nothing_of_that_number_was_found = "nothing of that number was found"
no_profile_was_found_to_read = "no profile was found to read it"
the_chain_was_changed_while_it = "the chain was changed while it was searched"
nowhere_to_save_no_config_folder = "nowhere to save: no config folder given"
no_steps_to_save = "no steps to save"
step_fails = "step {bad} fails: {layers_bad_error}"

# ---- analysis/chain_search.py

only_i_q_samples_are_searched = "only I/Q samples are searched: pick a step for a demodulated level"
analog_audio_has_no_symbols = "an analog station has no symbol rate or bits: demodulate it with a wave step to listen"
only_complex_symbols_are_searched_pick = "only complex symbols are searched: pick a step for levels"

# ---- analysis/code/block/ldpc.py

need_about_words_for_k_have = "need about {use} words for k = {k}, have {w}"
the_information_bits_do_not_have = (
    "the information bits do not have full rank over the words: not k information bits first"
)
k_and_n_k_are_not = "k = {k} and n - k = {n_k} are not multiples of z = {z}"
need_about_words_for_k_z = "need about {use} words for k = {k}, z = {z}, have {w}"
minimal_polynomial_not_binary = "minimal polynomial not binary"
no_gf_2_m_m = "no GF(2^m), m <= 16, has an n = {n}th root of unity"
n_k_and_k_are_not = "n - k = {m} and k = {k} are not multiples of Z = {z}"
need_about_words_have = "need about {use} words, have {w}"
no_subset_of_frames_spans_the = "no subset of frames spans the information bits: not an IRA code with this k and Z"
n_is_not_a_multiple_of = "n = {n} is not a multiple of Z = {z}"

# ---- analysis/code/conv/rsc.py

g_b_has_no_d = "g_b has no D^0 term: not a recursive encoder"
g_f_has_no_d = "g_f has no D^0 term: not invertible"
frames_cannot_tell_positions_apart_need = "{f} frames cannot tell {k} positions apart: need about log2(K) + 8"
g_f_has_no_d_0 = "g_f has no D^0 term"

# ---- analysis/code/conv/tcm.py

bit_windows_keep_max_nu = "{w_m}-bit windows: keep (max_nu + 1) log2 M within 24"
h0_needs_taps_at_delay = "h0 needs taps at delay 0 and nu"

# ---- analysis/code/interleave.py

no_checks_over_the_columns_not = "no checks over the columns: not a column code at this rows x cols"
too_few_frames = "too few frames"

# ---- analysis/framing/fields.py

frames_need_4_at_least_to = "{n} frames: need 4 at least to tell fields from chance"

# ---- analysis/framing/replica.py

the_two_bursts_are_and_bits = "the two bursts are {len_a} and {len_b} bits: a replica of a frame is as long as it"

# ---- analysis/identify/_detection.py

no_code_found = "no code found: {value}"

# ---- analysis/identify/_save.py

save_frames_among_symbols_need_the = "save: frames among symbols need the constellation (mod)"

# ---- analysis/identify/capture/_result.py

no_definition_decodes_this_signal = "no definition decodes this signal: {unsolved_what_if}"

# ---- analysis/modulation/cpm.py

cpm_is_not_binary_h = (
    "cpm: {mod_name} is not binary h = 1/2 with at most a map precoder of memory 2 (rp.wave.CPMDemod takes it)"
)
fewer_samples_than_a_symbol = "fewer samples than a symbol"
no_symbol_rate_no_x = "no symbol rate: no x^2 lines, and {r_why}"
fewer_than_8_symbols = "fewer than 8 symbols"

# ---- analysis/modulation/fsk.py

not_fsk = "Not FSK: {r_why}"

# ---- analysis/modulation/slicer.py

differential_how_many_samples_a_bit = "differential: how many samples a bit?"
mode_one_of = "{mode!r}: one of {join_modes}"
the_frequency_has_one_level_only = "the frequency has one level only"
samples_a_bit_a_bit_takes = "{sps:g} samples a bit: a bit takes one sample at least"
the_signal_is_shorter_than_one = "the signal is shorter than one bit"

# ---- analysis/sequence/recurrence.py

max_degree_up_to_24 = (
    "max_degree up to 24 (2^25 counts); a sparse search (rpps.analysis.sequence.scrambler) goes further"
)

# ---- analysis/sequence/scrambler.py

known_search_a_frame_of_a = (
    "known_search: a frame of a power of two bits and at least one known position, not {period} and {len_at}"
)

# ---- analysis/sequence/spread.py

periods_need_32_or_more = "{n} periods: need 32 or more"
no_x_2_line_at_a = "no |x|^2 line at a multiple of the code rate (pass the fluctuations for the peak's width)"

# ---- analysis/signalfile.py

an_object_not = "{where}: an object, not {type_obj_name}"
signals_file_rpps_signals_not = "signals file: \"rpps_signals\": {version}, not {obj_get_rpps_signals!r}"
source_a_file_or_a_device = "source: a file or a device, one of them"
source_fs_a_sample_rate_above = "source: Fs, a sample rate above 0"
config_a_list_of_directories = "config: a list of directories"
id_a_whole_number_no_other = "{where}: id, a whole number no other signal has"
offset_and_width_hz = "{where}: offset and width [Hz]"
pair_a_signal_s_id = "{where}: pair, a signal's id"
priority_a_number = "{where}: priority, a number"
received_counts = "{where} received: counts"
demod_profile_null_unknown = "{where} demod: profile (null: unknown)"
demod_params_an_object = "{where} demod: params, an object"
save_give_a_path = "save: give a path"
no_signal_have = "no signal {missing} (have {sorted_s_id})"

# ---- analysis/spectrum/cyclic.py

features_the_samples_are_not_all = "features: the samples are not all finite (NaN or inf)"
too_few_samples_for_the_frames = "Too few samples for the frames asked"

# ---- analysis/spectrum/ofdm_pilots.py

fewer_than_two_symbols = "fewer than two symbols"
no_subcarriers_over_the_floor = "no subcarriers over the floor"
not_ofdm_rpps_analysis_spectrum_waveform = "not OFDM (rpps.analysis.spectrum.waveform.ofdm found no cyclic prefix)"
a_comb_of_at_us_but = "a comb of {o_comb} at {o_tu:.2f} us, but no system with Tu {tu:.2f} us: give tcp"

# ---- analysis/spectrum/pencil.py

too_few_samples = "too few samples"

# ---- analysis/spectrum/scf.py

coherence_the_samples_are_not_all = "coherence: the samples are not all finite (NaN or inf)"
scf_too_few_samples_for_the_frames = "too few samples for the frames asked"

# ---- analysis/spectrum/separate.py

fewer_than_two_carrier_lines_in = "fewer than two carrier lines in x^M"

# ---- analysis/survey/capture.py

an_array_needs_fs = "An array needs Fs"
survey_the_band_to_hz_holds = "survey: the band {low:g} to {high:g} Hz holds too few bins to look at"

# ---- analysis/survey/floor.py

find_the_samples_are_not_all = "find: the samples are not all finite (NaN or inf)"

# ---- analysis/survey/region.py

a_region_s_ends_past_where = "a region's {what} ends past where it starts"

# ---- analysis/survey/types.py

this_signal_doesn_t_know_its = "This signal doesn't know its capture's Fs: build it from rp.analysis.survey"
no_signals_to_pick_from = "No signals to pick from"
no_signals_to_choose_from = "No signals to choose from"
no_interactive_backend_taking_the_strongest = (
    "No interactive backend ({backend}): taking the strongest signal, {sig_describe}"
)
the_survey_was_closed_without_choosing = "The survey was closed without choosing a signal"
unknown_keys_dropped = "{where}: unknown keys dropped: {said}"
an_eye_takes_2_samples_a = "an eye takes 2 samples a symbol or more, not {sps:g}"
no_samples = "no samples"
fewer_samples_than_the_symbols_a = "fewer samples than the {symbols} symbols a trace holds"
too_little_to_correlate = "too little to correlate"
hex_digits_after_0x = "{text!r}: hex digits after 0x"
bits_as_0_and_1_0x = "{text!r}: bits as 0 and 1, 0x and hex digits, or a sequence's name as word/p25_fs"
a_word_of_2_bits_or = "a word of 2 bits or more, and at least as much to look in ({len_x} here)"
fewer_than_two_rows_of_bits = "fewer than two rows of {width} bits"
no_symbols_or_no_points_to = "no symbols, or no points to hold them against"
fewer_samples_than_two_frames_of = "fewer samples than two frames of {nfft}"
fewer_than_256_samples = "fewer than 256 samples"
an_fft_of_8_or_more = "an FFT of 8 or more, and two symbols of {step} samples or more"
symbols_an_impulse_response_of_takes = "{len_x} symbols: an impulse response of {span} takes {span_2}"
bits_overlap_the_field_before = "{name}: bits {start} to {last} overlap the field before it"
has_no_bits = "{name} has no bits"
no_step_comes_of_it = "no step comes of it"

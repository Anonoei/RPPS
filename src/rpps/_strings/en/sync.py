"""Strings of the sync package (rpps._strings)"""

# ---- sync/acquire.py

no_constellation_to_look_for_what = (
    "no constellation to look for: what is searched has none (the shipped definitions left out by "
    "use_shipped(False), or narrowed by rp.select_paths or select_tags): add your own to config/constellation, "
    "search \"builtin\", or give `names`"
)
no_symbol_rate_in_samples = "no symbol rate in {len_x} samples"
samples_hold_fewer_than_2_symbols = "{len_x} samples hold fewer than 2 symbols at {fs_sps:.6g} Bd"
no_symbol_rate_line_needs_a = "no symbol rate (line {line:.1f}, needs {lock:g}): a carrier, or noise?"
no_symbol_rate_the_strongest_line = "no symbol rate (the strongest line is at {baud:.6g} Bd): a carrier, or noise?"
not_the_next_block_it_starts = (
    "not the next block: it starts at {int_at}, this one ended at {end} ({int_at_end:+d} samples)"
)
samples = "{len_x} samples, {why}"
the_samples_are_not_all_finite = "the samples are not all finite (NaN or inf)"
no_signal_the_samples_are_all = "no signal: the samples are all zero"
samples_hold_fewer_than_symbols_at = "{len_x} samples hold fewer than {cls_min_symbols} symbols at {det_baud:.6g} Bd"
nothing_like_symbols_here_the_estimates = "nothing like symbols here (the estimates are not finite)"
matched_up_is_a_whole_number = "matched: up is a whole number of points a symbol, 1 or more"

# ---- sync/agc.py

peakagc_decay_in_0_1_not = "PeakAGC: decay in (0, 1], not {decay}"

# ---- sync/align.py

give_one_of_markers_any_of = "give one of markers (any of a set), pattern (one per period) or check"
align_a_stride_of_bits_does = "align: a stride of {stride} bits does not divide a period of {period} units of {unit}"
aligntx_each_write_is_as_many = "AlignTx: each write is as many bits as positions"
aligntx_the_bits_written_are_within = "AlignTx: the bits written are within a period of {period}"

# ---- sync/beacon.py

beacon_needs = "beacon {name}: needs {e_args!r}"
beacon_tracking_in_slots_needs = "beacon {name}: tracking in slots needs {e_args!r}"
is_not_a_rate_of_a = "{name}: {units_format_fs} is not a rate of a {units_format_scs} spacing ({have} MS/s)"
beacon_the_map_has_no_cells = "beacon {spec_name}: the map {spec_map} has no {primary_if_not} cells"
beacon_the_secondary_and_the_primary = "beacon {spec_name}: the secondary and the primary are in one symbol"
beacon_variant_auto = "Beacon: variant {variant!r} (auto, {join_spec_variants})"

# ---- sync/beacon_slots.py

beacon_subcarrier_spacing = "beacon {spec_name}: subcarrier spacing {units_format_scs}"
beacon_pattern_at_have = "beacon {spec_name}: pattern {name!r} at {units_format_spec} (have {list_spec_patterns})"

# ---- sync/burst.py

burst_win_is_at_least = (
    "Burst: win is at least 1 sample, factor positive, quiet above 2 (below it the floor sinks to 0)"
)
burst_tail_is_within_a_window = "Burst: tail is within a window, 0..win"
burst_lead_is_not_negative = "Burst: lead is not negative"
bursttx_gap_s_and_ramp_s = "BurstTx: gap_s and ramp_s are not negative"
bursttx_fs_is_positive = "BurstTx: Fs is positive"
bursttx_hop_is_a_list_of = "BurstTx: hop is a list of offsets [Hz], not empty"
bursttx_hz_is_outside_the_stream = "BurstTx: {freq:g} Hz is outside the stream ({fs:g} Hz)"
bursttx_at_is_from_the_stream = "BurstTx: at is from the stream's start, not before it"
bursttx_bursts_come_in_the_order = "BurstTx: bursts come in the order of their starts ({start} is before {start_2})"
bursttx_sample_was_handed_out_already = "BurstTx: sample {start} was handed out already (the stream is out to {base})"
bursttx_no_burst_added_yet = "BurstTx: no burst added yet"
bursttx_hz_is_not_a_ratio = "BurstTx: {fs:g} Hz is not a ratio of small integers of the bursts' {fs_in:g} Hz"

# ---- sync/cancel.py

canceltones_count_is_1_or_more = "CancelTones: count is 1 or more, win 64 samples or more"

# ---- sync/checks.py

a_check_s_bits_are_positive = "a check's bits are positive and its offsets (\"at\") 0 or more"
same_is_the_offsets_1_or = "\"same\" is the offsets (1 or more bits) the unit repeats at"
a_crc_check_s_over_is = (
    "a crc check's \"over\" is [start, end) bits of the unit, \"field\" where its CRC is (0 or more)"
)
a_code_check_s_offsets_at = "a code check's offsets (\"at\") are whole words of {c_n} bits"
a_check_of_parts_needs_at = "a check of parts needs at least one"
the_parts_of_a_check_have = "the parts of a check have cycles of different lengths: {sorted_many}"
majority_is_an_odd_number_of = "\"majority\" is an odd number of copies' offsets, 0 or more"
a_check_names_one_of_not = "a check names one of {sorted_keys}, not {spec!r}"
check = "check {kind}: {e}"

# ---- sync/cpm.py

cpmsync_ns_of_2_or_more = "CPMSync: ns of 2 or more, not {ns}"
cpmsync_needs_2_samples_a_symbol = "CPMSync needs 2 samples a symbol or more, got {sps:g} (set sps)"

# ---- sync/equalize.py

equalize_scramble_is_the_phasors_of = (
    "equalize: scramble is the phasors of a frame's positions (an array, repeated), or a PhaseScramble"
)
taps_is_an_odd_number = "taps is an odd number"
sps_is_the_input_samples_a = "sps is the input samples a symbol: 1 or more"
feedback_is_a_number_of_taps = "feedback is a number of taps"
blockls_blind_is_for_signals_with = "BlockLS: blind is for signals with no known symbols, without feedback taps"
equalize_channel_taps_1_or_more = (
    "equalize: `channel` taps (1 or more), `pre` of them (0 .. channel - 1) before the symbol's own"
)
equalize_frames_alone_each_from_its = (
    "equalize: frames `alone` (each from its own probes) neither `repeat` nor `smooth`"
)
equalize_a_channel_of_taps_needs = (
    "equalize: a channel of {l} taps needs probes of {need} known symbols; layout {f_layout_name}'s longest run is "
    "{longest}"
)
probedfe_1_to_2_channel_forward = "ProbeDFE: 1 to 2*channel forward taps"
probedemap_method_mlse_or_dfe_not = "ProbeDemap: method \"mlse\" or \"dfe\", not {method!r}"
probedemap_1_to_2_channel_forward = "ProbeDemap: 1 to 2*channel forward taps"
probedemap_symbols_over_taps_is_branches = (
    "ProbeDemap: {m} symbols over {l} taps is {m}^{l} branches a symbol, more than {max_labels}: use method \"dfe\""
)
probedemap_how_many_data_symbols_a = "ProbeDemap: how many data symbols a frame holds is not known (`data`)"
framels_taps_1_or_more_pre = (
    "FrameLS: taps 1 or more, pre in 0 .. taps - 1, blocks and iters 1 or more, train at least twice the taps"
)
framels_two_or_more_levels = "FrameLS: two or more levels"
framels_how_many_data_symbols_a = "FrameLS: how many data symbols a frame holds is not known (`data`)"
framels_layout_has_no_known_symbols = "FrameLS: layout {l_name} has no known symbols to find its frames by"
framels_layout_s_first_known_stretch = (
    "FrameLS: layout {l_name}'s first known stretch ({b_a} symbols) is too short to find"
)
framels_the_layout_s_frames_must = "FrameLS: the layout's frames must be of one length"

# ---- sync/follow.py

patterntrack_patterns_that_repeat_with_one = "PatternTrack: patterns that repeat, with one period"
patterntrack_a_pattern_s_first_segment = "PatternTrack: a pattern's first segment is one period of its code"
patterntrack_window_2_periods_or_more = (
    "PatternTrack: window 2 periods or more, misses and sps 1 or more, spacing above 0"
)
followtx_does_not_repeat = "FollowTx: {pattern_name} does not repeat"
followtx_a_pattern_s_first_segment = "FollowTx: a pattern's first segment is one period of its code"
followtx_a_value_a_code_period = "FollowTx({name}): a value a code period is {rate_n:g}/s, not {meta_fs:g}"
pilot_mode_is_add_or_alternate = "Pilot: mode is \"add\" or \"alternate\" (an even sps), not {mode!r} with sps {sps}"

# ---- sync/frame.py

framesync_a_preamble_or_pending_true = "FrameSync: a preamble, or pending=True (set_template gives it later)"
framesync_words_follow_a_preamble_given = "FrameSync: words follow a preamble given now, not a pending one"
framesync_segment_cuts_rise_from_over = "FrameSync: segment cuts rise from over 0, not {segments}"
framesync_segments = "FrameSync: segments >= 1"
framesync_search_in_0_0 = "FrameSync: `search` in (0, 0.5) cycles a symbol, without header words, cfo \"track\" or gpu"
framesync_dc_is_for_real_levels = "FrameSync: `dc` is for real levels in one segment, without header words, `search` or `cfo`"
framesync_before_0_symbols_of_the = "FrameSync: before >= 0 (symbols of the frame ahead of its preamble)"
framesync_period_0_with_0_slack = "FrameSync: `period` > 0 with 0 <= `slack` < period, without `length` and `overlap`"
framesync_best_takes_no_period_count = "FrameSync: `best` takes no `period`, `count`, `overlap` or cfo \"track\""
framesync_cfo_true_false_or_track = "FrameSync: cfo True, False or 'track', not {cfo!r}"
framesync_header_words_follow_one_preamble = (
    "FrameSync: header words follow one preamble correlated whole (no alternatives, no segments)"
)
framesync_segments_of_a_symbol_preamble = "FrameSync: {segments} segments of a {l}-symbol preamble"
framesync_frames_of_a_period_take = "FrameSync: frames of a `period` take no `length`"
framesync_frames_overlap_only_with_a = "FrameSync: frames overlap only with a fixed `length`"
framesync_before_names_the_alternatives_not = (
    "FrameSync: `before` names the alternatives {sorted_map_str}, not {sorted_befores}"
)
framesync_a_frame_of_symbols_does = (
    "FrameSync: a frame of {length} symbols does not reach its preamble ({before} before it)"
)
framesync_an_empty_preamble = "FrameSync: an empty preamble"
framesync_alternatives_of_one_length_not = "FrameSync: alternatives of one length, not {sorted_len_p}"
no_preamble_yet_a_profile_makes = "{value}: no preamble yet (a profile makes it from its word: set_template)"
search_takes_complex_symbols = "{value}: `search` takes complex symbols"
length_and_errors_are_0_or = "{name}: `length` and `errors` are 0 or more, not {length} and {errors}"
run_is_0_to_the_word = "{name}: `run` is 0 to the word's {n} bits, not {run}"

# ---- sync/inversion.py

inversion_the_known_sequence_never_turns = (
    "Inversion: the known sequence never turns (steps of 0 or 180 degrees only): it looks the same conjugated"
)
inversion_window = "Inversion: window >= 1"

# ---- sync/loops/costas.py

costas_order_must_be_2_or = "Costas order must be 2 or more, got {order}"

# ---- sync/loops/mm.py

mm_needs_meta_sps_1_got = "MM needs meta.sps >= 1, got {meta_sps}"

# ---- sync/loops/tll.py

tll_ted_one_of = "TLL: ted {ted!r}, one of {sorted_detectors}"
tll_needs_more_than_1_sample = "TLL needs more than 1 sample per symbol, got {sps}"

# ---- sync/ofdm.py

cp_modes_no_mode_to_try = "cp_modes: no mode to try"
find_symbol_x_at_s_s = "find_symbol: x at {fs:g} S/s is under the map's {rate:g}"
pilotalign_a_window_of_more_than = "PilotAlign: a window of more than the pattern's {period} symbols"
ofdmwordsync_where_is_tried_on_frames = "OFDMWordSync: `where` is tried on frames of words[0]: start \"first\""
ofdmwordsync_words_of_one_length_in = (
    "OFDMWordSync: words of one length, in a frame from symbol 1 on, and data cells to carry them"
)
ofdmframesync_has_no_frames_a_burst = (
    "OFDMFrameSync: {m_name} has no frames (a burst's preamble is rp.sync.Preamble's)"
)
ofdmframesync_symbol_of_holds_nothing_known = "OFDMFrameSync: symbol {symbol} of {m_name} holds nothing known"

# ---- sync/pattern_search.py

patternsearch_patterns_searched_together_repeat_with = (
    "PatternSearch: patterns searched together repeat with one period, or none"
)
patternsearch_a_rpps_sequence_pattern_or = (
    "PatternSearch: a rpps.sequence.Pattern or its definition's name, not {type_p_name}"
)
patternsearch_no_pattern = "PatternSearch: no pattern"
patternsearch_freq_is_a_range_pfa = (
    "PatternSearch: freq is a range, pfa a probability, limit 1 or more, drift 0 or more"
)
the_pattern_is_at_samples_s = "{value}: the pattern is at {p_rate:g} samples/s, the stream at {fs:g} (resample first)"

# ---- sync/phase/decided.py

ddcarrier_a_window_of_2_symbols = "DDCarrier: a window of 2 symbols at least"

# ---- sync/phase/staggered.py

staggeredcarrier_chips_are_pairs_an_even = "StaggeredCarrier: chips are pairs, an even number"
staggeredcarrier_needs_an_even_number_of = "StaggeredCarrier needs an even number of samples a chip pair: {sps}"
staggeredwordcarrier_needs_an_even_number_of = (
    "StaggeredWordCarrier needs an even number of samples a symbol, 4 or more: {sps}"
)

# ---- sync/pilots.py

pilotequalizer_holds_no_pilot_or_training = "PilotEqualizer: {m_name} holds no pilot or training cells"
pilotphase_search_in_0_0 = "PilotPhase({name}): `search` in (0, 0.5) cycles a symbol"

# ---- sync/plan.py

bursts_the_carriers_or_a_plan = "Bursts: the carriers, or a plan that has them"
plantx_a_burst_s_fields_name = "PlanTx: a burst's fields name its window in {p_name}: no {join_missing} in {f}"
plantx_no_window_for_in = "PlanTx: no window for {f} in {p_name}"

# ---- sync/preamble.py

preamble_a_template_or_a_repetition = "Preamble: a template, or a repetition (repeat=lag, window=samples) to find"
preamble_span_is_within_the_template = "Preamble: span is within the template"
no_template_yet_a_profile_makes = "{value}: no template yet (a profile makes it: set_template)"
its_preamble_has_no_template_yet = "{value}: its Preamble has no template yet (a profile makes it)"

# ---- sync/puncture.py

puncture_rails_are_the_two_bits = "Puncture: rails are the two bits a symbol of offset QPSK, not {k}"

# ---- sync/quality.py

need_at_least_8_symbols = "Need at least 8 symbols"
from_sequence_needs_y_as_long = "from_sequence needs y as long as ref (at least 8): {len_y} and {n}"
guard_leaves_too_few_noise_lags = "guard {guard} leaves too few noise lags in {n}"

# ---- sync/repeated.py

repeatedpreamblesync_has_no_frames_behind_a = "RepeatedPreambleSync: {m_name} has no frames behind a preamble \"gap\""
repeatedpreamblesync_a_frame_s_length_the = (
    "RepeatedPreambleSync: a frame's length, the preamble's {preamble_length} samples or more"
)

# ---- sync/runs.py

unit_is_shortest_longest_dot_in = "unit is (shortest, longest) dot in seconds"
skew_is_under_half_a_unit = "skew is under half a unit, either way"
hold_is_0_to_under_one = "hold is 0 to under one unit"
sps_is_the_samples_of_a = "sps is the samples of a unit, 1 or more"

# ---- sync/skip.py

skip_bits_is_not_a_count = "skip: {count} bits is not a count"

# ---- sync/solve.py

solve_word_no_errors_at_ber = "solve_word: no errors at BER {ber:g} come in bursts as short as {burst:g}"
solve_word_a_word_of = "solve_word: a word of 1 bit or more, not {n}"
solve_word_a_ber_from = "solve_word: a BER from 0 to under 0.5, not {ber:g}"
solve_word_a_burst_is = "solve_word: a burst is 1 bit or more, not {burst:g}"

# ---- sync/spatial.py

portestimator_a_list_of_resource_maps = "PortEstimator: a list of resource maps, one per transmit port"
portestimator_the_ports_maps_share_the = (
    "PortEstimator: the ports' maps share the carriers, the time structure and the data cells"
)
portestimator_port_s_map_holds_no = "PortEstimator: port {p}'s map holds no pilot or training cells"
portestimator_estimate_windows_of_pilots_by = (
    "PortEstimator.estimate: windows of pilots by themselves (interpolate=False)"
)
portestimator_estimate_windows_of_symbols_not = "PortEstimator.estimate: windows of {block} symbols, not {block_2}"
portestimator_estimate_no_known_cell_in = "PortEstimator.estimate: no known cell in the window at symbol {l}"
portsubset_one_port_or_more = "PortSubset: one port or more"
portsubset_ports_of_an_estimate_for = "PortSubset: {ports} ports of an estimate for {meta_csi_shape}"
porttraining_the_ports_layouts_mark_the = "PortTraining: the ports' layouts mark the same positions as known"
porttraining_the_ports_known_symbols_don = "PortTraining: the ports' known symbols don't tell them apart"
spatialequalizer_mmse_needs_the_noise_variance = "SpatialEqualizer: mmse needs the noise variance (noise > 0)"
the_channel_is_n_receive_layers = (
    "{value}: the channel is (n, {x_shape} receive, layers), not {h_shape} for {x_shape_2}"
)
one_layer_the_channel_has_use = "{value}: one layer, the channel has {l} (use zf or mmse)"
layers_need_as_many_receive_channels = "{value}: {l} layers need as many receive channels, not {x_shape}"

# ---- sync/spread.py

spreadsync_pair_needs_real_waveforms_of = "SpreadSync: pair needs real waveforms of an even number of chips"
spreadsync_a_window_of_one_symbol = "SpreadSync: a window of one symbol or more"
spreadsync_hold_is_1_window_or = "SpreadSync: hold is 1 window or more"
spreadsync_lock_is_2_or_more = (
    "SpreadSync: lock is 2 or more indices of the {len_w} waveforms, and does not go with hold"
)

# ---- sync/squelch.py

noisesquelch_needs_the_symbol_rate_the = "NoiseSquelch needs the symbol rate: the stream's sps"
noisesquelch_the_cutoff_hz_is_not = (
    "NoiseSquelch: the cutoff {cutoff:g} Hz is not between 0 and half the sample rate {meta_fs:g}"
)
noisesquelch_takes_a_discriminator_s_real = "NoiseSquelch takes a discriminator's real output, not complex samples"

# ---- sync/startstop.py

data_bits_are_1_or_more = "data bits are 1 or more, stop 0.5 bit times or more, mark +1 or -1 (the level of a 1)"
start_stop_framing_needs_4_or = "start-stop framing needs 4 or more samples a bit, not {t:g}"
start_stop_transmit_needs_sps_samples = "start-stop transmit needs sps, samples a bit"

# ---- sync/subtract.py

cancel_complex_samples = "cancel: complex samples"
cancel_an_empty_reference = "cancel: an empty reference"
cancel_a_reference_at_lies_outside = "cancel: a reference at {start} lies outside the {len_y} samples"
cancel_under_of_the_reference_at = (
    "cancel: under {settings_subtract_min_overlap:.0%} of the reference at {start} lies in the samples"
)

# ---- sync/time/mat.py

matrix_mf_a_symbol_s_support = "matrix_mf: a symbol's support runs outside x"

# ---- sync/time/om.py

oerdermeyr_out_is_the_samples_given = (
    "OerderMeyr: out is the samples given a symbol, a whole number from 1, not {out!r}"
)
oerdermeyr_needs_a_sample_a_symbol = "OerderMeyr needs a sample a symbol or more, got {sps}"
oerdermeyr_with_a_code_needs_a = "OerderMeyr with a code needs a whole number of samples a chip, got {sps}"

# ---- sync/time/preamble.py

preambletiming_a_word_of_2_or = "PreambleTiming: a word of 2 or more symbols, not constant"
preambletiming_pairs_needs_hold_the_word = (
    "PreambleTiming: pairs needs hold, the word's symbols and the pairs after them"
)

# ---- sync/time/word.py

wordtiming_a_word_of_2_or = (
    "WordTiming: a word of 2 or more symbols, shorter than the period; window 1 or more segments, acquire "
    "{settings_word_sub} or more"
)
wordtiming_the_word_must_not_be = "WordTiming: the word must not be constant"
wordtiming_at_least_1_2_samples = "WordTiming: at least 1.2 samples a symbol, not {sps:g}"

# ---- sync/tone.py

tonelock_unit_is_hz_or_baud = "ToneLock: unit is \"Hz\" or \"baud\" (cycles a symbol), not {unit!r}"
tonelock_search_is_a_span_above = "ToneLock: search is a span above 0, acquire at least 16 samples"
modulation_unclear = "modulation unclear: {best} leads by {evidence:.0f} nats (needs {needs:g})"
nothing_like_a_constellation = "nothing like a constellation: {over:.0f} nats over Gaussian noise"
centres_in_is_centers_in = (
    "rp.sync.centres_in is now rp.sync.centers_in; the old name goes in the release after this one"
)
lock_centres_is_centers = "Lock.centres is now Lock.centers; the old name goes in the release after this one"

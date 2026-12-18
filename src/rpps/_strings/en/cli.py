"""Strings of the cli package (rpps._strings)"""

# ---- cli/__init__.py

rf_parameter_processor_suite = "RF Parameter Processor Suite"
rpps_no_compiled_kernels_so_this = (
    "rpps {args_cmd}: no compiled kernels, so this will be many times slower: build them with `python -m rpps "
    "build`"
)
rpps_serve = "rpps serve: {e}"

# ---- cli/analyze.py

survey_o_with_watch_is_not = "survey: -o with --watch is not supported"
survey_o = "survey -o: {e}"
at_signals_hz_bins_floor_db = (
    "{args_file_or}: {units_format_sv} at {units_format_sv_2}, {len_sv} signals, {sv_bin_hz:.0f} Hz bins, floor "
    "{sv_floor:.1f} dB"
)
lines_not_signals = "  lines (not signals): {len_sv_lines}"
plot_needs_matplotlib_pip_install_rpps = "--plot needs matplotlib (pip install rpps[viz])"
messages_no_bits_were_demodulated = "      messages: no bits were demodulated"
bursts_device_needs_seconds_kept_in = "bursts --device needs --seconds (kept in memory for the trials)"
no_group_of_bursts = "  no group of bursts"
trial = "      trial: {e}"
is_of_another_source_not_overwritten = "{path} is of another source ({join_f_k}): not overwritten"
only_takes_the_directories_config_names = "--only takes the directories --config names"
out_resumes_from_a_file_not = "--out resumes from a file: not with --device"
signals = "{len_sv} signals"
signals_already_in_skipped = "{len_done} signals already in {kept}, skipped"
identify_save = "identify --save: {e}"
identify_not_with_a_signals_file = "identify: {join_d_replace} not with a signals file"
identify_redo_is_for_a_signals = "identify: --redo is for a signals file"
identify_not_for_as_says_what = "identify: {join_d_replace} not for {what} (--as says what the input is)"
identify_are_read_from_a_file = "identify: {what} are read from a file"
read_as_symbols_a_capture_needs = "{args_file}: read as symbols (a capture needs --fs)"
symbols_are_complex_as_bits_for = "{args_file}: symbols are complex (--as bits for bits)"
payload_turned_degrees_onto_the_constellation = (
    "  payload turned {degrees_framed_turn:.0f} degrees onto the constellation"
)
frame_aligned_block_code_z = "  frame-aligned block code: {h_name}  (z {h_z:.1f})"
bits_ones = "{len_bits} bits, {bits_mean:.1f}% ones"
nothing_found_no_code_rs_scrambler = (
    "  nothing found: no code, RS, scrambler or PRBS (white under every test: encrypted, compressed, or too short)"
)
layer_save_to_decode_with_it = "  layer {i}, save to decode with it: {g!r}"
wrote = "wrote {f}"
no_profile = "no profile: {why}"
profile_guess_loads_rpps_config = "profile guess/{args_save_lower} loads (RPPS_CONFIG={root})"
find_and_list_the_signals_in = "find and list the signals in a capture, or watch them"
samples_to_read_default_settings_capture = (
    "samples to read (default: settings.capture.FRAMES frames of settings.capture.BIN_HZ bins or "
    "settings.capture.SAMPLES, the more: 2**20 at 100 MS/s)"
)
the_spectrum_s_bin_width_hz = (
    "the spectrum's bin width [Hz] (default: settings.capture.BIN_HZ, 3.05 kHz, whatever the rate)"
)
samples_read_at_most_up_to = (
    "samples read at most (up to twice the first read) where a narrow signal needs finer bins (default 0: never)"
)
no_symbol_rate_estimates = "no symbol rate estimates"
look_only_from_low_to_high = (
    "look only from LOW to HIGH [Hz from the center]: for a capture a filter has been through (not with --watch)"
)
the_detector_s_false_alarm_rate = "the detector's false-alarm rate (default: 1e-3)"
keep_reading_the_signals_redrawn_as = "keep reading, the signals redrawn as they are (Ctrl-C stops)"
watch_stop_after_this_much_of = "--watch: stop after this much of the source"
watch_seconds_a_signal_not_found = "--watch: seconds a signal not found again stays, -1: for good"
show_the_survey_plot_needs_matplotlib = "show the survey plot (needs matplotlib)"
also_append_each_signal_as_a = "also append each signal as a JSON line here"
write_a_signals_file_for_identify = (
    "write a signals file for `identify` (-: to stdout); one of the same source keeps its ids and what was filled "
    "in"
)
a_length_in_bits_0x_hex = "{text!r}: a length in bits, 0x hex, or 0s and 1s"
rpps_syncword = "rpps syncword: {e}"
how_many_bits_of_a_sync = "how many bits of a sync word to require: false matches from noise against missed words"
the_word_0x1acffc1d_or_0s_and = "the word (0x1ACFFC1D, or 0s and 1s), or its length in bits (32)"
the_bit_error_rate_the_word = "the bit error rate the word arrives at (default: 0.01)"
places_a_search_tries_the_word = (
    "places a search tries the word: a frame's bits, when it restarts every frame (default: 1, a place already "
    "known)"
)
matches_noise_may_give_a_search = "matches noise may give a search (default: 1e-3)"
the_inverted_word_matches_too = "the inverted word matches too"
mean_length_of_a_run_of = "mean length of a run of bit errors (default: 1, independent)"
every_burst_of_a_capture_grouped = (
    "every burst of a capture, grouped into systems (width, channels, hopping) and tried (modulation, rate, LoRa "
    "SF, a shipped profile)"
)
read_this_much_of_the_source = "read this much of the source (default: all of a file)"
frame_length_samples_default_about = (
    "frame length [samples] (default: about 25 us; a narrower signal wants a longer one: 1/width)"
)
list_every_burst_too = "list every burst too"
bursts_a_group_has_at_least = "bursts a group has at least (default: settings.burst.MIN_BURSTS)"
bursts_of_a_group_each_trial = "bursts of a group each trial reads (default: settings.burst.TRIAL_BURSTS)"
the_groups_only_no_modulation_tried = "the groups only: no modulation tried"
after_each_trial_its_bursts_as = "after each trial, its bursts as messages: types, fields, check"
also_append_each_burst_list_and = "also append each burst (--list) and group as a JSON line here"
how_to_receive_a_capture_s = (
    "how to receive a capture's signals, and what is unknown; what a symbol or bit stream carries"
)
what_the_input_is_default_by = "what the input is (default: by what it is: see below)"
no_progress_on_stderr = "no progress on stderr"
also_append_what_was_found_as = "also append what was found as JSON lines here"
save_what_no_definition_covers_as = (
    "save what no definition covers as definitions guess/NAME (signals: guess/NAME_<index>) and, where every layer "
    "runs as found, a profile of that name"
)
save_the_config_directory_or_a = (
    "--save: the config directory, or a config path's name (default: the first of $RPPS_CONFIG)"
)
a_signals_file_also_the_signals = "a signals file: also the signals that already have \"demod\""
device_seconds_captured_then_identified_default = "--device: seconds captured, then identified (default: 1)"
samples_the_survey_reads_default_settings = (
    "samples the survey reads (default: settings.capture.FRAMES frames of settings.capture.BIN_HZ bins or "
    "settings.capture.SAMPLES, the more: 2**20 at 100 MS/s)"
)
only_these_by_survey_index_a = "only these, by survey index (a signals file: by id): 0,3"
instead_only_the_one_nearest_this = "instead, only the one nearest this frequency (Hz from the center)"
how_much_of_the_capture_each = "how much of the capture each chain runs over (default: 7372800 samples)"
a_signal_with_no_code_decided = "a signal with no code decided yet reads on up to here (default: 8 x --seconds)"
while_it_has_fewer_symbols_than = "... while it has fewer symbols than this (default: 262144)"
signals_at_once_each_a_process = (
    "signals at once, each a process (default: one a signal, up to about 60%% of the cores)"
)
a_row_a_signal_redrawn_in = (
    "a row a signal, redrawn in place, instead of each signal's steps (--out and --json keep those)"
)
each_step_s_notes_too = "each step's notes too"
write_each_signal_here_as_it = "write each signal here as it finishes; a rerun skips those done"
seconds_of_work_a_signal_then = "seconds of work a signal, then it is left unfinished"
after_each_signal_what_took_it = "after each signal, what took it longest"
skip_the_blind_tools_where_no = "skip the blind tools where no definition fits (faster)"
their_constellation_default_qpsk = "their constellation (default: qpsk)"
the_symbol_rate_when_known = "the symbol rate, when known"
also_look_for_what_no_definition = "also look for what no definition covers (tens of seconds)"
reed_solomon_codeword_lengths_to_try = "Reed-Solomon codeword lengths to try: 204,255 (default: the common ones)"
every_reed_solomon_length = "every Reed-Solomon length"
feedthrough_scrambler_taps_searched_default = "feedthrough scrambler taps searched (default: 2)"
no_binary_block_code_search = "no binary block code search"
bits_a_frame_for_an_additive = "bits a frame, for an additive scrambler that restarts with each"

# ---- cli/common.py

none = "  (none)"
sample_rate_hz_as_2_4m = (
    "sample rate [Hz], as 2.4M (default: what a SigMF recording or the file's name says, as x_2.4Msps.cs16 or a "
    "gqrx or rtl_433 name)"
)
sample_format_of_a_raw_file = (
    "sample format of a raw file or a tcpiq:// or udpiq:// stream, see rp.source.formats.ls() (default: what the "
    "extension names, such as .cs16 or .cu8, else cf32)"
)
center_frequency_hz_as_433_92m = "center frequency [Hz], as 433.92M (default: what the file's name says, else 0)"
how_a_file_of_bits_holds = (
    "how a file of bits holds them: bits (one a byte), bytes (packed) or npy (default: {default})"
)
device = "--device: {gain}"
device_tune_the_lo_this_far = (
    "--device: tune the LO this far off (Hz, or auto) and shift back in software, so the radio's DC leakage is "
    "outside the band; it must have room to run faster"
)
device_take_a_strong_signal_at = (
    "--device: take a strong signal at this frequency out of the stream (repeatable; Hz, width 10k)"
)
fmt_is_not_for_only_a = (
    "--fmt is not for {args_device} (only a file or a tcpiq:// or udpiq:// stream has a sample format to say)"
)
repeatable = "{what} (repeatable)"
a_directory_of_definitions_of_your = "a directory of definitions of your own (repeatable)"
try_only_config_s_definitions_what = "try only --config's definitions (what they use is still found)"
try_only_definitions_with_these_tags = "try only definitions with these tags, and untagged ones: dvb-s2,ccsds"
speed_against_recovered_snr_default_rpps = (
    "speed against recovered SNR (default: $RPPS_EFFORT, else balanced; see rpps._effort)"
)
a_capture_file_or_device_one = "a capture file or --device, one of them"
device_needs_fs = "--device needs --fs"
listening_on_port_for_samples = "listening on port {src_sdr_port} for {args_fmt_or} samples"
values_clipped_at_full_scale = "{path}: {clipped} values clipped at full scale"
the_signal_s_center_from_the = (
    "the signal's center from the capture's [Hz], as 250k (0: it is centered): it is shifted and resampled to the "
    "profile's rate (rp.profile.Decoder)"
)
the_symbol_rate_bd_as = (
    "the symbol rate [Bd], as 42.667k, for a profile that leaves it open: the capture is resampled to it"
)
not_a_pcm_wav_file = "{name}: not a PCM WAV file ({e_or_it})"
give_fs_it_isn_t_sigmf = (
    "{name}: give --fs (it isn't SigMF, and no naming in config/filename reads a sample rate from its name)"
)

# ---- cli/definitions.py

only_the_user_s_definitions_rpps = "Only the user's definitions ($RPPS_CONFIG_SHIPPED=0): {join_str_r}"
searches_try_only_the_paths_and = (
    "Searches try only the paths {join_rp_selected_paths} and what their definitions use ($RPPS_SELECT_PATHS)"
)
searches_try_only_tags_and_untagged = (
    "Searches try only tags {join_rp_config} and untagged definitions ($RPPS_SELECT_TAGS)"
)
in_brackets_the_profiles_that_say = "\nIn brackets: the profiles that say so. python -m rpps ls --link <field>=<value>"
link_give_it_as_field_value = "--link {given}: give it as FIELD=VALUE, such as access=tdma (python -m rpps ls --links)"
a_profile_step_is_in_receive = (
    "A profile step is {{\"<category>\": \"<kind>\", ...}}, in receive order (python -m rpps show "
    "profile/<family>/<mode> for examples):"
)
give_resource_name_resource_one_of = "{args_ref}: give <resource>/<name>, resource one of {config_domains}"
not_found = "{args_ref}: not found{config_hint_domain}"
loader = "# {where}{extended}  (loader: {base})"
wrote_schemas_to = "wrote {len_entries} schemas to {out}"
definitions_wrote = "wrote {settings}"
add_to_vs_code_s_settings = (
    "add to VS Code's settings.json (your workspace's .vscode/settings.json, or the user's):\n\n{block}"
)
error_is_not_a_resource_s = (
    "{rel_as_posix}: error: {rel_parts!r} is not a resource's folder{rp_config_suggest} (python -m rpps keys lists "
    "them)"
)
error = "{rel_as_posix}: error: {e}"
note_a_blind_search_never_names = "{rel_as_posix}: note: a blind search never names it: {r_unreachable}"
definitions_with_errors = "{len_files} definitions, {bad} with errors"
header_fields_as_an_object_or = "{args_fields}: header fields as an object, or a list of them, one a frame"
trace_out_is_of_one_run = "trace: --out is of one run, not of a --sweep"
trace_freq_and_baud_are_for = "trace: --freq and --baud are for a capture"
warning = "  warning: {text}"
trace = "trace: {e}"
out_the_last_step_run_gave = (
    "--out: the last step run gave branches ({join_got}): name one of their steps with --until branch/step"
)
out_the_last_step_could_not = "--out: the last step could not be run, so there is nothing to write"
out_writes_a_npy_not = "--out writes a .npy, not {path_name}"
definitions_wrote_2 = "wrote {file}"
add_to_it_only_the_keys = (
    "Add to it only the keys that differ: python -m rpps show {args_ref_split}/{obj_extends} prints its parent"
)
fill_in_the_nulls_add_what = "Fill in the nulls, add what else applies, then: python -m rpps check {file}"
to_use_it_by_name_rpps = "To use it by name: RPPS_CONFIG={dest}, or rp.add_config_path({str_dest!r})"
list_the_definitions_there_are_by = "list the definitions there are, by resource"
limit_output_to_these_categories_default = "limit output to these categories (default: all)"
only_the_definitions_with_this_tag = (
    "only the definitions with this tag (a standard, a system or a family of them: dvb-s2, dvb, wifi, aviation; "
    "several with commas), across every resource"
)
only_the_definitions_of_this_config = "only the definitions of this config path (its name; builtin: the shipped ones)"
list_the_tags_and_how_many = "list the tags and how many definitions carry each"
only_the_profiles_and_systems_whose = (
    "only the profiles and systems whose link is so: access=tdma, role=return (repeatable: all must hold; several "
    "values with commas: any; with --tag: both)"
)
list_the_link_fields_their_values = "list the link fields, their values and how many profiles have each"
also_the_abstract_parents_other_definitions = "also the abstract parents other definitions extend"
only_what_the_blind_tools_survey = (
    "only what the blind tools (survey, identify, solve) try: no examples, only the selected tags "
    "($RPPS_SELECT_TAGS)"
)
list_the_step_kinds_and_sync = "list the step kinds and sync methods a profile can use"
show_the_keys_of_this_category = "show the keys of this category's kinds (signal, sync, wave...)"
of_this_kind = "of this kind"
of_this_method_of_a_sync = "of this method of a sync kind"
the_keys_a_resource_s_definitions = "the keys a resource's definitions take: fec/block rs, crc, sequence word"
a_resource_or_resource_folder_default = "a resource, or resource/folder (default: list them)"
one_type_of_it = "one type of it"
json_schemas_of_definition_files_for = "JSON Schemas of definition files, for an editor's completion and hover help"
profile_default_or_a_resource_crc = "profile (default), or a resource: crc, fec/block..."
write_it_here_default_stdout = "write it here (default: stdout)"
write_every_resource_s_schema_into = "write every resource's schema into this directory"
every_schema_into_dir_default_vscode = (
    "every schema into DIR (default .vscode/schemas) and the VS Code setting that applies each to its files"
)
with_vscode_the_folder_the_resource = (
    "with --vscode: the folder the resource folders are in (default **/config; yours: my_config)"
)
print_a_definition_e_g_fec = "print a definition, e.g. fec/block/rs/204_188"
resource_name = "<resource>/<name>"
fill_the_params_in_this_one = "fill the params in, this one so (repeatable; the others their defaults)"
whether_a_definition_or_profile_is = "whether a definition or profile is right: every error at once, a loopback"
a_profile_s_name_resource_name = "a profile's name, <resource>/<name>, a .json file, or a config directory"
transmit_random_bytes_through_the_profile = "transmit random bytes through the profile and receive them"
loopback_bytes_a_send_default_what = (
    "--loopback: bytes a send (default: what the profile's \"loopback\" says, else 4096)"
)
a_loopback_with_these_header_fields = (
    "a loopback with these header fields, each compared with what is received: an object for every frame, or a "
    "list with one a frame"
)
the_loopback_also_through_a_pysdrlib = (
    "the loopback also through a pysdrlib air: after quiet of several lengths and ending with the signal, in "
    "blocks (a warning where it finds less)"
)
air_noise_this_many_db_under = "--air: noise this many dB under the signal, over the sample rate"
air_the_transmitter_this_many_hz = "--air: the transmitter this many Hz off"
air_the_carrier_moving_this_many = "--air: the carrier moving this many Hz a second"
air_the_signal_this_many_samples = "--air: the signal this many samples (a fraction) late"
air_the_sample_clocks_this_many = "--air: the sample clocks this many ppm apart"
air_samples_a_receiver_call_default = "--air: samples a receiver call (default 4096)"
run_a_profile_step_by_step = (
    "run a profile step by step on a capture or its own transmission: where does the signal get lost"
)
a_profile_s_name = "a profile's name"
samples_per_symbol_of_the_capture = "samples per symbol of the capture (default: the profile's)"
instead_of_a_capture_what_the = "instead of a capture, what the profile transmits (its \"loopback\")"
stop_after_this_step_its_id = "stop after this step (its id)"
save_what_the_last_step_run = "save what the last step run gave (with --until: that step's samples, symbols or bits)"
bits_from_the_standard_s_sample = (
    "bits from the standard's sample data (0/1 or 0x hex): the last step's output is matched against them, naming "
    "a shift, an inversion or a bit order that is wrong"
)
change_a_key_of_a_step = "change a key of a step for this run (JSON value), without editing the profile (repeatable)"
run_once_for_each_value_of = (
    "run once for each value of a parameter, or of STEP.KEY, and say what messages each gave (values are JSON)"
)
show_the_fields_of_the_first = "show the fields of the first N messages of each kind"
where_a_transmission_differs_from_a = (
    "where a transmission differs from a reference of the same signal: which frames, OFDM symbols and subcarriers, and how "
    "they differ in frequency (bandwidth, spectral shape). What a radio adds is taken off first: carrier and sample clock offsets, LO leakage"
)
the_transmission_raw_samples_npy_wav = "the transmission: raw samples, .npy, .wav or a SigMF recording"
what_it_should_be_in_any = "what it should be, in any of the same forms"
sample_format_of_raw_files_default = "sample format of raw files (default: what the extension names, else cf32)"
sample_rate_of_the_files_where = "sample rate of the files, where one needs it to be read (nothing is resampled)"
the_signal_s_profile_its_ofdm = "the signal's profile: its OFDM frame and symbols name where the two differ"
samples_a_frame_default_the_profile = "samples a frame (default: the profile's, else a hundredth of the capture)"
an_error_over_this_much_of = "an error over this much of the reference's level is a difference (default 0.001)"
start_a_definition_of_your_own = "start a definition of your own: crc/mine, profile/mine/mode --from dvbs/qpsk"
resource_folder_name_rpps_keys_lists = "<resource>/[<folder>/]<name> (rpps keys lists the resources and folders)"
a_child_of_this_definition_extends = "a child of this definition (\"extends\")"
a_profile_start_from_a_copy = (
    "a profile: start from a copy of a working template (rpps ls profile lists template/*: gfsk_burst, psk_burst, "
    "ofdm_burst, ook_burst), to change step by step"
)
without_from_which_kind_where_the = "without --from: which kind, where the resource has several"
your_config_directory_default_the_first = (
    "your config directory (default: the first of $RPPS_CONFIG, else ./my_config)"
)
what_a_definition_does_and_needs = "what a definition does and needs, as a flow chart: gsm/downlink, crc/crc32_ieee"
a_profile_s_name_or_resource = "a profile's name, or <resource>/<name>"
a_mermaid_flowchart = "a Mermaid flowchart"
write_a_self_contained_page = "write a self-contained page"
the_chart_s_data = "the chart's data"
rewrite_config_json_files_in_one = "rewrite config json files in one style"
config_directory_default_the_shipped_config = "config directory (default: the shipped config), or one file of one"
only_list_files_that_would_change = "only list files that would change, exit 1 if any"

# ---- cli/docs.py

exists_give_a_directory_to_make = "{dest} exists: give a directory to make"
copied_the_guides_and_examples_to = "copied the guides and examples to {dest}"
no_guide_or_example_python_m = "no guide or example {args_name!r}{suggest_args_name} (python -m rpps docs lists them)"
python_m_rpps_docs_name_prints = "python -m rpps docs <name> prints one; --copy DIR writes them all there"
the_guides_and_examples_list_print = "the guides and examples: list, print one, or copy them out"
a_guide_definitions_profiles_or_an = "a guide (definitions, profiles...) or an example (own_profile.py)"
write_them_all_into_this_new = "write them all into this new directory"

# ---- cli/extcap.py

value_arg_value_display = "value {{arg={i}}}{{value={p}}}{{display={p}}}"
value_arg = "value {{arg={number}}}{{value=}}{{display=(none)}}{{default=true}}"
extcap_value_arg_value_display = "value {{arg={number}}}{{value={target}}}{{display={label}}}"
choose_a_profile = "choose a profile"
is_a_pysdrlib_server_not_a = (
    "{a_device} is a pysdrlib server, not a radio: choose one from the Radio list (set Radio servers, then "
    "refresh), or name it as 192.168.1.10/b210"
)
rpps_extcap = "rpps extcap: {e}"
extcap = "extcap {{version=1.0}}{{display=RPPS}}"
interface_value = "interface {{value={interface}}}{{display=RPPS: a profile's packets}}"
extcap_interface_value = "interface {{value={monitor}}}{{display=RPPS monitor: every signal of a capture or radio}}"
dlt_number = "dlt {{number={user0}}}{{name=USER0}}{{display=RPPS packets}}"
rpps_extcap_capture_needs_fifo = "rpps extcap: --capture needs --fifo"
rpps_extcap_is_run_by_wireshark = (
    "rpps extcap is run by Wireshark: `rpps extcap --install` puts it in Wireshark's extcap folder"
)
wrote_restart_wireshark_or_capture_refresh = (
    "wrote {f}: restart Wireshark or Capture > Refresh Interfaces, then choose \"RPPS\""
)
rpps_as_a_wireshark_capture_interface = "RPPS as a Wireshark capture interface: run by Wireshark, or --install it"
wireshark_s_extcap_protocol_extcap_capture = (
    "Wireshark's extcap protocol (--extcap-*, --capture, --fifo, and the options of its dialog); run by Wireshark, "
    "not by hand. --install is yours."
)
write_the_program_wireshark_runs_into = "write the program Wireshark runs into its personal extcap folder (or DIR)"

# ---- cli/machine.py

removed_snapshot_s_from = "Removed {config_clear_snapshots} snapshot(s) from {config_cache_dir}"
no_snapshot_of_these_config_directories = (
    "No snapshot of these config directories ({st_file}): python -m rpps cache builds it"
)
definition_files_mb_built_h_ago = (
    "{st_file}: {st_files} definition files, {st_bytes:.2f} MB, built {st_age:.1f} h ago, {used}"
)
since_e_g = "  {what} since: {len_st_what} (e.g. {st_what})"
config_definition_files_of_in_s = (
    "Config: {n} definition files of {join_str_r}\n  in {f} ({time_perf_counter_t:.2f} s)"
)
bytecode_s = "Bytecode: {pkg} {compiled_if_ok} ({time_perf_counter_t:.2f} s)"
bytecode_not_written = "Bytecode: not written ({e})"
used_from_now_on_python_m = "Used from now on (python -m rpps cache status / clear)"
rpps_build_no_c_sources_next = (
    "rpps build: no C++ sources next to {path_file_resolve}: the kernels are built from a source checkout (git "
    "clone, pip install -e .); an installed package has them prebuilt, or runs the Python loops"
)
building_the_kernels = "Building the C++ kernels (rpps._native) for Python {python} on {machine}\n  {executable}"
checking_the_build_tools = "Checking the build tools (setuptools, pybind11)"
the_build_tools_could_not_be_installed = "rpps build: pip could not install the build tools (above)"
kernels_built_in = "Built in {took}"
compiling_files = "Compiling {files} files, {jobs} at once"
getting_ready = "Getting ready"
compiling = "Compiling"
linking = "Linking"
the_kernels_did_not_build = "rpps build: the kernels did not build (the compiler's output is above); the old ones are kept"
show_what_pip_and_the_compiler_print = "show what pip and the compiler print, in place of the progress"
the_version_c_kernels_and_cpu = "the version, C++ kernels and CPU extensions, machine, GPU, libraries and settings"
as_json = "as JSON"
build_the_c_kernels_in_place = "build the C++ kernels in place (a source checkout), for this Python"
build_the_config_snapshot_and_bytecode = "build the config snapshot and bytecode ahead, so later runs start faster"
build_default_used_from_then_on = (
    "build (default): used from then on; status: is it there and current (exit 1 if not); clear"
)
only_the_config_snapshot = "only the config snapshot"
measure_this_machine_cpu_gpus_storage = "measure this machine (CPU, GPUs, storage) and report"
default_both = "(default: both)"
storage_the_directory_to_measure_default = "storage: the directory to measure (default: here)"

# ---- cli/serve.py

user_and_memory_max_go_with = "--user and --memory-max go with --install-service"
log_one_of_trace_debug_info = "--log {args_log}: one of TRACE, DEBUG, INFO, WARNING, ERROR"
in_a_browser_a_monitor_s = (
    "in a browser: a monitor's folder, or a file of samples, symbols or bits to take apart (experimental)"
)
a_folder_rpps_monitor_out_writes = (
    "a folder `rpps monitor --out` writes, or a file for the workbench (default: open one in the page)"
)
what_the_file_holds_default_as = (
    "what the file holds (default: as `rpps identify` reads it: SigMF, a sample format's name, --fs or --fmt are "
    "samples, a complex .npy symbols, else bits)"
)
a_raw_file_s_sample_format = "a raw file's sample format (default: what its name says, else cf32)"
its_sample_rate_hz_as = "its sample rate [Hz], as 2.4M (symbols: their rate); can be changed in the page"
samples_a_symbol_a_search_of = "samples a symbol (a search of samples finds it)"
where_the_workbench_saves_profiles_a = (
    "where the workbench saves profiles: a config directory (default: the first of $RPPS_CONFIG, else my_config)"
)
where_the_page_keeps_the_recordings = (
    "where the page keeps the recordings it makes and the monitor runs it starts (default: rpps_work)"
)
the_address_to_listen_on_default = (
    "the address to listen on (default: this machine only; 0.0.0.0: all, to anyone on the network)"
)
behind_a_proxy_a_name_the_page = (
    "behind a proxy: a name the page is reached by (its Host, as www.example.com), which is not this machine's own "
    "(repeatable). The page's Origin may be one of these too"
)
behind_a_proxy_answer_to_any_address = (
    "behind a proxy: answer to any Host. A page's Origin must still be its own Host (the proxy passes Host on), but a "
    "web site you visit can still reach the server by DNS rebinding, which --allow-host NAME does not allow (with "
    "--allow-tx, such a site could transmit)"
)
a_folder_of_this_machine_the = "a folder of this machine the page may open files from, its folders too (repeatable)"
let_the_generator_tab_transmit_what = (
    "let the Generator tab transmit what it makes, out of a radio you name (off: it only makes recordings); with "
    "--host 0.0.0.0, anyone who reaches the page can. Transmit where you may"
)
what_is_said_here_as_it = (
    "what is said here as it goes: TRACE, DEBUG, INFO (browsers coming and going, runs, radios looked for, what is "
    "refused), WARNING or ERROR (default: INFO)"
)
also_write_the_log_to_this = "also write the log to this file"
default_settings_server_port = "default: settings.server.PORT (8350)"
leave_out_the_definitions_shipped_with_rpps = (
    "leave out the definitions shipped with RPPS: only --config's directories (and $RPPS_CONFIG's) are searched"
)
options_in_a_toml_file_their = (
    "options in a TOML file (their names without the dashes: host = \"0.0.0.0\"); those typed here win (see "
    "rpps.cli.service)"
)
install_a_systemd_service_that_runs = (
    "install a systemd service that runs this server with these options, and say how to start it (a system service "
    "asks for sudo)"
)
with_install_service_the_most_memory = (
    "with --install-service: the most memory the service may use, as systemd says (default: half the machine's; "
    "infinity: no limit)"
)
with_install_service_a_service_that = (
    "with --install-service: a service that starts when you log in, not at boot, and needs no sudo"
)

# ---- cli/service.py

config = "--settings {path}: {e_strerror}"
service_config = "--settings {path}: {e}"
config_doesn_t_go_in_the = "--settings {path}: {v_key!r} doesn't go in the file"
config_takes_one_value = "--settings {path}: {v_key!r} takes one value"
error_install_service_writes_a_systemd = "error: --install-service writes a systemd unit: there is no systemd here"
error_writing_takes_root_or_user = "error: writing {path} takes root (or --user for a user service)"
writing_takes_root_sudo = "writing {path} takes root: sudo {shlex_join_command}"
start_it_now_and_at_boot = "start it now and at boot:  {ctl} daemon-reload && {ctl} enable --now rpps"
its_log_journalctl_rpps_f = "its log:                   journalctl {user_unit_if} rpps -f"
to_run_without_a_login_loginctl = "to run without a login:    loginctl enable-linger {owner}"

# ---- cli/streams.py

rx_gpu_and_explain_are_for = "rx: --gpu and --explain are for a signals file"
rx_a_capture_file_or_device = "rx: a capture file or --device, one of them"
rx_messages_and_pcap_both_write = "rx: --messages and --pcap - both write to stdout"
rx_against = "rx: --against: {e}"
freq_and_baud_are_for_a = "--freq and --baud are for a capture's samples"
has_no_branch = "{args_profile} has no branch {args_branch!r}"
rx = "rx: {hint}"
rx_the_packet_reader_closed_its = "rx: the packet reader closed its end"
rx_stopped = "rx: stopped"
messages_bits_out_of = "{what}: {n_msgs} messages, {out_bits_count} bits out of {args_profile}"
packets_of_other_link_types_not = "{s_name}: packets of other link types not written: {s_skipped}"
streams_wrote = "wrote {args_out}"
no_line_holds_a_frame_in = "{path}: no line holds a frame in hex"
streams_rx = "rx: {st_get_state}: {st_why}"
rx_not_with_a_signals_file = "rx: {join_d_replace} not with a signals file"
rx_give_out_dir_or_pcap = "rx: give --out DIR or --pcap (else nothing comes of it)"
not_received = "{s_id}: not received ({skipped_if_s})"
signals_file_receive_signals_of_one = (
    "signals file: receive signals of one profile together on a GPU where they can be; require: refuse any that "
    "can't"
)
tx_a_sample_file_or_device = "tx: a sample file or --device, one of them"
tx_is_a_stream_that_never = (
    "tx: {p_name} is a stream that never stops, and its definition does not say what it sends with no data (an "
    "\"idle\" block, rpps.profile.idle): that fact is missing, so its packets are not sent as the stream they are. "
    "--no-continuous sends each packet on its own, --gap bursts spaced by it"
)
tx_duration_and_idle_are_for = "tx: --duration and --idle are for a continuous transmitter"
tx_sweep_and_fuzz_change_frames = "tx: --sweep and --fuzz change frames of --in or --random data, not of packets"
tx_log_lists_the_variants_of = "tx: --log lists the variants of --sweep and --fuzz"
tx_a_continuous_transmitter_has_no = (
    "tx: a continuous transmitter has no --sweep, --fuzz, --gap, --hop or --rate-out: the profile's idle is the gap"
)
tx_an_interface_needs_a_radio = (
    "tx: an interface needs a radio (--device): a file takes samples as fast as they are made"
)
tx_idle_sends_nothing_else_give = "tx: --idle sends nothing else: give --duration"
reply_a_capture_file_or_device = "reply: a capture file or --device, one of them"
reply_out_file_tx_device_or = "reply: --out FILE, --tx-device, or the --device that receives"
reply_delay_is_a_time_of = (
    "reply: --delay is a time of the receiving radio's clock, which the transmitting radio is: --device, no "
    "--tx-device"
)
reply_rules_not_json = "reply rules {args_rules}: not JSON: {e}"
reply_sent = "reply: {answer_sent} sent"
streams_wrote_2 = "wrote {shutil_copy_dissector}"
wrote_the_profile_rpps_the_spectrum = (
    "wrote the profile RPPS ({profile}): the spectrum's packets dimmed, and a button that hides them (wireshark -C "
    "RPPS)"
)
receive_a_capture_file_with_a = "receive a capture file with a profile, or every signal of a signals file"
profile_e_g_dvbs2_normal_or = (
    "profile, e.g. dvbs2/normal; or a signals file (`rpps identify`'s): --out is then a folder, a signal each"
)
what_the_file_holds_default_by = "what the file holds (default: by the file and what the profile's first step takes)"
samples_per_symbol_default_the_profile = "samples per symbol (default: the profile's sps parameter)"
samples_per_block_default = "samples per block (default: 65536)"
a_sync_method_e_g_timing = "a sync method, e.g. timing=known (repeatable)"
write_the_bits_out_as_bytes = "write the bits out as bytes here"
a_profile_that_branches_the_branch = "a profile that branches: the branch whose bits go out (default: the last)"
on_stderr_as_it_goes_samples = "on stderr as it goes: samples read, messages, failed checks, drops"
print_every_frame_decoded_one_json = "print every frame decoded, one JSON line each (to stdout)"
compare_the_frames_received_with_another = (
    "compare the frames received with another decoder's: a file with a frame a line in hex (or lines of "
    "--messages); says how many match, which were missed and which are extra"
)
only_these_message_kinds_and_only = (
    "only these message kinds, and only the steps they need (default: all; rp.profile.info(name).kinds lists them)"
)
every_frame_as_a_packet_the = (
    "every frame as a packet (the profile's capture rules), pcapng to a file, a FIFO, - (stdout: | wireshark -k -i "
    "-) or pipe:NAME (Windows: wireshark -k -i \\\\.\\pipe\\NAME)"
)
pcap_every_packet_in_rpps_s = "--pcap: every packet in RPPS's header for the dissector `rpps wireshark` names"
pcap_stamp_packets_with_their_message = (
    "--pcap: stamp packets with their message's time (default) or the time they are written"
)
a_signals_file_with_out_also = "a signals file with --out: also a packets.pcapng in each signal's folder"
write_packets_of_this_link_type = (
    "write packets of this link type (default raw IP) onto a Linux TUN interface (repeatable)"
)
write_ethernet_packets_onto_a_linux = "write Ethernet packets onto a Linux TAP interface"
signals_file_say_where_each_signal = "signals file: say where each signal would run, and why, then stop"
symbols_are_complex_values_as_bits = "{path}: symbols are complex values (--as bits for bits)"
stopped = "stopped"
monitor_opening = "monitor: opening {args_device}"
monitor_is_open = "monitor: {args_device} is open"
monitor_the_file_is_too_short = "monitor: the file holds {n:,} samples, fewer than the {least:,} a look at the spectrum needs: no signals can be found in it"
band_low_below_high_and_inside = (
    "--band {args_band:g} {args_band_2:g}: low below high, and inside the stream's {src_cf_src:g} to "
    "{src_cf_src_2:g} Hz"
)
follow_a_capture_or_radio_survey = "follow a capture or radio: survey, identify and receive its signals as they come"
the_folder_signals_json_a_folder = "the folder: signals.json, a folder a signal, status.jsonl"
every_frame_as_a_packet_as = "every frame as a packet, as `rx --pcap`"
as_rx_pcap_clock = "as `rx --pcap-clock`"
also_a_packets_pcapng_in_each = "also a packets.pcapng in each signal's folder (its own frames as packets)"
signals_identified_at_once_default = "signals identified at once (default: 2, a radio's 1)"
take_commands_from_stdin_as_it = (
    "take commands from stdin as it runs, a JSON object a line: {{\"pause\": true}}, {{\"set\": \"gain\", "
    "\"value\": \"30dB\"}} (a control of the radio, as pysdrlib.controls names them)"
)
most_signals_received_at_once_the = "most signals received at once, the strongest first (default: no limit)"
seconds_a_signal_gone_stays_default = (
    "seconds a signal gone stays (default: 2, and once identified 1 to 5 by how its profile is on)"
)
seconds_of_a_signal_it_is = "seconds of a signal it is identified from (default: 1)"
seconds_of_nothing_good_before_identifying = "seconds of nothing good before identifying again, 0: never (default: 10)"
also_the_blind_tools_where_no = "also the blind tools where no definition fits (slower)"
samples_per_block_default_settings_monitor = (
    "samples per block (default: settings.monitor.BLOCK seconds of the stream, 65536 samples at least)"
)
each_signal_s_counts_as_it = "each signal's counts as it goes"
also_each_signal_s_samples_as = "also each signal's samples, as <out>/captures/<id>.sigmf, to look into afterward"
also_the_stream_s_spectrum_as = "also the stream's spectrum as it goes, as <out>/spectrum.jsonl, for a display"
receive_signals_of_one_profile_together = "receive signals of one profile together on a GPU where they can be"
only_the_signals_centered_between_these = (
    "only the signals centered between these frequencies [Hz], as 433.8M 434.0M (default: the whole stream)"
)
transmit_data_or_packets_with_a = "transmit data or packets with a profile into a sample file or out of a radio"
profile_e_g_ble_adv = "profile, e.g. ble/adv"
sample_file_to_write_raw_or = "sample file to write, raw or .wav (complex samples as I and Q), or --device"
device_transmit_frequency_hz = "--device: transmit frequency [Hz]"
rate_of_the_data_at_the = "rate of the data at the profile's first step (bits or symbols a second)"
sample_format_default_what_the_output = "sample format (default: what the output's extension names, else cf32)"
the_data_this_file_s_bytes = "the data: this file's bytes"
the_data_this_many_random_bytes = "the data: this many random bytes"
packets_the_system_sends_on_a = "packets the system sends on a Linux TUN interface"
ethernet_frames_the_system_sends_on = "Ethernet frames the system sends on a Linux TAP interface"
the_packets_of_a_pcap_or = "the packets of a pcap or pcapng capture (a FIFO is read as written)"
a_continuous_transmitter_nothing_but_the = "a continuous transmitter: nothing but the profile's idle, for --duration"
packets_each_packet_s_bytes_are = (
    "packets: each packet's bytes are a frame's data, whatever the profile's capture rule says"
)
packets_a_json_line_when_ready = "packets: a JSON line when ready, then one a packet, on stdout"
packets_the_message_kind_whose_capture = (
    "packets: the message kind whose capture rule they follow (default: the profile's one)"
)
from_tun_tap_stop_after_this = "--from-tun/tap: stop after this many seconds with no packet"
seed_of_random = "seed of --random"
bytes_a_packet_each_sent_as = "bytes a packet, each sent as a burst of its own"
seconds_between_packets_a_burst_profile = "seconds between packets (a burst profile: its gap_s otherwise)"
a_burst_profile_carrier_offsets_hz = "a burst profile: carrier offsets [Hz] cycled burst by burst"
a_burst_profile_output_sample_rate = "a burst profile: output sample rate (the bursts' own otherwise)"
a_header_field_of_every_frame = "a header field of every frame (repeatable)"
test_a_receiver_a_frame_for = (
    "test a receiver: a frame for each value of a header field (all, edges, lo..hi, a,b,c) or of payload_bytes "
    "(repeatable; rp.profile.fuzz)"
)
test_a_receiver_n_frames_made = "test a receiver: N frames made wrong at random (--seed repeats them)"
sweep_fuzz_a_json_line_of = "--sweep, --fuzz: a JSON line of each frame, written before it is sent"
on_stderr_as_it_goes_bytes = "on stderr as it goes: bytes and packets in, samples out"
one_stream_that_never_stops_the = (
    "one stream that never stops: the profile's idle (flags, null packets) when no packet is waiting, each packet "
    "put into it. Default: a profile with an \"idle\" block does it for packets (an interface needs --device), any "
    "other keys up a burst a packet"
)
a_continuous_transmitter_stop_after_this = (
    "a continuous transmitter: stop after this many seconds of the stream (else when a file or pcap ends, or at "
    "Ctrl-C)"
)
answer_what_a_profile_receives_by = "answer what a profile receives, by rules (rp.profile.Responder)"
profile_e_g_zwave_r2 = "profile, e.g. zwave/r2"
the_rules_a_json_file_rpps = "the rules: a JSON file (rpps.profile.reply)"
streams_rate_of_the_data_at_the = "rate of the data at the profile's first transmit step"
transmit_with_this_radio_default_device = (
    "transmit with this radio (default: --device, which then has to be full duplex)"
)
transmit_frequency_hz_default_cf = "transmit frequency [Hz] (default: --cf)"
transmit_gain_a_fraction_0 = "transmit gain, a fraction 0-1 of its range, or decibels (30dB)"
write_the_replies_to_a_sample = "write the replies to a sample file instead of transmitting"
out_s_sample_format_default_what = "--out's sample format (default: what its extension names, else cf32)"
a_reply_s_first_sample_leaves = (
    "a reply's first sample leaves this long after the received frame began, by the radio's clock (pysdrlib's "
    "timed transmit: a USRP to the sample, another radio by the computer's clock); default: as soon as it is made"
)
stop_answering_after_this_many_replies = "stop answering after this many replies"
samples_a_read_default_a_millisecond = "samples a read (default: a millisecond)"
where_rpps_s_wireshark_dissector_is = (
    "where RPPS's Wireshark dissector is (rpps rx --pcap-rpps), or install it with the profile RPPS (the "
    "spectrum's I/O graphs of `rpps extcap`)"
)
copy_it_into_wireshark_s_personal = (
    "copy it into Wireshark's personal Lua plugins folder (or DIR), and without DIR write the profile RPPS "
    "(`wireshark -C RPPS`)"
)
file_or_radio = "a capture file or a radio, one of them"
file_or_radio_both = (
    "a capture file or a radio, one of them (the dialog has the file {file} and the radio {device}: Wireshark "
    "keeps what was last set, clear one)"
)

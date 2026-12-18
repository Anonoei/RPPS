"""Strings of the ui package (rpps._strings)"""

# ---- ui/bursts.py

no_such_system = "no such system"
learn_the_system_s_time_plan = "learn the system's time plan first"
no_such_burst = "no such burst"
no_bursts_in_that_box = "no bursts were found in that box: draw it round the signal, or widen it"
a_system_by_hand_needs = "a system by hand needs a frequency, a width, a burst length and, for more than one channel, a spacing and how long from one burst to the next"
the_system_does_not_fit_the_band = "the system's channels (plus their width) are not all within what the file holds: {low} to {high} MHz"
the_system_has_no_bursts = "no burst of that length and period fits in the file's first {seconds} s"

# ---- ui/download.py

mb_too_large_to_download_mb = "{size:.0f} MB: too large to download ({settings_server_download:.0f} MB at most)"
no_packets_nothing_was_decoded_or = "no packets: nothing was decoded, or its capture rules leave it all out"
no_recording = "no recording {name}"
this_layer_holds_no_bits = "this layer holds no bits"
this_layer_holds_no_messages = "this layer holds no messages"
this_layer_holds_no_samples = "this layer holds no samples"
no_samples_in_that_span = "no samples in that span"
no_download = "no download {kind}"
no_signals_json_yet = "no signals.json yet"

# ---- ui/files.py

files_no_such_folder = "--files {f}: no such folder"
no_such_folder_of_the_server = "no such folder of the server's (rpps serve --files)"
outside_the_folder = "{path}: outside the folder"
no_such_folder = "{path}: no such folder"
no_such_file = "{path}: no such file"

# ---- ui/folder.py

not_a_folder = "{path}: not a folder"
no_signals_json_or_status_jsonl = "{path}: no signals.json or status.jsonl (a folder `rpps monitor --out` writes)"
signal_has_no_samples_kept_rpps = "signal {v_key} has no samples kept (rpps monitor --keep)"
run_read_no_file_a_box = "this run did not read a file: a box can be opened from a run of one"
signal_no_recording = "signal {v_key}: no recording {name}"

# ---- ui/generator.py

hex_pairs_of_hex_digits_as = "hex: pairs of hex digits, as de ad be ef"
random_bytes_at_most = "random: {settings_generator_bytes} bytes at most"
a_chain_of_one_step_or = "a chain of one step or more"
no_profile_leave_it_empty_to = "no profile {name!r}: leave it empty to build the steps alone"
no_profile = "no profile {name!r}"
a_profile_or_steps_of_your = "a profile, or steps of your own"
its_steps_end_in_not_data = (
    "{name}: its steps end in {end_name_lower}, not data: there is no message to send through it"
)
rate_the_data_s_bits_or = "rate: the data's bits or symbols a second at the profile's first step, as 40k"
the_profile_made_no_samples_of = "the profile made no samples of that"
s_of_samples_s_at_most = "{len_x_fs:.3g} s of samples: {seconds:g} s at most"
repeat_at_most = "repeat: {settings_generator_repeat} at most"
test_data_is_a_profile_s = "test data is a profile's as it is: give the message for steps of your own"
data_the_profile_s_test_data = "{e}. Data \"the profile's test data\" makes a transmission this profile takes"
sweep_and_fuzz_vary_a_message = "sweep and fuzz vary a message: give one as text, hex or random bytes"
more_than_variants_narrow_the_sweep = "more than {settings_generator_variants} variants: narrow the sweep"
no_variant_could_be_built = "no variant could be built"
make_it_first_only_what_this = "make it first: only what this page made since the server began can be sent"
generator_repeat_at_most = "repeat: {settings_generator_sends} at most"
this_server_does_not_transmit_start = "this server does not transmit: start it with rpps serve --allow-tx"
a_frequency_and_a_transmit_gain = "a frequency and a transmit gain, both said: nothing is assumed"
an_interface_s_name_15_letters = "an interface's name: 15 letters, digits, - _ . at most"

# ---- ui/server.py

the_ui_needs_websockets_pip_install = "the UI needs websockets: pip install \"rpps[ui]\""
rpps_serve = "rpps serve: {s_url}"

# ---- ui/source.py

s_as = "as {kind!r}: {join_inputs}"
are_complex_values = "{path}: {kind} are complex values"
are_complex_values_an_i_q = "{path}: {kind} are complex values (an I/Q sample format)"
the_sample_rate_and_the_samples = "the sample rate and the samples a symbol are above 0"

# ---- ui/views.py

no_such_tab = "no such chain"
a_monitor_needs_the_sample_rate = "a monitor needs the sample rate"
a_signal_s_number = "a signal's number"
a_control_of_the_radio_and = "a control of the radio, and its value"
the_runs_to_delete_as_names = "the runs to delete, as names"
is_running_stop_it_first = "{work_running} is running: stop it first"
that_run_was_not_of_a = "that run was not of a file of the Workbench's"
seconds_at_most = "seconds: {settings_work_record:g} at most"
is_being_recorded_wait_for_it = "{recording} is being recorded: wait for it"
no_run_is_shown = "no run is shown"
views_signal_has_no_samples_kept_rpps = (
    "signal {v_key} has no samples kept (rpps monitor --keep), and the file it came from is not one of the "
    "server's (rpps serve --files)"
)
a_file_with_a_name = "a file with a name"
open_a_file_of_samples_in = "open a file of samples in the Workbench first"
is_running_wait_for_it_or = "{running_what} is running: wait for it, or stop it"
is_gone_a_file_sent_from = (
    "{path_path_name} is gone (a file sent from a browser is kept while it is open): open it again"
)
open_a_file_first = "open a file first"
find_the_bursts_first = "find the bursts first"
wait_for_it = "{busy}: wait for it"
a_tap_is_being_sent_stop = "a TAP is being sent: stop it first"
no_such_file_or_folder = "{path}: no such file or folder"

# ---- ui/work.py

a_number = "{what}: a number"
frequency_is_write_it_with_its = "frequency: {str_v_strip} is {units_format_hz}; write it with its unit, as 433.92M"
sample_rate_above = "sample rate: above 0"
seconds_above = "seconds: above 0"
is_a_server_not_a_radio = (
    "{device} is a server, not a radio: enter it under Server, and leave Device empty to let it choose the radio "
    "nearest the frequency and sample rate"
)
server_host_or_host_port = "server: host or host:port"
a_device_pick_a_radio_below = "a device: pick a radio below, or name a server to choose one"
dc_leakage_auto_or_left_where = "DC leakage: auto, or left where it is"
samples_one_of = "samples: one of {join_tcpiq_formats}"
sample_rate_the_sender_s_which = "sample rate: the sender's, which raw I/Q does not say"
a_server_host_or_host_port = "a server: host or host:port"
work_no_recording = "no recording {name!r}"
no_run = "no run {name!r}"
work_is_running_stop_it_first = "{name} is running: stop it first"
work_is_running_stop_it_first_2 = "{running} is running: stop it first"
no_run_is_going = "no run is going"

# ---- ui/workbench.py

a_class_step_runs_code_of = "a \"class\" step runs code of its own: write it into a profile yourself"
a_step_names_one_of = "a step names one of {join_chain_steps_categories}"
bits_have_no_sample_rate = "bits have no sample rate"
the_file_holds_s_take_samples = (
    "the file holds {input_total_fs:g} s: take {settings_workbench_shortest} samples or more of it"
)
only_samples_are_sliced = "only samples are sliced"
amplitude_or_frequency_phase_is_read = (
    "{mode}: amplitude or frequency (phase is read by a carrier recovery and a demap)"
)
these_samples_are_real_already = "these samples are real already"
a_bit_takes_a_sample_at = "a bit takes a sample at least"
choose_amplitude_frequency_or_differential_to = (
    "choose amplitude, frequency or differential to slice complex samples: the phase itself is read by a carrier "
    "recovery and a demap"
)
too_few_samples_to_slice = "too few samples to slice"
only_samples_are_cut_out_of = "only samples are cut out of a waterfall"
drag_a_box_with_a_width = "drag a box with a width and a height"
no_plot = "no plot {plot!r}"
a_number_2 = "{label}: a number"
too_few_samples_to_demodulate = "too few samples to demodulate"
samples_channels_take = "{len_look_x} samples: {nch} channels take {nch_2}"
no_cycle_frequencies_at_this_resolution = "no cycle frequencies at this resolution"
type_the_word_to_look_for = "type the word to look for: bits, 0x and hex, or a sequence definition's name"
no_symbols = "no symbols"
fewer_than_one_row_of_symbols = "fewer than one row of {width} symbols"
bursts_are_found_in_time_give = "bursts are found in time: give the samples their sample rate"
hops_are_found_in_time_give = "hops are found in time: give the samples their sample rate"
bursts_and_no_period_they_repeat = "{len_b:,} bursts, and no period they repeat at: type one to fold them by it"
burst_statistics_take_two_or_more = "{len_b} burst{s_if_len}: statistics take two or more"
no_messages_that_say_where_they = "no messages that say where they start"
no_spectrum_of_this_run_yet = "no spectrum of this run yet"
not_a_definition_s_name = "{ref!r}: not a definition's name"
no_such_definition = "{ref}: no such definition"
data_bytes_at_most = "data: {settings_profiles_try_bytes} bytes at most"
frames_1_to = "frames: 1 to {settings_profiles_try_frames}"
header_fields_a_name_and_a = "header fields: a name and a value each"
noise_is_one_of = "noise is one of {join_settings_profiles}"
only_a_profile_can_be_run = "{ref}: only a profile can be run"
nothing_to_run_for = "{ref}: nothing to run: it has no charts of what it does"
did_not_finish_in_s_try = (
    "{name} did not finish in {settings_profiles_try_seconds:g} s: try `rpps trace {name} --loopback` in a terminal"
)
could_not_be_run = "{name} could not be run: {last}"
a_decoded_message = "a decoded message"
not_a_profile = "{parent}: not a profile"
a_name_is_family_mode_of = "{name!r}: a name is family/mode, of letters, digits, _ and -"
is_there_already_give_it_another = "{name} is there already: give it another name"
no_plot_of_a_run = "no plot {plot!r} of a run"
this_server_has_nowhere_to_save = "this server has nowhere to save profiles: start it with --dest"
a_fault_not_a_refusal = "{text} (a fault, not a refusal)\n{trace}"
no_messages_were_received = "no messages were received"
no_messages_were_received_of_this_signal = "no messages were received of this signal"
its_test_data_made_no_samples = "{name}: its test data made no samples"
gap_and_repeat_leave_no_room = "the gap and repeat leave no room in {samples:,} samples"
browser_connected_from = "browser connected from {who}"
browser_left = "browser from {who} left"
looked_for_radios = "looked for radios ({where}): {found} found"
this_machine = "this machine"
gave_no_samples = "{device} gave no samples"
gave_no_samples_lost = "{device} gave no samples: {lost}"
run_deleted = "run {name}: deleted"
run_started = "run {name} started: rpps monitor {args} (its words: {log})"
run_asked_to_stop = "run {name}: asked to stop (killed after {seconds:g} s if it has not)"
run_ended = "run {name} ended ({code})"
s_own_transmission_holds_no_cell = "{profile}'s own transmission holds no cell it can find"

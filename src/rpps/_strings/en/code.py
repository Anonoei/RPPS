"""Strings of the code package (rpps._strings)"""

# ---- code/alist.py

an_alist_for_bits_and_checks = "{path}: an alist for {n} bits and {m} checks has {n_m} lines, found {len_lines}"
the_row_lines_and_the_column = "{path}: the row lines and the column lines describe different matrices"

# ---- code/coding.py

code_fec_is_in_give_one = "code fec: {name!r} is in {and_join_fec}; give one of them another name"
code_fec_no_code_in_config = "code fec: no code {name!r} in config/fec ({join_fec}){config_hint_fec}"
unknown_coding_type_have = "Unknown coding type {obj_type!r}, have {sorted_types_registry}"
is_not_a_decoder_another_block = (
    "{name}: {want!r} is not a decoder another block code can use (it is a code type of its own); decoders built "
    "from a code: {sorted_k_for}"
)
decoder_is_built_from_and_is = (
    "{name}: decoder {want!r} is built from {what}, and {type_code_name} is not one ({e}).{hint}"
)
decoder = "{name}: decoder {want!r}: {e}"
feedback_is_the_number_of_a = "{name}: feedback is the number of a generator (0..{len_generator})"
the_feedback_generator_must_tap_the = "{name}: the feedback generator must tap the current input"
pad_is_the_frame_s_input = "{name}: pad is {{\"to\": N, \"bits\": [...]}}: the frame's input bits a multiple of N"
pad_bits_to_fill_in_the = "pad: {more} bits to fill, {len_fill} in the pattern"
a_convolutional_code_is_one_set = (
    "{name}: a convolutional code is one set of keys (constraint, generator, puncture, decoder), not separate "
    "encode / decode blocks"
)
a_convolutional_code_needs_generator_and = "{name}: a convolutional code needs 'generator' (and 'constraint')"
lead_bits_sent_as_they_are = (
    "{name}: `lead` (bits sent as they are before the code starts) is for a rate one code, not punctured"
)
feedback_and_pad_are_for_a = (
    "{name}: `feedback` and `pad` are for a rate 1/n code, not with `lead` or a puncture pattern"
)
feedback_and_pad_end_the_frame = "{name}: `feedback` and `pad` end the frame themselves, not tail-biting"

# ---- code/commutator.py

commutator_is_not_a_state_machine = "Commutator: {type_fsm_name} is not a state machine code (type \"fsm\")"
commutator_the_encoders_run_on_a = "Commutator: the encoders run on: a code without `tail` and `length`"
commutator_ways_and_unit_at_least = (
    "Commutator: ways and unit at least 1, a period that is a multiple of ways (got {ways}, {unit}, {period})"
)
commutator_depth_is_longer_than_an = "Commutator: depth {depth} is longer than an encoder's {steps} steps of a cycle"

# ---- code/diversity.py

diversity_unit_and_step_are_positive = "diversity: unit and step are positive, copies offsets of 0 or more"
diversity_copies_must_have_different_remainders = (
    "diversity: copies {copies} must have different remainders mod step {step}"
)
diversity_fill_is_characters_of = "diversity: fill is {unit} characters of 0 and 1, by place mod {step}"
bits_not_whole_units_of = "{len_d} bits: not whole units of {width}"

# ---- code/factory.py

hamming_isn_t_a_hamming_code = "Hamming({n}, {k}) isn't a Hamming code or a shortened one: need n <= 2**(n-k) - 1"
golay_23_or = "Golay({n}): 23 or 24"
constraint_is_needed_when_generators_are = "constraint is needed when generators are numbers"

# ---- code/line.py

line_marks_are_of_the_prefix = (
    "line: marks are {{\"every\": bits, \"at\": a bit of them, \"chips\": 0s and 1s}} of the prefix code, not "
    "{marks}"
)
line_words_go_with_the_prefix = "line: words go with the prefix code, and only with it"
line_words_are_the_channel_bits = (
    "line: words are the channel bits of a 0 and of a 1, two strings that differ, not {words}"
)

# ---- code/marker.py

marker_words_in_turn_are_of = (
    "Marker: {words} words in turn are of one length, before frames of a `length`, not restored"
)
marker_a_tail_follows_frames_of = "Marker: a tail follows frames of no fixed length (a profile's control starts them)"
marker_the_frame_length_in_bits = (
    "Marker: the frame length in bits after the word is positive (or None: frames by control)"
)
marker_restore_puts_the_word_before = "Marker: `restore` puts the word before each `length` bits: give the length"
marker_is_not_a_word = "Marker: {word!r} is not a word"

# ---- code/place.py

code_place_a_part_of = "code Place: a part of 1 to {length} items, not {part}"
code_place_a_word_of = "code Place: a word of 1 item or more and an offset inside it, not {length}, {offset}"
code_place_only_receives_unless_it = (
    "code Place only receives, unless it is given the \"part\" of the word that is sent"
)
items_from_of_whole_words_given = "{value}: {part} items from {offset} of whole words, given {len_x}"
soft_bits_do_not_fit_a = "{value}: {len_x} soft bits do not fit a word of {length} from {offset}"

# ---- code/scram/scrambler.py

scramble_adverse_is_not = "scramble: adverse is {{\"lag\", \"run\", \"every\"}}, not {sorted_adverse}"
scramble_adverse_lag_run_and_every = "scramble: adverse {adverse}: lag, run and every are positive"
scramble_pass_is_positions_of_a = "scramble {sequence_name}: `pass` is positions of a `period`"
scramble_pass_positions_inside_the_period = (
    "scramble {sequence_name}: `pass` positions inside the period {period}, not all of them"
)
scramble_recover_is_for_a_sequence = (
    "scramble {seq_name}: recover is for a sequence restarted by frame starts, not `frame` or `period`"
)
scramble_recover_reads_a_recurrence_of = (
    "scramble {seq_name}: recover reads a recurrence of one component from at least its register's bits, not {bits}"
)
scramble_seed_component_the_sequence_has = (
    "scramble {seq_name}: seed_component {component}: the sequence has {len_parts_or} components"
)
scramble_offset_not_negative_and_not = "scramble {seq_name}: offset {offset}: not negative, and not with `frame`"
scramble_no_seed_to_set_a = (
    "scramble {seq_name}: no seed to set (a recurrence; name `seed_component` when it has several)"
)
scramble_seed = "scramble {seq_name}: seed {seed!r}: {e}"
scramble_an_additive_scrambler_names_its = "scramble {name}: an additive scrambler names its 'sequence'"

# ---- code/scram/serial.py

scramble_no_type_have_additive_feedthrough = "scramble {name}: no type {t!r} (have additive, feedthrough)"

# ---- code/serial.py

unknown_coding_base_in_have = "Unknown coding base {obj_get_base!r} in {name}: have {sorted_loaders}"
is_ambiguous = "{ref} is ambiguous: {f_k_n}"
no_code_definition_give_kind_name = (
    "{ref}: no code definition (give <kind>/<name>, kind one of {kinds}){config_suggest_ref}, see rp.code.ls()"
)

# ---- code/take.py

code_take_a_flag_is_not = "code Take: a flag is {{\"at\": an item of the block, \"is\": 0 or 1}}, not {dict_flag}"
code_take_the_flag_is_one = "code Take: the flag is one of the items of a block that are not taken, not {flag}"
code_take_flag_and_start_don = "code Take: `flag` and `start` don't go together"
code_take_items_to_of_every = "code Take: items {first} to {first_count} of every {every}"
code_take_start_is_the_items = (
    "code Take: `start` is the {gap} items a block does not take, not {len_start}, some before those taken (they "
    "say it receiving)"
)

# ---- code/types/bchgf.py

bch_generator_has_degree_but_n = "BCH generator has degree {len_gen}, but n-k={n_k}"

# ---- code/types/chain.py

chain_a_part_is_code_block = "chain: a part is {{\"code\": <block definition>, \"args\": {{...}}}}, not {p}"
chain_no_parts = "chain: no parts"
chain_a_part_sends_bits_and = "chain: a part sends {n} bits and the next takes {k}"
chain_filler_bits_of_a_bit = "chain: {filler} filler bits of a {sizes}-bit word"

# ---- code/types/circular.py

nothing_to_send_in_the_circular = "Nothing to send in the circular buffer"
bits_are_not_a_multiple_of = "{count} bits are not a multiple of qm {qm}"
a_column_order_is_a_permutation = "A column order is a permutation of 0..{columns}"
circular_buffer_orders_and_offsets_are = "circular_buffer: \"orders\" and \"offsets\" are one a stream ({s})"

# ---- code/types/code_blocks.py

code_blocks_per_block_is_a = "code_blocks: \"per_block\" is a list per argument, each one entry a block"
code_blocks_the_blocks_carry_bits = "code_blocks: the blocks carry {message} bits, not the message's {length}"

# ---- code/types/codebook.py

codebook_a_power_of_two = "codebook: a power of two (2 or more) of words, not {len_rows}"
codebook_words_of_the_same_length = "codebook: words of the same length, of 0 and 1"
codebook_every_word_once = "codebook: every word once"

# ---- code/types/concat.py

concat_a_part_is_or_not = "concat: a part is {{\"code\": <block definition>}} or {{\"uncoded\": n}}, not {p}"
concat_fill_is_for_a_coded = "concat: `fill` is for a coded part (the zero bits that complete its last word)"
concat_uncoded_bits = "concat: {one} uncoded bits"
concat_fill_is_the_zero_bits = (
    "concat: fill {fill} is the zero bits that complete the last of {times} words of {e_num_e} message bits"
)
concat_no_parts = "concat: no parts"

# ---- code/types/conv.py

termination_one_of = "termination {t!r}: one of {terminations}"
generators_given_as_numbers_need_constraint = "Generators given as numbers need \"constraint\""
generator_is_longer_than_the_constraint = "Generator {x:#o} is longer than the constraint length {k}"
a_tail_biting_code_encodes_whole = "A tail-biting code encodes whole frames"

# ---- code/types/cyclic.py

cyclic_generator_has_degree_need_n = "cyclic ({n},{k}): generator {poly:#x} has degree {poly_bit_length}, need n-k={r}"
cyclic_does_not_divide_x = "cyclic ({n},{k}): {poly:#x} does not divide x^{n}+1"
cyclic_can_t_shorten_by = "cyclic ({n},{k}): can't shorten by {shorten}"

# ---- code/types/duobinary.py

turbo_puncture_of_the_parity_streams = "turbo: puncture of {unknown}: the parity streams are {list_names}"
turbo_message_bits_are_not_whole = "turbo: {length} message bits are not whole couples"
turbo_inputs_gives_the_connections_of = "turbo: \"inputs\" gives the connections of the couple's two bits"
turbo_the_interleaver_is_not_a = "turbo: the interleaver is not a permutation of {n} couples"
turbo_swap_has_flags_for_couples = "turbo: \"swap\" has {len_swap} flags for {n} couples"
turbo_couples_have_no_circulation_state = (
    "turbo: {n} couples have no circulation state (a multiple of the register's period)"
)
turbo_output_one_of = "turbo: output {o!r}: one of {streams}"
turbo_outputs_leaves_the_message_a = "turbo: \"outputs\" leaves the message (A, B) out"

# ---- code/types/expr.py

expr_code_k_need_1_its = "expr code: k={k}, need 1..{settings_expr_max_k} (its codebook has 2^k words)"
expr_code_two_messages_give_the = (
    "expr code: two messages give the same codeword (the bits do not determine the message)"
)

# ---- code/types/fsm.py

next_and_output_tables_differ = "next {nxt_shape} and output {out_shape} tables differ"
table_entries_out_of_range = "Table entries out of range"
bit_words_don_t_split_into = "{n}-bit words don't split into {b}-bit symbols"
symbols_give_levels_amplitudes_or_points = "symbols: give \"levels\" (amplitudes) or \"points\" ([re, im] pairs)"
levels_needed_for_bit_symbols = "{b} levels needed for {b_2}-bit symbols"
length_a_positive_number_of_bit = "length {length}: a positive number of {k}-bit input words"
some_state_can_t_be_reached = "Some state can't be reached"

# ---- code/types/interleave.py

forney_delays_one_per_branch_or = "forney: \"delays\" (one per branch), or \"I\" and \"M\", not both"
forney_needs_delays_one_per_branch = "forney: needs 'delays' (one per branch), or 'I' and 'M'"
forney_fill_is_random_or_left = "forney: fill is \"random\" or left out (zeros), not {fill!r}"
forney_delays_of_0_or_more = "forney: delays of 0 or more, one per branch, not {delays}"
forney_trim_is_true_or_a = "forney: trim is true or a number of symbols, 0 or more, not {trim!r}"
block_interleaver_needs_perm_or_length = "block interleaver: needs 'perm', or 'length' and 'cols'"
block_interleaver_pad_or_shift_not = "block interleaver: \"pad\" or \"shift\", not both"
map_from_or_to = "map {mapping!r}: 'from' or 'to'"
block_interleaver_pad_is_a_list = "block interleaver: \"pad\" is a list of bits, 0s and 1s"
block_interleaver_used_is_1_to = "block interleaver: \"used\" is 1 to {n} units, not {used}"
block_interleaver_period_with_shifts = "block interleaver: period {period} with {len_shift} shifts"

# ---- code/types/ira.py

n_k_is_not_a_multiple = "n-k={m} is not a multiple of the group size {group}"
table_rows_of_bits_do_not = "{len_table} table rows of {group} bits do not cover k={k}"
ira_the_two_parity_parts_of = (
    "ira: the two parity parts of {m1} and {m2} bits are not multiples of the group size {group}"
)
ira_table_rows_of_bits_do = (
    "ira: {len_table} table rows of {group} bits do not cover k={k} and the first {m1} parity bits"
)
ira_an_address_past_the_parity = "ira: an address {int_x_max} past the {m} parity bits"

# ---- code/types/layout.py

layout_give_message_and_parity_one = "layout {spec}: give \"message\" and \"parity\" (one of them may be \"rest\")"
layout_only_one_of_message_parity = "layout: only one of message / parity can be \"rest\""
layout_not_a_placement_of_the = (
    "layout: not a placement of the {n} codeword bits on {n} positions (repeated, missing or out of range)"
)
xor_bits_for_a_bit_word = "xor: {len_m} bits for a {n}-bit word"
give_one_of_head_and_tail = "{v_key}: give one of \"head\" and \"tail\" (a count), not {sorted_spec}"
is_a_count_of_0_bits = "{v_key}: {side} is a count of 0..{n} bits, not {c!r}"
puncture_positions_of_the_bit_codeword = "puncture: positions of the {n}-bit codeword ({n_2}..{n_3})"
puncture_a_position_is_listed_twice = "puncture: a position is listed twice"
repeat_positions_of_the_bit_codeword = "repeat: positions of the {n}-bit codeword ({n_2}..{n_3})"
send_a_list_or = "send {sorted_spec}: a list, or {{\"of\": a permutation, \"keep\": a, \"every\": b}}"
send_keep_of_every = "send: keep {keep} of every {every}"
shorten_of_message_bits = "shorten: {len_ends} of {k} message bits"
layout_shorten_of_message_bits = "shorten: {spec} of {k} message bits"
shorten_distinct_message_bits_0_not = "shorten: distinct message bits 0..{k}, not all of them"
shorten_a_reed_solomon_code_is = "shorten: a Reed-Solomon code is shortened in symbols, by its \"n\" and \"k\""
shorten_does_not_send_its_message = (
    "shorten: {type_code_name} does not send its message as the first {k} bits of its codeword, so a message bit "
    "cannot be left out"
)
append_codeword_bits_0_not = "append {j}: codeword bits 0..{n0_j}, not {e_tolist}"
puncture_a_shortened_bit_is_not = "puncture: a shortened bit is not sent already"
repeat_only_bits_that_are_sent = "repeat: only bits that are sent (not punctured or shortened ones)"
send_it_says_which_bits_are = (
    "send: it says which bits are sent and where, so no \"puncture\", \"repeat\" or \"layout\""
)
send_positions_of_the_bit_codeword = "send: positions of the {full}-bit codeword (0..{full_2})"
send_a_shortened_bit_is_not = "send: a shortened bit is not sent"
puncture_nothing_is_sent = "puncture: nothing is sent"
pad_a_count_of_bits_or = "pad: a count of bits, or {{\"bits\": n, \"value\": 0 or 1}}, not {pad}"
pad_a_count_of_bits_not = "pad: a count of bits, not {pad}"

# ---- code/types/ldpc.py

n_must_be_a_multiple_of = "n={n} must be a multiple of wr={wr}"
shifts_a_block_s_list_holds = "shifts {list_entry}: a block's list holds shifts of 0 and up ([] or -1 is a zero block)"
every_row_of_the_base_matrix = "every row of the base matrix has the same number of blocks"
ldpc_schedule_one_of = "ldpc: schedule {schedule!r}, one of {cls_schedules}"
ldpc_osd_feed_tries_a_word = "ldpc: osd \"feed\" tries a word twice, which needs a \"crc\" or a \"margin\" to say when"
ldpc_check_one_of = "ldpc: check {check!r}, one of {cls_checks}"
ldpc_needs_its_parity_checks_one = "ldpc: needs its parity checks, one of {join_map_repr}"
ldpc_needs_n_the_codeword_bits = "ldpc: needs 'n', the codeword bits of its 'table' or 'checks'"
ldpc_needs_k_the_message_bits = "ldpc: needs 'k', the message bits of its 'table'"
k_needs_systematic_head_tail_or = "k needs `systematic` (head, tail or positions), or neither"
message_positions_in_the_definition_do = "Message positions in the definition do not match the checks"
ldpc_message_positions_in_the_definition_do = "Message positions in the definition do not match k"
message_positions_are_not_an_information = "Message positions are not an information set of this code"

# ---- code/types/lifted_ldpc.py

lifted_ldpc_lifting_size_is_in = "lifted_ldpc: lifting size {z} is in none of the sets"
lifted_ldpc_the_core_at_z = "lifted_ldpc: the core at Z {z} is singular"
lifted_ldpc_k_is_more_than = "lifted_ldpc: K' {kp} is more than K = {k} (Z {z})"
lifted_ldpc_give_ncb_or_lbrm = "lifted_ldpc: give \"ncb\" or \"lbrm\", not both"
lifted_ldpc_a_transmission_is_soft = "lifted_ldpc: a transmission is {e} soft bits, not {len_llr}"

# ---- code/types/linear.py

parity_equations_for_parity_bits = "parity: {len_parity} equations for {n_k} parity bits"
parity_bit_message_bit_is_not = "parity bit {j}: message bit {i} is not one of 0..{k}"
linear_code_give_one_of_g = "linear code: give one of \"g\" (with \"h\"), \"p\" or \"parity\", not {forms_or_none}"

# ---- code/types/osd.py

osd_codewords_of_bits_at_most = "osd: codewords of {n} bits (at most {settings_osd_max_n})"
osd_is_not_a_linear_code = "osd: {type_enc_name} is not a linear code of {k} message bits"
osd_order = "osd: order {order}, 0..{max_order}"
osd_order_of_k_is_more = "osd: order {order} of k = {k} is more than {settings_osd_max_patterns} patterns a word"
osd_the_generator_has_rank_not = "osd: the generator has rank {len_piv}, not {k}"
osd_a_crc_of_bits_in = "osd: a CRC of {check_width} bits in a message of {k}"

# ---- code/types/permutation.py

lfsr_no_taps_for_address_bits = "lfsr: no taps for {bits} address bits (have {sorted_taps})"
lfsr_taps_of_a_register_of = "lfsr: taps {list_taps} of a register of {width} bits"
lfsr_wires_is_a_permutation_of = "lfsr: wires is a permutation of the register's {width} bits"
congruential_holes_are_left_out_of = "congruential: `holes` are left out of `keep`'s range"
congruential_the_modulus_is_under_n = "congruential: the modulus {m} is under n = {n}"
congruential_a_c_m_never_come = "congruential: a = {a}, c = {c}, m = {m} never come back under {n}"
congruential_values_in_less_the_holes = (
    "congruential: {len_values} values in {low}..{high} less the holes, not n = {n}"
)
congruential_a_c_m_give_of = "congruential: a = {a}, c = {c}, m = {m} give {len_got} of the {n} values kept"
inverse_n_for_a_permutation_of = "inverse: n = {n} for a permutation of {len_p}"
rotated_a_count_of_0_or = (
    "rotated: a count of 0 or more and a period within the {len_shift} shifts, not {count}, {period}"
)
rotated_n_for = "rotated: n = {n} for {len_out}"
row_multiply_a_table_of_a = "row_multiply: a table of a power of two entries, not {t}"
row_multiply_bits_a_row_reach = "row_multiply: {bits} bits a row reach {t_bits}, under n = {n}"
twist_n_is_not_rows_x = "twist: n = {n} is not rows x cols = {rows_cols}"
twist_one_start_per_column_not = "twist: one start per column ({cols}), not {len_t}"
concat_a_count_of_0_or = "concat: a count of 0 or more of the parts, not {count}"
concat_first_is_the_part_a = "concat: `first` is the part a `count` begins with"
concat_n_for_parts_of = "concat: n = {n} for parts of {at}"
zigzag_2_rails_or_more_and = (
    "zigzag: 2 rails or more and an offset within the cycle of 2 (rails - 1), not {rails}, {offset}"
)
rows_x_cols_of_1_or = "{kind}: rows x cols of 1 or more (and n their product), not {rows} x {cols}, n = {n}"
stepped_a_load_step_of_does = "stepped: a load step of {load_step} does not reach all {rows} rows"
compose_parts_of_one_length_n = "compose: parts of one length (n = {n}), not {len_q_for}"
arp_a_number_of_shifts_that = "arp: a number of shifts that divides n = {n}, not {len_shifts}"
welch_costas_n_1_is_prime = "welch_costas: n + 1 is prime, not {n}"
welch_costas_is_not_a_primitive = "welch_costas: {root} is not a primitive element modulo {n}"
takeshita_costello_n_a_power_of = (
    "takeshita_costello: n a power of two, k odd and under it, h from 0 under it, not {n}, {k}, {h}"
)
cyclic_n_of_1_or_more = "cyclic: n of 1 or more"
prime_matrix_no_rows_for_n = "prime_matrix: no rows for n = {n}"
prime_matrix_n_is_larger_than = "prime_matrix: n = {n} is larger than the primes allow"
prime_matrix_an_inter_row_pattern = "prime_matrix: an inter-row pattern is a permutation of the {r} rows"
triangular_n_is_a_triangle_number = "triangular: n is a triangle number m (m + 1)/2, not {n}"
s_random_a_spread_of = "s_random: a spread of 1 or more, and n over twice it, not {s} for n = {n}"
permutation_kind_one_of = "permutation kind {spec_get_kind!r}: one of {sorted_generators}"
permutation = "permutation {spec_kind}: {e}"
not_a_permutation_of_0_repeated = "Not a permutation of 0..{n} (repeated or missing positions)"

# ---- code/types/polar.py

polar_n_is_not_a_power = "polar: N {n} is not a power of 2"
polar_needs_distinct_frozen_positions_below = "polar ({n}, {k}): needs {n_k} distinct frozen positions below {n}"
polar_a_bit_crc_leaves_no = "polar ({n}, {k}): a {width}-bit CRC leaves no message"
polar_order_one_of_or_give = "polar: order {order!r}, one of {sorted_orders} (or give \"frozen\")"

# ---- code/types/polar_rm.py

polar_rm_the_input_interleaver_takes = "polar_rm: the input interleaver takes up to {len_p} bits, not {k}"
polar_rm_a_free_mask_is = "polar_rm: a free mask is the CRC's: it needs a crc"
polar_rm_k_needs_e_k = "polar_rm: K {k} needs E >= K and more than the {width} CRC bits"
polar_rm_minimum_weight_parity_bits = "polar_rm: {pcwm} minimum-weight parity bits of {pc_n}"
polar_rm_k_and_parity_bits = "polar_rm: K {k} and {pc_n} parity bits do not fit E {e}"
polar_rm_tables_names_the_sequence = (
    "polar_rm: \"tables\" names the \"sequence\", \"interleaver\" and \"subblock\" tables"
)

# ---- code/types/product.py

product_rows_and_cols_or_axes = "product: \"rows\" and \"cols\", or \"axes\""
product_axes_need_two_or_more = "product: {len_axes} axes, need two or more"
product_can_t_shorten_an_array = "product: can't shorten an array of {size} bits by {shorten}"
product_the_first_bits_of_the = (
    "product: the first {shorten} bits of the array are not all zero, so they can't be left out"
)
offset_bits_for_a_word_of = "offset: {len_raw} bits for a word of {n}"

# ---- code/types/rm.py

rm_needs_0_r_m_m = "RM({r}, {m}): needs 0 <= r <= m, m >= 1"

# ---- code/types/rs.py

rs_is_longer_than_gf = "RS({n}, {num}) is longer than GF(2^{m}) allows ({m_2})"
rs_fill_symbols_the_message_has = "RS({n}, {num}): fill {fill} symbols, the message has {num}"
rs_punctured_symbols_more_than_the = (
    "RS({n}, {num}): {len_punct} punctured symbols, more than the {nroots} parity symbols"
)
rs_dual_basis_needs_beta_the = "RS dual basis: needs \"beta\", the power of alpha whose powers it is the dual of"
rs_dual_basis_alpha_s_powers = "RS dual basis: alpha^{beta}'s powers are not a basis"
rs_basis_conventional_or_dual = "RS basis {basis!r}: conventional or dual"
erasures_lists_for_codewords = "erasures: {len_erasures} lists for {w} codewords"

# ---- code/types/rs_soft.py

rs_soft_decodes_a_reed_solomon = "rs_soft decodes a Reed-Solomon code, not {type_enc_name}"
rs_soft_trials_of_0_or = "rs_soft: trials of 0 or more, chase 0..{settings_rs_soft_max_chase}, factor above 0"

# ---- code/types/segmented.py

segmented_needs = "segmented: needs {k!r}"
segmented_is_not_a_block_code = "segmented: {ref} is not a block code"
segmented_payload_bits_in_words_of = "segmented: {length} payload bits in {words} words of {k}"
segmented_payload_bits_leave_a_word = "segmented: {length} payload bits leave a word of {words} with none"
segmented_bits_to_shorten_the_shorten = "segmented: {cut} bits to shorten, the \"shorten\" order lists {len_shorten}"
segmented_bits_to_puncture_the_puncture = (
    "segmented: {more_i} bits to puncture, the \"puncture\" order gives {len_punct}"
)
segmented_bits_to_repeat_the_repeat = "segmented: {more_i} bits to repeat, the \"repeat\" order gives none"
segmented_is_an_order_of_distinct = "segmented: \"{what}\" is an order of distinct positions 0..{top}"

# ---- code/types/sequential.py

sequential_a_tail_biting_code_has = (
    "sequential: a tail-biting code has no known start, termination \"zero\" or \"truncated\""
)
sequential_constraint_length_2 = "sequential: constraint length {k}, 2..64"
sequential_rate_1_at_most = "sequential: rate 1/{n}, at most 1/{settings_sequential_max_outputs}"
sequential_a_block_of_a_punctured = (
    "sequential: a block of a punctured code says which positions it does not send (layout)"
)
sequential_nodes_expansions_per_message_bit = "sequential: nodes (expansions per message bit) of 1 or more"

# ---- code/types/syndrome.py

syndrome_table_needs_2_entries_too = (
    "Syndrome table needs 2^{r} entries: too many (limit 2^{settings_syndrome_max_check_bits})"
)
t_too_many_error_patterns_of = "t={t}: too many error patterns of weight {w} in {n} bits"
k_too_many_codewords_to_find = "k={k}: too many codewords to find the minimum distance, give t"

# ---- code/types/trellis.py

trellis_next_states_are_s_m = "Trellis: next states are (S, M) or (P, S, M), not {shape_next_state}"
trellis_a_next_state_is_out = "Trellis: a next state is out of range"
trellis_labels_for_branches = "Trellis: labels {label_shape} for branches {nxt_shape}"
trellis_a_label_is_out_of = "Trellis: a label is out of range"
recursive_an_input_s_connections_are = (
    "recursive: an input's connections are {m} flags, one in front of each register stage"
)
syndrome_trellis_needs_2_states_too = (
    "Syndrome trellis needs 2^{m} states: too many (limit 2^{settings_trellis_max_state_bits})"
)
siso_x_is_words_steps_values = "siso: x is (words, steps, values), not {x_shape}"
siso_metric_dot_or_distance = "siso: metric {metric!r}: \"dot\" or \"distance\""
siso_branch_metrics_are_words_steps = (
    "siso: branch metrics are (words, steps, {tr_c} labels) real values, not {x_shape}"
)
siso_table_for_labels_of_values = "siso: table {tab_shape} for {tr_c} labels of {x_shape} values"
siso_prior_is_not = "siso: prior is {w_t_tr}, not {pri_shape}"
siso_circular_over_1_steps_not = "siso: circular over 1 .. {t} steps, not {wrap}"
siso_a_circular_block_of_steps = "siso: a circular block of {t} steps over a trellis of period {tr_p}"
siso_state_of = "siso: {name} state {v} of {s}"
siso_metrics_are_or_not = "siso: {name} metrics are ({s},) or ({w}, {s}), not {out_shape}"

# ---- code/types/turbo.py

qpp_is_not_a_permutation_of = "QPP ({f1}, {f2}) is not a permutation of {k}"
turbo_no_interleaver_for_block_size = (
    "turbo: no interleaver for block size {k} (\"interleave\", \"qpp\" or \"qpp_table\")"
)
turbo_tail_says_where_the = "turbo: \"tail\" says where the 12 tail bits go: three lists of four \"<output>:<step>\""
turbo_the_three_stream_layout_needs = "turbo: the three-stream layout needs constraint length 4"
turbo_turbo_the_interleaver_is_not_a = "turbo: the interleaver is not a permutation of {length}"
turbo_tail_is_three_lists_of = "turbo: \"tail\" is three lists of four entries"
turbo_tail_output_step_once_each = (
    "turbo: tail {entry!r}: \"<output>:<step>\", once each, an output of {sorted_names} and a step 0..2"
)
turbo_turbo_the_interleaver_is_not_a_2 = "turbo: the interleaver is not a permutation of {kb}"
turbo_output_names_no_forward_polynomial = "turbo: output {o!r} names no forward polynomial"
turbo_tail_output_step_an_output = (
    "turbo: tail {entry!r}: \"<output>:<step>\", an output of {sorted_names} and a tail step 0..{m}"
)

# ---- code/types/uep.py

uep_termination_zero_or_tailbiting_not = "uep: termination \"zero\" or \"tailbiting\", not {termination!r}"
uep_no_puncture_pattern_have = "uep: no puncture pattern {p!r} (have {sorted_patterns_or})"
uep_a_puncture_pattern_is_rows = "uep: a puncture pattern is {n} rows, one per generator, sending something"
uep_no_part_with_coded_bits = "uep: no part with coded bits"
uep_a_tail_biting_code_has = "uep: a tail-biting code has no tail"
uep_a_tail_pattern_covers_the = "uep: a tail pattern covers the {k} tail steps"
uep_no_tail_pattern_sends_the = "uep: no tail pattern sends the {left} bits left of {coded}"
uep_a_part_of_bits_is = "uep: a part of {coded} bits is not whole periods of {ones}"
uep_a_last_part_of_bits = "uep: a last part of {coded} bits holds no more than the tail"
uep_the_parts_and_the_tail = "uep: the parts and the tail do not add up"

# ---- code/words.py

give_the_parity_as_poly_or = "{name}: give the parity as \"poly\" or as \"parity\" lists, one of them"
is_not_a_data_bit_d1 = "{name}: {t} is not a data bit (d1..d{k})"
s_1_to_62_parity_bits_not = "{name}: 1 to 62 parity bits, not {r}"
invert_names_a_bit_of_the = "{name}: invert names a bit of the word before (\"p30\"), not {invert!r}"
bits_of_the_word_before_are = "{name}: bits of the word before are p1..p{n}"
an_offset_is_a_value_a = "{name}: an offset is a value, a list, or {{\"values\": [...], \"by\": [word, bit]}}"
offset_words_have_bits = "{name}: offset words have {r} bits"
by_names_an_earlier_word_of = (
    "{name}: \"by\" names an earlier word of the cycle and one of its data bits, and picks of two values"
)
solve_is = "{name}: solve is {{\"words\", \"cycle\", \"bits\": [\"dN\", ...], \"zero\": [\"pN\", ...]}}"
solve_s_bits_are_data_bits = "{name}: solve's bits are data bits d1..d{k}, not {t!r}"
solve_zeroes_parity_bits_p_p = "{name}: solve zeroes parity bits p{k}..p{n}, not {t!r}"
solve_s_bits_do_not_set = "{name}: solve's bits do not set its parity bits (as many of each, independent)"
solve_s_words_are_0_of = "{name}: solve's words are 0..{cycle} of its cycle"
a_parity_term_is_dn_or = "{name}: a parity term is \"dN\" or \"pN\", not {t!r}"
a_words_code_needs_k_its = "{name}: a words code needs \"k\", its data bits"
bits_not_whole_words_of = "{len_d} bits: not whole words of {k}"
words_a_words_code_has_no = "words {name}: a words code has no other decoder"
coding = "Coding"
decoding = "Decoding"
scrambling = "Scrambling"
descrambling = "Descrambling"

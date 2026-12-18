"""Strings of the link package (rpps._strings)"""

# ---- link/bytestuff.py

byte_stuffing_the_flag_and_the = "byte stuffing: the flag and the escape byte must both be escaped"

# ---- link/capture.py

linktype_unknown_keys = "linktype {name}: unknown keys {sorted_kw}"
no_conversion_between_link_types_and = (
    "no conversion between link types {src_name} and {dst_name} (a link type's \"from\" says one)"
)
exported_pdu_no_end_tag = "exported PDU: no end tag"
linktype_find_needs_find = "{where}: \"linktype\": \"find\" needs \"find\": {{\"in\": [link types], \"max\": bytes}}"
include_takes_not = "{where}: include takes {list_parts}, not {bad}"
a_transform_is_one_of_got = "{where}: a transform is one of {list_transforms}, got {t}"
no_pseudo_header_have = "{where}: no pseudo-header {t_header!r}; have {sorted_headers}"
no_restore_have = "{where}: no restore {t_restore!r}; have {sorted_restores}"
transform = "{w}: transform {t}"
the_packet_s_fcs_does_not = "{w}: the packet's FCS ({t_fcs}) does not check out"

# ---- link/check.py

a_transform_is_a_name_or = "{name}: a transform is a name or {{\"op\": name, ...}}, not {spec!r}"
no_transform_have_rp_link_check = (
    "{name}: no transform {op!r} (have {sorted_transforms}; rp.link.check.register adds one)"
)
output_is_one_of = "{name}: output {o!r} is one of {outputs}"
bits_a_part_with_byte_transforms = "{len_bits} bits: a part with byte transforms or \"previous\" needs whole bytes"
a_composite_check_needs_parts = "{name}: a composite check needs parts"
xor_combines_parts_of_one_width = "{name}: xor combines parts of one width, have {p_width_for}"
previous_covers_earlier_fields_the_first = "{name}: \"previous\" covers earlier fields: the first part has none"
previous_covers_fields_as_sent_which = (
    "{name}: \"previous\" covers fields as sent, which only concat has, not {combine}"
)
previous_covers_earlier_fields_in_whole = (
    "{name}: \"previous\" covers earlier fields in whole bytes, not widths {q_width_for}"
)
composite_check_fails_its_check_value = "{name}: composite check fails its check value: {compute_b:#x} != {check:#x}"
bits_shorter_than_the_bit_check = "{len_bits} bits: shorter than the {width}-bit check"

# ---- link/checksum.py

taps_go_with_the_parity_algorithm = "{name}: taps go with the parity algorithm, and only with it"
parity_taps_are_lists_of_message = "{name}: parity taps are lists of message bit positions, one per check bit"
poly_and_key_go_with_the = "{name}: poly and key go with the lfsr algorithm, which needs both"
an_lfsr_digest_is_1_to = "{name}: an lfsr digest is 1 to 32 bits wide, shifting right or left"
fletcher_is_16_or_32_bits = "{name}: Fletcher is 16 or 32 bits wide, not {width}"
width_and_word_are_8 = "{name}: width and word are 8, 16 or 32 bits"
endian_and_order_are_big_or = "{name}: endian and order are big or little"
a_modulus_goes_with_sum_or = "{name}: a modulus goes with sum or fletcher, not {algorithm}"
the_modulus_is_2_to_not = "{name}: the modulus is 2 to {top}, not {modulus}"
digits_is_hex_for_a_checksum = (
    "{name}: digits is \"hex\", for a checksum of whole bytes, not {digits!r} with {algorithm} of {width} bits"
)
checksum_fails_its_check_value = "{name}: checksum fails its check value: {compute_b:#x} != {check:#x}"
bits_a_checksum_is_over_whole = "{len_bits} bits: a checksum is over whole bytes"
bits_shorter_than_the_bit_checksum = "{len_bits} bits: shorter than the {width}-bit checksum"

# ---- link/compression.py

compression_given_may_not_name_frame = "compression {name}: given may not name frame, length, lost or reset"
compression_no_parameter_given = "compression {name}: no parameter {sorted_unknown} (given: {sorted_values})"

# ---- link/context.py

invalid = "invalid"
compression_needs = "compression {name}: needs {k!r}"
compression_a_header_field_takes_name = "compression {name}: a header field takes name, at and bits, not {f}"
compression_two_header_fields_are_named = "compression {name}: two header fields are named {f_name!r}"
compression_type_takes_if_and_full = (
    "compression {name}: type {k!r} takes if, and full or items (with {sorted_type_keys})"
)
compression_type_full_takes_cid_and = "compression {name}: type {k!r}: full takes cid, and {sorted_full_keys_cid}"
compression_type_a_prefix_is_fields = (
    "compression {name}: type {k!r}: a prefix is fields of name, bits and tx, whole bytes together"
)
compression_type_cid_takes_bits_read = (
    "compression {name}: type {k!r}: cid takes bits (read from the packet) or a value (given)"
)
compression_type_a_built_header_has = (
    "compression {name}: type {k!r}: a built header has a fixed length: no bytes items"
)
compression_bad_item_bytes_takes_from = "compression {name}: bad item {item}: bytes takes [from, to], size and if"
compression_bad_item = "compression {name}: bad item {item}"
compression_item_no_header_field = "compression {name}: item {item}: no header field {item_field!r}"
compression_item_no_code = "compression {name}: item {item}: no code {item_code!r}"
compression_lead_takes_name_if_bits = "compression {name}: lead takes name, if, bits (whole bytes), tx and tx_if"
compression_tx_needs = "compression {name}: tx needs {k!r}"
compression_tx_names_a_full_type = "compression {name}: tx names a full type and a compressed type"
takes_packets_and_clock_with_after = "{where}: takes \"packets\", and \"clock\" with \"after\", not {r!r}"
clock_is_a_value_under_given = "{where}: clock {r_clock!r} is a value under \"given\" ({sorted_values})"
compression_header_field_expressions_already_have = (
    "compression {name}: header field {n!r}: expressions already have {n!r} ({join_sorted_reserved}, and names "
    "starting {join_reserved_starts}); rename the field"
)
compression_header_field_is_also_expressions = (
    "compression {name}: header field {n!r} is also {others_n}: expressions would see that and not the field; "
    "rename one"
)
check = "check"
context_id = "context id"
tossed = "tossed"
no_context = "no context"
sequence = "sequence"
compression_the_definition_has_no_tx = "compression {name}: the definition has no \"tx\": it only decompresses"

# ---- link/counted.py

frame_burst_needs = "frame \"burst\" needs {e}"
a_burst_holds_1_to_bits = "a burst holds 1 to {width} bits, not {n}"

# ---- link/crc.py

crc_width_need_1_to = "CRC width {width}: need 1 to 64 bits"
crc_keep_1_to_the_width = "CRC keep {keep}: 1 to the width, {width}"
crc_definition_fails_its_check_value = "CRC definition fails its check value: {compute_b:#x} != {check:#x}"
bits_shorter_than_the_bit_crc = "{len_bits} bits: shorter than the {width}-bit CRC"

# ---- link/delimited.py

link_delimited_order_is_msb_or = "link delimited {name}: order is msb or lsb, skip 0 or more, align 1 or more"
link_delimited_needs_length_and_a = (
    "link delimited {name}: needs \"length\" and a \"delimiter\" with \"fields\" (takes {sorted_delimiter_keys})"
)
link_delimited_a_delimiter_s_fields = "link delimited {name}: a delimiter's fields have fixed sizes"
link_delimited_a_record_of_whole = (
    "link delimited {name}: a record of whole bytes, its length a field's name to transmit (not {length!r}, "
    "{len_sent} bits)"
)
link_delimited_the_delimiter_built_doesn = (
    "link delimited {name}: the delimiter built doesn't match {match!r}: give its fields a \"default\""
)

# ---- link/encap.py

unknown_encapsulation_type_in_have_crc = (
    "Unknown encapsulation type {t!r} in {name}: have crc, composite, checksum, hdlc, bytes"
)
crc_part_needs_a_crc_a = "crc {name}: part {i} needs a \"crc\" (a config/crc name)"
crc_part_has_no_key_have = "crc {name}: part {i} has no key {unknown!r} (have {sorted_part_keys})"
crc_part_previous_is_true_or = "crc {name}: part {i}: \"previous\" is true or false, not {p_previous!r}"

# ---- link/encapsulation.py

encapsulation_needs = "encapsulation {name}: needs {missing}"
encapsulation_the_header_is_whole_bytes = (
    "encapsulation {name}: the header is whole bytes, one field of them the \"length\""
)
encapsulation_keep_names_not_a_pdu = "encapsulation {spec_name}: \"keep\" names {sorted_unknown}, not a PDU's field"
encapsulation_transmitting_is_pack_pdus_size = (
    "encapsulation {spec_name}: transmitting is `pack(pdus, size)` (packets fill each frame)"
)
encapsulation_a_pdu_over_bytes_with = "encapsulation {spec_name}: a PDU over {spec_longest} bytes with its fields"
encapsulation_a_pdu_that_does_not = (
    "encapsulation {spec_name}: a PDU that does not fit a frame, and no \"check\" to fragment"
)

# ---- link/fields.py

a_field_needs_a_name_and = "{name}: a field needs a name and takes {sorted_keys}; got {f}"
field_an_align_field_takes_a = "{name}: field {f_name}: an align field takes a whole number of bits (and if)"
field_a_value_field_takes_its = "{name}: field {f_name}: a value field takes its expression (and if)"
field_pick_is_a_repeated_group = (
    "{name}: field {f_name}: \"pick\" is a repeated group's, {{\"match\": {{field: value}}, \"prefix\": text}}"
)
field_a_sized_group_bytes_repeats = (
    "{name}: field {f_name}: a sized group (bytes) repeats only as \"*\" (to fill them)"
)
field_type_is_bytes_or_text = "{name}: field {f_name}: type is {join_integers}, bytes or text, not {kind!r}"
field_needs_bits = "{name}: field {f_name} needs 'bits'"
field_takes_no_scale_offset_or = "{name}: field {f_name} ({kind}) takes no scale, offset or enum"
field_encoding_ascii_or_prefixed_is = "{name}: field {f_name}: encoding (ascii or prefixed) is a text field's"
field_needs_bytes = "{name}: field {f_name} ({kind}) needs 'bytes'"
field_order_is_msb_or_lsb = "{name}: field {f_name}: order is msb or lsb"
repeats_without_reading_any_bits = "{name}: {name_2} repeats without reading any bits"
is_bits_long = "{name}: {name_2} is {n} bits long"
a_schema_with_from_positions_is = "{name}: a schema with 'from' positions is read only"
is_bits_more_than_its_bytes = "{name}: {name_2} is {len_bits} bits, more than its {nb} bytes"
has_no_value_named = "{name}: {name_2} has no value named {v_key!r} ({sorted_back})"
is_bits_given = "{name}: {name_2} is {n} bits, given {len_seq}"
field_group_is_not_one_of = "{name}: field {f_get_name}: group {g!r} is not one of {sorted_groups} (or fields too)"
group_contains_itself = "{name}: group {g!r} contains itself"

# ---- link/hdlc.py

hdlc_training_is_a_string_of = "HDLC: training is a string of 0s and 1s, not {training!r}"

# ---- link/header.py

header_crc_is_a_crc_name = "header {name}: crc is a crc name or {{\"crc\": ..., \"args\": {{...}}}}, not {crc}"
header_fcs_is_a_crc_name = (
    "header {name}: fcs is a crc name or {{\"crc\": ..., \"args\": ..., \"if\": ..., \"over\": \"frame\" | "
    "\"payload\", \"mask\": bits or a number, \"free\": a field name, \"valid\": an expression, \"with\": {name: "
    "number it may use}}}, not {fcs}"
)
header_fcs_free_names_the_field = (
    "header {name}: fcs \"free\" names the field the mask is read into (and takes no \"mask\")"
)
header_fcs_valid_says_when_a = "header {name}: fcs \"valid\" says when a free mask is plausible: it needs \"free\""
header_fcs_sent_is_a_check = (
    "header {name}: fcs \"sent\" is a check over a whitened payload alone: it needs \"over\": \"payload\" and "
    "`whiten`"
)
header_fcs_select_picks_payload_bits = (
    "header {name}: fcs \"select\" picks payload bits: it needs \"over\": \"payload\" and no \"skip\""
)
header_fcs_select_is_a_list = "header {name}: fcs \"select\" is a list of payload bit positions, 0 or more"
header_fcs_skip_is_a_count = (
    "header {name}: fcs \"skip\" is a count of payload bits, for a check \"over\": \"payload\""
)
header_a_framed_header_s_fcs = "header {name}: a framed header's FCS is on every frame"
header_the_fcs_mask_is_bits = "header {name}: the fcs mask is {w} bits (as long as the check), not {len_bits}"
header_a_payload_ended_by_a = (
    "header {name}: a payload ended by a unit is {{\"until\": an expression over c, \"max\": units, \"unit\": "
    "bits, \"end\": c, \"parity\": \"odd\" | \"even\"}}, not {payload}"
)
header_a_payload_s_units_are = (
    "header {name}: a payload's units are 1 to 16 bits (a parity bit more), not {until_unit}"
)
header_header_a_payload_ended_by_a = (
    "header {name}: a payload ended by a unit is not framed or whitened, its units bytes when sent least "
    "significant bit first"
)
header_blocks_is_not = (
    "header {name}: blocks is {{\"crc\": a crc name, \"bytes\": [block sizes], \"header\": bool}}, not {blocks}"
)
header_blocks_header_puts_the_fields = (
    "header {name}: blocks \"header\" puts the fields under the first block's CRC: it takes no `crc`"
)
header_blocks_need_a_payload_length = (
    "header {name}: blocks need a `payload` length on the wire, and take no fcs, whiten, framed, payload_order or "
    "units"
)
header_a_payload_of_bits_makes = (
    "header {name}: a payload of {nbits} bits makes {f_name} {v_f_name}, more than its {w} bits hold"
)
header_a_payload_of_bits_is = "header {name}: a payload of {len_x} bits is not whole units of {u_unit}"
header_a_payload_ends_at_its = "header {name}: a payload ends at its last unit, not before (unit {ends_index_true})"
header_a_payload_ends_with_a = "header {name}: a payload ends with a unit `until` holds for (no \"end\" to add)"
header_a_payload_of_units_more = "header {name}: a payload of {len_units} units, more than its {u_max}"
header_fcs_select_reaches_payload_bit = (
    "header {name}: fcs select reaches payload bit {int_fcs_select_max} of {len_payload}"
)
link_header_publish_is_failed_and = "link header {name}: publish is \"failed\" and \"payload\", not {sorted_what}"
link_header_publish_payload_is_for = (
    "link header {name}: publish \"payload\" is for a header with payload_fields or an fcs"
)
link_header_publish_uses_the_name = "link header {name}: publish uses the name \"ok\", which is one of its fields"
header_a_frame_of_bits_has = (
    "header {name}: a frame of {length} bits has no room for a payload of {len_payload} (what a header holds "
    "itself is its fields)"
)
header_needs_fields = "header {name}: needs 'fields'"
header_failed_keep_is_for_a = (
    "header {name}: failed \"keep\" is for a payload of a said length with no check of its own"
)
header_postamble_is_not = "header {name}: postamble is {{\"word\": ..., \"bits\": n}}, not {post}"
header_length_is_the_frame_length = "header {name}: `length` is the frame length of a framed header (\"framed\": true)"

# ---- link/kernels.py

a_row_of_bits_holds_more = "{name}: a row of {l} bits holds more than one frame of {length}"
frames_of_one_batch_gave_different = "{name}: frames of one batch gave different lengths {sorted_set_lengths}"

# ---- link/packets.py

a_filler_packet_s_head_is = (
    "a filler packet's head is hexadecimal (\"0x471FFF10\") within its {bits} bits, not {head!r}"
)
link_standing_are_not_params = "link {kind} {name}: standing {sorted_standing_set} are not params ({params})"
link_defaults_are_not_params = "link {kind} {name}: defaults {sorted_set_defaults} are not params ({params})"
link_no_parameter_params = "link {kind} {name}: no parameter {sorted_unknown} (params: {params})"
link_packets_needs_pointer_and_length = "link packets {name}: needs \"pointer\" and \"length\", or \"cuts\""
link_packets_check_is_of_the = (
    "link packets {name}: \"check\" is of the pieces \"cuts\" makes (a packet that crosses frames has a "
    "\"carried_check\")"
)
link_packets_with_cuts_it_takes = "link packets {name}: with \"cuts\" it takes no {bad}"
link_packets_cuts_is_a_list = "link packets {name}: cuts is a list of offsets"
link_packets_a_cut_is_an = (
    "link packets {name}: a cut is an expression, or {{\"list\": name, \"at\": e, \"if\": e}}, not {c}"
)
link_packets_a_packet_s_header = "link packets {name}: a packet's header has fields of fixed size"
link_packets_prefix_is_whole_bytes = (
    "link packets {name}: prefix is whole bytes in hexadecimal (\"0x47\"), not {prefix!r}"
)
link_packets_insert_takes_count_bits = (
    "link packets {name}: insert takes count, bits, head and fill (needs count and bits), not {sorted_bad}"
)
link_packets_pad_is_fields_fill = (
    "link packets {name}: pad is {{\"fields\": {{name: expression}}, \"fill\": byte}}, not {pad}"
)
link_packets_transmitting_packets_cut_at = "link packets {name}: transmitting packets cut at offsets is not built"
link_packets_frame_fields_built_bits = (
    "link packets {name}: frame_fields built {len_bits} bits, not the {ff} of the frame's values"
)
link_packets_transmitting_needs_a_channel = "link packets {name}: transmitting needs a channel ({channel} is {ch})"
link_packets_a_frame_to_fill = "link packets {name}: a frame to fill, and no \"pad\" to fill it with"
link_packets_transmitting_a_frame_that = (
    "link packets {name}: transmitting a frame that carries no packets ({active} fails over {scalars_vals})"
)
link_packets_a_stream_sent_carries = (
    "link packets {name}: a stream sent carries one channel ({channel}: {st_channel}, then {ch})"
)
link_packets_a_packet_to_send = "link packets {name}: a packet to send is {n} bits long by its header"
link_packets_transmitting_a_trailer_is = "link packets {name}: transmitting a trailer is not built"

# ---- link/payload.py

compression_wrap_is_raw_zlib_or = "compression {name}: wrap is raw, zlib or gzip, window 9 to 15"
compression_flush_is_sync_or_finish = "compression {name}: flush is sync or finish (a history needs sync)"
compression_a_history_takes_uncompressed_packets = (
    "compression: a history takes uncompressed packets only with \"wrap\": \"raw\""
)
compression_raw_takes_if_start_history = "compression {name}: raw takes if, start, history_from and history"
compression_a_check_is_at_the = "compression {name}: a check is at the start or the end"

# ---- link/reassemble.py

a_unit_is_a_positive_number = "{where}: a unit is a positive number of bits"
data_takes_from_and_bits_not = "{where}: data takes from and bits, not {sorted_set_data}"
segments_are_told_by_both_index = "{where}: segments are told by both \"index\" and \"segments\""
a_message_is_told_by_index = "{where}: a message is told by index and segments, or by flags, not both ({flags})"
needs_a_way_to_tell_messages = (
    "{where}: needs a way to tell messages apart: first, last, end or length, or index and segments"
)
resync_passes_fragments_over_from_a = (
    "{where}: resync passes fragments over from a skipped count to the next last: it needs count and last"
)
order_of_segments_with_index_is = "{where}: order (of segments, with index) is \"rising\" or \"any\""
tx_takes_not = "{where}: \"tx\" takes {sorted_tx_keys}, not {sorted_set_tx}"
tx_frames_gives_each_fragment_a = (
    "{where}: \"tx\" \"frames\" gives each fragment a frame of its own: not with unit, cycle or fill"
)
tx_cycle_sends_segments_round_and = (
    "{where}: \"tx\" \"cycle\" sends segments round and round: it needs index and segments"
)
tx_fill_is_fields_or_not = "{where}: \"tx\" \"fill\" is {{\"fields\": {{...}}}} or {{\"word\", \"bits\"}}, not {fill}"
tx_frame_counts_units_give_the = "{where}: \"tx\" \"frame\" counts units: give the unit"
link_reassemble_a_message_of_bits = (
    "link reassemble {name}: a message of {len_st_buf} bits, more than the {whole} its segments hold"
)
link_reassemble_a_frame_of_units = "link reassemble {name}: a frame of {per} units given {st_slot_at}"
link_reassemble_no_slot_holds_place = "link reassemble {name}: no slot holds \"place\" {place}"
transmitting_needs_tx_fill_the_fields = (
    "{where}: transmitting needs \"tx\" \"fill\": the fields of a fragment where none is"
)
tx_fill_is_not_an_end = "{where}: \"tx\" \"fill\" {fill} is not an end ({end})"
link_reassemble_a_fragment_of_bits = (
    "link reassemble {name}: a fragment of {len_frag} bits, more than the unit's {unit}"
)
tx_split_data_bits_a_fragment = "{where}: \"tx\" \"split\" (data bits a fragment carries) is needed to transmit"
fragment_of_carries_bits_by_its = "{where}: fragment {i} of {n} carries {want} bits by its fields, given {len_part}"
fragment_of_its_fields_tx_say = (
    "{where}: fragment {i} of {n}: its fields' \"tx\" say index {index} and segments {segments} otherwise"
)
fragment_of_its_fields_tx_make = "{where}: fragment {i} of {n}: its fields' \"tx\" make {flag} ({expr}) {not_when}"

# ---- link/serial.py

is_ambiguous = "{ref} is ambiguous: {f_k_rest}"
no_link_definition_give_kind_name = (
    "{ref}: no link definition (give <kind>/<name>, kind one of {kinds}){config_hint_ref}"
)

# ---- link/text.py

a_code_is_a_string_of = "{where}: a code is a string of 0 and 1, not {code!r}"
needs_codes = "{where}: needs \"codes\""
fold_is_upper_or_lower = "{where}: fold is upper or lower"
start_is_one_of_the_shifts = "{where}: start is one of the shifts {shifts}"
gap_is_of_a_code_with = "{where}: gap is {{\"zeros\", \"min\", \"text\"}}, of a code with a separator"
a_text_or_one_per_shift = "{where}: {code}: a text, or one per shift ({n})"
is_not_bits = "{where}: {code} is not {width} bits"
is_a_shift_code = "{where}: {code} is a shift code"
with_a_separator_a_code_starts = (
    "{where}: {code}: with a separator a code starts and ends with 1 and holds no {separator} zeros in a row"
)
without_a_separator_no_code_may = "{where}: without a separator no code may start another"
text_max_is_1_or_more = "text: max is 1 or more characters"
text_no_code_for = "text {a_name}: no code for {c!r}"

# ---- link/trailer.py

link_trailer_needs_bits_and_trailer = "link trailer {name}: needs \"bits\" and \"trailer\""
link_trailer_the_header_is_fields = (
    "link trailer {name}: the header is fields of fixed size within the packet's {bits} bits"
)

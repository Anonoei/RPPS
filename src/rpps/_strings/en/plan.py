"""Strings of the plan package (rpps._strings)"""

# ---- plan/__init__.py

frame_type_tx_type_is_not = "frame type {id}: tx type {tx} is not in the plan's tx types"
frame_type_its_sections_need_more = (
    "frame type {id}: its sections need more than its {len_grid} carriers x {time_units} BTUs"
)
plan_hop_needs_channels_and_a = "plan hop: needs channels and a carrier expression"
plan = "plan {name}: {what}"
plan_is_a_number_not = "plan {name}: {what} is a number, not {v!r}"
plan_frame_type_needs_btu = "plan {name}: frame type {k} needs btu.{need}"
plan_frame_type_places_slots_at = "plan {name}: frame type {k} places slots at {missing}, not on its grid {grid}"
plan_sequence_names_frame_type_not = "plan {name}: sequence {k} names frame type {f_type}, not one of {sorted_fts}"
plan_a_hop_takes_channels_carrier = "plan {name}: a hop takes channels, carrier and params, not {sorted_set_h}"
plan_is_a_plan_builder_rp = "plan {name} is a plan builder: rp.plan.builder({name!r})"
plan_is_a_plan_not_a = "plan {name} is a plan, not a builder: rp.plan.load({name!r})"

# ---- plan/air.py

plan_builder_tables_needs = "plan builder {name}: tables needs {need!r}"
plan_builder_sections_are_not = "plan builder {name}: sections are {sections}, not {sorted_bad}"
plan_builder_section_reads_table_not = (
    "plan builder {name}: section {k} reads table {s_get_table!r}, not one of {sorted_t_ids}"
)
plan_builder_section_needs_each_the = "plan builder {name}: section {k} needs 'each' (the table's list of its entries)"
plan_builder_no_clock_reference = "plan builder {name}: no clock reference"
plan_builder_section_s_rx_gives = "plan builder {name}: section {v_key}'s rx gives no 'id'"
plan_builder_has_no_list = "plan builder {name}: {s_table} has no list {t_each!r}"

# ---- plan/follow.py

takes_not = "{where} takes {join_sorted_keys}, not {join_bad}"
needs = "{where} needs {need!r}"
needs_when_another_link_says_who = (
    "{where} needs 'when' (another link says who sends) or 'reserve' (the senders do), one of them"
)
count_takes_else_may_be_left = (
    "{where}: \"count\" takes {join_sorted_count} (else may be left out), not {join_sorted_c}"
)
a_reserve_rule_takes_not = "{where}: a reserve rule takes {join_sorted_rule}, not {join_bad}"
a_reserve_rule_needs_after_the = (
    "{where}: a reserve rule needs 'after', the slots from the message's to the reserved one"
)
plan_builder_the_message_at_sample = (
    "plan builder {name}: the {m_kind} message at sample {m_sample} has no frame start (Message.start): messages "
    "saved by an older version, or of another profile"
)

# ---- plan/periodic.py

plan_a_rule_is_not = "plan {name}: a rule is {{\"branch\", \"only\", \"fields\", \"data\" (with a branch)}}, not {r!r}"

"""Strings of the parallel package (rpps._strings)"""

# ---- parallel/channels.py

take_channels_whose_every_step_runs = "take: channels whose every step runs on the device"
take_the_two_are_not_at = "take: the two are not at the same counters"
rows_on_the_device_for_a = "rows on the device: for a receiver with device steps, {block} samples at most"
channels_of_samples_channels_n_not = "{channels} channels of samples (channels, n), not {samples_shape}"
these_streams_ended_with_flush_true = "these streams ended with flush=True: reset() before the next ones"

# ---- parallel/executor.py

a_worker_gives_one_result_per = "a worker gives one Result per frame, in the order given"
no_executor_have = "no executor {executor!r}, have {sorted_kinds}"

# ---- parallel/kernel.py

frames_of_one_batch_gave_different = "{name}: frames of one batch gave different lengths {sorted_len_a}"

# ---- parallel/plan.py

step_cannot_be_controlled_on_it = "step {st_id!r} cannot be controlled on {k!r} (it takes {sorted_st_controls})"

# ---- parallel/runner.py

a_gpu_runs_in_this_process = "a GPU runs in this process: use the inline or thread executor"
a_parallel_region_is_a_receive = "a parallel region is a receive-side thing"
a_parallel_region_does_not_carry = (
    "a parallel region does not carry per-symbol weights (Data.weights): run it without parallel"
)

# ---- parallel/scheduler.py

frames_come_in_order_expected_seq = "frames come in order: expected seq {seen}, got {frame_seq}"

# ---- parallel/worker.py

a_batch_holds_frames_of_one = "a batch holds frames of one key, got {len_keys}"

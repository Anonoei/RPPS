"""Strings of the source package (rpps._strings)"""

# ---- source/bits.py

complex_values_are_symbols_or_samples = "{path}: complex values are symbols or samples, not bits"
bits_are_0_and = "{path}: bits are 0 and 1"
not_one_bit_a_byte_format = "{path}: not one bit a byte (--format bytes for packed ones)"
format_bits_bytes_or_npy = "format {format!r}: bits, bytes or npy"

# ---- source/formats.py

filename_match_is_not_a_regular = "filename {name}: \"match\" is not a regular expression: {e}"
filename_match_has_groups_a_name = "filename {name}: \"match\" has groups {sorted_unknown}: a name says Fs, cf or fmt"
filename_read_from_not_a_number = "filename {name}: {k} read {v!r} from {filename!r}, not a number"
unknown_format_have = "Unknown format {fmt!r}, have {ls}"

# ---- source/latest.py

latest_1_sample_or_more_not = "Latest: 1 sample or more, not {count}"

# ---- source/pcap.py

pipe_named_pipes_are_windows_on = (
    "pipe:{name}: named pipes are Windows'; on Linux and macOS make a FIFO (mkfifo) or write to \"-\""
)
pcap_not_a_pcap_or_pcapng = "Pcap: not a pcap or pcapng capture (starts {head_hex})"
pcap_damaged_capture = "Pcap: damaged capture: {what}"

# ---- source/shm.py

shmsink_publishes_blocks_rp_data_their = (
    "ShmSink publishes blocks (rp.Data): their rate, frequency and position go with them"
)
channel_s_in_the_block_name = "{cols_shape} channel(s) in the block, {len_names} name(s)"

# ---- source/sigmf.py

a_recording_has_one_sample_rate = (
    "a recording has one sample rate, {units_format_fs}, and this block is at {units_format_m}"
)

# ---- source/source.py

can_t_peek = "{type_name} can't peek"
give_the_source_a_block_size = "Give the source a block size first: source(4096) + stage"
record_seconds_above_0_not = "record: seconds above 0, not {seconds}"

# ---- source/transmit.py

devicesink_can_t_transmit = "DeviceSink: {name} can't transmit"
devicesink_auto_finds_a_receive_gain = "DeviceSink: \"auto\" finds a receive gain; give a fraction or decibels"
devicesink_a_time_to_transmit_at = "DeviceSink: a time to transmit at needs a sink made with bursts=True"
devicesink_a_block_at_the_device = (
    "DeviceSink: a block at {units_format_fs}, the device transmits at {units_format_fs_2} (resample first)"
)

# ---- source/tun.py

tun_tun_tap_interfaces_are_linux = (
    "Tun: TUN/TAP interfaces are Linux's here; write a pcapng stream instead (rp.source.PcapSink(\"pipe:<name>\") "
    "on Windows, a FIFO or \"-\" elsewhere)"
)
tun_a_tap_carries_ethernet_frames = (
    "Tun {name}: a TAP carries Ethernet frames, not {lt_name} (make a TUN of that link type)"
)
tun_linux_has_no_interface_type = (
    "Tun {name}: Linux has no interface type for {lt_name}; a TUN takes raw IP or one of the link types with an "
    "`arphrd` and a `proto` (config/linktype); write a pcapng stream for the rest"
)
tun_its_link_type_is_set = "Tun {name}: its link type is set while it is down: ip link set {name} down"
tun_this_kernel_does_not_let = (
    "Tun {name}: this kernel does not let a TUN take {lt_name} (patched kernels refuse 802.15.4, CVE-2026-143197); "
    "write a pcapng stream instead (rp.source.PcapSink)"
)

# ---- source/wav.py

wavsink_give_rate_or_write_data = "WavSink: give `rate`, or write Data that carries its Fs"
bit_samples_8_16_or = "{path}: {width}-bit samples (8, 16 or 32-bit PCM)"
iq_needs_2_channels_it_has = "{path}: IQ needs 2 channels, it has {channels}"

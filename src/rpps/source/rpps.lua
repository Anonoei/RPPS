-- RPPS: what each decoded frame was, as fields to filter on, before its own link type's dissector
--
-- Captures written with RPPS's header (rp.source.PcapSink(target, rpps=True); `rpps rx ... --pcap - --pcap-rpps`) are
-- on LINKTYPE_USER0: "RPPS", a version byte, the header's length (16 bits), TLVs (type byte, 16-bit length, value),
-- then the packet. This shows the TLVs and hands the packet to the dissector of its pcap link type (the ones RPPS's
-- config/linktype has: a new one there is a line in ENCAP below).
--
--   rpps wireshark --install      (or: wireshark -X lua_script:"$(rpps wireshark)" -k -i -)
--
-- Filters: rpps.crc_ok == 0 (failed checks), rpps.profile == "ble/adv", rpps.kind == "pdu", rpps.check,
-- rpps.freq, rpps.quality, rpps.field == "type.name=ADV_IND" (each field the capture rule names, as name=value).

local rpps = Proto("rpps", "RPPS decoded frame")
local f = rpps.fields
f.version = ProtoField.uint8("rpps.version", "Version")
f.profile = ProtoField.string("rpps.profile", "Profile")
f.kind = ProtoField.string("rpps.kind", "Message kind")
f.check = ProtoField.string("rpps.check", "Check")
f.crc_ok = ProtoField.uint8("rpps.crc_ok", "Check passed", base.DEC, { [0] = "failed", [1] = "passed", [2] = "not checked" })
f.sample = ProtoField.int64("rpps.sample", "Sample")
f.time = ProtoField.double("rpps.time", "Time [s]")
f.freq = ProtoField.double("rpps.freq", "Frequency [Hz]")
f.quality = ProtoField.double("rpps.quality", "Quality [dB]")
f.dlt = ProtoField.uint16("rpps.dlt", "Link type (pcap)")
f.dissector = ProtoField.string("rpps.dissector", "Dissector")
f.fields = ProtoField.string("rpps.fields", "Fields")
f.field = ProtoField.string("rpps.field", "Field")

local failed = ProtoExpert.new("rpps.failed", "The frame's check failed", expert.group.CHECKSUM, expert.severity.WARN)
rpps.experts = { failed }

local encaps = DissectorTable.get("wtap_encap")
local W = wtap_encaps or wtap
-- pcap link types (config/linktype) to Wireshark's encapsulations, which its wtap_encap table is keyed by
local ENCAP = {
    [1] = W.ETHERNET, [3] = W.AX25, [9] = W.PPP, [101] = W.RAW_IP, [104] = W.CHDLC, [105] = W.IEEE_802_11,
    [127] = W.IEEE_802_11_RADIOTAP, [195] = W.IEEE802_15_4, [202] = W.AX25_KISS, [228] = W.RAW_IP4, [229] = W.RAW_IP6,
    [230] = W.IEEE802_15_4_NOFCS, [243] = W.MPEG_2_TS, [251] = W.BLUETOOTH_LE_LL, [252] = W.WIRESHARK_UPPER_PDU,
    [256] = W.BLUETOOTH_LE_LL_WITH_PHDR,
}

function rpps.dissector(tvb, pinfo, tree)
    if tvb:len() < 7 or tvb(0, 4):string() ~= "RPPS" then
        return 0
    end
    local hlen = tvb(5, 2):uint()
    local t = tree:add(rpps, tvb(0, hlen))
    t:add(f.version, tvb(4, 1))
    local i, dlt, ok, profile, kind, name = 7, nil, nil, "", "", nil
    while i + 3 <= hlen do
        local typ, n = tvb(i, 1):uint(), tvb(i + 1, 2):uint()
        local v = tvb(i + 3, n)
        if typ == 1 then
            profile = v:string()
            t:add(f.profile, v)
        elseif typ == 2 then
            kind = v:string()
            t:add(f.kind, v)
        elseif typ == 3 then
            t:add(f.check, v)
        elseif typ == 4 then
            ok = v:uint()
            local it = t:add(f.crc_ok, v)
            if ok == 0 then
                it:add_proto_expert_info(failed)
            end
        elseif typ == 5 then
            t:add(f.sample, v, v:int64())
        elseif typ == 6 then
            t:add(f.time, v)
        elseif typ == 7 then
            t:add(f.freq, v)
        elseif typ == 8 then
            t:add(f.quality, v)
        elseif typ == 9 then
            dlt = v:uint()
            t:add(f.dlt, v)
        elseif typ == 10 then
            name = v:string()
            t:add(f.dissector, v)
        elseif typ == 11 then
            local s = v:string()
            local ft = t:add(f.fields, v)
            for k, val in string.gmatch(s, '"([^"]+)":%s*"([^"]*)"') do
                ft:add(f.field, v, k .. "=" .. val)
            end
        end
        i = i + 3 + n
    end
    if hlen < tvb:len() then
        local payload = tvb(hlen):tvb()
        local found, d = false, nil
        if name ~= nil then
            found, d = pcall(Dissector.get, name) -- by name first: some encapsulations dispatch on the frame's own (USER0)
        end
        if found and d ~= nil then
            d:call(payload, pinfo, tree)
        elseif dlt ~= nil and ENCAP[dlt] ~= nil then
            encaps:try(ENCAP[dlt], payload, pinfo, tree)
        else
            Dissector.get("data"):call(payload, pinfo, tree)
        end
    end
    local mark = (ok == 0) and " [check FAILED]" or ""
    pinfo.cols.info:prepend(profile .. " " .. kind .. mark .. ": ")
    return tvb:len()
end

encaps:add(W.USER0, rpps)

-- The spectrum `rpps extcap` records (USER1): one bin of a sweep (rpps:sweep).
-- I/O Graph: rpps.spectrum.bin_level at an interval of 1 ms: a packet a bin, a millisecond apart, so each sweep is a spectrum
local spec = Proto("rpps_spectrum", "RPPS spectrum")
local s = spec.fields
s.nbins = ProtoField.uint16("rpps.spectrum.bins", "Bins")
s.index = ProtoField.uint16("rpps.spectrum.bin", "Bin")
s.bin_freq = ProtoField.double("rpps.spectrum.bin_freq", "Bin frequency [Hz]")
s.bin_level = ProtoField.int8("rpps.spectrum.bin_level", "Bin level [dB]")

function spec.dissector(tvb, pinfo, tree)
    if tvb:len() < 19 or tvb(0, 4):string() ~= "RPSB" then return 0 end
    pinfo.cols.protocol = "RPPS-SPEC"
    local t = tree:add(spec, tvb())
    t:add(s.index, tvb(6, 2))
    t:add(s.nbins, tvb(8, 2))
    t:add(s.bin_freq, tvb(10, 8))
    t:add(s.bin_level, tvb(18, 1))
    pinfo.cols.info = string.format("sweep bin %d at %.4f MHz", tvb(6, 2):uint(), tvb(10, 8):float() / 1e6)
    return tvb:len()
end

encaps:add(W.USER1, spec)

-- One spectrum at a time, live: Tools > RPPS live spectrum opens a window that shows the latest complete sweep as bars
-- (x: the bins, low to high frequency; y: dB relative to full scale), redrawn as each sweep arrives
local ROWS = 16
local sweep = { index = Field.new("rpps.spectrum.bin"), bins = Field.new("rpps.spectrum.bins"),
                freq = Field.new("rpps.spectrum.bin_freq"), level = Field.new("rpps.spectrum.bin_level") }

local function render(level, freq, n)
    local top, bottom = -1000, 1000
    for i = 0, n - 1 do
        top, bottom = math.max(top, level[i]), math.min(bottom, level[i])
    end
    top = math.ceil((top + 1) / 5) * 5 -- (the scale: the peak rounded up, 60 dB down at most)
    bottom = math.max(bottom, top - 60)
    local out = {}
    for r = ROWS, 1, -1 do
        local cut = bottom + (top - bottom) * (r - 0.5) / ROWS
        local line = {}
        for i = 0, n - 1 do
            line[#line + 1] = level[i] >= cut and "#" or " "
        end
        local label = (r == ROWS) and string.format("%4d dB", top) or (r == 1 and string.format("%4d dB", bottom) or "       ")
        out[#out + 1] = label .. " |" .. table.concat(line)
    end
    local lo, hi = freq[0] / 1e6, freq[n - 1] / 1e6
    local axis = string.format("%.3f MHz", lo)
    local mid = string.format("%.3f MHz", (lo + hi) / 2)
    local last = string.format("%.3f MHz", hi)
    local pad1 = math.max(1, math.floor(n / 2) - #axis - math.floor(#mid / 2))
    local pad2 = math.max(1, n - #axis - pad1 - #mid - #last)
    out[#out + 1] = "        +" .. string.rep("-", n)
    out[#out + 1] = "         " .. axis .. string.rep(" ", pad1) .. mid .. string.rep(" ", pad2) .. last
    return table.concat(out, "\n")
end

RPPS_SPECTRUM = {
    render = render,
    -- show(text) is called with the latest complete sweep, as each is drawn; returns the listener (:remove() stops it)
    new = function(show)
        local tap = Listener.new(nil, "rpps.spectrum.bin_level")
        local level, freq, shown, shown_f, count = {}, {}, nil, nil, 0
        function tap.packet()
            local i, n = sweep.index().value, sweep.bins().value
            level[i], freq[i] = sweep.level().value, sweep.freq().value
            count = i == 0 and 1 or count + 1
            if i == n - 1 and count == n then
                shown, shown_f = { n = n }, {}
                for k = 0, n - 1 do shown[k], shown_f[k] = level[k], freq[k] end
            end
        end
        function tap.reset() level, freq, shown, count = {}, {}, nil, 0 end
        function tap.draw()
            if shown then show(render(shown, shown_f, shown.n)) end
        end
        return tap
    end,
}

if gui_enabled() then
    register_menu("RPPS live spectrum", function()
        local win = TextWindow.new("RPPS live spectrum")
        local tap = RPPS_SPECTRUM.new(function(text) win:set(text) end)
        win:set_atclose(function() tap:remove() end)
        retap_packets()
    end, MENU_TOOLS_UNSORTED)
end

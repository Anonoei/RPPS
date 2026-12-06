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

-- The spectrum `rpps extcap` records (USER1, interface rpps:sweep): a packet four times a second, `bins` levels (int8 dB relative
-- to full scale, low to high frequency) and the signals `rpps monitor` has found, each with its offset, width and profile.
-- Tools > RPPS live spectrum shows the latest one: the levels as bars, the signals marked under them
local spec = Proto("rpps_spectrum", "RPPS spectrum")
local s = spec.fields
s.nbins = ProtoField.uint16("rpps.spectrum.bins", "Bins")
s.cf = ProtoField.double("rpps.spectrum.cf", "Centre frequency [Hz]")
s.fs = ProtoField.double("rpps.spectrum.fs", "Sample rate [Hz]")
s.nsig = ProtoField.uint16("rpps.spectrum.signals", "Signals found")
s.data = ProtoField.bytes("rpps.spectrum.data", "Levels (int8 dB, low to high frequency)")
s.sig_offset = ProtoField.double("rpps.spectrum.signal_offset", "Signal offset from the centre [Hz]")
s.sig_width = ProtoField.double("rpps.spectrum.signal_width", "Signal width [Hz]")
s.sig_received = ProtoField.bool("rpps.spectrum.signal_received", "Signal received")
s.sig_id = ProtoField.uint8("rpps.spectrum.signal_id", "Signal id (mod 256)")
s.sig_profile = ProtoField.string("rpps.spectrum.signal_profile", "Signal profile")

local HEAD, SIGNAL = 26, 19 -- (bytes: the sweep's header, a signal's fixed part: see rpps.cli.extcap_spectrum)

function spec.dissector(tvb, pinfo, tree)
    if tvb:len() < HEAD or tvb(0, 4):string() ~= "RPSW" then return 0 end
    pinfo.cols.protocol = "RPPS-SPEC"
    local n, nsig = tvb(6, 2):uint(), tvb(24, 2):uint()
    local t = tree:add(spec, tvb())
    t:add(s.nbins, tvb(6, 2))
    t:add(s.cf, tvb(8, 8))
    t:add(s.fs, tvb(16, 8))
    t:add(s.nsig, tvb(24, 2))
    if tvb:len() < HEAD + n then return 0 end
    t:add(s.data, tvb(HEAD, n))
    local at, names = HEAD + n, {}
    for _ = 1, nsig do
        if tvb:len() < at + SIGNAL then break end
        local len = tvb(at + 18, 1):uint()
        local st = t:add(tvb(at, SIGNAL + len), "Signal")
        st:add(s.sig_offset, tvb(at, 8))
        st:add(s.sig_width, tvb(at + 8, 8))
        st:add(s.sig_received, tvb(at + 16, 1))
        st:add(s.sig_id, tvb(at + 17, 1))
        st:add(s.sig_profile, tvb(at + SIGNAL, len))
        names[#names + 1] = len > 0 and tvb(at + SIGNAL, len):string() or "?"
        at = at + SIGNAL + len
    end
    pinfo.cols.info = string.format("%.3f MHz, %d bins, %d signals %s", tvb(8, 8):float() / 1e6, n, nsig, table.concat(names, " "))
    return tvb:len()
end

encaps:add(W.USER1, spec)

-- One spectrum at a time, live: Tools > RPPS live spectrum opens a window that shows the latest sweep as bars (x: the bins, low to
-- high frequency; y: dB relative to full scale), the frequencies under it, then the signals RPPS has found: [=== profile ===]
-- where each is, "?" until identified, redrawn as each sweep arrives
local ROWS = 16
local sweep = { data = Field.new("rpps.spectrum.data"), bins = Field.new("rpps.spectrum.bins"), cf = Field.new("rpps.spectrum.cf"),
                fs = Field.new("rpps.spectrum.fs"), offset = Field.new("rpps.spectrum.signal_offset"),
                width = Field.new("rpps.spectrum.signal_width"), received = Field.new("rpps.spectrum.signal_received"),
                profile = Field.new("rpps.spectrum.signal_profile") }

local function values(field)
    local out = {}
    for _, fi in ipairs({ field() }) do out[#out + 1] = fi.value end
    return out
end

-- sw: { n, cf, fs, level = {[0..n-1]}, signals = { { offset, width, received, profile }, ... } }
local function render(sw)
    local n, level = sw.n, sw.level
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
    local lo, hi = (sw.cf - sw.fs / 2 + sw.fs / n / 2) / 1e6, (sw.cf + sw.fs / 2 - sw.fs / n / 2) / 1e6
    local axis, mid, last = string.format("%.3f MHz", lo), string.format("%.3f MHz", (lo + hi) / 2), string.format("%.3f MHz", hi)
    local pad1 = math.max(1, math.floor(n / 2) - #axis - math.floor(#mid / 2))
    local pad2 = math.max(1, n - #axis - pad1 - #mid - #last)
    out[#out + 1] = "        +" .. string.rep("-", n)
    out[#out + 1] = "         " .. axis .. string.rep(" ", pad1) .. mid .. string.rep(" ", pad2) .. last
    -- the signals: a bracket across the bins each covers, its profile in it (or after it, where there is room), on the first
    -- line it does not touch another
    local lines = {}
    table.sort(sw.signals, function(a, b) return a.offset < b.offset end)
    for _, sig in ipairs(sw.signals) do
        local c0 = math.max(0, math.floor((sig.offset - sig.width / 2 + sw.fs / 2) / sw.fs * n))
        local c1 = math.min(n - 1, math.max(c0, math.ceil((sig.offset + sig.width / 2 + sw.fs / 2) / sw.fs * n) - 1))
        local name = sig.profile ~= "" and sig.profile or "?"
        if not sig.received then name = name .. (sig.profile ~= "" and " (waiting)" or "") end
        local span = c1 - c0 + 1
        local text = span >= #name + 2 and name or name:sub(1, math.max(0, span - 2))
        local reach = math.max(c1, c0 + #name + 1) -- (where its name ends, when it does not fit inside)
        local placed = false
        for k = 1, 6 do
            lines[k] = lines[k] or { free = -1, text = {} }
            if lines[k].free < c0 then
                local cells = {}
                for c = c0, c1 do cells[#cells + 1] = (c == c0 and "[") or (c == c1 and "]") or "=" end
                if span == 1 then cells = { "|" } end
                local pad = math.floor((span - 2 - #text) / 2)
                if #text > 0 and span >= 3 then
                    for j = 1, #text do cells[1 + math.max(pad, 0) + j] = text:sub(j, j) end
                end
                for c = c0, c1 do lines[k].text[c] = cells[c - c0 + 1] end
                if span < #name + 2 then
                    for j = 1, #name do lines[k].text[c1 + 1 + j] = name:sub(j, j) end
                end
                lines[k].free = reach + 1
                placed = true
                break
            end
        end
        if not placed then break end
    end
    for _, ln in ipairs(lines) do
        local row = {}
        for c = 0, n - 1 do row[#row + 1] = ln.text[c] or " " end
        out[#out + 1] = "         " .. table.concat(row)
    end
    if #sw.signals == 0 then out[#out + 1] = "         (no signals found)" end
    return table.concat(out, "\n")
end

RPPS_SPECTRUM = {
    render = render,
    -- show(text) is called with the latest sweep as each is drawn; returns the listener (:remove() stops it)
    new = function(show)
        local tap = Listener.new(nil, "rpps.spectrum.data")
        local latest
        function tap.packet()
            local n = sweep.bins().value
            local bytes = sweep.data().range:bytes()
            local sw = { n = n, cf = sweep.cf().value, fs = sweep.fs().value, level = {}, signals = {} }
            for i = 0, n - 1 do
                local v = bytes:get_index(i)
                sw.level[i] = v > 127 and v - 256 or v
            end
            local off, wid, rec, prof = values(sweep.offset), values(sweep.width), values(sweep.received), values(sweep.profile)
            for k = 1, #off do
                sw.signals[k] = { offset = off[k], width = wid[k], received = rec[k], profile = prof[k] or "" }
            end
            latest = sw
        end
        function tap.reset() latest = nil end
        function tap.draw()
            if latest then show(render(latest)) end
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

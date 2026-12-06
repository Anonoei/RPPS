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
--
-- The same file shows the spectrum `rpps extcap` records (interface rpps:sweep, further down) and adds Tools > RPPS live spectrum.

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

-- Preferences > Protocols > RPPS-SPEC: how the live window draws (a font may lack the braille or block characters, or draw them
-- wider than a letter: then a row wraps; ASCII always lines up)
spec.prefs.style = Pref.enum("Live spectrum style", 1, "How the live spectrum window draws the levels",
                             { { 1, "Blocks (bars in eighths of a row)", 1 }, { 2, "Braille (dots, two a column)", 2 },
                               { 3, "ASCII (#)", 3 } }, false)
spec.prefs.columns = Pref.uint("Live spectrum columns", 120, "Characters across the spectrum (a window shows about 150)")
spec.prefs.rows = Pref.uint("Live spectrum rows", 12, "Lines high")

local HEAD, SIGNAL = 26, 19 -- (bytes: the sweep's header, a signal's fixed part: see rpps.cli.extcap_spectrum)

s.status = ProtoField.string("rpps.status", "Signal status")

function spec.dissector(tvb, pinfo, tree)
    if tvb:len() > 6 and tvb(0, 4):string() == "RPST" then -- (a line of the monitor's log: the text is the Info column)
        pinfo.cols.protocol = "RPPS-LOG"
        local text = tvb(6, tvb:len() - 6):string()
        tree:add(spec, tvb()):add(s.status, tvb(6, tvb:len() - 6))
        pinfo.cols.info = text
        return tvb:len()
    end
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

-- One spectrum at a time, live: Tools > RPPS live spectrum opens a window that shows the latest sweep as braille dots, filled under the levels (x: frequency, low to
-- high; y: dB relative to full scale), the frequencies under it, then the signals RPPS has found: [=== profile ===] where each is,
-- "?" until identified, redrawn as each sweep arrives. A sweep has thousands of bins and the window COLS columns: each column is
-- the strongest bin it covers (two dots a column). Tools > RPPS live spectrum (zoom) takes a centre and a span [MHz] and shows only that, bin by bin
local ROWS, COLS = 12, 120 -- (spec.prefs: rows and columns, read as a window is drawn)
local BLOCKS = { " ", "\xE2\x96\x81", "\xE2\x96\x82", "\xE2\x96\x83", "\xE2\x96\x84", "\xE2\x96\x85", "\xE2\x96\x86", "\xE2\x96\x87", "\xE2\x96\x88" } -- (U+2581..U+2588)
local BRAILLE = { [0] = { [0] = 0x01, 0x02, 0x04, 0x40 }, { [0] = 0x08, 0x10, 0x20, 0x80 } } -- (dot bits of a braille cell, [column][row])
local function braille(mask) -- (U+2800 + mask in UTF-8: Wireshark's Lua has no utf8 library)
    return string.char(0xE2, 0xA0 + (mask // 64), 0x80 + (mask % 64))
end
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
-- view: { lo, hi } (offsets from the centre) or { absolute, span } [Hz] the window shows (nil: the whole sweep)
local function render(sw, view)
    local n, fs = sw.n, sw.fs
    local lo, hi = -fs / 2, fs / 2
    if view then
        local vlo, vhi = view.lo, view.hi
        if view.absolute then vlo, vhi = view.absolute - view.span / 2 - sw.cf, view.absolute + view.span / 2 - sw.cf end
        lo, hi = math.max(lo, vlo), math.min(hi, vhi)
    end
    if hi <= lo then hi = lo + 1 end
    local span = hi - lo
    local style = spec.prefs.style
    local ROWS, COLS = math.max(4, spec.prefs.rows), math.max(20, spec.prefs.columns)
    local NX = style == 2 and COLS * 2 or COLS -- (a braille cell is 2 dots wide and 4 high)
    local cols = {} -- the strongest bin at each column; where bins are wider than the columns, the nearest
    for i = 0, n - 1 do
        local f = (i + 0.5) / n * fs - fs / 2
        if f >= lo and f < hi then
            local c = math.floor((f - lo) / span * NX)
            if cols[c] == nil or sw.level[i] > cols[c] then cols[c] = sw.level[i] end
        end
    end
    for c = 0, NX - 1 do
        if cols[c] == nil then
            local f = lo + (c + 0.5) / NX * span
            cols[c] = sw.level[math.max(0, math.min(n - 1, math.floor((f + fs / 2) / fs * n)))]
        end
    end
    local top, bottom = -1000, 1000
    for c = 0, NX - 1 do
        top, bottom = math.max(top, cols[c]), math.min(bottom, cols[c])
    end
    top = math.ceil((top + 1) / 5) * 5 -- (the scale: the peak rounded up, 60 dB down at most)
    bottom = math.max(bottom, top - 60)
    local frac = function(level) return (math.max(level, bottom) - bottom) / (top - bottom) end -- (0 at the bottom, 1 at the top)
    local rows = {}
    for r = 0, ROWS - 1 do rows[r] = {} end
    if style == 2 then
        local H = ROWS * 4
        local cell = {}
        for r = 0, ROWS - 1 do cell[r] = {} for c = 0, COLS - 1 do cell[r][c] = 0 end end
        for x = 0, NX - 1 do -- (filled to the bottom)
            for y = math.floor((1 - frac(cols[x])) * (H - 1) + 0.5), H - 1 do
                cell[y // 4][x // 2] = cell[y // 4][x // 2] | BRAILLE[x % 2][y % 4]
            end
        end
        for r = 0, ROWS - 1 do for c = 0, COLS - 1 do rows[r][c] = braille(cell[r][c]) end end
    else
        for c = 0, COLS - 1 do
            local h = math.floor(frac(cols[c]) * ROWS * 8 + 0.5) -- (eighths of a row filled, from the bottom)
            for r = 0, ROWS - 1 do
                local e = math.max(0, math.min(8, h - (ROWS - 1 - r) * 8))
                rows[r][c] = style == 3 and (e >= 4 and "#" or " ") or BLOCKS[e + 1]
            end
        end
    end
    local out = {}
    for r = 0, ROWS - 1 do
        local label = (r == 0) and string.format("%4d dB", top) or (r == ROWS - 1 and string.format("%4d dB", bottom) or "       ")
        out[#out + 1] = label .. " |" .. table.concat(rows[r])
    end
    local f0, f1 = (sw.cf + lo) / 1e6, (sw.cf + hi) / 1e6
    local axis, mid, last = string.format("%.3f MHz", f0), string.format("%.3f MHz", (f0 + f1) / 2), string.format("%.3f MHz", f1)
    local pad1 = math.max(1, math.floor(COLS / 2) - #axis - math.floor(#mid / 2))
    local pad2 = math.max(1, COLS - #axis - pad1 - #mid - #last)
    out[#out + 1] = "        +" .. string.rep("-", COLS)
    out[#out + 1] = "         " .. axis .. string.rep(" ", pad1) .. mid .. string.rep(" ", pad2) .. last
    -- the signals: a bracket across the columns each covers, its profile in it (or after it, where there is room), on the first
    -- line it does not touch another
    local lines, shown = {}, 0
    table.sort(sw.signals, function(a, b) return a.offset < b.offset end)
    for _, sig in ipairs(sw.signals) do
        local s0, s1 = sig.offset - sig.width / 2, sig.offset + sig.width / 2
        if s1 > lo and s0 < hi then
            shown = shown + 1
            local c0 = math.max(0, math.floor((s0 - lo) / span * COLS))
            local c1 = math.min(COLS - 1, math.max(c0, math.ceil((s1 - lo) / span * COLS) - 1))
            local name = sig.profile ~= "" and sig.profile or "?"
            if not sig.received and sig.profile ~= "" then name = name .. " (waiting)" end
            local w = c1 - c0 + 1
            local text = w >= #name + 2 and name or name:sub(1, math.max(0, w - 2))
            local reach = math.max(c1, c0 + #name + 1) -- (where its name ends, when it does not fit inside)
            for k = 1, 6 do
                lines[k] = lines[k] or { free = -1, text = {} }
                if lines[k].free < c0 then
                    local cells = {}
                    for c = c0, c1 do cells[#cells + 1] = (c == c0 and "[") or (c == c1 and "]") or "=" end
                    if w == 1 then cells = { "|" } end
                    local pad = math.floor((w - 2 - #text) / 2)
                    if #text > 0 and w >= 3 then
                        for j = 1, #text do cells[1 + math.max(pad, 0) + j] = text:sub(j, j) end
                    end
                    for c = c0, c1 do lines[k].text[c] = cells[c - c0 + 1] end
                    if w < #name + 2 then
                        for j = 1, #name do lines[k].text[c1 + 1 + j] = name:sub(j, j) end
                    end
                    lines[k].free = reach + 1
                    break
                end
            end
        end
    end
    for _, ln in ipairs(lines) do
        local row = {}
        for c = 0, COLS - 1 do row[#row + 1] = ln.text[c] or " " end
        out[#out + 1] = "         " .. table.concat(row)
    end
    if shown == 0 then out[#out + 1] = "         (no signals found" .. (view and " here" or "") .. ")" end
    return table.concat(out, "\n")
end

RPPS_SPECTRUM = {
    render = render,
    -- show(text) is called with the latest sweep as each is drawn; returns the listener (:remove() stops it)
    new = function(show, view)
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
            if latest then show(render(latest, view)) end
        end
        return tap
    end,
}

if gui_enabled() then
    local function open(title, view)
        local win = TextWindow.new(title)
        local tap = RPPS_SPECTRUM.new(function(text) win:set(text) end, view)
        win:set_atclose(function() tap:remove() end)
        retap_packets()
    end
    register_menu("RPPS live spectrum", function() open("RPPS live spectrum") end, MENU_TOOLS_UNSORTED)
    register_menu("RPPS live spectrum (zoom)", function()
        new_dialog("RPPS live spectrum: zoom", function(centre, span)
            local c, w = tonumber(centre), tonumber(span)
            if not (c and w and w > 0) then return end
            -- (the centre is a frequency in MHz: it is shown as an offset from the capture's centre once a sweep says it)
            local view = { absolute = c * 1e6, span = w * 1e6 }
            open(string.format("RPPS live spectrum: %.3f MHz, %.3f MHz span", c, w), view)
        end, "Centre [MHz]", "Span [MHz]")
    end, MENU_TOOLS_UNSORTED)
end

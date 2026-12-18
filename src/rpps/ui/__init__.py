"""A page in the browser for what rpps does: experimental, and outside the stable API (`pip install "rpps[ui]"`)

    rpps serve run/                              # a folder `rpps monitor --out run/` writes, as it runs or after
    rpps serve capture.cf32 --fs 4M --dest my_config    # a file taken apart into a profile (the workbench)
    rpps serve demod.bin                         # of samples, symbols or bits
    rpps serve                                   # the workbench (open a file in the page), the monitor on a stream
    rpps serve --work DIR                        # where the page's recordings and monitor runs go

Its views: Monitor, Workbench, Generator, and Profiles (what each profile does).

Which file does what: `folder` (a monitor's folder followed as it grows), `source` (what a workbench's file holds),
`workbench` (the file, the steps applied to it and the searches), `bursts` (every burst of the workbench's file, its
systems, their time plans and receive steps), `generator` (a message made into samples by a profile's transmitter, and
sent), `profiles` (the profiles there are and each one's chart), `download` (the files a browser is given to keep: pcaps, profiles, bits, samples), `work` (recordings and `rpps monitor` runs, each a
process of its own), `plots` (the numbers a plot takes), `views` (what each
view says over the socket), `server` (the page and one websocket a browser), `static/` (the page: plain JavaScript,
nothing to build; `shell.js` and a script a view). No signal processing is done here: the steps run as a profile, and the
searches, spectra, slicing and naming of fields are rpps.analysis (`modulation.slicer`, `chain.Chain.erase` and `label`).
Nothing imports this package but the command line.

**The socket.** The server first sends {"type": "state", "view"} of every view, then {"type": "work"} (the recordings
and runs there are, the run going and what it last said), again whenever it changes; every message names its view.
Monitor: {"type": "update"} follows as the folder grows (the monitor's, the signals and spans that changed, the
spectrum's new rows);
{"type": "select", "id"} asks for a signal's {"type": "messages"}, the newest and then what follows. "start" {"from":
"stream" | "capture" | "file", a stream's | "name", "blind"} runs a monitor, which is then followed;
"halt" stops it; "pause" {"on"} holds it (the radio
stays open) and goes on with it; "retry" {"id"} has the run identify a signal it read nothing of again; "tune" {"key", "value"} sets a control of
its radio (pysdrlib.controls; the monitor's "controls" lists them); "record" {a stream's, "seconds"} records it into the work folder ({"type": "recorded", "name", "text"});
"run" {"name"} follows an earlier one; "rename" {"name", "label"}
"delete" {"names"} (runs) and "reopen" {"name"} (the file it was of, in the workbench) are of runs; "take" {"id"} opens a signal's kept samples in the workbench, "take" {"recording"} a recording
({"type": "show"}); "devices" {"servers"} gives {"type": "devices", "radios", "problems"} (`work.Finder`). A stream is
{"via": "radio", "device", "gain", "lo"} or {"via": "tcp" | "udp", "host", "port", "fmt"}, with "fs" and "cf" as text with units, "2.4M" (`work.stream`).
Workbench: {"type": "upload", "name", "kind", "format", "fmt", "meta"} (what the file holds, null: by name and content;
"meta": a SigMF recording's metadata as text) and then the file as one binary message opens it; "source" {"fs", "sps"},
"search" {"mod"}, "apply" {"layer"}, "add" {"step" | "steps"}, "replace" {"step", "value"}, "remove" {"step"}, "move" {"step",
"to"}, "rotate" {"layer", "degrees", "invert"} (first {"type": "moved"}: where those symbols now are), "build" {"mod"}
(search and add until there is nothing more: {"type": "progress", "text"} as it goes) each answer with a new state to the page that asked (each page has its own workbench: it connects with /ws?session=<an id of its own>, and a page that returns with the same id has its workbench back for `settings.server.KEEP` seconds); "view" {"pane", "layer", "plot", "start", "count", "mod", "opts"} gives {"type":
"data"} and then the plot's numbers as a binary message (`workbench.Workbench.view`; "slicer": opts {"mode", "sps",
"offset", "threshold"}, the trace as float32 then a byte a bit; "table": the bits as "raster" gives them);
"demodulate" {"layer", "mode"}, "slice" {"layer", "sps", "offset", "threshold"}, "erase" {"layer", "spans", "delete"}
and "label" {"layer", "fields", "length"} add the steps they say (`Workbench.demodulate`, `slice`, `erase`, `label`); "suggest" {"layer", "length"} gives {"type": "fields", "fields", "check", "length"} (`Workbench.suggest`); "check" {"layer", "start", "bits", "length"} gives {"type": "checked", "found", "text", "covers"} (`Workbench.check`); "messages" {"pane", "layer"};
"save" {"name", "replace"} gives {"type": "saved"}, or {"type": "exists"} when the profile is there and "replace" is not true (the page asks, then sends it again with it). "open" {"name"} opens a recording of the work folder's. "preview" {"step" | "found"} adds a last layer marked "preview" until
"discard" or a change; "open_found" {"layer"} opens the profile a search named; "survey" {"layer", "start"} gives
{"type": "boxes", "layer", "items"}: the signals in it (`workbench.Workbench.survey`). "spectrum" and "waterfall" take
opts {"band": [low, high]}, shares of the band zoomed to (the answer says the band it spans), and a waterfall's "count"
is the samples it shows (0: all). "trace" {"layer", "first", "stop"} or {"layer", "message"} gives {"type": "traced",
"spans": {layer: [first, stop]}} (`Chain.trace`, `trace_message`). A refusal is {"type": "error",
"text"}.
Generator (its own view): "gen_form" {"profile"} gives {"type": "form", "rate", "fields", "bursts", "branches"}; "gen_make"
{"profile", "rate", "kind": "hex" | "text" | "random" | "test" (the profile's test data), "data", "fields", "repeat", "gap", "sweeps", "fuzz"} gives {"type": "made",
"name", "text"}, a recording of the work folder that "open" takes into the workbench; "gen_send" {"name", a stream's
"device", "cf", and "gain": the transmit gain, "repeat"} gives {"type": "sent"}, and a refusal unless the server was
begun with `--allow-tx`. The state says whether it was ("tx").
"gen_steps" {"profile"} gives {"type": "steps", "steps" (as transmitted), "forms"}; "gen_form", "gen_make" and "gen_tap"
take "steps" in place of the profile's. "gen_tap" {"interface", a stream's, "profile", "rate", "fields", "carry":
"whole" | "rule"} and "gen_untap" start and stop what a TAP interface's packets are sent by (a profile with an idle sends them as
one stream that never stops, its idle between); {"type": "tap", "tap"} says how it is doing.
"browse" {"root", "path"} lists a folder of the server's (--files) as {"type": "files", "dirs", "files"} and "pick"
{"root", "path", "kind", "format", "fmt"} opens a file of it; the "work" state says what folders there are ("roots")
and what file is open ("opened"). A "start" of symbols or bits searches them in the workbench.
Bursts (a part of the workbench page: its burst map and systems): "bursts_find" looks through the workbench's file (a new state: its bursts and systems); "bursts_plan"
{"group"} gives {"type": "plan"}, "bursts_try" {"group"} {"type": "trial"}, "bursts_save" {"group", "name"} writes the
plan learned into `--dest`, "bursts_demod" {"group"} opens that system's receive steps as another chain of the file (a tab: the state has "tabs", their
names, and "tab", the one shown; "tab" {"tab"} shows another, "tab_close" {"tab"} closes one but the file's own), and
"bursts_open" {"burst"} cuts that burst out in the workbench (the file's own chain), and "bursts_add" {"center" [Hz],
"width", "length" and "period" [s], "spacing", "count", "start", "hops"} lists a system the user describes among the found
(its group has "hand": true; the monitor's "take" {"region": [low, high, from, to]} opens such a box of a run's file).
Profiles (its own view): "profiles" gives {"type": "profiles", "profiles", "link", "tags"} (every profile with its link and
tags, and what their values mean) and "definition" {"ref"} {"type": "definition", "ref", "chart", "source"} (`rp.profile.chart`'s
data of a profile or of any definition it uses, the definition as written, and a "preview" of one that is easier seen
than read). "definitions" gives {"type", "refs"} (the other definitions there are), "sources" {"ref", "uses": [refs]} {"type": "sources", "ref",
"files", "left_out"} (the definition as written and with what it extends merged, those it extends, and the definitions
`uses` names, to read together; a definition's chart also carries its flow chart as "graph", laid out), "try" {"ref", and of what to send "kind", "text",
"frames", "fields", "noise"} "tried" (the profile's receiver on what it transmits, step by step), "frame" {"key", "message"} {"type": "frame", "key", "layout"}
(`rp.profile.layout`: a message's bits and where each field was read from), "near" {"key", "baud", "bw", "cf"} {"type":
"near", "key", "fits", "near"} (the profiles a signal may be, and why the nearest others are not) and "new_profile"
{"ref", "name"} {"type": "created", "name"} (a profile in `--dest` that extends it). What fails is {"type": "error",
"view": "profiles", "asked", "text"} with the ref or key it was asked for.
The page's address keeps its view and settings (`static/shell.js`, **the address**).
With the server gone the page keeps what it was last told, and can still be looked through.
**Downloads.** `GET /download/<kind>?...` gives a file (`download.Download` names the kinds and what each takes), under
the same Host and Origin checks as the page.
No message carries a path of the server's: recordings and runs go by the names "work" lists.

**Who may look.** There is no password: whoever reaches the port sees what is decoded off the air, can record from the
radios this machine reaches and run monitors on them, have it connect out or listen for raw samples, and can save profiles into `--dest` (never a "class" step, which
runs code of its own). It transmits only if begun with `--allow-tx` (on an address other machines reach, anyone who reaches it can). So the server listens on the loopback address unless
told otherwise, and answers only its own page, by an address of its own (`server.Server`): another web page open in the
same browser can't use it.
"""

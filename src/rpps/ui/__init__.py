"""A page in the browser for what rpps does: experimental, and outside the stable API (`pip install "rpps[ui]"`)

    rpps serve run/                              # a folder `rpps monitor --out run/` writes, as it runs or after
    rpps serve capture.cf32 --fs 4M --dest my_config    # a file taken apart into a profile (the workbench)
    rpps serve demod.bin                         # of samples, symbols or bits
    rpps serve                                   # the workbench: open a file in the page

Which file does what: `folder` (a monitor's folder followed as it grows), `source` (what a workbench's file holds),
`workbench` (the file, the steps applied to it and the searches), `plots` (the numbers a plot takes), `views` (what each
view says over the socket), `server` (the page and one websocket a browser), `static/` (the page: plain JavaScript,
nothing to build; `shell.js` and a script a view). No signal processing is done here: the steps run as a profile, and the
searches and spectra are rpps.analysis. Nothing imports this package but the command line.

**The socket.** The server first sends {"type": "state", "view"} of each view it has; every message from it names its
view. Monitor: {"type": "update"} follows as the folder grows (the monitor's, the signals and spans that changed);
{"type": "select", "id"} asks for a signal's {"type": "messages"}, the newest and then what follows.
Workbench: {"type": "upload", "name", "kind", "format", "fmt", "meta"} (what the file holds, null: by name and content;
"meta": a SigMF recording's metadata as text) and then the file as one binary message opens it; "source" {"fs", "sps"},
"search" {"mod"}, "apply" {"layer"}, "add" {"step"}, "replace" {"step", "value"}, "remove" {"step"}, "move" {"step",
"to"}, "rotate" {"layer", "degrees", "invert"} (first {"type": "moved"}: where those symbols now are), "build" {"mod"}
(search and add until there is nothing more: {"type": "progress", "text"} as it goes) each answer with a new state to every browser; "view" {"pane", "layer", "plot", "start", "count", "mod"} gives {"type":
"data"} and then the plot's numbers as a binary message (`workbench.Workbench.view`); "messages" {"pane", "layer"};
"save" {"name"} gives {"type": "saved"}. A refusal is {"type": "error", "text"}.

**Who may look.** There is no password: whoever reaches the port sees what is decoded off the air and can save profiles
into `--dest` (never a "class" step, which runs code of its own). So the server listens on the loopback address unless
told otherwise, and answers only its own page, by an address of its own (`server.Server`): another web page open in the
same browser can't use it.
"""

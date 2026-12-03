"""What the command line shows while it works (rpps.cli): lines redrawn in place on a terminal, plain lines elsewhere"""
import os
import re
import shutil
import sys
import time


def redraws(stream):
    """Whether lines already written to `stream` can be redrawn: a terminal that takes ANSI cursor codes. A Windows
    console does once told to (Windows Terminal already does); one that can't be gets the plain output"""
    if not stream.isatty():
        return False
    if os.name != "nt":
        return True
    try:
        import ctypes
        import msvcrt
        from ctypes import wintypes
        kernel32 = ctypes.windll.kernel32
        handle, mode = wintypes.HANDLE(msvcrt.get_osfhandle(stream.fileno())), wintypes.DWORD()
        if not kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            return False
        return bool(kernel32.SetConsoleMode(handle, mode.value | 0x0004)) # ENABLE_VIRTUAL_TERMINAL_PROCESSING
    except (ImportError, OSError, ValueError):
        return False


class Redraw:
    """A block of lines at the end of a stream (default stderr) that `draw` replaces. Where `tty` is False nothing can be
    replaced: `draw` and `clear` do nothing, and the caller writes its own plain lines"""
    def __init__(self, stream=None):
        self.stream = stream or sys.stderr
        self.tty = redraws(self.stream)
        self.drawn = 0

    def size(self):
        return shutil.get_terminal_size()

    def draw(self, lines):
        """These lines in place of those drawn before, each cut to the terminal's width"""
        if not self.tty:
            return
        width = self.size().columns - 1
        up = f"\x1b[{self.drawn}F" if self.drawn else ""
        # (over what is there, a line at a time, so it doesn't flicker)
        self.stream.write(up + "".join(f"{line.split(chr(10))[0][:width]}\x1b[K\n" for line in lines) + "\x1b[J")
        self.stream.flush()
        self.drawn = len(lines)

    def clear(self):
        if self.drawn:
            self.stream.write(f"\x1b[{self.drawn}F\x1b[J")
            self.stream.flush()
            self.drawn = 0

    def keep(self):
        """What is drawn stays: the next draw goes after it"""
        self.drawn = 0


def columns(head, rows, key, cell, room, width, least):
    """`rows` side by side, down each column then the next: [the column names, the lines, "... n more" where they don't
    fit]. head: a column's names; cell(row): its text; room: lines for the rows; width: characters in all; least: the
    narrowest column. Where not all fit, those first by key(row) are shown, in the order given"""
    room = max(1, room)
    n = min(max(1, (width + 2)//(least + 2)), max(1, -(-len(rows)//room)))
    more = []
    if len(rows) > n*room:
        room = max(1, room - 1)
        kept = {id(r) for r in sorted(rows, key=key)[:n*room]}
        more = [f"     ... {len(rows) - len(kept)} more"]
        rows = [r for r in rows if id(r) in kept]
    tall = -(-len(rows)//n)
    wide = (width - 2*(n - 1))//n
    join = lambda parts: "  ".join(f"{x[:wide]:<{wide}}" for x in parts).rstrip()
    return [join([head]*n)] + [join([cell(r) for r in rows[i::tall]]) for i in range(tall)] + more


class EventView:
    """rpps.events on stderr: on a terminal a line for the whole and one for each signal being worked on, redrawn in
    place; else a line for each thing found or tried"""
    def __init__(self, stream=None):
        self.out = Redraw(stream)
        self.lines, self.tenth = {}, None

    def __call__(self, ev):
        if ev.kind == "survey":
            return
        key = None if getattr(ev, "freq", None) is None else (ev.signal, ev.freq)
        if ev.kind == "done":
            self.lines.pop(key, None)
            self.lines.pop(None, None)
        elif self.out.tty:
            self.lines[key] = " ".join(str(ev).split("\n")[0:2])
            self.draw()
        elif ev.kind == "read": # (a line a tenth of the way)
            tenth = (ev.what, 10*ev.done//ev.total)
            if tenth != self.tenth:
                self.tenth = tenth
                print(ev, file=self.out.stream, flush=True)
        else:
            print(ev, file=self.out.stream, flush=True)

    def clear(self):
        self.out.clear()

    def draw(self):
        self.out.draw(list(self.lines.values()))


def outcome(p):
    """(the code a SignalProfile names or "-", how it ended)"""
    code = next((s.what.split()[1] if s.what.startswith("conv ") else s.what.split()[-1] for s in p.steps
                 if s.kind == "fec" and s.status != "unsolved" and s.what), "-")
    end = p.profile_name or ("no data" if not p.carries_data else "solved" if p.solved else
                             f"at {p.unsolved.kind}" if p.unsolved is not None else "?")
    return code, end


class ProfileTable:
    """`rpps profile --table`: a row a signal, redrawn in place on a terminal while the run goes (never taller than it,
    so nothing scrolls), and `text()` the whole of it at the end"""
    HEAD = f"{'#':>4} {'MHz':>11} {'kHz':>6} {'kBd':>8} {'mod':<7} {'code':<22} state"

    def __init__(self, signals, picked, cf=0.0, stream=None, every=0.1):
        """signals: the survey's; picked: the indices profiled; every: seconds between redraws, at least"""
        self.out = Redraw(stream)
        self.every, self.last, self.head = every, 0.0, ""
        self.cf = cf
        self.rows = {str(i): self._row(str(i), cf + signals[i].mid, signals[i].width) for i in picked}

    @staticmethod
    def _row(name, hz, width):
        return {"name": name, "hz": hz, "width": width, "kbd": "-", "mod": "-", "code": "-", "state": "waiting", "rank": 2}

    def __call__(self, ev):
        """ranks: 0 being worked on, 1 done and solved, 2 waiting, 3 done unsolved: the order rows are kept on screen"""
        if ev.kind == "done":
            self._done(ev)
        elif ev.signal is not None and str(ev.signal) in self.rows:
            row = self.rows[str(ev.signal)]
            row["state"], row["rank"] = ev.what, 0
            at = re.match(r"(\S+) at ([\d.eE+]+) kBd", ev.what) if ev.kind == "acquired" else None
            if at:
                row["mod"], row["kbd"], row["state"] = at[1].lower(), f"{float(at[2]):.4g}", "acquired"
        percent = int(ev.percent)
        done = sum(r["rank"] in (1, 3) for r in self.rows.values())
        solved = sum(r["rank"] == 1 for r in self.rows.values())
        self.head = f"{percent:3d}% {ev.elapsed:6.1f}s  {done}/{len(self.rows)} done, {solved} solved"
        if ev.signal is None and ev.kind != "done":
            self.head += f"  {ev.what}" + (f" {ev.done}/{ev.total}" if ev.total else "")
        if self.out.tty and (ev.kind == "done" or time.monotonic() - self.last >= self.every):
            self.draw()

    def _done(self, ev):
        p = ev.profile
        at = re.match(r"signal (\d+(?:\.\d+)?)", p.name)
        name = at[1] if at else p.name
        sig = p.signal
        row = self.rows.get(name)
        if row is None: # (a carrier of a box that was split)
            row = self.rows[name] = self._row(name, self.cf + sig.mid, sig.width)
        det = p.det
        row["hz"], row["width"] = self.cf + sig.mid, sig.width
        row["kbd"], row["mod"] = ("-", "-") if det is None else (f"{det.baud/1e3:.4g}", det.mod)
        row["code"], row["state"] = outcome(p)
        row["rank"] = 1 if p.solved and p.carries_data else 3

    @staticmethod
    def _line(r):
        return (f"{r['name']:>4} {r['hz']/1e6:>+11.4f} {r['width']/1e3:>6.0f} {r['kbd']:>8} {r['mod']:<7} "
                f"{r['code'][:22]:<22} {r['state']}")

    def _ordered(self, rows):
        return sorted(rows, key=lambda r: [int(x) if x.isdigit() else 0 for x in r["name"].split(".")])

    CELL = 30 # The narrowest column of several: number, frequency and the start of a status

    @staticmethod
    def _cell(r):
        """A row in short, for one of several columns: number, frequency, status (what matters most first)"""
        about = "" if r["kbd"] == "-" else f"{r['kbd']}k {r['mod']}"
        if r["rank"] == 1:
            status = f"SOLVED {r['code'] if r['code'] != '-' else r['state']} {about}"
        elif r["rank"] == 3:
            status = f"{r['state']}  {about}"
        elif r["rank"] == 0:
            status = f"> {about if r['state'] == 'acquired' else r['state']}"
        else:
            status = r["state"]
        return f"{r['name']:>4} {r['hz']/1e6:>+11.4f} {status}"

    def lines(self, height=None, width=None):
        """The head and a row a signal. Where they don't fit in `height` lines, columns of short rows side by side in
        `width` characters; where those don't either, the rows shown are the ones worked on, then solved, waiting,
        unsolved. height None: one column of full rows, all of them"""
        rows = self._ordered(self.rows.values())
        room = len(rows) if height is None else max(1, height - 2) # (the head and the column names)
        if len(rows) <= room:
            return [self.head, self.HEAD] + [self._line(r) for r in rows]
        return [self.head] + columns(f"{'#':>4} {'MHz':>11} status", rows, lambda r: r["rank"], self._cell, room,
                                     width or 80, self.CELL)

    def draw(self):
        size = self.out.size()
        self.out.draw(self.lines(size.lines - 1, size.columns - 1))
        self.last = time.monotonic()

    def text(self):
        return "\n".join([self.HEAD] + [self._line(r) for r in self._ordered(self.rows.values())])



class Status:
    """One line of counts as work goes: on a terminal redrawn, else a line now and then. A subclass says `line`"""
    def __init__(self, stream=None, every=5.0):
        self.out = Redraw(stream)
        self.every, self.last = every, 0.0

    def line(self):
        raise NotImplementedError

    def update(self):
        if time.monotonic() - self.last >= (0.2 if self.out.tty else self.every):
            self.draw()

    def draw(self):
        if self.out.tty:
            self.out.draw([self.line()])
        else:
            print(self.line(), file=self.out.stream, flush=True)
        self.last = time.monotonic()

    def clear(self):
        """Before something else is written: the line comes back after it"""
        if self.out.drawn:
            self.out.clear()
            self.last = 0.0

    def close(self):
        self.draw()
        self.out.keep()


class RxStatus(Status):
    """`rx --status`: how far the receive is, from the receiver's and the source's rpps.events.StreamEvents"""
    def __init__(self, source, stream=None):
        super().__init__(stream)
        self.source = source
        self.samples = self.messages = self.failed = self.dropped = 0
        self.sync = ""

    def event(self, ev):
        """The `progress` of the receiver and of the source"""
        if ev.kind in ("found", "failed"):
            self.messages += 1
            self.failed += ev.kind == "failed"
        elif ev.kind == "dropped":
            self.dropped = ev.done
        elif ev.kind in ("locked", "lost", "slip"):
            self.sync = f"{ev.kind}: {ev.step}: {ev.what}"

    def __call__(self, block):
        """After a block: the line redrawn when it is time"""
        self.samples += len(block)
        self.update()

    def line(self):
        out = f"{self.samples/self.source.Fs:8.1f} s of samples"
        percent = getattr(self.source, "percent", None)
        if percent is not None:
            out += f"  {100*percent:3.0f}%"
        out += f"  {self.messages} messages, {self.failed} failed checks"
        if self.dropped:
            out += f", {self.dropped} samples dropped"
        return out + (f"  ({self.sync})" if self.sync else "")


class TxStatus(Status):
    """`tx --status`: what has gone out"""
    def __init__(self, stream=None):
        super().__init__(stream)
        self.bytes = self.packets = self.samples = 0
        self.Fs = None

    def sent(self, out):
        self.samples += len(out)
        self.Fs = out.meta.Fs
        self.update()

    def line(self):
        seconds = f" ({self.samples/self.Fs:.3f} s)" if self.Fs else ""
        packets = f", {self.packets} packets" if self.packets else ""
        return f"{self.bytes} bytes in{packets}, {self.samples} samples out{seconds}"


class SignalList:
    """`survey --watch`: the signals a Finder holds, redrawn on a terminal; else each as it first appears"""
    HEAD = f"{'id':>4} {'MHz':>11} {'kHz':>8} {'SNR dB':>7}"

    def __init__(self, cf=0.0, stream=None, every=0.5):
        self.cf, self.out = cf, Redraw(stream or sys.stdout)
        self.every, self.last, self.seen = every, 0.0, set()

    def row(self, s):
        snr = "-" if s.snr is None else f"{s.snr:.1f}"
        return f"{s.id:>4} {(self.cf + s.mid)/1e6:>+11.4f} {s.width/1e3:>8.1f} {snr:>7}" + ("  gone" if s.stale else "")

    def __call__(self, signals, seconds, last=False):
        if not self.out.tty:
            for s in signals:
                if s.id not in self.seen:
                    self.seen.add(s.id)
                    print(f"{seconds:8.1f} s {self.row(s)}", file=self.out.stream, flush=True)
            return
        if not last and time.monotonic() - self.last < self.every:
            return
        live = sum(not s.stale for s in signals)
        size = self.out.size()
        table = columns(self.HEAD, sorted(signals, key=lambda s: s.mid), lambda s: (s.stale, -(s.snr or 0)), self.row,
                        size.lines - 4, size.columns - 1, 38)
        gone = len(signals) - live
        self.out.draw([f"{seconds:8.1f} s  {live} signals" + (f", {gone} gone" if gone else "")] + table)
        self.last = time.monotonic()

"""rx, tx, wireshark: a profile run on samples (rpps.cli)"""
import argparse
import contextlib
import functools
import json
import re
import os
import queue
import shutil
import signal
import sys
import threading
import time
from pathlib import Path
from rpps._terminal import RxStatus, TxStatus
from rpps.profile.runner import outputs
from .common import (_params, _param_arg, _configured, _options, _capture, _capture_args, _front_args, _rate_hint, _sample_sink, _device, _hz, _baud, _time, _count, _size, _rate,
                     _hold, _gain, _units, _radio_args, _radio, _bits_format_arg)

def cmd_rx(args):
    """Receive a capture (or a radio, --device) with a profile: the data bits out, as bytes (most significant bit first)
    to --out; --messages: every frame decoded, one JSON line each (rp.profile.Message); --pcap: every frame as a packet of
    its link type (the profile's capture rules), pcapng to a file, a FIFO, "-" (stdout: `| wireshark -k -i -`) or
    pipe:NAME (a Windows named pipe); --tun / --tap: onto a Linux interface

    A profile that starts after demodulation (the workbench's) reads a file of symbols or bits (--as, `_rx_input`)

    `rx signals.json` receives every signal of a signals file instead (_rx_signals)"""
    if _is_signals_file(args.profile):
        return _rx_signals(args)
    if args.gpu or args.explain:
        print("rx: --gpu and --explain are for a signals file", file=sys.stderr)
        return 1
    import numpy as np
    import rpps as rp
    try:
        _configured(rp, args)
    except (ValueError, FileNotFoundError, KeyError) as e:
        print(e, file=sys.stderr)
        return 1
    params = _params(args.param)
    sync = {}
    for kv in args.sync:
        kind, method = kv.split("=", 1)
        sync[kind] = {"method": method}
    if (args.file is None) == (args.device is None):
        raise SystemExit("rx: a capture file or --device, one of them")
    if args.messages and args.pcap == "-":
        raise SystemExit("rx: --messages and --pcap - both write to stdout")
    kinds = args.kinds.split(",") if args.kinds else None
    try:
        against = _Against(args.against) if args.against else None
    except (OSError, ValueError) as e:
        print(f"rx: --against: {e}", file=sys.stderr)
        return 1
    out_bits = _BitFile(args.out)
    front = args.freq is not None or args.baud is not None
    p = rx = None
    try:
        if front: # (the signal is brought to the profile's rate first: rp.profile.Decoder)
            if args.device is None and (args.input not in (None, "samples") or args.format is not None):
                raise ValueError("--freq and --baud are for a capture's samples")
            sps = 0.0
        else:
            p = rp.profile.load(args.profile, sync=sync or None, **params)
            alone = args.messages and not (args.out or args.branch or args.status or args.input not in (None, "samples"))
            rx = p.message_rx(kinds) if alone else p.rx(kinds=kinds) # (messages and nothing else: may be read in batches)
            sps = args.sps or p.params.get("sps", 0.0)
        what = "samples" if args.device or front else _rx_input(p, args)
        if args.device:
            src = _device(rp, args, sps=sps)
        elif what == "samples":
            src = _capture(rp, args, sps=sps)[0]
        else:
            src = _decided(rp, args, what)
        if front:
            if args.sps:
                params["sps"] = args.sps
            rx = _Fronted(rp.profile.Decoder(args.profile, Fs=src.Fs, offset=args.freq or 0.0, cf=src.cf or None, baud=args.baud,
                                             sync=sync or None, kinds=kinds, data=out_bits.add, **params))
    except (ValueError, FileNotFoundError, KeyError) as e:
        print(e, file=sys.stderr)
        return 1
    sinks = []
    if args.pcap:
        sinks.append(rp.source.PcapSink(args.pcap, rpps=args.pcap_rpps, clock=args.pcap_clock))
    for spec, mode in [(t, "tun") for t in args.tun] + [(t, "tap") for t in args.tap]:
        name, _, lt = spec.partition(":")
        sinks.append(rp.source.Tun(name, mode=mode, linktype=lt or None))
    report = sys.stderr if args.pcap == "-" else sys.stdout
    def deliver(out):
        nonlocal n_msgs
        wanted = args.messages or sinks or against
        msgs = rx.take_messages() if wanted else []
        if wanted:
            if against:
                against.add(msgs)
            n_msgs += len(msgs)
            if args.messages:
                if status is not None and msgs:
                    status.clear()
                for m in msgs:
                    print(json.dumps(m.to_dict()))
            if sinks:
                packets = (rx.capture if front else p.capture).packets(msgs)
                for s in sinks:
                    packets >> s
        if front or out is None: # (its data went to the file as it came; a receiver read in batches gives messages alone)
            return
        try: # (a profile that branches: one branch's output; bursts or a detect's windows: one each)
            blocks = outputs(out, args.branch)
        except KeyError:
            raise SystemExit(f"{args.profile} has no branch {args.branch!r}") from None
        for o in blocks:
            x = np.asarray(o.data)
            out_bits.add(x < 0 if x.dtype.kind == "f" else x.astype(bool))
    status = RxStatus(src) if args.status else None
    if status is not None:
        rx.watch(status.event)
    n_msgs, stopped = 0, False
    try:
        on_block = getattr(args, "on_block", None) # (what `rpps extcap` sets: the spectrum)
        for block in src(args.block, progress=None if status is None else status.event):
            if on_block is not None:
                on_block(block, sinks[0] if args.pcap else None)
            out = rx(block)
            if status is not None:
                status(block)
            deliver(out)
        if front:
            deliver(rx.close())
        elif what == "samples" and args.device is None and not n_msgs and not out_bits.count and (hint := _rate_hint(rp, args.profile, src.Fs, params)):
            print(f"rx: {hint}", file=sys.stderr)
    except KeyboardInterrupt: # How a radio is stopped: what was received is kept
        stopped = True
    except BrokenPipeError: # The reader (Wireshark) went away
        print("rx: the packet reader closed its end", file=sys.stderr)
    finally:
        for s in sinks:
            s.close()
        out_bits.close()
        if status is not None:
            status.close()
    if stopped:
        print("rx: stopped", file=sys.stderr)
    what = args.file or args.device
    if args.messages:
        print(f"{what}: {n_msgs} messages, {out_bits.count} bits out of {args.profile}", file=sys.stderr)
    else:
        print(f"{what}: {out_bits.count} bits out of {args.profile}" + (f" ({args.branch})" if args.branch else "")
              + (f", {n_msgs} messages" if sinks else ""), file=report)
    if against:
        print(against.text(), file=report)
    for s in sinks:
        if isinstance(s, rp.source.Tun) and s.skipped:
            print(f"{s.name}: packets of other link types not written: {s.skipped}", file=report)
    if args.out:
        print(f"wrote {args.out}", file=report)
    return 130 if stopped and not args.device else 0 # (a file's run cut short is not done)

class _Against:
    """`--against FILE`: what was received beside the frames another decoder got from the same recording. A frame is matched
    by its bytes (a message's frame, or its payload where the other decoder leaves the check off), each once, in any order"""
    SHOWN = 5

    def __init__(self, path):
        self.path = Path(path)
        self.want, self.skipped, self.got = [], 0, []
        for line in self.path.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if (h := self._hex(line)) is None:
                self.skipped += 1
            else:
                self.want.append(h)
        if not self.want:
            raise ValueError(f"{path}: no line holds a frame in hex")

    @staticmethod
    def _hex(line):
        if line.startswith("{"): # (a line of rpps rx --messages)
            try:
                d = json.loads(line)
            except ValueError:
                return None
            v = d.get("frame") or d.get("payload")
            return v.lower() if isinstance(v, str) else None
        whole = re.sub(r"[\s:]", "", line)
        if re.fullmatch(r"(?:[0-9a-fA-F]{2})+", whole):
            return whole.lower()
        runs = re.findall(r"(?<![0-9a-zA-Z])(?:[0-9a-fA-F]{2}){4,}(?![0-9a-zA-Z])", line)
        return max(runs, key=len).lower() if runs else None

    def add(self, msgs):
        self.got += [(m.crc_ok, None if m.frame is None else m.frame.hex(), None if m.payload is None else m.payload.hex())
                     for m in msgs]

    def text(self):
        left = {}
        for h in self.want:
            left[h] = left.get(h, 0) + 1
        matched, failed, extra = 0, 0, []
        for ok, frame, payload in sorted(self.got, key=lambda g: g[0] is False): # (a good copy is matched first)
            hit = next((h for h in (frame, payload) if h is not None and left.get(h)), None)
            if hit is not None:
                left[hit] -= 1
                matched += 1
                failed += ok is False
            elif ok is not False and (frame or payload):
                extra.append(frame or payload)
        missed = [h for h, n in left.items() for _ in range(n)]
        out = [f"against {self.path}: {matched} of {len(self.want)} frames received, {len(missed)} missed, {len(extra)} extra"]
        if failed:
            out.append(f"  {failed} of those received failed their check here")
        if self.skipped:
            out.append(f"  {self.skipped} lines of the file hold no hex and were left out")
        for what, frames in (("missed", missed), ("extra", extra)):
            for h in frames[:self.SHOWN]:
                out.append(f"  {what}: {h[:96]}{'...' if len(h) > 96 else ''}")
            if len(frames) > self.SHOWN:
                out.append(f"  {what}: and {len(frames) - self.SHOWN} more")
        return "\n".join(out)

class _Fronted:
    """A rp.profile.Decoder as `rpps rx` runs a receiver: blocks in, `take_messages` out. Why it received nothing is said
    at the end"""
    def __init__(self, decoder):
        self.decoder, self.held = decoder, []

    def __call__(self, block):
        import numpy as np
        self.held += self.decoder.feed(np.asarray(block.data))

    def close(self):
        self.held += self.decoder.close()
        st = self.decoder.status
        if st.get("state") != "locked" and st.get("why"):
            print(f"rx: {st.get('state')}: {st['why']}", file=sys.stderr)

    def take_messages(self):
        out, self.held = self.held, []
        return out

    def watch(self, event):
        pass

    @property
    def capture(self):
        import rpps as rp
        return rp.profile.load(self.decoder.name, **self.decoder.params).capture

def _is_signals_file(name):
    """Whether rx's first argument is a signals file, not a profile"""
    if not name.endswith(".json"):
        return False
    try:
        return "rpps_signals" in json.loads(Path(name).read_text())
    except (OSError, ValueError, TypeError):
        return False

class SignalPcaps:
    """`--pcaps`: a packets.pcapng in each signal's folder (made when its first packet comes), the signal's own packets"""
    def __init__(self, rp, clock):
        self.rp, self.clock = rp, clock
        self.sinks, self._written = {}, set() # {folder: (sink, its file)} of those open; folders written before

    def write(self, found, status, names):
        """found: (key, packets) pairs; status: {key: the receiver's status, with its folder}; names: {key: interface name}"""
        for key, some in found:
            folder = (status.get(key) or {}).get("folder")
            if folder:
                if folder not in self.sinks: # (a signal received again adds a section to its file)
                    f = open(Path(folder)/"packets.pcapng", "ab" if folder in self._written else "wb", buffering=0)
                    self.sinks[folder] = (self.rp.source.PcapSink(f, clock=self.clock), f)
                    self._written.add(folder)
                self.sinks[folder][0].write(some, interface=names.get(key))
        if self.sinks: # (a run of hours has hundreds of receivers: no file stays open for one that has ended)
            ended = {st.get("folder") for st in status.values() if st.get("state") in ("done", "failed")}
            for folder in ended & set(self.sinks):
                self.sinks.pop(folder)[1].close()

    def close(self):
        for _, f in self.sinks.values():
            f.close()
        self.sinks.clear()

# What `rx signals.json` takes: the file says what each signal's receiver is
ONE_PROFILE = ("sps", "param", "sync", "branch", "messages", "kinds", "pcap_rpps", "tun", "tap")

def _rx_signals(args):
    """Receive every signal of a signals file (rp.analysis.SignalFile) at once, each a process (rp.profile.Receiver):
    --out: a folder per signal (bits.bin, messages.jsonl) and status.jsonl; --pcap: one capture, an interface per signal
    and kind; --pcaps: a packets.pcapng in each signal's folder. The file is read again when it changes: a signal added, or whose "demod" changed, starts there; one gone or
    skipped stops. The source is the file's, unless a capture or --device is given.
    A signal memory has no room for waits (a capture is then read again for it); when memory is nearly gone the least
    by priority stops."""
    import rpps as rp
    given = [d for d in ONE_PROFILE if getattr(args, d) not in (None, False, [], 0.0)]
    if given:
        print(f"rx: {', '.join('--' + d.replace('_', '-') for d in given)} not with a signals file", file=sys.stderr)
        return 1
    if args.explain:
        return _explain(rp, args)
    if not args.out and not args.pcap:
        print("rx: give --out DIR or --pcap (else nothing comes of it)", file=sys.stderr)
        return 1
    path = Path(args.profile)
    try:
        _configured(rp, args)
        f = rp.analysis.SignalFile.load(path)
        for d in f.config:
            rp.add_config_path(path.parent/d)
        src, live = _signals_source(rp, args, f)
    except (ValueError, FileNotFoundError, KeyError) as e:
        print(e, file=sys.stderr)
        return 1
    from rpps.analysis.monitor.tracks import ranked
    out = None if not args.out else Path(args.out)
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
    log = None if out is None else open(out/"status.jsonl", "w")
    sink = rp.source.PcapSink(args.pcap, clock=args.pcap_clock) if args.pcap else None
    say = lambda line: print(line, file=sys.stderr, flush=True)
    each = SignalPcaps(rp, args.pcap_clock) if args.pcaps and out is not None else None
    rx = rp.profile.Receiver(src.Fs, cf=src.cf, out=out, packets=sink is not None or each is not None, drop=live, gpu=args.gpu)
    names, silent = {}, set()
    wanted = f # (the file as last read)

    def note(event, key=None, **more):
        if log is not None:
            log.write(json.dumps({"event": event, "id": key, "time": rx.position/rx.Fs, **more}, default=str) + "\n")
            log.flush()

    def packets(found):
        found = list(found)
        if sink is not None:
            for key, some in found:
                sink.write(some, interface=names[key])
        if each is not None:
            each.write(found, rx.status, names)

    def tell(event, key, status):
        if event == "waiting":
            note(event, key, why="memory")
            say(f"  {key}: waiting, the memory free holds no more")
            return
        note(event, key, **status)
        if event == "added":
            demod = watch.running[key]
            names[key] = f"{key} {_units().format((src.cf + demod['offset']), 'Hz', precision=4, prefix='M')} {demod['profile']}"
            say(f"+ {names[key]}{_where(status)}")
        elif event == "failed":
            say(f"! {names[key]}: {status['why']}")
        else:
            say(f"- {names[key]}: " + _counts(status))
            if event == "pruned":
                say(f"  {key}: waiting, the memory free holds no more")

    def least(running):
        entries = {s["id"]: s for s in wanted.signals}
        return ranked(running, entries.get)[-1]

    watch = rp.profile.Supervisor(rx, tell, packets=packets, least=least)

    def follow(f):
        """Run what the file says"""
        watch.follow({s["id"]: f.demod(s) for s in f.signals if f.demod(s) is not None})
        for s in f.signals:
            if f.demod(s) is None and not s.get("skip") and s["id"] not in silent:
                silent.add(s["id"])
                note("no profile", s["id"], offset=s["offset"])
                say(f"  {s['id']}: no profile, not received")

    stamp, reported, stopped = path.stat().st_mtime_ns, time.monotonic(), False
    t0, earlier = time.monotonic(), 0 # (samples of the passes before this one)

    def receive(src):
        nonlocal wanted, stamp, reported
        for block in src(args.block):
            watch.feed(block.data, start=block.meta.pos)
            if (new := path.stat().st_mtime_ns) != stamp:
                stamp = new
                try:
                    wanted = rp.analysis.SignalFile.load(path)
                    follow(wanted)
                except ValueError as e: # (being edited: keep on with what runs)
                    say(f"rx: {e}")
            now = time.monotonic()
            if now - reported >= 1.0:
                reported = now
                watch.check()
                for key in watch.running:
                    note("status", key, **rx.status[key])
                    if args.status:
                        say(f"  {names[key]}: " + _counts(rx.status[key]))

    try:
        try:
            follow(f)
        except ValueError as e: # (--gpu require, and a signal that can't be)
            rx.close()
            say(f"rx: {e}")
            return 1
        receive(src)
        while watch.waiting and not live and args.file != "-": # (a capture is read again for those memory had no room for)
            earlier += watch.again()
            say("rx: reading the capture again for those that waited")
            follow(wanted)
            if not watch.running:
                break
            receive(_signals_source(rp, args, f)[0])
    except KeyboardInterrupt:
        stopped = True
    except BrokenPipeError:
        say("rx: the packet reader closed its end")
    finally:
        found = watch.close()
        if sink is not None or each is not None:
            try:
                packets(found)
                if sink is not None:
                    sink.close()
            except BrokenPipeError:
                pass
            if each is not None:
                each.close()
        watch.failures()
        for key in watch.running:
            note("end", key, **rx.status[key])
        if log is not None:
            log.close()
    for key in watch.running:
        say(f"{names[key]}: " + _counts(rx.status[key]))
    air, took = (earlier + rx.position)/rx.Fs, time.monotonic() - t0
    say(f"{air:.3g} s of samples in {took:.3g} s ({air/max(took, 1e-9):.2g}x real time)")
    return 130 if stopped and not live else 0

def _explain(rp, args):
    """`rx signals.json --explain`: where each signal would run, and why"""
    from rpps.profile.group import explain
    path = Path(args.profile)
    try:
        _configured(rp, args)
        f = rp.analysis.SignalFile.load(path)
        for d in f.config:
            rp.add_config_path(path.parent/d)
    except (ValueError, FileNotFoundError, KeyError) as e:
        print(e, file=sys.stderr)
        return 1
    Fs = args.fs or f.source["Fs"]
    cf = args.cf or f.source["cf"]
    demods = {s["id"]: d for s in f.signals if (d := f.demod(s)) is not None}
    for key, (group, why) in explain(demods, Fs, cf=cf).items():
        d = demods[key]
        where = f"GPU group {group}" if group is not None else f"host: {why}"
        print(f"{key} {_units().format(((cf or 0.0) + d.get('offset', 0.0)), 'Hz', precision=4, prefix='M')} {d['profile']}: {where}")
    for s in f.signals:
        if f.demod(s) is None:
            print(f"{s['id']}: not received ({'skipped' if s.get('skip') else 'no profile'})")
    return 0

def _where(st):
    """Where a signal runs, in words, when a GPU was asked for"""
    if "gpu" in st:
        return f" (GPU group {st['gpu']})"
    return f" (host: {st['host']})" if "host" in st else ""

def _gpu_option(p):
    p.add_argument("--gpu", nargs="?", const=True, default=False, choices=("require",),
                   help="signals file: receive signals of one profile together on a GPU where they can be; require: "
                   "refuse any that can't")

def _counts(st):
    """A signal's status in words"""
    if st["state"] == "failed":
        return f"failed: {st['why']}"
    text = f"{st.get('messages', 0)} messages ({st.get('failed', 0)} failed), {st.get('bits', 0)} bits"
    if st.get("dropped"):
        text += f", {st['dropped']} samples dropped"
    return text

def _groups(f):
    """A line for each thing a signals file holds over several channels (rp.analysis.SignalFile.groups)"""
    said = {"hopping": "{profile}: one hopping signal, on {n} channels", "network": "{profile}: one network, of {n} carriers"}
    return [said[g["kind"]].format(profile=g["profile"], n=len(g["offsets"])) for g in f.groups()]

def _summary(f):
    """A signals file's channels in words: those with a profile a line each, the others counted"""
    from rpps.profile.describe import of_signal
    cf = f.source["cf"]
    lines, unnamed = [], 0
    by_id = {s["id"]: s for s in f.signals}
    for c in f.summary():
        if c["profile"] is None:
            unnamed += 1
            continue
        got = c["received"]
        ids = ", ".join(map(str, c["ids"][:6])) + (", ..." if len(c["ids"]) > 6 else "")
        lines.append(f"{_units().format((cf + c['offset']), 'Hz', precision=4, prefix='M')} {c['profile']}: " +
                     _counts({"state": "done", **got}) + f" (signal{'s' if len(c['ids']) > 1 else ''} {ids})")
        if said := of_signal(by_id[c["ids"][0]], cf):
            lines.append(f"    {said}")
    lines += _groups(f)
    if unnamed:
        lines.append(f"{unnamed} channel{'s' if unnamed > 1 else ''} not identified")
    return lines

def _signals_source(rp, args, f):
    """(the samples of `rx signals.json`, whether they come from a radio): the capture or --device given, else the file's"""
    from pysdrlib.file.sigmf import is_sigmf
    s = f.source
    if args.file is None and args.device is None:
        args.file = None if s.get("file") is None else str(f.file)
        args.device = s.get("device")
        args.gain = s.get("gain") if args.gain is None else args.gain
    for name, key in (("fs", "Fs"), ("cf", "cf"), ("fmt", "format")):
        if getattr(args, name) in (None, 0.0) and not (name == "fs" and is_sigmf(str(args.file or ""))):
            setattr(args, name, s.get(key) if s.get(key) is not None else getattr(args, name))
    if args.device is not None:
        if args.file is not None:
            raise ValueError("a capture file or --device, one of them")
        return _device(rp, args), True
    return _capture(rp, args)[0], False

class _BitFile:
    """`rx --out`: bits written to a file as they come, MSB first, the last byte padded; path None: only counted"""
    def __init__(self, path):
        self.f = None if path is None else open(path, "wb")
        self.count, self.rest = 0, None

    def add(self, bits):
        import numpy as np
        self.count += len(bits)
        if self.f is None:
            return
        if self.rest is not None:
            bits = np.concatenate((self.rest, bits))
        whole = len(bits)//8*8
        self.f.write(np.packbits(bits[:whole]).tobytes())
        self.f.flush()
        self.rest = bits[whole:].copy()

    def close(self):
        import numpy as np
        if self.f is not None and not self.f.closed:
            if self.rest is not None and len(self.rest):
                self.f.write(np.packbits(self.rest).tobytes())
            self.f.close()

def _fields(pairs):
    """--field NAME=VALUE, a STEP.NAME one under its step (a profile that ends in branches)"""
    out = {}
    for k, v in _params(pairs).items():
        step, dot, name = k.partition(".")
        if dot:
            out.setdefault(step, {})[name] = v
        else:
            out[k] = v
    return out

def cmd_tx(args):
    """Transmit with a profile: data (a file's bytes, or random) or packets (from a Linux TUN/TAP interface or a pcap, each
    undone by the profile's capture rule) through its transforms to samples, in a file or out of a radio (--device)

    --packet N splits the data into packets of N bytes, each sent as a burst of its own (its pulses complete), --gap
    seconds apart; otherwise it is one stream. A profile with a burst step places the bursts itself (rpps.sync.BurstTx):
    --gap overrides its gap_s, --hop its carrier offsets, --rate-out its output rate (MF-TDMA, hopping). --field
    NAME=VALUE sets the fields of every frame's header (the profile's schedule or defaults otherwise).

    A profile that ends in branches sends each packet, or --packet bytes, as a frame of --kind's branch; its other
    fields are --field STEP.NAME=VALUE (what a sync step would find too: dmr/burst's fs.word=bs_data).

    From an interface (--from-tun, --from-tap) each packet goes out as it comes, as a burst of its own; one the profile
    can't send is left out (and said), and Ctrl-C ends it.

    A profile that says what its transmitter sends with no data (an "idle" block) sends packets of an interface or a pcap as one
    stream that never stops (rpps.profile.ContinuousTx): its idle (flags, null packets) whenever no packet is waiting, and each
    packet where the idle unit being sent ends, with no key-up and no silence between. A profile that has none keys up for each
    packet (a burst profile places its own bursts). --no-continuous keeps a profile that has idle to a burst a packet (so does --gap, --hop or --rate-out);
    --continuous sends data (--in, --random) the same way; --idle sends the idle alone, for --duration. From an interface it
    needs a radio (--device)."""
    import numpy as np
    import rpps as rp
    try:
        _configured(rp, args)
    except (ValueError, FileNotFoundError, KeyError) as e:
        print(e, file=sys.stderr)
        return 1
    if (args.out is None) == (args.device is None):
        raise SystemExit("tx: a sample file or --device, one of them")
    p = rp.profile.load(args.profile, **_params(args.param))
    packets = args.from_tun or args.from_tap or args.from_pcap
    from_lt = (args.from_tun or "").partition(":")[2] or ("raw" if args.from_tun else "ethernet" if args.from_tap else None)
    if args.continuous is None: # (the profile says: a transmitter that never stops sends the packets as a stream, where it can be kept up)
        live_without_radio = bool(args.from_tun or args.from_tap) and not args.device
        spaced = args.gap is not None or bool(args.hop) or bool(args.rate_out) # (asked for the gaps of a burst a packet)
        if packets and not spaced and not live_without_radio and p.stream() and not p.continuous():
            raise SystemExit(f"tx: {p.name} is a stream that never stops, and its definition does not say what it sends with no "
                             f"data (an \"idle\" block, rpps.profile.idle): that fact is missing, so its packets are not sent as "
                             f"the stream they are. --no-continuous sends each packet on its own, --gap bursts spaced by it")
        args.continuous = bool(args.idle) or bool(packets and not spaced and not live_without_radio and p.continuous())
    if args.continuous:
        return _tx_continuous(rp, args, p, from_lt, packets)
    if args.duration is not None or args.idle:
        raise SystemExit("tx: --duration and --idle are for a continuous transmitter")
    enc = rp.profile.Encoder(p, args.rate, kind=args.kind, fields=_fields(args.field) or None, gap=args.gap,
                             hop=[_hz(f) for f in args.hop.split(",")] if args.hop else None, rate_out=args.rate_out,
                             linktype=from_lt)
    if not enc.bursts and not (args.packet or packets):
        enc.gap = None # (one stream: no silence after it)
    sink, n_out, n_in = None, 0, 0
    live = bool(args.from_tun or args.from_tap) # (packets as the system sends them: each its own burst)
    def opened(Fs):
        try:
            if args.device:
                return rp.source.DeviceSink(_radio(args), cf=args.cf, Fs=Fs, tx_gain=args.gain, bursts=live)
            return _sample_sink(rp, args.out, args.fmt)
        except ValueError as e: # (the radio's fault, not a packet's: it ends the run)
            raise RuntimeError(str(e)) from e
    def report(**said):
        if args.report:
            print(json.dumps(said), flush=True)
    status = TxStatus() if args.status else None
    def put(o):
        nonlocal sink, n_out
        if sink is None:
            sink = opened(o.meta.Fs)
        sink.write(o)
        n_out += len(o)
        if status is not None:
            status.sent(o)
    fuzzing = bool(args.sweep or args.fuzz)
    if fuzzing and packets:
        raise SystemExit("tx: --sweep and --fuzz change frames of --in or --random data, not of packets")
    if args.log and not fuzzing:
        raise SystemExit("tx: --log lists the variants of --sweep and --fuzz")
    try:
        if fuzzing:
            data = Path(args.input).read_bytes() if args.input else \
                np.random.default_rng(args.seed).integers(0, 256, args.random, dtype=np.uint8).tobytes()
            sent, skipped = _tx_variants(rp, args, enc, data[:args.packet] if args.packet else data, put)
            print(f"{args.out or args.device}: {sent} variants sent through {args.profile}"
                  + (f", {skipped} that can't be built skipped" if skipped else ""))
            return 0
        elif packets:
            if args.from_pcap: # (each packet of its own link type: one the rule's converts from, or the rule's)
                from rpps.link.capture import by_dlt
                items = ((r.data, by_dlt(r.dlt)) for r in rp.source.Pcap(args.from_pcap))
            else:
                name, _, lt = (args.from_tun or args.from_tap).partition(":")
                tun = rp.source.Tun(name, mode="tun" if args.from_tun else "tap", linktype=lt or None)
                items = ((pkt, None) for pkt in tun.packets(timeout=args.timeout))
            if live and not enc.branches: # (the radio open before the first packet: what is wrong with it is said at once)
                probe = None
                with contextlib.suppress(ValueError): # (a frame of one byte it can't make: opened with the first packet)
                    probe = enc.single(b"\0")
                if probe is not None:
                    sink = opened(probe.meta.Fs)
            report(ready=True)
            sent, left = 0, 0
            try:
                for pkt, lt in items:
                    if status is not None:
                        status.bytes, status.packets = status.bytes + len(pkt), status.packets + 1
                    try:
                        data, fields = (pkt, None) if args.raw_packets else enc.unpacket(pkt, lt)
                        if live and not enc.branches:
                            put(enc.single(data, fields))
                        else:
                            put(enc.bits(data, fields, last=live))
                    except ValueError as e: # (a packet too long for a frame, of another link type...)
                        if not live:
                            raise
                        left += 1
                        report(packets=sent, bytes=n_in, samples=n_out, left=left, why=str(e))
                        continue
                    sent, n_in = sent + 1, n_in + len(pkt)
                    report(packets=sent, bytes=n_in, samples=n_out, left=left)
            except KeyboardInterrupt:
                if not live:
                    raise
            if not live:
                put(enc.flush())
        else:
            if args.input:
                data = np.frombuffer(Path(args.input).read_bytes(), np.uint8)
            else:
                data = np.random.default_rng(args.seed).integers(0, 256, args.random, dtype=np.uint8)
            bits = np.unpackbits(data).astype(bool)
            size = 8*args.packet if args.packet else len(bits)
            starts = list(range(0, len(bits), max(size, 1)))
            for k, a in enumerate(starts):
                if status is not None:
                    status.bytes = min(a + size, len(bits))//8
                put(enc.bits(bits[a:a + size], last=k == len(starts) - 1))
            n_in = len(data)
    except (ValueError, RuntimeError) as e: # (a radio that can't be opened or tuned, a value the profile refuses)
        print(e, file=sys.stderr)
        return 1
    finally:
        if sink is not None:
            sink.close()
        if status is not None:
            status.close()
    print(f"{args.out or args.device}: {n_out} samples at {_units().format(enc.Fs, 'Hz')} ({n_in} bytes"
          + (f" in {sent} packets" if packets else "") + f" through {args.profile})")
    return 0

def _tx_continuous(rp, args, p, from_lt, packets):
    """A continuous transmitter: the idle fill of the profile with the packets (or the data) put into it, out of a radio or
    into a file"""
    import numpy as np
    enc = rp.profile.Encoder(p, args.rate, kind=args.kind, fields=_fields(args.field) or None, linktype=from_lt, continuous=True)
    if args.sweep or args.fuzz or args.gap is not None or args.hop or args.rate_out:
        raise SystemExit("tx: a continuous transmitter has no --sweep, --fuzz, --gap, --hop or --rate-out: the profile's idle is the gap")
    live = bool(args.from_tun or args.from_tap)
    if live and not args.device:
        raise SystemExit("tx: an interface needs a radio (--device): a file takes samples as fast as they are made")
    if args.idle and args.duration is None:
        raise SystemExit("tx: --idle sends nothing else: give --duration")
    items, convert = None, None
    if args.from_pcap:
        from rpps.link.capture import by_dlt
        items = ((r.data, by_dlt(r.dlt)) for r in rp.source.Pcap(args.from_pcap))
    elif live:
        name, _, lt = (args.from_tun or args.from_tap).partition(":")
        tun = rp.source.Tun(name, mode="tun" if args.from_tun else "tap", linktype=lt or None)
        items = ((pkt, None) for pkt in tun.packets(timeout=args.timeout))
    elif not args.idle:
        data = Path(args.input).read_bytes() if args.input else \
            np.random.default_rng(args.seed).integers(0, 256, args.random, dtype=np.uint8).tobytes()
        size = args.packet or max(len(data), 1)
        items = ((data[a:a + size], None) for a in range(0, len(data), size))
        convert = lambda pkt, lt: (pkt, None) # (data are frames' bytes, not packets of a capture rule)
    if args.raw_packets:
        convert = lambda pkt, lt: (pkt, None)
    def report(**said):
        if args.report:
            print(json.dumps(said), flush=True)
    def opened(Fs):
        try:
            sink = rp.source.DeviceSink(_radio(args), cf=args.cf, Fs=Fs, tx_gain=args.gain) if args.device else \
                _sample_sink(rp, args.out, args.fmt)
        except ValueError as e:
            raise RuntimeError(str(e)) from e
        where = f"{args.device} at {_units().format(args.cf, 'Hz')}" if args.device and args.cf else (args.device or args.out)
        print(f"transmitting continuously on {where} through {args.profile}: "
              + (f"for {args.duration} s" if args.duration is not None else "until it ends (Ctrl-C)"), file=sys.stderr, flush=True)
        report(ready=True)
        return sink
    pump = rp.profile.ContinuousTx(enc, opened, items, lossless=not live, convert=convert, report=report if args.report else None)
    try:
        stats = pump.run(args.duration)
    except (ValueError, RuntimeError) as e:
        print(e, file=sys.stderr)
        return 1
    finally:
        if pump.sink is not None:
            pump.sink.close()
    print(f"{args.out or args.device}: {stats['samples']} samples at {_units().format(enc.Fs, 'Hz')} "
          f"({stats['idle']} of them idle; {stats['packets']} packets, {stats['bytes']} bytes"
          + (f", {stats['left']} left out" if stats["left"] else "") + (f", {stats['dropped']} dropped" if stats["dropped"] else "")
          + (f", {stats['underruns']} samples of underrun" if stats["underruns"] else "")
          + (f", latency {1000*stats['latency_s']:.0f} ms (at most {1000*stats['latency_max_s']:.0f})" if stats["latency_s"] is not None else "")
          + f") through {args.profile}")
    return 0

def _tx_variants(rp, args, enc, payload, put):
    """--sweep and --fuzz: each variant a frame of its own with quiet after it, and a JSON line of it to --log. (sent,
    those that could not be built)"""
    import numpy as np
    gap = rp.profile.settings.fuzz.GAP if args.gap is None else args.gap
    sweeps = dict(kv.split("=", 1) for kv in args.sweep)
    log = open(args.log, "w") if args.log else None
    sent = skipped = 0
    try:
        for v in rp.profile.fuzz.variants(enc.header(), payload, sweeps, args.fuzz, args.seed):
            try:
                out = enc.single(v.payload, override=v.override, spoil=v.spoil)
                said = v.to_dict()
            except ValueError as e: # (a value or a length the frame can't hold)
                out, said, skipped = None, {**v.to_dict(), "skipped": str(e)}, skipped + 1
            if log is not None: # (before it goes out: what a receiver fell over on is the last line)
                log.write(json.dumps(said) + "\n")
                log.flush()
            if out is None:
                continue
            quiet = np.zeros(int(round(gap*out.meta.Fs)), np.complex64)
            put(rp.Data(np.concatenate((out.data, quiet)), Fs=out.meta.Fs))
            sent += 1
    finally:
        if log is not None:
            log.close()
    return sent, skipped

def cmd_reply(args):
    """Answer what a profile receives (rp.profile.Responder, its rules a JSON file): from a radio or a capture, the replies
    out of a radio or into a sample file, one JSON line a reply on stdout"""
    import rpps as rp
    try:
        _configured(rp, args)
    except (ValueError, FileNotFoundError, KeyError) as e:
        print(e, file=sys.stderr)
        return 1
    if (args.file is None) == (args.device is None):
        raise SystemExit("reply: a capture file or --device, one of them")
    if args.out is None and args.tx_device is None and args.device is None:
        raise SystemExit("reply: --out FILE, --tx-device, or the --device that receives")
    if args.delay is not None and (args.tx_device is not None or args.device is None):
        raise SystemExit("reply: --delay is a time of the receiving radio's clock, which the transmitting radio is: --device, "
                         "no --tx-device")
    params = _params(args.param)
    sink = src = None
    try:
        src = _device(rp, args) if args.device else _capture(rp, args)[0]
        dec = rp.profile.Decoder(args.profile, Fs=src.Fs, cf=src.cf or None, **params)
        try:
            rules = json.loads(Path(args.rules).read_text())
        except json.JSONDecodeError as e:
            raise ValueError(f"reply rules {args.rules}: not JSON: {e}") from None
        sends = [r["send"] for r in (rules.get("rules", []) if isinstance(rules, dict) else rules) if r.get("send")]
        other = next((s for s in sends if "profile" in s), None) # (replies on another profile: an uplink)
        enc = None if other is not None and all("profile" in s for s in sends) else rp.profile.Encoder(args.profile, args.rate, **params)
        answer = rp.profile.Responder(enc, rules, limit=args.count)
        if enc is not None:
            rate = enc.single(b"\0").meta.Fs # (the replies' sample rate)
        else: # (its params may come from what is received: the rate is its definition's)
            sps = rp.profile.load(other["profile"]).params.get("sps", 1)
            rate = float(other["rate"])*sps
        if args.out is not None:
            sink = rp.source.Sink(args.out_fmt, args.out)
        else: # (one radio, full duplex, unless --tx-device names another)
            timed = args.delay is not None or any("at" in s for s in sends)
            sink = rp.source.DeviceSink(args.tx_device or src.sdr, cf=args.tx_cf or args.cf or src.cf, Fs=rate, tx_gain=args.tx_gain,
                                        bursts=timed)
        block = args.block or max(int(src.Fs*1e-3), 1) # (a millisecond: what a reply waits for)
        for b in src(block):
            for m in dec.feed(b.data, start=b.meta.pos, time=b.meta.time_of(0)):
                _reply(answer, m, sink, args)
        for m in dec.close():
            _reply(answer, m, sink, args)
    except KeyboardInterrupt:
        pass
    except (ValueError, FileNotFoundError, KeyError) as e:
        print(e, file=sys.stderr)
        return 1
    finally:
        if sink is not None:
            sink.close()
    print(f"reply: {answer.sent} sent", file=sys.stderr)
    return 0

def _reply(answer, message, sink, args):
    from pysdrlib import err
    from rpps.source import DeviceSink
    t = time.perf_counter()
    out = answer(message)
    if out is None:
        return
    made = round(1e3*(time.perf_counter() - t), 2)
    late = False
    at = answer.at if answer.at is not None else None if args.delay is None else message.time + args.delay
    if at is not None and isinstance(sink, DeviceSink):
        try:
            sink.write(out, at=at)
        except err.Late: # (the time had passed by the time the reply was made: it goes now)
            late = True
            sink.write(out)
    else:
        sink.write(out)
    name, payload, fields = answer.last
    print(json.dumps({"rule": name, "sample": message.sample, "fields": fields, "payload": payload.hex(),
                      "made_ms": made, **({} if answer.at is None else {"at": answer.at}),
                      **({"late": True} if late else {})}), flush=True)


def _wireshark_plugins():
    """Wireshark's personal Lua plugins folder"""
    if sys.platform == "win32":
        return Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming")) / "Wireshark" / "plugins"
    return Path.home() / ".local" / "lib" / "wireshark" / "plugins"

def _wireshark_profile():
    """Wireshark's personal configuration profile RPPS (`wireshark -C RPPS`)"""
    if sys.platform == "win32":
        return Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming")) / "Wireshark" / "profiles" / "RPPS"
    return Path.home() / ".config" / "wireshark" / "profiles" / "RPPS"

SWEEP_FILTER = 'frame.interface_name == "rpps:sweep"'

def _profile_files():
    """{file: text} of the profile RPPS: the spectrum's packets dimmed, a button that hides them and one for the monitor's log"""
    q = lambda v: '"' + str(v).replace("\\", "\\x5c").replace('"', "\\x22") + '"' # (a UAT writes a quote as \x22)
    buttons = "\n".join(",".join(q(v) for v in row) for row in (
        ("TRUE", "Hide Spectrum", f"!({SWEEP_FILTER})", "Hide the spectrum packets (Tools > RPPS live spectrum shows them)"),
        ("TRUE", "Signal log", 'frame.interface_name == "rpps:status"', "Only the monitor's log: each signal found, identified or not, received")))
    return {"dfilter_buttons": "# This file is automatically generated. BE CAREFUL MODIFYING.\n"
                               '#"Enabled","Label","Filter","Comment"\n' + buttons + "\n",
            "colorfilters": "# This file is automatically generated. BE CAREFUL MODIFYING.\n"
                            f"@RPPS spectrum@{SWEEP_FILTER}@[40863,40863,40863][65535,65535,65535]\n"}

def cmd_wireshark(args):
    from rpps.source.pcap import DISSECTOR
    if args.install is None:
        print(DISSECTOR) # (alone on its line: wireshark -X lua_script:"$(rpps wireshark)")
        return 0
    folder = Path(args.install) if args.install else _wireshark_plugins()
    folder.mkdir(parents=True, exist_ok=True)
    print(f"wrote {shutil.copy(DISSECTOR, folder / DISSECTOR.name)}")
    if not args.install: # (the personal folders: also the profile with the spectrum's I/O graphs)
        profile = _wireshark_profile()
        profile.mkdir(parents=True, exist_ok=True)
        for name, text in _profile_files().items():
            (profile / name).write_text(text)
        print(f"wrote the profile RPPS ({profile}): the spectrum's packets dimmed, and a button that hides them (wireshark -C RPPS)")
    return 0

def add_rx(sub):
    p_rx = sub.add_parser("rx", help="receive a capture file with a profile, or every signal of a signals file")
    p_rx.add_argument("profile", help="profile, e.g. dvbs2/normal; or a signals file (`rpps identify`'s): --out is then a "
                      "folder, a signal each")
    _capture_args(p_rx, radio=True)
    p_rx.add_argument("--as", dest="input", choices=("samples", "symbols", "bits"), help="what the file holds (default: "
                      "by the file and what the profile's first step takes)")
    _bits_format_arg(p_rx)
    p_rx.add_argument("--sps", type=float, default=0.0, help="samples per symbol (default: the profile's sps parameter)")
    _front_args(p_rx)
    p_rx.add_argument("--block", type=_count, default=1 << 16, help="samples per block (default: 65536)")
    _param_arg(p_rx)
    p_rx.add_argument("--sync", action="append", default=[], metavar="KIND=METHOD", help="a sync method, e.g. timing=known (repeatable)")
    p_rx.add_argument("--out", help="write the bits out as bytes here")
    p_rx.add_argument("--branch", help="a profile that branches: the branch whose bits go out (default: the last)")
    p_rx.add_argument("--status", action="store_true", help="on stderr as it goes: samples read, messages, failed checks, "
                      "drops")
    p_rx.add_argument("--messages", action="store_true", help="print every frame decoded, one JSON line each (to stdout)")
    p_rx.add_argument("--against", metavar="FILE", help="compare the frames received with another decoder's: a file with a frame "
                      "a line in hex (or lines of --messages); says how many match, which were missed and which are extra")
    p_rx.add_argument("--kinds", metavar="KIND,...", help="only these message kinds, and only the steps they need "
                      "(default: all; rp.profile.info(name).kinds lists them)")
    p_rx.add_argument("--pcap", metavar="TARGET", help="every frame as a packet (the profile's capture rules), pcapng to a "
                      "file, a FIFO, - (stdout: | wireshark -k -i -) or pipe:NAME (Windows: wireshark -k -i \\\\.\\pipe\\NAME)")
    p_rx.add_argument("--pcap-rpps", action="store_true", help="--pcap: every packet in RPPS's header for the dissector `rpps wireshark` names")
    p_rx.add_argument("--pcap-clock", default="message", choices=("message", "wall"),
                      help="--pcap: stamp packets with their message's time (default) or the time they are written")
    p_rx.add_argument("--pcaps", action="store_true",
                      help="a signals file with --out: also a packets.pcapng in each signal's folder")
    p_rx.add_argument("--tun", action="append", default=[], metavar="NAME[:LINKTYPE]",
                      help="write packets of this link type (default raw IP) onto a Linux TUN interface (repeatable)")
    p_rx.add_argument("--tap", action="append", default=[], metavar="NAME", help="write Ethernet packets onto a Linux TAP interface")
    _gpu_option(p_rx)
    p_rx.add_argument("--explain", action="store_true", help="signals file: say where each signal would run, and why, "
                      "then stop")
    _options(p_rx)
    p_rx.set_defaults(fn=cmd_rx)

def _rx_input(p, args):
    """What `rpps rx` was given: "samples", "symbols" (one complex value a symbol) or "bits". --as says it; else --format
    is bits, a complex .npy with no --fs symbols, and otherwise what the profile's first step takes (a conjugate or a
    skip aside, which take any)"""
    if args.input:
        return args.input
    if args.format is not None:
        return "bits"
    if str(args.file).lower().endswith(".wav"):
        return "samples"
    if args.fs is None and str(args.file).endswith(".npy") and Path(args.file).is_file():
        import numpy as np
        if np.iscomplexobj(np.load(args.file, mmap_mode="r")):
            return "symbols"
    first = next((s for s in p.steps if (s.category, s.kind) != ("signal", "conjugate") and not ((s.category, s.kind) == ("code", "take") and "every" not in s.spec)), None)
    if first is None:
        return "samples"
    if first.category == "symbol":
        return "symbols"
    word = (first.category, first.kind) == ("sync", "find_word") and type(first.obj).__name__ != "FrameSync"
    if first.category in ("code", "link") or (first.category, first.kind) == ("sync", "find_period") or word:
        return "bits"
    return "samples"

def _decided(rp, args, what):
    """The source of a file of symbols or of bits. Bits: one a byte, packed (first bit the most significant) or .npy
    (--format; else by what it holds)"""
    import numpy as np
    from .analyze import _read_samples
    path = str(args.file)
    if what == "symbols":
        x = np.asarray(_read_samples(rp, path, args.fmt)).reshape(-1)
        if not np.iscomplexobj(x):
            raise ValueError(f"{path}: symbols are complex values (--as bits for bits)")
        return rp.source.Memory(x.astype(np.complex64), Fs=args.fs or 1.0, sps=1)
    return rp.source.Memory(rp.source.read_bits(path, args.format).astype(bool), Fs=args.fs or 1.0, sps=1)

def _read(src, block, mon):
    """The blocks of a source, read in a thread of their own: the processing is never what the source waits for. A radio's queue
    holds settings.monitor.QUEUE seconds, and drops what comes past that (counted in the stream's `dropped`); a file's waits"""
    from rpps.analysis import settings
    s = settings.monitor
    n = int(block or max(1 << 16, 4096*round(s.BLOCK*src.Fs/4096)))
    return src(n).threaded(depth=max(2, int(s.QUEUE*src.Fs/n)), drop=mon.live)


@contextlib.contextmanager
def _interruptible():
    """Ctrl-C and a plain kill (docker stop, a service manager, rpps serve) both end a run in order, though the shell that
    started it had interrupts ignored. Only from the main thread: elsewhere there is nothing to set"""
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    before = {sig: signal.signal(sig, signal.default_int_handler) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        yield
    finally:
        for sig, handler in before.items():
            signal.signal(sig, signal.SIG_DFL if handler is None else handler)

def cmd_monitor(args):
    """Follow a capture or a radio (rp.analysis.Monitor): its signals surveyed as it goes, identified in the background
    and received; --out holds signals.json (edit it as it runs), a folder a signal and status.jsonl"""
    with _interruptible():
        try:
            return _monitor(args)
        except KeyboardInterrupt: # (stopped before it was reading, or a second time: nothing more to keep)
            print("stopped", file=sys.stderr)
            return 130

def _controls(stream):
    """What is told to a run through `stream` (`monitor --control`), a JSON object a line -> the queue they arrive in"""
    said = queue.SimpleQueue()
    def read():
        with contextlib.suppress(OSError, ValueError): # (closed under us: nothing more to hear)
            for line in stream:
                with contextlib.suppress(ValueError):
                    if isinstance(told := json.loads(line), dict):
                        said.put(told)
    threading.Thread(target=read, daemon=True).start()
    return said

def _radio_controls(sdr):
    """What can be set on the radio being read (pysdrlib.controls), as plain data; []: it says none (not a radio)"""
    from pysdrlib import controls
    try:
        return [c.json() for c in controls.controls(sdr)]
    except Exception: # (a network stream, or a radio that went away: its events say so)
        return []

def _monitor(args):
    import math
    import time
    import numpy as np
    import rpps as rp
    from rpps.analysis import settings
    try:
        _configured(rp, args)
        if (args.file is None) == (args.device is None):
            raise ValueError("a capture file or --device, one of them")
        if args.device: # (some radios take tens of seconds)
            print(f"monitor: opening {args.device}", file=sys.stderr, flush=True)
        src = _device(rp, args) if args.device else _capture(rp, args)[0]
    except (ValueError, FileNotFoundError, KeyError) as e:
        print(e, file=sys.stderr)
        return 1
    if args.device:
        print(f"monitor: {args.device} is open", file=sys.stderr, flush=True)
    band = None
    if args.band is not None:
        band = tuple(f - src.cf for f in args.band)
        if not band[0] < band[1] or band[1] < -src.Fs/2 or band[0] > src.Fs/2:
            print(f"--band {args.band[0]:g} {args.band[1]:g}: low below high, and inside the stream's {src.cf - src.Fs/2:g} to {src.cf + src.Fs/2:g} Hz", file=sys.stderr)
            return 1
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log = open(out/"status.jsonl", "w")
    sink = rp.source.PcapSink(args.pcap, clock=args.pcap_clock) if args.pcap else None
    each = SignalPcaps(rp, args.pcap_clock) if args.pcaps else None
    say = lambda line: print(line, file=sys.stderr, flush=True)
    on_log = getattr(args, "on_log", None) # (what `rpps extcap` sets: the signals' status into the capture)

    def report(event, key, info):
        log.write(json.dumps({"event": event, "id": key, **info}, default=str) + "\n")
        log.flush()
        if event == "burst": # (several a second: for the display, not for a person)
            return
        name = mon.names.get(key, f"signal {key}") if key is not None else "monitor"
        words = {"appeared": lambda: f"appeared at {_units().format((src.cf + info['offset']), 'Hz', precision=4, prefix='M')}, {info['width']/1e3:.4g} kHz wide",
                 "identified": lambda: info["profile"] + (f" (time plan: rp.plan.builder({info['plan'].removeprefix('builder/')!r}))" if info.get("plan") else "")
                               if info["profile"] else f"not identified ({info['unsolved']})",
                 "receiving": lambda: "receiving" + _where(info), "stopped": lambda: _counts(info), "gone": lambda: "gone",
                 "stalled": lambda: "nothing good lately: identifying again", "waiting": lambda: f"waiting: {info['why']}",
                 "pruned": lambda: f"stopped: {info['why']}",
                 "failed": lambda: f"failed: {info['why']}"}
        line = f"{name}: " + words[event]()[:100]
        if event == "identified" and info.get("summary"):
            line += f"  [{info['summary']}]"
        say(f"{info['time']:8.2f} s  {line}")
        if on_log is not None:
            on_log(line)

    def packets(found):
        found = list(found)
        if sink is not None:
            for key, some in found:
                sink.write(some, interface=mon.names[key])
        if each is not None:
            each.write(found, mon.status, mon.names)

    stopped, t0, reported = False, time.monotonic(), -math.inf
    controls = _controls(sys.stdin) if args.control else None
    paused = False
    peak, had = 0.0, None # the strongest sample since the last "health" line, and (when, samples) of that line
    radio_last = None # (the radio's own status, pysdrlib's Device.status(): written when it changes)
    clock_at = 0.0 # the stream's second of the last "clock" line
    logged = {} # id: the status last written (one that has ended says the same for the rest of the run)
    identify = {"paths": args.config if args.only else None, "tags": None if not args.tags else args.tags.split(","),
                "blind": args.blind}
    try:
        mon = rp.analysis.Monitor(src.Fs, out, cf=src.cf, live=args.device is not None, jobs=args.jobs,
                                  max_signals=args.max, hold=args.hold, capture=args.capture, stale=args.stale,
                                  packets=sink is not None or each is not None, report=report, identify=identify, gpu=args.gpu,
                                  keep=args.keep, spectrum=args.spectrum, band=band)
    except ValueError as e:
        print(e, file=sys.stderr)
        return 1
    unlocked = False # (as the radio says it: a reference it is not using reads as not locked in its status)
    def radio_said(ev): # (the radio's own report: its lock, a stall; its lost samples and overload are said below)
        nonlocal unlocked
        if ev.kind in ("unlocked", "relocked"):
            unlocked = ev.kind == "unlocked"
        if ev.kind in ("unlocked", "relocked", "stalled", "reconnected"):
            say(f"monitor: {ev.what} (sample {ev.sample})")
    def health(rate=None):
        said = {"event": "health", "time": mon.position/mon.Fs, "samples": mon.position, "lost": src.stream.dropped, "rate": rate,
                "peak_dbfs": round(20*math.log10(peak), 1) if peak > 0 else None, "overload": overloaded, "gain_db": None,
                "unlocked": unlocked, "paused": paused}
        if args.device and hasattr(src.sdr, "get_rx_gain_db"):
            with contextlib.suppress(Exception): # (as the status: a radio that went away says so itself)
                said["gain_db"] = src.sdr.get_rx_gain_db()
        log.write(json.dumps(said, default=str) + "\n")
        log.flush()

    revision, listed = None, None
    def controls_now(again=False):
        """The radio's controls into the log, where they are not what was last written"""
        nonlocal revision, listed
        if not args.device:
            return
        with contextlib.suppress(Exception):
            now = src.sdr.get_controls_revision()
            if not again and now == revision:
                return
            revision = now
        found = _radio_controls(src.sdr)
        if found != listed:
            listed = found
            log.write(json.dumps({"event": "controls", "controls": found, "time": mon.position/mon.Fs}, default=str) + "\n")
            log.flush()

    applied = queue.SimpleQueue() # (ok, what came of it), from the thread that reads
    def apply(key, value): # (on that thread: a gain searched for reads the radio itself)
        try:
            from pysdrlib import controls as radio
            got, note = radio.apply_noted(src.sdr, key, value)
            applied.put((True, f"{key}: {note or (f'{got:.4g}' if isinstance(got, float) else radio.show(got))}"))
        except Exception as e: # (what the radio refuses: any of pysdrlib's errors)
            applied.put((False, f"{key} is as it was: {e}"))

    def heard():
        nonlocal paused, had
        while not applied.empty():
            ok, text = applied.get()
            mon.regain() # (what was heard before is at another level)
            say(f"monitor: {text}")
            log.write(json.dumps({"event": "control", "ok": ok, "text": text, "time": mon.position/mon.Fs}) + "\n")
            controls_now(again=True)
            health()
        while controls is not None and not controls.empty():
            told = controls.get()
            if "set" in told and args.device:
                src.between_blocks(functools.partial(apply, str(told["set"]), told.get("value")))
            if "retry" in told:
                ok = mon.identifier.retry(int(told["retry"]))
                say(f"monitor: signal {told['retry']} " + ("will be identified again" if ok else "cannot be tried again now"))
            if "pause" in told and bool(told["pause"]) != paused:
                paused, had = bool(told["pause"]), None
                if not paused:
                    mon.regain() # (what was held from before the pause is not one stretch with what comes now)
                say("monitor: paused" if paused else "monitor: going on")
                health()

    watching = contextlib.ExitStack()
    watching.enter_context(rp.events.watching(radio_said, rp.events.StreamEvent))
    try:
        on_block = getattr(args, "on_block", None) # (what `rpps extcap` sets: the spectrum)
        regained, overloaded = None, 0.0
        for block in _read(src, args.block, mon):
            heard()
            while paused and not args.device: # (a file waits where it is: a radio's samples are let by)
                time.sleep(0.1)
                heard()
            if paused:
                continue
            if (share := block.meta.stream.overload) > 2*overloaded: # (said again only when much worse)
                overloaded = share
                say(f"monitor: the radio's converter is overloaded ({share:.2%} at full scale): lower the gain, or --notch")
            at = block.meta.stream.gain_at
            if at is not None and at != regained and block.meta.pos >= at: # (the blocks queued before it are the old gain's)
                mon.regain()
                regained = at
            if len(block.data):
                peak = max(peak, float(np.abs(block.data[::7]).max())) # (one in 7: a level, not a measurement)
            found = mon.feed(block.data, start=block.meta.pos)
            if on_block is not None:
                on_block(block, sink, mon.present)
            if sink is not None or each is not None:
                packets(found)
            if (air := mon.position/mon.Fs) - clock_at >= settings.monitor.CLOCK: # (the page's clock: status lines come only on change)
                clock_at = air
                log.write(json.dumps({"event": "clock", "time": air}) + "\n")
            now = time.monotonic()
            if now - reported >= 1.0:
                reported = now
                if args.device and hasattr(src.sdr, "status"):
                    try:
                        radio = src.sdr.status()
                    except Exception: # (a radio that went away says so through its events)
                        radio = None
                    shown = None if radio is None else {k: v for k, v in radio.items() if k != "time"} # (its clock always moves)
                    if shown is not None and shown != radio_last:
                        radio_last = shown
                        log.write(json.dumps({"event": "radio", **radio, "time": mon.position/mon.Fs}, default=str) + "\n") # (the stream's seconds: not the radio's own clock)
                controls_now()
                health(None if had is None else (mon.position - had[1])/(now - had[0]))
                peak, had = 0.0, (now, mon.position)
                for key, st in mon.status.items():
                    if logged.get(key) != st:
                        logged[key] = dict(st)
                        log.write(json.dumps({"event": "status", "id": key, "time": mon.position/mon.Fs, **st}, default=str) + "\n")
                    if args.status and st["state"] != "done":
                        say(f"  {mon.names[key]}: " + _counts(st))
    except KeyboardInterrupt:
        stopped = True
    except BrokenPipeError:
        say("monitor: the packet reader closed its end")
    finally:
        watching.close()
        found = mon.close(finish=False if stopped else None) # (interrupted: stop now, whatever is under way)
        if sink is not None or each is not None:
            try:
                packets(found)
                if sink is not None:
                    sink.close()
            except BrokenPipeError:
                pass
            if each is not None:
                each.close()
        for key, st in mon.status.items():
            log.write(json.dumps({"event": "end", "id": key, "time": mon.position/mon.Fs, **st}, default=str) + "\n")
        log.write(json.dumps({"event": "end", "time": mon.position/mon.Fs}) + "\n") # (the run's own: it has ended)
        log.close()
    for key, st in mon.status.items():
        if st["state"] == "failed":
            say(f"{mon.names[key]}: " + _counts(st))
    for line in _summary(mon.file):
        say(line)
    air, took = mon.position/mon.Fs, time.monotonic() - t0
    say(f"{air:.3g} s of samples in {took:.3g} s ({air/max(took, 1e-9):.2g}x real time)")
    if (lost := src.stream.dropped) and mon.position:
        say(f"{lost:,} samples lost ({lost/(lost + mon.position):.2%}): the radio's, or blocks the processing was too far behind to take")
    return 130 if stopped and args.device is None else 0

def add_monitor(sub):
    p = sub.add_parser("monitor", help="follow a capture or radio: survey, identify and receive its signals as they come")
    _capture_args(p, radio=True)
    p.add_argument("--out", required=True, help="the folder: signals.json, a folder a signal, status.jsonl")
    p.add_argument("--pcap", metavar="TARGET", help="every frame as a packet, as `rx --pcap`")
    p.add_argument("--pcap-clock", default="message", choices=("message", "wall"), help="as `rx --pcap-clock`")
    p.add_argument("--pcaps", action="store_true", help="also a packets.pcapng in each signal's folder (its own frames as packets)")
    p.add_argument("--jobs", type=int, help="signals identified at once (default: 2, a radio's 1)")
    p.add_argument("--control", action="store_true", help='take commands from stdin as it runs, a JSON object a line: '
                   '{"pause": true}, {"set": "gain", "value": "30dB"} (a control of the radio, as pysdrlib.controls names them)')
    p.add_argument("--max", type=int, help="most signals received at once, the strongest first (default: no limit)")
    p.add_argument("--hold", type=_hold, help="seconds a signal gone stays (default: 2, and once identified 1 to 5 by how its profile is on)")
    p.add_argument("--capture", type=_time, help="seconds of a signal it is identified from (default: 1)")
    p.add_argument("--stale", type=_time, help="seconds of nothing good before identifying again, 0: never (default: 10)")
    p.add_argument("--blind", action="store_true", help="also the blind tools where no definition fits (slower)")
    p.add_argument("--block", type=_count, default=None, help="samples per block (default: settings.monitor.BLOCK seconds of the stream, 65536 samples at least)")
    p.add_argument("--status", action="store_true", help="each signal's counts as it goes")
    p.add_argument("--keep", action="store_true",
                   help="also each signal's samples, as <out>/captures/<id>.sigmf, to look into afterwards")
    p.add_argument("--spectrum", action="store_true",
                   help="also the stream's spectrum as it goes, as <out>/spectrum.jsonl, for a display")
    p.add_argument("--gpu", action="store_true", help="receive signals of one profile together on a GPU where they can be")
    p.add_argument("--band", nargs=2, type=_hz, metavar=("LOW", "HIGH"), help="only the signals centred between these frequencies [Hz], as 433.8M 434.0M (default: the whole stream)")
    _options(p, search=True)
    p.set_defaults(fn=cmd_monitor)

def add_record(sub):
    """`rpps record` is `pysdrlib record`: its options, and what it does"""
    from pysdrlib import options
    options.add_record_command(sub).set_defaults(fn=lambda args: args.run(args))

def add_tx(sub):
    p_tx = sub.add_parser("tx", help="transmit data or packets with a profile into a sample file or out of a radio")
    p_tx.add_argument("profile", help="profile, e.g. ble/adv")
    p_tx.add_argument("out", nargs="?", help="sample file to write, raw or .wav (complex samples as I and Q), or --device")
    _radio_args(p_tx, "transmit with a radio instead", gain="transmit gain, a fraction 0-1 of its range, or decibels (30dB)", receive=False)
    p_tx.add_argument("--cf", type=_hz, default=None, help="--device: transmit frequency [Hz]")
    p_tx.add_argument("--rate", type=_rate, required=True, help="rate of the data at the profile's first step (bits or symbols a second)")
    p_tx.add_argument("--fmt", help="sample format (default: what the output's extension names, else cf32)")
    src = p_tx.add_mutually_exclusive_group(required=True)
    src.add_argument("--in", dest="input", help="the data: this file's bytes")
    src.add_argument("--random", type=_size, help="the data: this many random bytes")
    src.add_argument("--from-tun", metavar="NAME[:LINKTYPE]", help="packets the system sends on a Linux TUN interface")
    src.add_argument("--from-tap", metavar="NAME", help="Ethernet frames the system sends on a Linux TAP interface")
    src.add_argument("--from-pcap", metavar="FILE", help="the packets of a pcap or pcapng capture (a FIFO is read as written)")
    src.add_argument("--idle", action="store_true", help="a continuous transmitter: nothing but the profile's idle, for --duration")
    p_tx.add_argument("--raw-packets", action="store_true",
                      help="packets: each packet's bytes are a frame's data, whatever the profile's capture rule says")
    p_tx.add_argument("--report", action="store_true", help="packets: a JSON line when ready, then one a packet, on stdout")
    p_tx.add_argument("--kind", help="packets: the message kind whose capture rule they follow (default: the profile's one)")
    p_tx.add_argument("--timeout", type=_time, default=None, help="--from-tun/tap: stop after this many seconds with no packet")
    p_tx.add_argument("--seed", type=int, default=0, help="seed of --random")
    p_tx.add_argument("--packet", type=_size, default=0, help="bytes a packet, each sent as a burst of its own")
    p_tx.add_argument("--gap", type=_time, default=None, help="seconds between packets (a burst profile: its gap_s otherwise)")
    p_tx.add_argument("--hop", default="", metavar="F1,F2,...", help="a burst profile: carrier offsets [Hz] cycled burst by burst")
    p_tx.add_argument("--rate-out", type=_hz, default=None, help="a burst profile: output sample rate (the bursts' own otherwise)")
    _param_arg(p_tx)
    p_tx.add_argument("--field", action="append", default=[], metavar="[STEP.]NAME=VALUE", help="a header field of every frame (repeatable)")
    p_tx.add_argument("--sweep", action="append", default=[], metavar="FIELD=SPEC", help="test a receiver: a frame for each "
                      "value of a header field (all, edges, lo..hi, a,b,c) or of payload_bytes (repeatable; rp.profile.fuzz)")
    p_tx.add_argument("--fuzz", type=_count, default=0, metavar="N", help="test a receiver: N frames made wrong at random "
                      "(--seed repeats them)")
    p_tx.add_argument("--log", metavar="FILE", help="--sweep, --fuzz: a JSON line of each frame, written before it is sent")
    p_tx.add_argument("--status", action="store_true", help="on stderr as it goes: bytes and packets in, samples out")
    p_tx.add_argument("--continuous", action=argparse.BooleanOptionalAction, default=None,
                      help="one stream that never stops: the profile's idle (flags, null packets) when no packet is waiting, each "
                      "packet put into it. Default: a profile with an \"idle\" block does it for packets (an interface needs "
                      "--device), any other keys up a burst a packet")
    p_tx.add_argument("--duration", type=_time, default=None, help="a continuous transmitter: stop after this many seconds of "
                      "the stream (else when a file or pcap ends, or at Ctrl-C)")
    _options(p_tx)
    p_tx.set_defaults(fn=cmd_tx)

def add_reply(sub):
    p = sub.add_parser("reply", help="answer what a profile receives, by rules (rp.profile.Responder)")
    p.add_argument("profile", help="profile, e.g. zwave/r2")
    p.add_argument("rules", help="the rules: a JSON file (rpps.profile.reply)")
    _capture_args(p, radio=True)
    p.add_argument("--rate", type=_rate, required=True, help="rate of the data at the profile's first transmit step")
    p.add_argument("--tx-device", help="transmit with this radio (default: --device, which then has to be full duplex)")
    p.add_argument("--tx-cf", type=_hz, default=None, help="transmit frequency [Hz] (default: --cf)")
    p.add_argument("--tx-gain", type=_gain, default=None, help="transmit gain, a fraction 0-1 of its range, or decibels (30dB)")
    p.add_argument("--out", help="write the replies to a sample file instead of transmitting")
    p.add_argument("--out-fmt", help="--out's sample format (default: what its extension names, else cf32)")
    p.add_argument("--delay", type=float, default=None, metavar="SECONDS",
                   help="a reply's first sample leaves this long after the received frame began, by the radio's clock "
                        "(pysdrlib's timed transmit: a USRP to the sample, another radio by the computer's clock); default: "
                        "as soon as it is made")
    p.add_argument("--count", type=_count, default=None, help="stop answering after this many replies")
    p.add_argument("--block", type=_size, default=0, help="samples a read (default: a millisecond)")
    _param_arg(p)
    _options(p)
    p.set_defaults(fn=cmd_reply)

def add_wireshark(sub):
    p_ws = sub.add_parser("wireshark", help="where RPPS's Wireshark dissector is (rpps rx --pcap-rpps), or install it with the profile RPPS "
                             "(the spectrum's I/O graphs of `rpps extcap`)")
    p_ws.add_argument("--install", nargs="?", const="", metavar="DIR", help="copy it into Wireshark's personal Lua "
                      "plugins folder (or DIR), and without DIR write the profile RPPS (`wireshark -C RPPS`)")
    p_ws.set_defaults(fn=cmd_wireshark)

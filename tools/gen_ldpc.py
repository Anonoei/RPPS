"""Turn DVB-S2 LDPC parity address tables into config/fec/block/ldpc files

    python tools/gen_ldpc.py <dvb_s2_tables.hh> [table ids ...] [--out dir]
"""
import argparse
import re
from pathlib import Path

from rpps._config import PATH_CONFIG, format_json

_LDPC_RATES = {"B1": "1_4", "B2": "1_3", "B3": "2_5", "B4": "1_2", "B5": "3_5", "B6": "2_3", "B7": "3_4", "B8": "4_5",
               "B9": "5_6", "B10": "8_9", "B11": "9_10"}

def _ldpc_parse(text):
    out = {}
    for m in re.finditer(r"struct DVB_S2_TABLE_(\w+)\s*\{(.*?)\n\};", text, re.S):
        body = m.group(2)

        def arr(name):
            a = re.search(name + r"\[\]\s*=\s*\{(.*?)\};", body, re.S)
            return [int(x) for x in re.findall(r"\d+", a.group(1))] if a else None

        def const(n):
            return int(re.search(rf"static const int {n} = (\d+);", body).group(1))

        out[m.group(1)] = dict(M=const("M"), N=const("N"), K=const("K"), DEG=arr("DEG"), LEN=arr("LEN"), POS=arr("POS"))
    return out

def _ldpc_rows(t):
    pos, out = iter(t["POS"]), []
    for deg, n in zip(t["DEG"], t["LEN"]):
        if deg == 0:
            break
        for _ in range(n):
            out.append([next(pos) for _ in range(deg)])
    return out

def cmd_gen_ldpc(args):
    """Turn DVB-S2 LDPC parity address tables (EN 302 307 annex B/C) into config/fec/block/ldpc files

    The input is xdsopl/LDPC's dvb_s2_tables.hh (https://github.com/xdsopl/LDPC). It is read as data, never executed.
    """
    tables = _ldpc_parse(Path(args.tables).read_text())
    root = Path(args.out) if args.out else PATH_CONFIG / "fec" / "block" / "ldpc"
    root.mkdir(parents=True, exist_ok=True)
    for i in args.ids or ["B5", "B7"]:
        t = tables[i]
        r = _ldpc_rows(t)
        assert len(r) * t["M"] == t["K"], (i, len(r), t["K"])
        name = f"dvbs2_64800_{_LDPC_RATES[i]}"
        obj = {"extends": "dvbs2_64800",
               "comment": f"DVB-S2 normal frame LDPC rate {_LDPC_RATES[i].replace('_', '/')}: parity address table B.{i[1:]} of EN 302 307",
               "k": t["K"], "table": r}
        obj.update({key: v for key, v, parent in (("n", t["N"], 64800), ("group", t["M"], 360)) if v != parent})
        (root / f"{name}.json").write_text(format_json(obj) + "\n")
        print(name, "rows", len(r), "k", t["K"])
    return 0

def main(argv=None):
    p = argparse.ArgumentParser(description="generate DVB-S2 LDPC config files from dvb_s2_tables.hh")
    p.add_argument("tables", help="path to xdsopl/LDPC dvb_s2_tables.hh")
    p.add_argument("ids", nargs="*", help="table ids, e.g. B5 B7 (default: B5 B7)")
    p.add_argument("--out", help="output directory (default: the shipped config/fec/block/ldpc)")
    return cmd_gen_ldpc(p.parse_args(argv))

if __name__ == "__main__":
    raise SystemExit(main())

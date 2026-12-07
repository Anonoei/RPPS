"""Read a table out of a standard's .docx (3GPP specs are Word files), to turn it into a config table.

    python tools/spec_table.py 36213-h80.docx --find "Table 7.1.7.2.1-1"       # which tables follow that text
    python tools/spec_table.py 36213-h80.docx --table 412 [--json]            # a table's rows

`--find TEXT` lists the index and size of each table that comes after a paragraph containing TEXT, the first
cells of its first row; `--table N` prints it as tab-separated rows or, with `--json`, as a list of lists.
"""
import argparse
import json
import sys
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def body(path):
    with zipfile.ZipFile(path) as z:
        return ET.fromstring(z.read("word/document.xml")).find(W + "body")


def text(el):
    return "".join(t.text or "" for t in el.iter(W + "t")).strip()


def tables(path):
    """[(index, preceding paragraph text, rows)] for every top-level table"""
    out, last = [], ""
    for el in body(path):
        if el.tag == W + "p":
            if text(el):
                last = text(el)
        elif el.tag == W + "tbl":
            rows = [[text(c) for c in r.findall(W + "tc")] for r in el.findall(W + "tr")]
            out.append((len(out), last, rows))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file")
    ap.add_argument("--find", help="tables after a paragraph containing this text")
    ap.add_argument("--table", type=int, help="print this table")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    found = tables(Path(a.file))
    if a.table is not None:
        if not 0 <= a.table < len(found):
            print(f"{len(found)} tables, no {a.table}", file=sys.stderr)
            return 1
        rows = found[a.table][2]
        print(json.dumps(rows) if a.json else "\n".join("\t".join(r) for r in rows))
        return 0
    for i, last, rows in found:
        if a.find is None or a.find.lower() in last.lower():
            print(f"{i}: {len(rows)} rows x {max((len(r) for r in rows), default=0)}  after {last[:70]!r}  first row: {rows[0][:4] if rows else []}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

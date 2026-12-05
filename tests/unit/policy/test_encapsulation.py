"""Private names stay where they are defined, and packages do not come to need each other (docs/contributing.md, Design rules)

Checked on the source. The lists below are what broke each rule when the check was written: they only shrink. An entry
that no longer occurs fails too, so a cleanup takes its line with it.
"""
import ast
from pathlib import Path

import rpps

SRC = Path(rpps.__file__).resolve().parent # the package under test: src/rpps in a checkout, site-packages in a wheel
FOREIGN = {"_asdict", "_replace", "_fields", "_exit", "_getframe", "_MEIPASS"} # Public in all but name (stdlib)
OWN = {"_config"} # rpps._config's modules share one another's state by design (rpps._config.current)

PRIVATE_IMPORTS = """
"""

PRIVATE_ACCESS = """
_bench.py _APIS
_bench.py _hops
_gpu/webgpu/downconvert.py _new
_gpu/webgpu/framing.py _groups
_gpu/webgpu/framing.py _new
_gpu/webgpu/loops.py _new
_gpu/webgpu/puncture.py _new
_gpu/webgpu/rows.py _new
_gpu/webgpu/stream.py _new
analysis/_shipped.py _copy
analysis/identify/_blind.py _code
analysis/identify/_core.py _product
analysis/identify/_profiles.py _base
analysis/identify/_scans.py _decode
analysis/identify/_streams.py _base
analysis/identify/capture/_codes.py _deep
analysis/identify/capture/_jobs.py _total
analysis/monitor/ask.py _EXTRA
analysis/monitor/ask.py _next_id
analysis/spectrum/boxes/read.py _excess
analysis/spectrum/boxes/read.py _range
analysis/spectrum/boxes/read.py _snr0
cli/analyze.py _actions
cli/definitions.py _SHIPPED
cli/definitions.py _title
cli/definitions.py _variant
code/coding.py _SEARCH
code/coding.py _pat
code/kernels.py _locate
code/types/rs_soft.py _to_dual
link/encap.py _data
link/encap.py _stream
logger.py _rpps
parallel/executor.py _EXTRA
parallel/worker.py _build
profile/_chart.py _from_table
profile/_chart.py _head
profile/_chart.py _parent
profile/_chart.py _sync
profile/_check.py _EXTRA
profile/batch.py _block
profile/burst.py _stream
profile/catalogue.py _head
profile/detect.py _loaded
profile/detect.py _receiver
profile/detect.py _sync
profile/group.py _pending
profile/group.py _tails
profile/pipeline.py _block
profile/pipeline.py _input
profile/pipeline.py _placed
profile/pipeline.py _read
profile/pipeline.py _sync
profile/pipeline.py _tlock
profile/pipeline.py _trunk
profile/receive.py _EXTRA
profile/steps/_sync.py _turns
signal/condition.py _run
signal/filters/serial.py _default_taps
symbol/constellation.py _comment
sync/acquire.py _base
sync/acquire.py _comment
sync/spatial.py _fit
"""

# analysis/sync: AcquireFEC runs the blind code search (test_layering). link/symbol: one "header" resource holds both
# kinds. sync/wave: CPM synchronization reads wave's modulation definitions
CYCLES = """
analysis sync
analysis viz
link symbol
parallel profile
sync wave
"""

FILES = {p.relative_to(SRC).as_posix(): ast.parse(p.read_text(encoding="utf-8")) for p in sorted(SRC.rglob("*.py"))}

def _package(rel):
    """The package below rpps a file belongs to (a root module is its own)"""
    return rel.split("/")[0].removesuffix(".py")

def _rpps_imports(rel, tree):
    """(module below rpps as a list, the name imported from it or None) for each import of rpps in a file"""
    here = rel.split("/")[:-1]
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if node.level:
                mod = here[:len(here) - node.level + 1] + (node.module.split(".") if node.module else [])
            elif node.module and node.module.split(".")[0] == "rpps":
                mod = node.module.split(".")[1:]
            else:
                continue
            for a in node.names:
                yield (mod, a.name) if mod else ([a.name], None)
        elif isinstance(node, ast.Import):
            for a in node.names:
                if a.name.startswith("rpps."):
                    yield a.name.split(".")[1:], None

def private_imports():
    """"<file> <module>[.<name>]": a private module or name of another package. The root helpers (rpps._accel,
    rpps._config...) are everyone's; what is private inside them is not"""
    found = set()
    for rel, tree in FILES.items():
        for mod, name in _rpps_imports(rel, tree):
            if mod[0] == _package(rel):
                continue
            inner = mod[1:] + ([name] if name else [])
            if any(p.startswith("_") and not p.startswith("__") for p in inner):
                found.add(f"{rel} {'.'.join(mod + ([name] if name else []))}")
    return found

def _defined(tree):
    """Every name a file defines: functions, classes, variables, attributes it sets on self or cls, slots"""
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            names.add(node.id)
        elif isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store) and isinstance(node.value, ast.Name) \
                and node.value.id in ("self", "cls"):
            names.add(node.attr)
        elif isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "__slots__" for t in node.targets):
            names.update(c.value for c in ast.walk(node.value) if isinstance(c, ast.Constant))
    return names

def private_access():
    """"<file> <name>": x._name where the file defines no _name, so x is someone else's"""
    found = set()
    for rel, tree in FILES.items():
        if _package(rel) in OWN:
            continue
        own = _defined(tree) | FOREIGN
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr.startswith("_") and not node.attr.startswith("__") \
                    and node.attr not in own and not (isinstance(node.value, ast.Name) and node.value.id in ("self", "cls")):
                # (rp._config, rp._accel: a root helper, not a private member)
                if not (isinstance(node.value, ast.Name) and node.value.id in ("rp", "rpps")):
                    found.add(f"{rel} {node.attr}")
    return found

def cycles():
    """"<package> <package>": each imports the other, at module level or inside a function"""
    needs = {}
    for rel, tree in FILES.items():
        a = _package(rel)
        for mod, name in _rpps_imports(rel, tree):
            needs.setdefault(a, set()).add(mod[0])
    packages = {p.name for p in SRC.iterdir() if (p/"__init__.py").is_file()}
    return {f"{a} {b}" for a in packages for b in needs.get(a, ()) if a < b and b in packages and a in needs.get(b, ())}

def _check(found, listed, what):
    listed = {line.strip() for line in listed.splitlines() if line.strip()}
    new, gone = sorted(found - listed), sorted(listed - found)
    assert not new, f"new {what} (give it a public name, or move it):\n" + "\n".join(new)
    assert not gone, f"{what} no longer there, take it off the list:\n" + "\n".join(gone)

def test_private_names_are_not_imported_across_packages():
    _check(private_imports(), PRIVATE_IMPORTS, "private imports")

def test_private_members_are_not_reached_into():
    _check(private_access(), PRIVATE_ACCESS, "private access")

def test_no_new_package_cycles():
    _check(cycles(), CYCLES, "package cycles")

CONTRACT = {"CONTROLS", "control", "mark_frame", "controllable", "EMITS", "check_name", "DECODE_GIVES", "BATCH", "pos_rate",
            "STREAM_FLAGS", "SCOPE", "SCOPE_NEEDS", "CATEGORY", "GIVES", "WEIGHTS", "CSI"} # What Pipe and Stage declare

def test_the_operator_contract_is_asked_not_looked_for():
    bad = [f"{rel}:{n.lineno} {n.args[1].value}" for rel, tree in FILES.items() for n in ast.walk(tree)
           if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in ("getattr", "hasattr")
           and len(n.args) > 1 and isinstance(n.args[1], ast.Constant) and n.args[1].value in CONTRACT]
    assert not bad, "declared on rpps.base.Pipe or Stage, so read it there:\n" + "\n".join(bad)

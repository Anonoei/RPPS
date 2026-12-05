"""Periodic plans: what a transmitter sends in each frame of a profile that ends in branches (rpps.profile.branch_tx)

    {"base": "periodic",
     "params": {"cfi": {"default": 2}},
     "values": {"cfi": {"param": "cfi"}},          what the expressions below read besides the counters
     "counters": {"sf": "k % 10", "sfn": "(k//10) % 1024"},   from k, the frame's number; each may read those before
     "rules": [{"branch": "pbch", "only": "sf == 0", "fields": {"mib": {"sfn_hi": {"calc": "sfn//4"}}}},
               {"fields": {"cfi": {"cfi": {"calc": "cfi"}}}, "branch": "pcfich"},
               {"branch": "pdsch", "only": "sf == 5 and sfn % 2 == 0", "data": "sib"}]}

A rule holds in the frames its "only" is true for (every frame without one; not "when", which the loader reads). One
that holds puts its "branch" in the frame, gives the "fields" of the steps it names ({step id: {field: value or {"calc": expression}}}; a later rule's over
an earlier's) and names with "data" the bits the branch carries, which the caller gives by that name. A branch without
"data" sends what its headers make of none. A rule may give fields alone, without a "branch".
"""
from .. import _config
from ..errors import ConfigError

_RULE_KEYS = {"branch", "only", "fields", "data", "comment"}


class Entry:
    """A frame of a periodic plan: branches {branch: data name or None}, fields {step id: {field: value}}"""
    __slots__ = ("branches", "fields")

    def __init__(self, branches, fields):
        self.branches, self.fields = branches, fields

    def __repr__(self):
        return f"<Entry {self.branches} {self.fields}>"


class PeriodicPlan:
    def __init__(self, rules, counters=None, values=None, name="plan"):
        self.name = name
        self.counters, self.values = dict(counters or {}), dict(values or {})
        self.rules = [dict(r) for r in rules]
        for r in self.rules:
            if set(r) - _RULE_KEYS or ("data" in r and "branch" not in r):
                raise ConfigError(f"plan {name}: a rule is {{\"branch\", \"only\", \"fields\", \"data\" (with a branch)}}, "
                                  f"not {r!r}")
        self.branches = tuple(dict.fromkeys(r["branch"] for r in self.rules if "branch" in r))
        self.data = tuple(dict.fromkeys(r["data"] for r in self.rules if "data" in r))

    def __repr__(self):
        return f"<PeriodicPlan {self.name}: {len(self.rules)} rules, branches {list(self.branches)}>"

    def entry(self, k):
        """Frame k's Entry"""
        where = f"plan {self.name}"
        scope = {**self.values, "k": int(k)}
        for name, expr in self.counters.items():
            scope[name] = _config.evaluate(expr, scope, where)
        branches, fields = {}, {}
        for r in self.rules:
            if "only" in r and not _config.evaluate(r["only"], scope, where):
                continue
            if "branch" in r:
                branches[r["branch"]] = r.get("data", branches.get(r["branch"]))
            for step, given in (r.get("fields") or {}).items():
                fields.setdefault(step, {}).update(
                    {f: _config.evaluate(v["calc"], scope, where) if isinstance(v, dict) and set(v) == {"calc"} else v
                     for f, v in given.items()})
        return Entry(branches, fields)

    @staticmethod
    def load(name, obj):
        return PeriodicPlan(obj["rules"], obj.get("counters"), obj.get("values"), name)

"""The strings RPPS says: error messages, warnings, CLI help, what it prints and logs

They are in Python files, one a package: rpps/profile/... reads _strings/en/profile.py, the top-level modules
_strings/en/top.py, and all of them _strings/en/common.py for what several packages say. A string is a name there:

    no_branch = "{name}: there is no branch {branch!r}"

and a call in the code, its values by keyword:

    from .. import _strings
    _s = _strings.of(__name__)

    raise ConfigError(_s.no_branch(name=self.name, branch=b))

A template is Python's format syntax with named fields: {name}, {value!r}, {rate:.1f}, "{{" for a brace. A field is a
name and nothing else (no attributes or indexing: the caller works its values out). Formats besides Python's own:

    {n} {n:plural(frame|frames)}    a word by the number: the locale's plural forms, in its order (English: one, other)
    {names:list}                    "a, b and c"
    {names:or}                      "a, b or c"
    {values:choices}                the same of values, the text ones quoted: '"msb" or "lsb"'
    {keys:names}                    values, the text ones quoted: '"order", "width"'

`common` also has the messages many places give (one_of, unknown_keys, at_least): use those for a new check of that kind.

A locale is a folder beside en/ with the same files, as much of them as is translated: what one leaves out is said in
English. `use("de")` picks it, or RPPS_LANG in the environment. tools/strings.py moves a module's literals into its
catalog; tests/unit/policy/test_strings.py holds the catalogs to their callers.
"""
import importlib
import re
import string
from pathlib import Path

from .. import _env

ROOT = Path(__file__).parent
DEFAULT = "en"

_locale = _env.get("RPPS_LANG") or DEFAULT
_loaded = {} # (locale, area) -> {key: template}

# A locale's plural form of a number (an index into a template's forms), and its words for joining a list
_PLURAL = {"en": lambda n: 0 if n == 1 else 1}
_JOIN = {"en": {"list": "and", "or": "or"}}

_PLURAL_SPEC = re.compile(r"plural\((.*)\)\Z", re.DOTALL)


def use(locale=DEFAULT):
    """Say strings in `locale` from here on (a folder of rpps/_strings)"""
    global _locale
    if not (ROOT / locale).is_dir():
        raise ValueError(f"no strings for {locale!r}: {sorted(locales())}")
    _locale = locale


def locales():
    return [p.name for p in ROOT.iterdir() if p.is_dir() and not p.name.startswith("_")]


COMMON = "common"


def area_of(module):
    """The catalog of a module's name: "rpps.profile.branch_tx" -> "profile", "rpps.errors" -> "top" """
    parts = module.split(".")
    if len(parts) > 2:
        return parts[1]
    if len(parts) == 2 and (ROOT.parent / parts[1] / "__init__.py").exists(): # (a package's own __init__)
        return parts[1]
    return "top"


def catalog(area, locale=DEFAULT):
    """{key: template} of one catalog ({}: the locale has none)"""
    held = _loaded.get((locale, area))
    if held is None:
        held = {}
        if (ROOT / locale / f"{area}.py").is_file():
            module = importlib.import_module(f"{__name__}.{locale}.{area}")
            held = {k: v for k, v in vars(module).items() if isinstance(v, str) and not k.startswith("_")}
        _loaded[locale, area] = held
    return held


class _Formatter(string.Formatter):
    def __init__(self, locale):
        self.locale = locale

    def get_field(self, field_name, args, kwargs):
        return kwargs[field_name], field_name # (a name, whole: no attributes, no indexing)

    def format_field(self, value, spec):
        if spec in ("list", "or", "choices", "names"):
            quoted = spec in ("choices", "names")
            items = [f'"{v}"' if quoted and isinstance(v, str) else str(v) for v in value]
            if len(items) < 2 or spec == "names":
                return ", ".join(items)
            word = _JOIN.get(self.locale, _JOIN[DEFAULT])["or" if spec == "choices" else spec]
            return f"{', '.join(items[:-1])} {word} {items[-1]}"
        m = _PLURAL_SPEC.match(spec) if spec else None
        if m:
            forms = m[1].split("|")
            return forms[min(_PLURAL.get(self.locale, _PLURAL[DEFAULT])(value), len(forms) - 1)]
        return format(value, spec)


_formatters = {}


def render(template, values, locale=DEFAULT):
    f = _formatters.get(locale)
    if f is None:
        f = _formatters[locale] = _Formatter(locale)
    return f.vformat(template, (), values)


def fields(template):
    """The names a template takes"""
    return {name for _, name, _, _ in string.Formatter().parse(template) if name is not None}


class Strings:
    """One package's strings: `strings.key(**values)` says one"""
    __slots__ = ("_area",)

    def __init__(self, area):
        self._area = area

    def __getattr__(self, key):
        area = self._area

        def say(**values):
            for locale in dict.fromkeys((_locale, DEFAULT)):
                for where in (area, COMMON):
                    template = catalog(where, locale).get(key)
                    if template is not None:
                        return render(template, values, locale)
            raise KeyError(f"no string {key!r} in {area} or {COMMON}")
        return say

    def __repr__(self):
        return f"<Strings {self._area}>"


def of(module):
    """The strings of a module: `_s = _strings.of(__name__)`"""
    return Strings(area_of(module))

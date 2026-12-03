"""The command line says what the API says: every argument of the function behind a command is an option of it, or is
listed here with why not, with the same default; and the commands spell what they share alike"""
import argparse
import inspect

import pytest

from rpps import cli
from rpps.analysis import profile, survey
from rpps.analysis.identify import identify, solve

# command -> (its function, {argument: the option's dest}, {argument: why the command has none})
COMMANDS = {
    "survey": (survey,
               {"source": "file", "Fs": "fs", "cf": "cf", "samples": "samples", "more": "more", "baud": "no_baud"},
               {"kw": "the detector's settings: --pfa is the one given"}),
    "profile": (profile,
                {"source": "file", "signals": "signals", "freq": "freq", "seconds": "seconds", "max_seconds": "max_seconds",
                 "blind": "no_blind", "symbols": "symbols", "progress": "quiet", "jobs": "jobs", "paths": "only",
                 "tags": "tags", "device": "gpu", "budget": "budget"},
                {"survey": "the command makes it (--samples)", "hint": "a Python function",
                 "blocks": "deprecated", "block": "deprecated", "max_blocks": "deprecated"}),
    "solve": (solve,
              {"bits": "file", "rs_lengths": "rs_lengths", "max_taps": "max_taps", "exhaustive": "exhaustive",
               "block": "no_block", "frame": "frame"},
              {"codes": "for a caller that has tried the bits inverted"}),
    "identify": (identify,
                 {"symbols": "file", "constellation": "mod", "blind": "blind", "baud": "baud"},
                 {"names": "narrowed by --config --only and --tags", "differential": "a library caller's economy",
                  "profiles": "a library caller's economy", "prior": "what a streaming caller carries over",
                  "measured": "what a caller measured of the signal"}),
}
# Where the command means to differ: {(command, argument): why}
OWN_DEFAULT = {("profile", "jobs"): "a process a signal from the shell; a library call starts none of its own",
               ("identify", "constellation"): "a function can ask for it; a command has a usual one"}

def commands():
    sub = next(a for a in cli.parser()._actions if isinstance(a, argparse._SubParsersAction))
    return {name: {a.dest: a for a in p._actions} for name, p in sub.choices.items()}

@pytest.mark.parametrize("name", COMMANDS)
def test_every_argument_is_an_option_or_says_why_not(name):
    fn, mapped, without = COMMANDS[name]
    have = set(inspect.signature(fn).parameters)
    assert have == set(mapped) | set(without), f"rpps {name}: give the new argument an option, or say why not"
    assert not set(mapped) & set(without)
    missing = {d for d in mapped.values() if d not in commands()[name]}
    assert not missing, f"rpps {name} has no {missing}"

@pytest.mark.parametrize("name", COMMANDS)
def test_defaults_agree(name):
    fn, mapped, _ = COMMANDS[name]
    options = commands()[name]
    for arg, dest in mapped.items():
        default = inspect.signature(fn).parameters[arg].default
        action = options[dest]
        if default is inspect.Parameter.empty or (name, arg) in OWN_DEFAULT:
            continue
        if dest.startswith("no_"): # a switch turning it off
            assert default is True and action.default is False, (name, arg)
        elif isinstance(default, bool):
            assert action.default == default, (name, arg)
        elif default is not None and arg != "device" and arg != "Fs":
            assert action.default == default, (name, arg, default, action.default)

def test_the_commands_spell_what_they_share_alike():
    all_ = commands()
    says = lambda a: (tuple(a.option_strings), a.type, a.default, a.choices and tuple(a.choices))
    for dest, users in {"fs": ("survey", "profile", "rx"), "config": ("survey", "profile", "rx", "tx", "solve", "identify"),
                        "effort": ("survey", "profile", "rx", "tx", "solve", "identify"),
                        "only": ("survey", "profile", "solve", "identify"), "tags": ("survey", "profile", "solve", "identify"),
                        "device": ("survey", "profile"), "gain": ("survey", "profile", "rx")}.items():
        assert len({says(all_[c][dest]) for c in users}) == 1, (dest, {c: says(all_[c][dest]) for c in users})
    for command, options in all_.items():
        for dest, action in options.items():
            if dest in ("quiet", "json") and command in ("profile", "solve", "identify"):
                assert action.option_strings == [f"--{dest}"]

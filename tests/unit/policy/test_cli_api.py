"""The command line says what the API says: every argument of the function behind a command is an option of it, or is
listed here with why not, with the same default; and the commands spell what they share alike"""
import argparse
import inspect

import pytest

from rpps import cli
from rpps.analysis import survey
from rpps.analysis import identify

# function (as `rpps <command>[:kind]`) -> (it, {argument: the option's dest}, {argument: why the command has none})
COMMANDS = {
    "survey": (survey,
               {"source": "file", "Fs": "fs", "cf": "cf", "samples": "samples", "more": "more", "baud": "no_baud",
                "bin_hz": "bin_hz", "band": "band"},
               {"kw": "the detector's settings: --pfa is the one given",
                "nested": "a display's choice"}),
    "identify:signals": (identify.signals,
                {"source": "file", "signals": "signals", "freq": "freq", "seconds": "seconds", "max_seconds": "max_seconds",
                 "blind": "no_blind", "symbols": "symbols", "progress": "quiet", "jobs": "jobs", "paths": "only",
                 "tags": "tags", "budget": "budget"},
                {"survey": "the command makes it (--samples)", "hint": "a Python function"}),
    "identify:bits": (identify.bits,
              {"x": "file", "rs_lengths": "rs_lengths", "max_taps": "max_taps", "exhaustive": "exhaustive",
               "block": "no_block", "frame": "frame"},
              {"codes": "for a caller that has tried the bits inverted"}),
    "identify:symbols": (identify.symbols,
                 {"x": "file", "constellation": "mod", "blind": "blind", "baud": "baud"},
                 {"names": "narrowed by --config --only and --tags", "differential": "a library caller's economy",
                  "profiles": "a library caller's economy", "prior": "what a streaming caller carries over",
                  "measured": "what a caller measured of the signal"}),
}
# Where the command means to differ: {(command, argument): why}
OWN_DEFAULT = {("identify:signals", "jobs"): "a process a signal from the shell; a library call starts none of its own",
               ("identify:symbols", "constellation"): "a function can ask for it; a command has a usual one",
               ("identify:bits", "max_taps"): "unset says it was not given, and means the function's"}

def commands():
    sub = next(a for a in cli.parser()._actions if isinstance(a, argparse._SubParsersAction))
    return {name: {a.dest: a for a in p._actions} for name, p in sub.choices.items()}

@pytest.mark.parametrize("name", COMMANDS)
def test_every_argument_is_an_option_or_says_why_not(name):
    fn, mapped, without = COMMANDS[name]
    command = name.split(":")[0]
    have = set(inspect.signature(fn).parameters)
    assert have == set(mapped) | set(without), f"rpps {command}: give the new argument an option, or say why not"
    assert not set(mapped) & set(without)
    missing = {d for d in mapped.values() if d not in commands()[command]}
    assert not missing, f"rpps {command} has no {missing}"

@pytest.mark.parametrize("name", COMMANDS)
def test_defaults_agree(name):
    fn, mapped, _ = COMMANDS[name]
    options = commands()[name.split(":")[0]]
    for arg, dest in mapped.items():
        default = inspect.signature(fn).parameters[arg].default
        action = options[dest]
        if default is inspect.Parameter.empty or (name, arg) in OWN_DEFAULT:
            continue
        if dest.startswith("no_"): # a switch turning it off
            assert default is True and action.default is False, (name, arg)
        elif isinstance(default, bool):
            assert action.default == default, (name, arg)
        elif default is not None and arg != "Fs":
            assert action.default == default, (name, arg, default, action.default)

def test_the_commands_spell_what_they_share_alike():
    all_ = commands()
    says = lambda a: (tuple(a.option_strings), a.type, a.default, a.choices and tuple(a.choices))
    for dest, users in {"fs": ("survey", "identify", "rx"), "config": ("survey", "identify", "rx", "tx"),
                        "effort": ("survey", "identify", "rx", "tx"), "only": ("survey", "identify"),
                        "tags": ("survey", "identify"), "device": ("survey", "identify"),
                        "gain": ("survey", "identify", "rx")}.items():
        assert len({says(all_[c][dest]) for c in users}) == 1, (dest, {c: says(all_[c][dest]) for c in users})
    for command, options in all_.items():
        for dest, action in options.items():
            if dest in ("quiet", "json") and command == "identify":
                assert action.option_strings == [f"--{dest}"]

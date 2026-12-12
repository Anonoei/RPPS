# Editor setup

A profile or definition is a JSON file. With its JSON Schema an editor completes the keys, shows what each is for when
you hover it, and underlines a key that is misspelt or a value of the wrong type, as you type. RPPS writes the schemas
from what the code declares, so they are never behind the version you have installed.

## VS Code

From the folder you open in VS Code (your project, or a checkout):

```
python -m rpps schema --vscode
```

This writes every schema into `.vscode/schemas/` and, if the folder has no `.vscode/settings.json` yet, one that applies
each schema to its files: profiles in `config/profile/`, each other resource in its own folder (`config/crc/`,
`config/fec/block/`, ...). If `settings.json` exists, the setting is printed instead, to paste into it (VS Code's file
may hold comments, so RPPS does not rewrite it):

```json
"json.schemas": [
    {"fileMatch": ["**/config/profile/**/*.json"], "url": "./.vscode/schemas/profile.schema.json"},
    {"fileMatch": ["**/config/crc/**/*.json"], "url": "./.vscode/schemas/crc.schema.json"},
    ...
]
```

Your own definitions are in your own config directory ([Definitions](definitions.md)): say where, and the settings
follow it.

```
python -m rpps schema --vscode --root my_config      # my_config/profile/..., my_config/crc/..., ...
python -m rpps schema --vscode ~/schemas             # the schemas elsewhere, one setting for every workspace
```

Run it again after you upgrade RPPS: the schemas follow the version.

### What you get

- **Completion** of the keys a step takes: type `{"sync": "timing", "method": "` and the methods are listed, each with
  what it does. The keys offered are those of the step's kind, every method's together: the step's own page in [Profile steps](../api/steps.md) says which method takes which.
- **Hover** on a key: what it is for, its type and, where only some values do, which.
- **Underlines**: a key the step does not take, a value of the wrong type or outside its choices, a missing required
  key.

A value can also be filled in when the profile loads (`{"param": "sps"}`, `{"expr": "2*sps"}`): the schema takes those
anywhere a value goes.

## Other editors

Any editor that reads JSON Schema takes the same files. Write them with `python -m rpps schema --all DIR` (every
resource's) or `python -m rpps schema crc -o crc.schema.json` (one; `profile` is the default), then map each to its folder
in the editor's own way: JetBrains IDEs in *Settings, Languages & Frameworks, Schemas and DTDs, JSON Schema Mappings*;
Neovim's `jsonls` in its `settings.json.schemas`, the same `{fileMatch, url}` entries as above.

## What the schema cannot see

The schema checks one file by itself. Whether the steps fit together (a step that takes symbols after one that gives
samples), a name that is not defined, a parameter that is out of range for the variant it makes, and whether the profile
works at all, `rpps check` tells you, every mistake at once:

```
$ python -m rpps check my_config/profile/mine/mode.json
error: profile mine/mode: 2 steps failed
  step 1 (sync tone): sync tone: 'search' takes a number, not 'lots' (searched either way); it does not take 'frequency'
      (did you mean 'freq'?); it takes acquire, freq, harmonic, ki, kp, search, unit, win
  step 3 (sync timing): timing: no method 'wrod'; did you mean 'word'? (have fixed, gardner, known, mat, mm, ...)
FAILED: 1 errors, 0 warnings
```

`rpps check --loopback` also transmits data through the profile and receives it. To look things up from the shell:
`rpps keys <resource>` (what a definition takes), `rpps steps` (the step kinds and methods), `rpps show <ref>` (a
definition as it loads). The same lists are the [Definition keys](../api/keys.md) and [Profile steps](../api/steps.md)
pages.

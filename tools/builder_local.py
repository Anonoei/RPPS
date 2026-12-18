"""What `builder.py` does that is this project's own. `builder.py` is the same file in pysdrlib, RPPS and pyspecan: this one isn't.

Every command is the arguments of this Python (`["-m", "pip", ...]`), run from the project's root.
"""
# run by -s, after the package and its dev extras are installed
SETUP = [["-m", "rpps", "schema", "--all", ".vscode/schemas"]] # (the editor's: .vscode/settings.json)

# run by -c, in order; empty: there is no -c
COMPILE = [["-m", "rpps", "build"]]

# actions of this project's own that take a name
ACTIONS = []

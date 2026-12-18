# Config directories

Where definitions are looked for, how to narrow what a search tries, and how to stop re-reading files from a slow disk.

## Named config paths
Keep what belongs together in a directory of its own (the signals of an HF station, of a VHF one) and give it a name.
A directory's name is the one given, else its folder's; the shipped one is `builtin`.

```
export RPPS_CONFIG="my-hf=/cfg/hf:my-vhf=/cfg/vhf"     # ";" between them on Windows
python -m rpps ls --path my-hf                         # what a lookup finds in it
RPPS_SELECT_PATHS=my-hf python -m rpps identify capture.cf32 --fs 2e6
```
```python
# docs: skip
rp.add_config_path("/cfg/hf", name="my-hf")
rp.select_paths(["my-hf"])                             # None: every directory again
rp.config_paths()                                      # [(name, directory)], highest priority first
```

One program can run finders side by side, each with its own selection:

```python
# docs: skip
with rp.selecting(paths=["my-hf"]):                       # this thread or task, for the code within
    hf = rp.analysis.identify.signals(hf_capture)
vhf = rp.analysis.identify.signals(vhf_capture, paths=["my-vhf"])  # or for one call
rx = front + rp.sync.AcquireFEC(paths=["my-vhf"])         # or a stage's own, as long as it runs
```

`select_paths` narrows only what is searched, by `identify` and the survey (`identify`'s `blind=False` too): they try the definitions of the selected directories **and whatever those
use** from any other, so a profile of yours that names a shipped K=7 code, a header's table and a pulse brings them, and
what they use in turn, along. Everything still loads by name. Select `builtin` too for the broad searches (any CRC, any
convolutional code, every constellation): a selection that uses none leaves a blind search nothing of that kind to try.
With `select_tags`, a definition must pass both. A file that overrides a shipped name belongs to the directory a lookup
finds it in. `save` (and `--dest`) takes a path's name for its directory.

To profile a capture against your own definitions alone, give the directory itself:
`rp.analysis.identify.signals(source, paths=["my_config"])`, or `rpps identify capture.cf32 --fs 2e6 --config my_config --only`.
What your definitions use from the shipped ones is still found. `python -m rpps check my_config` checks every file of
the directory, and `python -m rpps fmt my_config` rewrites old keys.

## Only your definitions, or only some standards
The shipped definitions are many, and the blind tools (survey, identify, the catalog) try every one that fits.
Where most of those signals never appear, that time buys nothing. Besides [selected paths](#named-config-paths), two
switches narrow it:

- **Only your directories**: `RPPS_CONFIG=/my/config RPPS_CONFIG_SHIPPED=0`, or in code
  `rp.add_config_path("/my/config"); rp.use_shipped(False)`. Nothing shipped is found or tried. Copy in what you use
  (`python -m rpps show <ref>` prints a definition): a profile's codes, tables, pulses and headers, and what any of
  them `extends`. Code that loads a shipped definition by name (the NR grid's polar and LDPC codes, LTE's tables)
  needs it in your directory too. The shipped `tags.json` is still read, so your files can use its tags.
- **Only some standards, in searches**: `RPPS_SELECT_TAGS=dvb-s2,lte`, or `rp.select_tags(["dvb-s2", "lte"])`
  (`rp.select_tags(None)` for all again). Searches (`identify` with `blind=False` too) then try only the definitions tagged with one of them, plus
  the untagged generic ones (a CRC-32, the K=7 code, QPSK). Everything still loads by name.

`python -m rpps ls` says when either is on; `python -m rpps ls --blind` lists what the blind tools try.

## Reading the config once
Every lookup checks the config's files, so an edit is used at once. That is cheap on an SSD and slow on a hard disk or a
network share, where a first load can take a minute. A search (identify, the monitor) looks at the files once, so on a local
disk there is nothing to turn on. For slow storage `rp.config_cache(True, disk=True)` takes the config as it is, keeps the tree
as one local file, and looks at the files no more:

```python
# docs: skip
rp.config_cache(True, disk=True)    # the config tree is kept as one local file, which the next process reads in one go
rp.config_cache(True, disk=True)    # again: read the files afresh (after a change)
rp.config_cache(False)              # check every time again (the default)
```
```
export RPPS_CONFIG_CACHE=disk       # from the environment (1, memory only, is deprecated: it goes in the release after this one)
python -m rpps cache                # build the snapshot (and the bytecode): used from then on
python -m rpps cache status         # is it there, and does it match the files? (exit 1 if not)
python -m rpps cache clear          # stop using it
```

- **Memory only** drops the repeated checks: loading every shipped profile again takes 0.27 s of CPU, not 1.3 s; over a
  network share a repeat load of six profiles went from 3.5 s to 0.02 s.
- **On disk** drops the first read too. The snapshot is one JSON file in a local cache directory (`~/.cache/rpps`;
  `RPPS_CACHE_DIR` moves it) with the text of every definition file of the directories searched. A first profile from a share took
  50 s; from the snapshot, 0.3 s. Building it reads the tree once, 32 files at a time.
- **It follows the directories searched.** Each set of directories (yours, named or not, with or without `builtin`) has its
  own snapshot, so `add_config_path`, `use_shipped(False)`, `select_paths` and `select_tags` work as without it. With
  `builtin` off only the shipped `tags.json` is kept of its tree.
- **Edits are not seen** until a refresh: a file changed, added or removed outside RPPS reads as it did first
  (`python -m rpps cache status` lists them). What `save` writes is seen. Leave it off while writing definitions.

Within one search (`rp.analysis.identify.signals`) the config is taken as first read in the same way.

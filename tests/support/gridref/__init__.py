"""The old resource-grid receivers and transmitters of LTE and 5G NR (the library's `rpps.grid` before its steps were generic): the
reference the generic profiles `lte/downlink` and `nr/downlink` are compared with, and the transmitter of the synthetic signals the
standards tests receive

    from support.gridref import lte, nr
    x = lte.tx.channel(lte.tx.downlink(pci=77, ports=2, n_rb=6, frames=4), fs=1.92e6)

`oracle.load("lte/grid_downlink")` is the old receiver as a profile (steps `ref_*`, registered by `support.gridref.steps`)."""
from pathlib import Path

from . import lte
from . import nr

ROOT = Path(__file__).parent/"config" # (the oracle profiles: a config directory)

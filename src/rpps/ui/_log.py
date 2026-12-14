"""What `rpps serve` says as it goes (the "rpps.ui" log: `rpps serve --log`, `--log-file`)"""
import traceback

from .. import logger

log = logger.Logger("ui")

def refused(where, e):
    """Log what a browser's message came to: a refusal the library gives (a value, a file, a radio or a definition that is
    not there) in a line, anything else, which is a fault of this program or of a library, with its traceback"""
    from ..errors import RPPSError
    from ..source import formats
    text = f"{where}: {type(e).__name__}: {e}" if str(e) else f"{where}: {type(e).__name__}"
    if isinstance(e, (ValueError, OSError, ImportError, RPPSError, formats.pysdrlib().err.Error)):
        log.warn(text)
    else:
        log.error("%s (a fault, not a refusal)\n%s", text, "".join(traceback.format_exception(e)).rstrip())

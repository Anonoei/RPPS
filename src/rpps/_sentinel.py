"""The default of an argument whose value comes from its package's settings, read at each call

    def f(x, extra=SENTINEL):
        if extra is SENTINEL:
            extra = settings.linear.EXTRA

None stays free to mean what it says.
"""

SENTINEL = object()

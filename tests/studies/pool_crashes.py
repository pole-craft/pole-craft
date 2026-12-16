"""A grid-point function that stops its worker process, for the flux map's pool tests.

Worker processes import it by name, so it is a top-level function of a module.
"""

import os


def crash_point(i_d, i_q):
    """Stops its process without an error, as a crash in a compiled library would."""
    os._exit(3)

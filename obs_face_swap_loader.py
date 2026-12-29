# OBS Studio Script Loader (loads compiled obs_face_swap.pyc)
import os
import sys

_dir = os.path.dirname(os.path.abspath(__file__))
if _dir not in sys.path:
    sys.path.insert(0, _dir)

from obs_face_swap import *  # noqa: F401, F403

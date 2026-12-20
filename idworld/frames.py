"""The frames of a training sequence, one rule for every dataset.
F30 = 30 evenly spaced frames of the frames where the person is visible (CCPG: the visibility of step 1, stages/1_data/ccpg_visible.py;
      CCGR-MINI, MEVID: every tracklet frame)
F8  = 8 evenly spaced frames of F30: the frames that are rendered (step 1, stages/1_data/render.py) and that every channel of the
      imaginer trains on.
"""

import numpy as np


def pick(frames, n):
    """N evenly spaced elements of a list (all of them if it is shorter)"""
    frames = list(frames)
    return [frames[i] for i in np.unique(np.linspace(0, len(frames) - 1, n).round().astype(int))]

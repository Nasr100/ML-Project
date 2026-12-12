import numpy as np

def mode_fill(s):
    m = s.mode()
    return m.iloc[0] if not m.empty else np.nan
import numpy as np


def rel(a, b):
    """motion of pose b in pose a's frame (same as modal/vo.py rel): dx, dy, dtheta(rad). Poses: x, y, heading_deg, ..."""
    th = np.deg2rad(a[2]); c, s = np.cos(th), np.sin(th)
    dx, dy = b[0] - a[0], b[1] - a[1]
    dth = np.deg2rad(b[2] - a[2]); dth = (dth + np.pi) % (2 * np.pi) - np.pi
    return np.array([c * dx + s * dy, -s * dx + c * dy, dth], np.float32)

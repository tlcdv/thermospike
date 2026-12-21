"""The pulse protocol of gate B, chosen once (2026-12-21, from a look at 293 K only).

Every pulse is followed by a read window at a small voltage of the SET
polarity. The read current at the end of that window, divided by the read
voltage, is the read conductance.
"""

SET_V, SET_W, N_SET = -0.8, 100e-9, 40
RESET_V, RESET_W, N_RESET = 1.3, 1e-6, 60
READ_V, READ_W = -0.2, 100e-9
EDGE = 1e-9  # rise and fall time of every edge
GAP = 1e-9  # time at 0 V between a pulse and its read window
N0 = 0.010  # start in the high resistance state
TEMPERATURES = (233.0, 273.0, 293.0, 310.0, 358.0)


def pulse_with_read(amplitude: float, width: float, t_start: float = 0.0):
    """PWL points (t, v) of one pulse plus its read window, starting at ``t_start``."""
    t = t_start
    pts = []
    for dt, v in (
        (EDGE, amplitude),
        (width, amplitude),
        (EDGE, 0.0),
        (GAP, 0.0),
        (EDGE, READ_V),
        (READ_W, READ_V),
        (EDGE, 0.0),
        (GAP, 0.0),
    ):
        t += dt
        pts.append((t, v))
    return pts


def pwl_source(points) -> str:
    body = " ".join(f"{t!r} {v!r}" for t, v in [(0.0, 0.0)] + list(points))
    return f"Vin a 0 PWL({body})"


def train():
    """PWL points of the gate B train and the time at the end of each read window."""
    pts, reads, t = [], [], 0.0
    for amplitude, width, count in ((SET_V, SET_W, N_SET), (RESET_V, RESET_W, N_RESET)):
        for _ in range(count):
            p = pulse_with_read(amplitude, width, t)
            pts += p
            reads.append(p[5][0])  # end of the read window
            t = p[-1][0]
    return pts, reads, t

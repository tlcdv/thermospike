"""Run ngspice in batch mode on a netlist and read back the traces."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile

import numpy as np


def ngspice_available() -> bool:
    return shutil.which("ngspice") is not None


def run(netlist_builder, **kw):
    """Build a netlist with ``out_file`` set to a temp file, run it, return a dict of arrays."""
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "out.txt")
        cir = os.path.join(tmp, "cell.cir")
        with open(cir, "w") as f:
            f.write(netlist_builder(out_file=out, **kw))
        proc = subprocess.run(["ngspice", "-b", cir], capture_output=True, text=True, timeout=3600)
        if not os.path.exists(out):
            raise RuntimeError("ngspice failed:\n" + proc.stdout[-3000:] + proc.stderr[-3000:])
        data = np.genfromtxt(out, names=True)
    return {
        "t": np.asarray(data["time"]),
        "v": np.asarray(data["va"]),
        "n": np.asarray(data["vnd"]),
        "i": np.asarray(data["ivsense"]),
    }


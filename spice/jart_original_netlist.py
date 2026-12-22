"""ngspice netlist of one cell of the original JART VCM v1b var model (OSDI).

The model file is ``spice/jart_vcm_v1b_var_ngspice.va`` (the CC0 original with
the edits listed at its top), compiled with OpenVAF-Reloaded:

    OPENVAF_OSDI_MINOR=3 openvaf-r spice/jart_vcm_v1b_var_ngspice.va -o jart_v1b_var.osdi

``OPENVAF_OSDI_MINOR`` exists only in a locally patched OpenVAF-Reloaded that
labels the library OSDI 0.3, so that ngspice 42 loads it; ngspice 48 or newer
loads the unpatched output. Pass the library path as ``osdi``.
"""

from __future__ import annotations


def original_netlist(
    source: str,
    t_stop: float,
    out_file: str,
    osdi: str,
    r_filament: float = 45e-9,
    l_disc: float = 0.4,
    n0: float = 0.010,
    n_min: float = 4e-3,
    n_max: float = 22.0,
    t0: float = 293.0,
    max_step: float = 1e-3,
    options: str = "method=gear reltol=1e-5 abstol=1e-15 vntol=1e-9 maxord=2",
) -> str:
    model = (
        f".model jart jart_vcm_1b_var rnew={r_filament!r} rdet=45e-9 lnew={l_disc!r} ldet=0.4 "
        f"Ndiscmax={n_max!r} Ndiscmin={n_min!r} Ninit={n0!r} T0={t0!r}"
    )
    return "\n".join(
        [
            "* original JART VCM v1b var cell (OSDI)",
            model,
            source,
            "N1 a s jart",
            "Vsense s 0 0",
            f".options {options}",
            f".tran {max_step / 10!r} {t_stop!r} 0 {max_step!r}",
            ".control",
            f"pre_osdi {osdi}",
            "set wr_singlescale",
            "set wr_vecnames",
            "option numdgt=10",
            "run",
            f"wrdata {out_file} v(a) v(n1#n) i(vsense)",
            "quit",
            ".endc",
            ".end",
            "",
        ]
    )


def run_original(**kw):
    """Run ``original_netlist`` and return t, v, n, i arrays."""
    import os
    import subprocess
    import tempfile

    import numpy as np

    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "out.txt")
        cir = os.path.join(tmp, "cell.cir")
        with open(cir, "w") as f:
            f.write(original_netlist(out_file=out, **kw))
        proc = subprocess.run(["ngspice", "-b", cir], capture_output=True, text=True, timeout=3600)
        if not os.path.exists(out):
            raise RuntimeError("ngspice failed:\n" + proc.stdout[-3000:] + proc.stderr[-3000:])
        # Columns: time, v(a), v(n1#n), i(vsense). The '#' in a header name stops genfromtxt.
        data = np.loadtxt(out, skiprows=1)
    return {"t": data[:, 0], "v": data[:, 1], "n": data[:, 2], "i": data[:, 3]}

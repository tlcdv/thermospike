"""ngspice netlist of the simplified JART VCM HfOx cell, built from behavioural sources.

The netlist takes its coefficients from ``thermospike.devices.jart_tud`` so the
two implementations share one table of numbers but no code: the equations are
written out again below in SPICE syntax.

The state ``n`` (10^26 m^-3) is the voltage of node ``nd`` across a 1 F
capacitor; a behavioural current source feeds it ``dn/dt``.
"""

from __future__ import annotations

from thermospike.devices.jart_tud import NEG, POS, JartTudParameters


def _params_block(r_filament: float, l_disc: float, n_min: float, n_max: float, t0: float) -> str:
    p = JartTudParameters()
    lines = [
        f".param rvar={r_filament!r} lvar={l_disc!r} nmin={n_min!r} nmax={n_max!r} t0={t0!r}",
        f".param nplug={p.nplug!r} ahop={p.a!r} ny0={p.ny0!r} dwa={p.dwa!r} rth0={p.rth0!r}",
        f".param rdet={p.rdet!r} lcell={p.lcell!r} ldet={p.ldet!r} rthsc={p.rtheff_scaling!r}",
        f".param rtiox={p.r_series_tiox!r} rzero={p.r0!r} rthline={p.rth_line!r} alphaline={p.alpha_line!r}",
        f".param un={p.un!r} ndref={p.nd_min_ref!r} qe=1.602e-19 kb=1.3807e-23 zvo=2 pi=3.141592653589793",
        ".param dr='(rvar-rdet)/(0.1*rdet)' dl='(lvar-ldet)/(0.1*ldet)'",
        ".param area='pi*rvar*rvar'",
    ]
    for name, value in POS.items():
        lines.append(f".param P_{name}={value!r}")
    for name, value in NEG.items():
        lines.append(f".param N_{name}={value!r}")
    # Coefficients after the variability corrections.
    lines += [
        ".param a5p='P_p5_1+P_Dp5_1_r*dr+P_Dp5_1_l*dl'",
        ".param a6p='P_p6_0+P_Dp6_0_r*dr'",
        ".param a70p='P_p7_0+P_Dp7_0_r*dr+P_Dp7_0_r2*dr*dr+P_Dp7_0_l*dl'",
        ".param d72l='P_Dp7_2_l+P_Dp7_2_l_r*dr+P_Dp7_2_l_r2*dr*dr'",
        ".param a72p='P_p7_2+P_Dp7_2_r*dr+P_Dp7_2_r2*dr*dr+d72l*dl'",
        ".param a8p='P_p8_0+P_Dp8_0_l*dl'",
        ".param a10p='P_p10_0+P_Dp10_0_l*dl'",
        ".param a11p='P_p11_0+P_Dp11_0_l*dl'",
    ]
    for k in range(5):
        lines.append(f".param b1{k}='N_p1_{k}+N_Dp1_{k}_r*dr+N_Dp1_{k}_l*dl'")
    lines += [
        ".param b30='N_p3_0+N_Dp3_0_r*dr+N_Dp3_0_l*dl'",
        ".param b31='N_p3_1+N_Dp3_1_r*dr+N_Dp3_1_l*dl'",
        ".param b41='N_p4_1+N_Dp4_1_r*dr+N_Dp4_1_l*dl'",
        ".param b51='N_p5_1+N_Dp5_1_r*dr+N_Dp5_1_l*dl'",
        ".param b52='N_p5_2+N_Dp5_2_r*dr+N_Dp5_2_r2*dr*dr'",
        ".param b70='N_p7_0+N_Dp7_0_r*dr+N_Dp7_0_l*dl'",
        ".param b90='N_p9_0+N_Dp9_0_r*dr+N_Dp9_0_l*dl'",
        ".param b93='N_p9_3+N_Dp9_3_r*dr'",
        ".param b101='N_p10_1+N_Dp10_1_r*dr'",
        ".param b110='N_p11_0+N_Dp11_0_r*dr'",
    ]
    return "\n".join(lines)


FUNCS = r"""
* x = ln(n / ndref)
.func xs(n) {ln(max(n,1e-30)/ndref)}
* V > 0 (RESET polarity)
.func fp5(v) {a5p-a5p*exp(-P_p5_2*v)}
.func fp6(v) {a6p+P_p6_1*v}
.func fp7(v) {a70p+P_p7_1*v+a72p*exp(-P_p7_3*v)}
.func fp8(v) {a8p+P_p8_1*v}
.func fp10(v) {a10p+P_p10_1*v+P_p10_2*v*v}
.func fp11(v) {a11p+P_p11_1*v+P_p11_2*v*v}
.func fpos(v,n) {fp5(v)/pow(fp6(v)+fp7(v)*pow(fp8(v)*exp(xs(n)),-fp10(v)),1/fp11(v))}
* V <= 0 (SET polarity)
.func q1(v) {b10*(b11*v+b12*v*v)/(1+b13*v+b14*v*v)}
.func q3(v) {b30+b31*v}
.func q4(v) {N_p4_0-b41*exp(-N_p4_2*v)}
.func q9(v) {b90+(N_p9_1-b90)/(1+exp((v-N_p9_2)/b93))}
.func q10(v) {N_p10_0+(b101-N_p10_0)/(1+exp((v-N_p10_2)/N_p10_3))}
.func q11(v) {1/(b110+(N_p11_1-b110)/(1+exp((v-N_p11_2)/N_p11_3)))}
.func fneg(v,n) {q1(v)*(N_p2_0*(exp((xs(n)-q3(v))/q4(v))-1)+(xs(n)-q3(v))) + (b51*v+b52*v*v)/pow(1+b70*pow(exp(xs(n)-q9(v)),-q10(v)), 1/q11(v))}
.func fmem(v,n) {(v > 0) ? (fpos(v,n)) : (fneg(v,n))}
* ionic state equation
.func rser(i) {rtiox+rzero*(1+rzero*alphaline*i*i*rthline)}
.func rdisc(n) {lvar*1e-9/(max(n,1e-30)*1e26*zvo*qe*un*area)}
.func eion(v,n) {(v > 0) ? ((v-fmem(v,n)*rser(fmem(v,n)))/(lcell*1e-9)) : (fmem(v,n)*rdisc(n)/(lvar*1e-9))}
.func gam(v,n) {max(min(zvo*eion(v,n)*ahop/(pi*dwa),1),-1)}
.func wmin(v,n) {dwa*qe*(sqrt(1-gam(v,n)*gam(v,n))-gam(v,n)*pi/2+gam(v,n)*asin(gam(v,n)))}
.func wmax(v,n) {dwa*qe*(sqrt(1-gam(v,n)*gam(v,n))+gam(v,n)*pi/2+gam(v,n)*asin(gam(v,n)))}
.func rtheff(v) {(v > 0) ? (rth0*(rdet/rvar)*(rdet/rvar)*rthsc) : (rth0*(rdet/rvar)*(rdet/rvar))}
.func temp(v,n) {fmem(v,n)*(v-fmem(v,n)*rser(fmem(v,n)))*rtheff(v)+t0}
.func flim(v,n) {(v > 0) ? (1-pow(nmin/max(n,1e-30),10)) : (1-pow(n/nmax,10))}
* ionic current divided by the elementary charge (ngspice clamps divisors below about 1e-32,
* so no intermediate here may be that small)
.func fionq(v,n) {zvo*(nplug+n)/2*1e26*ahop*ny0*area*(exp(-wmin(v,n)/(kb*temp(v,n)))-exp(-wmax(v,n)/(kb*temp(v,n))))*flim(v,n)}
.func rate(v,n) {(((n < nmin) && (v > 0)) || ((n > nmax) && (v < 0)) || (v == 0)) ? (0) : (-fionq(v,n)/(area*lvar*1e-9*zvo*1e26))}
"""


def cell_netlist(
    source: str,
    t_stop: float,
    out_file: str,
    r_filament: float = 45e-9,
    l_disc: float = 0.4,
    n0: float = 0.010,
    n_min: float = 4e-3,
    n_max: float = 22.0,
    t0: float = 293.0,
    max_step: float = 1e-3,
) -> str:
    """Netlist of one cell driven by the voltage source line ``source`` (node ``a``)."""
    return "\n".join(
        [
            "* simplified JART VCM HfOx cell (behavioural)",
            _params_block(r_filament, l_disc, n_min, n_max, t0),
            FUNCS,
            source,
            "Bmem a s I={fmem(v(a),v(nd))}",
            "Vsense s 0 0",
            "Cst nd 0 1",
            "Bst 0 nd I={rate(v(a),v(nd))}",
            f".ic v(nd)={n0!r}",
            ".options method=gear reltol=1e-5 abstol=1e-15 vntol=1e-9 maxord=2",
            f".tran {max_step / 10!r} {t_stop!r} 0 {max_step!r} uic",
            ".control",
            "set wr_singlescale",
            "set wr_vecnames",
            "option numdgt=10",
            "run",
            f"wrdata {out_file} v(a) v(nd) i(vsense)",
            "quit",
            ".endc",
            ".end",
            "",
        ]
    )


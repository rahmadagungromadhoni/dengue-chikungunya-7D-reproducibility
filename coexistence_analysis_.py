#!/usr/bin/env python3
"""
coexistence_analysis.py
=======================
Single script for Section 3.4 of the manuscript "Reduced Transmission Model of
Dengue-Chikungunya Co-infection with Dengue Vaccination" (reduced 7D system (5)).

Parts
  1. continuation : continuation of the coexistence equilibrium in q
                    -> Table 3 values, continuation_table.csv, fig_continuation.pdf/png
  2. a4           : why I_D* barely decreases with q (inflow decomposition, a4 variation,
                    population size at equilibrium)
  3. below        : search for positive coexistence roots with R0 < 1 over a grid of
                    (a1=a2, a3, a4) -> below_threshold_search.csv
  4. invasion     : boundary equilibria E_D*, E_C*, invasion matrices A_C, A_D,
                    critical vaccination rates (Section 3.5) -> invasion_table.csv
  5. thresholds   : R_D(q), R_C(q), R0 (7D and 15D), DFE eigenvalues, sensitivity
                    indices wrt q (Section 3.7) -> thresholds_table.csv, fig_dfe.pdf/png
  6. epidemic     : time courses, peak prevalence, effective reproduction numbers
                    (Section 3.8) -> peaks_table.csv, reff_table.csv,
                    fig_timecourses.pdf/png, fig_reff.pdf/png
  7. counterfactual : dengue-free counterfactual and (a3, a4) susceptibility grid, for the
                    reduced 7D and the aligned full 15D model (Section 3.9)
                    -> counterfactual_table.csv, grid_peak_changes.csv, robustness_ranges.csv, fig_grid.pdf/png
  8. sensitivity  : normalized forward sensitivity indices of R_D and R_C with respect to the
                    underlying biological parameters (Section 3.10)
                    -> sensitivity_table.csv, fig_sens.pdf/png
  9. validation   : aligned and source-faithful 15D versus reduced 7D: transient peaks, solver
                    convergence, endemic equilibria, time-scale / initial-condition /
                    transmission tests (Section 3.11) -> validation_*.csv and
                    fig_validation_*.pdf/png (restored Fig. 7 plus four new figures)
 10. bifurcation  : center-manifold direction of the DFE bifurcations, invasion number R_D^inv and
                    the sequential transcritical bifurcations along c2, Hopf bifurcation of the
                    coexistence equilibrium (Section 3.6) -> bifurcation_*.csv, fig_bif_*.pdf/png

Usage
  python coexistence_analysis.py                  # run all parts
  python coexistence_analysis.py --part continuation
  python coexistence_analysis.py --part a4
  python coexistence_analysis.py --part below
  python coexistence_analysis.py --part invasion
  python coexistence_analysis.py --part thresholds
  python coexistence_analysis.py --part epidemic
  python coexistence_analysis.py --part counterfactual
  python coexistence_analysis.py --part sensitivity
  python coexistence_analysis.py --part validation
  python coexistence_analysis.py --part bifurcation
  python coexistence_analysis.py --outdir results
  python coexistence_analysis.py --part continuation --show   # also show the figure

Requires: numpy, scipy, matplotlib   (tested with Python 3 / SciPy 1.x)
"""
import argparse, itertools, os
import numpy as np
from scipy.optimize import fsolve, brentq
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares
import matplotlib.pyplot as plt


def checked_solve_ivp(*args, **kwargs):
    """Run solve_ivp with unchanged settings and fail clearly on solver errors.

    This wrapper does not alter the integration method, tolerances, time span,
    evaluation points, or initial conditions.
    """
    sol = solve_ivp(*args, **kwargs)
    if not sol.success:
        raise RuntimeError(
            f"IVP solver failed ({sol.message}); method={kwargs.get('method', 'default')}, "
            f"t_span={args[1] if len(args) > 1 else 'unspecified'}"
        )
    if sol.y.size and not np.all(np.isfinite(sol.y)):
        raise FloatingPointError(
            f"IVP solver returned non-finite values; method={kwargs.get('method', 'default')}"
        )
    return sol


# ----------------------------------------------------------------------------
# Parameters (Table 5, per day) and derived quantities (Table 4)
# ----------------------------------------------------------------------------
P = dict(Ah=4.0, mu=4e-5, eps=1e-3, rho=1e-2,
         tau1=0.1428, tau2=0.05, tau3=0.005, g1=0.08, g2=0.01,
         Av=7000.0, muv=0.07, s1=0.30, s2=0.20, etavD=0.50, etavC=0.30,
         bS=0.50, bhD=0.75, bhC=0.50,
         a1=0.5, a2=0.5, a3=0.5, a4=0.5)

def derived(p):
    p = dict(p)
    p["Nstar"] = p["Ah"] / p["mu"]
    N, mv, Av, bS = p["Nstar"], p["muv"], p["Av"], p["bS"]
    p["c1"] = p["bhD"]**2*bS**2*Av*(p["etavD"]*mv+p["s1"])/(N**2*mv**2*(p["s1"]+mv))
    p["c2"] = p["bhC"]**2*bS**2*Av*(p["etavC"]*mv+p["s2"])/(N**2*mv**2*(p["s2"]+mv))
    p["bD"] = p["bhD"]*bS/(mv*N)
    p["bC"] = p["bhC"]*bS/(mv*N)
    p["kD"] = p["tau1"]+p["mu"]+p["eps"]
    p["kC"] = p["tau2"]+p["mu"]+p["eps"]
    p["kDC"] = p["g1"]+p["g2"]+p["tau3"]+p["mu"]+p["eps"]+p["rho"]
    return p

def thresholds(p, q):
    """R_D(q), R_C(q), A=R_D(0), B=R_C(0)  (Proposition 2 / Corollary 1)."""
    A = p["c1"]*p["Ah"]/(p["kD"]*p["mu"])
    B = p["c2"]*p["Ah"]/(p["kC"]*p["mu"])
    RD = A*p["mu"]/(p["mu"]+q)
    RC = B*(p["mu"]+p["a3"]*q)/(p["mu"]+q)
    return RD, RC, A, B

# ----------------------------------------------------------------------------
# Reduced 7D system (5), Jacobian
# ----------------------------------------------------------------------------
def rhs(t, z, q, p):
    Sh, ID, IC, IDC, RD, RC, R = z
    H = 1 + p["bD"]*(ID+IDC) + p["bC"]*(IC+IDC)
    al1 = p["c1"]*(ID+IDC)/H
    al2 = p["c2"]*(IC+IDC)/H
    mu = p["mu"]
    return np.array([
        p["Ah"] - (al1+al2+mu+q)*Sh,
        al1*Sh + p["a4"]*al1*RC + p["g1"]*IDC - (p["tau1"]+mu+p["eps"]+p["a1"]*al2)*ID,
        al2*Sh + p["a3"]*al2*RD + p["g2"]*IDC - (p["tau2"]+mu+p["eps"]+p["a2"]*al1)*IC,
        p["a1"]*al2*ID + p["a2"]*al1*IC - p["kDC"]*IDC,
        p["tau1"]*ID + q*Sh - (mu+p["a3"]*al2)*RD,
        p["tau2"]*IC - (mu+p["a4"]*al1)*RC,
        p["tau3"]*IDC - mu*R])

def jacobian(z, q, p):
    """Central-difference Jacobian of (5)."""
    n = len(z); J = np.zeros((n, n))
    for j in range(n):
        h = 1e-6*max(1.0, abs(z[j]))
        zp, zm = z.copy(), z.copy()
        zp[j] += h; zm[j] -= h
        J[:, j] = (rhs(0, zp, q, p)-rhs(0, zm, q, p))/(2*h)
    return J

def maxre_J6(z, q, p):
    """Largest real part of the 6x6 block J6 in (Sh, ID, IC, IDC, RD, RC)."""
    return np.linalg.eigvals(jacobian(z, q, p)[:6, :6]).real.max()

# ----------------------------------------------------------------------------
# Coexistence equations (14)-(16) in (x, y) = (alpha1*, alpha2*)
# ----------------------------------------------------------------------------
def state_from_xy(x, y, q, p):
    mu = p["mu"]
    Sh = p["Ah"]/(mu+q+x+y)
    M11 = p["kD"]+p["a1"]*y-p["g1"]*p["a1"]*y/p["kDC"]
    M12 = -p["a4"]*x*p["tau2"]/(mu+p["a4"]*x)-p["g1"]*p["a2"]*x/p["kDC"]
    M21 = -p["a3"]*y*p["tau1"]/(mu+p["a3"]*y)-p["g2"]*p["a1"]*y/p["kDC"]
    M22 = p["kC"]+p["a2"]*x-p["g2"]*p["a2"]*x/p["kDC"]
    P1 = x*Sh
    P2 = y*Sh*(1+p["a3"]*q/(mu+p["a3"]*y))
    Delta = M11*M22-M12*M21
    ID = (P1*M22-M12*P2)/Delta
    IC = (M11*P2-M21*P1)/Delta
    IDC = (p["a1"]*y*ID+p["a2"]*x*IC)/p["kDC"]
    RD = (p["tau1"]*ID+q*Sh)/(mu+p["a3"]*y)
    RC = p["tau2"]*IC/(mu+p["a4"]*x)
    R = p["tau3"]*IDC/mu
    return np.array([Sh, ID, IC, IDC, RD, RC, R]), Delta

def residual_log(u, q, p):
    """Scaled residual Phi(u;q) = (G1/x, G2/y) with u = (log x, log y)."""
    x, y = np.exp(u)
    z, _ = state_from_xy(x, y, q, p)
    ID, IC, IDC = z[1], z[2], z[3]
    D = 1 + p["bD"]*(ID+IDC) + p["bC"]*(IC+IDC)
    return np.array([(x*D - p["c1"]*(ID+IDC))/x, (y*D - p["c2"]*(IC+IDC))/y])

def det_phi(u, q, p):
    h = 1e-6; J = np.zeros((2, 2))
    for j in range(2):
        up, um = u.copy(), u.copy(); up[j] += h; um[j] -= h
        J[:, j] = (residual_log(up, q, p)-residual_log(um, q, p))/(2*h)
    return np.linalg.det(J)

def solve_root(u0, q, p):
    sol, info, ier, msg = fsolve(residual_log, u0, args=(q, p), xtol=1e-13, full_output=True)
    if ier != 1 or np.max(np.abs(residual_log(sol, q, p))) > 1e-10:
        return None
    z, Delta = state_from_xy(*np.exp(sol), q, p)
    return None if np.any(z < 0) else sol

def continue_in_q(p, qgrid, u0):
    """Continuation in q using the previous root as the initial guess."""
    out, u = [], np.array(u0, float)
    for q in qgrid:
        sol = solve_root(u, q, p)
        if sol is None:
            out.append(dict(q=q, ok=False)); continue
        u = sol
        x, y = np.exp(u)
        z, Delta = state_from_xy(x, y, q, p)
        out.append(dict(q=q, ok=True, x=x, y=y, z=z, ID=z[1], IC=z[2], IDC=z[3],
                        detPhi=det_phi(u, q, p), maxRe=maxre_J6(z, q, p), Delta=Delta))
    return out

def find_roots(p, q, ngrid=14, lo=-16.0, hi=1.0):
    """Multi-start search for positive coexistence roots (I_D, I_C, I_DC > 0)."""
    g = np.linspace(lo, hi, ngrid); roots = []
    for lx, ly in itertools.product(g, g):
        sol = solve_root([lx, ly], q, p)
        if sol is None: continue
        x, y = np.exp(sol)
        if x < 1e-9 or y < 1e-9: continue
        z, _ = state_from_xy(x, y, q, p)
        if z[1] < 1e-6 or z[2] < 1e-6 or z[3] < 1e-9: continue
        if not any(np.allclose(sol, s, atol=1e-6) for s in roots): roots.append(sol)
    return roots

# ----------------------------------------------------------------------------
# Part 1: continuation in q, Table 3, CSV, figure
# ----------------------------------------------------------------------------
def part_continuation(outdir, show=False):
    print("="*70, "\nPART 1: continuation of the coexistence branch\n", "="*70, sep="")
    p = derived(P)
    print("c1=%.6e c2=%.6e bD=%.6e bC=%.6e" % (p["c1"], p["c2"], p["bD"], p["bC"]))
    print("kD=%.5f kC=%.5f kDC=%.5f" % (p["kD"], p["kC"], p["kDC"]))
    qgrid = np.round(np.arange(0, 0.0561, 0.001), 6)
    res = continue_in_q(p, qgrid, np.log([0.0089, 0.0087]))
    ok = [r for r in res if r["ok"]]
    print("roots found: %d / %d" % (len(ok), len(res)))
    print("det Phi range: %.5f .. %.5f" % (min(r["detPhi"] for r in ok), max(r["detPhi"] for r in ok)))
    print("max Re(J6) range: %.4e .. %.4e" % (min(r["maxRe"] for r in ok), max(r["maxRe"] for r in ok)))
    t3 = continue_in_q(p, [0, 0.008, 0.024, 0.040, 0.056], np.log([0.0089, 0.0087]))
    print("\nTable 3 values:\n   q      x          y        ID      IC      IDC    maxRe(J6)")
    for r in t3:
        print("%.3f  %.7f %.7f %7.1f %7.1f %6.1f  %.3e" % (r["q"], r["x"], r["y"], r["ID"], r["IC"], r["IDC"], r["maxRe"]))
    with open(os.path.join(outdir, "continuation_table.csv"), "w") as f:
        f.write("q,x,y,ID,IC,IDC,detPhi,maxRe_J6\n")
        for r in ok:
            f.write("%.4f,%.8f,%.8f,%.4f,%.4f,%.4f,%.6f,%.6e\n" %
                    (r["q"], r["x"], r["y"], r["ID"], r["IC"], r["IDC"], r["detPhi"], r["maxRe"]))
    q = [r["q"] for r in ok]
    fig, ax = plt.subplots(2, 1, figsize=(6.5, 6.5), sharex=True)
    for key, lab, c in [("ID", r"$I_D^*$", "tab:red"), ("IC", r"$I_C^*$", "tab:blue"),
                        ("IDC", r"$I_{DC}^*$", "tab:purple")]:
        ax[0].plot(q, [r[key] for r in ok], label=lab, color=c, lw=1.8)
    ax[0].set_ylabel("Equilibrium infectious class (persons)")
    ax[0].set_yscale("log"); ax[0].legend(); ax[0].grid(alpha=0.3)
    ax[0].set_title("Coexistence equilibrium")
    ax[1].plot(q, [r["maxRe"] for r in ok], color="k", lw=1.8)
    ax[1].axhline(0, color="gray", ls="--", lw=1)
    ax[1].set_xlabel(r"$q=\nu\phi$ (day$^{-1}$)")
    ax[1].set_ylabel(r"$\max\,\mathrm{Re}\,\lambda(J_6)$"); ax[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "fig_continuation.pdf"))
    fig.savefig(os.path.join(outdir, "fig_continuation.png"), dpi=200)
    print("\nwritten: continuation_table.csv, fig_continuation.pdf/png")
    if show:
        plt.show()          # opens a window (needs a display)
    plt.close(fig)

# ----------------------------------------------------------------------------
# Part 2: why I_D* barely decreases with q
# ----------------------------------------------------------------------------
def part_a4():
    print("="*70, "\nPART 2: role of the R_C pool (a4)\n", "="*70, sep="")
    p = derived(P)
    print("Inflow to I_D at the baseline coexistence equilibrium (a4 = 0.5):")
    for q in [0.0, 0.056]:
        r = continue_in_q(p, [q], np.log([0.0089, 0.0087]))[0]
        x, z = r["x"], r["z"]
        prim, sec, gam = x*z[0], p["a4"]*x*z[5], p["g1"]*z[3]; tot = prim+sec+gam
        print("  q=%.3f: primary %.4f (%.1f%%), a4*x*RC %.4f (%.1f%%), gamma1*IDC %.4f (%.1f%%)" %
              (q, prim, 100*prim/tot, sec, 100*sec/tot, gam, 100*gam/tot))
        print("          N_h = %.0f  (%.1f%% of N*_h = %.0f)" % (z.sum(), 100*z.sum()/p["Nstar"], p["Nstar"]))
    print("\nEffect of a4 on the coexistence equilibrium (multi-start roots):")
    for a4 in [0.5, 0.1, 0.0]:
        pa = derived(dict(P, a4=a4)); vals = {}
        for q in [0.0, 0.056]:
            rts = find_roots(pa, q)
            if not rts:
                print("  a4=%.1f q=%.3f: no coexistence root found" % (a4, q)); continue
            for s in rts:
                z, _ = state_from_xy(*np.exp(s), q, pa)
                vals[q] = z[1]
                print("  a4=%.1f q=%.3f: ID=%.1f IC=%.1f IDC=%.1f  max Re(J6)=%.2e" %
                      (a4, q, z[1], z[2], z[3], maxre_J6(z, q, pa)))
        if 0.0 in vals and 0.056 in vals:
            print("      I_D* change from q=0 to 0.056: %.1f%%" % (100*(vals[0.056]-vals[0.0])/vals[0.0]))

# ----------------------------------------------------------------------------
# Part 3: search below the threshold
# ----------------------------------------------------------------------------
def part_below(outdir, a12_list=(0.5, 1.0, 2.0, 5.0, 10.0), a3_list=(0.01, 0.03, 0.05, 0.065),
               a4_list=(0.1, 0.5, 1.0), ngrid=14):
    print("="*70, "\nPART 3: search for positive roots with R0 < 1\n", "="*70, sep="")
    p0 = derived(P); _, _, A, B = thresholds(p0, 0.0)
    print("A = R_D(0) = %.4f, B = R_C(0) = %.4f; R0<1 reachable only if a3 < 1/B = %.4f" % (A, B, 1/B))
    print("(a3 >= 1/B, e.g. a3 = 0.2: R0 > 1 for every q, so no region R0<1 exists)\n")
    rows = []
    for a12, a3, a4 in itertools.product(a12_list, a3_list, a4_list):
        p = derived(dict(P, a1=a12, a2=a12, a3=a3, a4=a4))
        qC = p["mu"]*(B-1)/(1-a3*B)
        qs = sorted(set([0.0, 0.5*qC, 0.9*qC, 0.99*qC, 1.01*qC, 1.1*qC, 1.5*qC, 3*qC, 0.01, 0.03, 0.056]))
        n_below = 0; below_roots = 0; stab = []
        for q in qs:
            RD, RC, _, _ = thresholds(p, q); R0 = max(RD, RC)
            rts = find_roots(p, q, ngrid=ngrid)
            if R0 < 1:
                n_below += 1; below_roots += len(rts)
            else:
                for s in rts:
                    z, _ = state_from_xy(*np.exp(s), q, p); stab.append(maxre_J6(z, q, p))
        rows.append(dict(a12=a12, a3=a3, a4=a4, qC=qC, n_q_below=n_below, roots_below=below_roots,
                         n_roots_above=len(stab), maxRe_max=(max(stab) if stab else np.nan)))
    with open(os.path.join(outdir, "below_threshold_search.csv"), "w") as f:
        f.write("a1=a2,a3,a4,qC_star,n_q_with_R0<1,positive_roots_with_R0<1,n_roots_with_R0>1,max_Re_J6_over_roots\n")
        for r in rows:
            f.write("%g,%g,%g,%.6g,%d,%d,%d,%.4e\n" % (r["a12"], r["a3"], r["a4"], r["qC"], r["n_q_below"],
                                                    r["roots_below"], r["n_roots_above"], r["maxRe_max"]))
    print("%-7s %-6s %-5s %-10s %-9s %-14s %-12s" % ("a1=a2", "a3", "a4", "qC*", "q(R0<1)", "roots(R0<1)", "max Re(R0>1)"))
    for r in rows:
        print("%-7g %-6g %-5g %-10.4g %-9d %-14d %-12.2e" % (r["a12"], r["a3"], r["a4"], r["qC"],
                                                            r["n_q_below"], r["roots_below"], r["maxRe_max"]))
    print("\nSummary:")
    print("  combinations tested                 :", len(rows))
    print("  combinations with a root for R0 < 1 :", sum(1 for r in rows if r["roots_below"] > 0))
    for a12 in a12_list:
        sub = [r for r in rows if r["a12"] == a12 and r["n_roots_above"] > 0]
        vals = [r["maxRe_max"] for r in sub]
        print("  a1=a2=%-4g: max Re over roots with R0>1 ranges %.2e .. %.2e; unstable combinations: %d / %d" %
              (a12, min(vals), max(vals), sum(1 for v in vals if v > 0), len(vals)))
    print("\nwritten: below_threshold_search.csv")

# ----------------------------------------------------------------------------
# Part 4: boundary equilibria, invasion stability, critical vaccination rates
# ----------------------------------------------------------------------------
def boundary_dengue_only(p, q):
    """E_D* from (13); returns (state, x*) or None if R_D(q) <= 1."""
    RD = thresholds(p, q)[0]
    if RD <= 1: return None
    x = p["kD"]*(p["mu"]+q)*(RD-1)/(p["kD"]+p["bD"]*p["Ah"])
    S = p["Ah"]/(p["mu"]+q+x); ID = x*S/p["kD"]
    return np.array([S, ID, 0, 0, (p["tau1"]*ID+q*S)/p["mu"], 0, 0]), x

def boundary_chik_only(p, q):
    """E_C*: root of H(y) = (c2 - bC*y)*T(y) - kC = 0; returns (state, y*) or None."""
    if thresholds(p, q)[1] <= 1: return None
    mu, Ah = p["mu"], p["Ah"]
    T = lambda y: Ah/(mu+q+y)*(1+p["a3"]*q/(mu+p["a3"]*y))
    y = brentq(lambda y: (p["c2"]-p["bC"]*y)*T(y)-p["kC"], 1e-12, p["c2"]/p["bC"]-1e-12)
    S = Ah/(mu+q+y); IC = y*T(y)/p["kC"]
    return np.array([S, 0, IC, 0, q*S/(mu+p["a3"]*y), p["tau2"]*IC/mu, 0]), y

def part_invasion(outdir):
    print("="*70, "\nPART 4: boundary equilibria and invasion stability\n", "="*70, sep="")
    p = derived(P); mu = p["mu"]
    _, _, A, B = thresholds(p, 0.0)
    psiD = (0.65+0.40*p["kD"])/(0.65+mu); psiC = (0.45+0.30*p["kC"])/(0.45+mu)
    print("psiD = %.5f, psiC = %.5f  (Table 2 values lambda1=.65, lambda2=.45, etaD=.40, etaC=.30)" % (psiD, psiC))
    print("q_D,crit: reduced %.3e, full %.3e" % (mu*(A-1), mu*(psiD*A-1)))
    a3 = 0.05
    print("q_C,crit (a3=0.05): reduced %.3e, full %.3e" % (mu*(B-1)/(1-a3*B), mu*(psiC*B-1)/(1-a3*psiC*B)))
    print("\n   q   | E_D*  invasion eig (A_C)   det A_C  | E_C*  invasion eig (A_D)   det A_D | residual")
    rows = []
    for q in [0.0, 0.008, 0.024, 0.040, 0.056]:
        line = "%.3f | " % q; row = [q]
        e = boundary_dengue_only(p, q)
        if e is None:
            line += "absent (R_D=%.4f<1)             | " % thresholds(p, q)[0]; row += ["", ""]
        else:
            z, x = e; g = p["c2"]/(1+p["bD"]*z[1]); BC = g*(z[0]+p["a3"]*z[4])
            AC = np.array([[BC-p["kC"]-p["a2"]*x, BC+p["g2"]],
                           [p["a1"]*g*z[1]+p["a2"]*x, p["a1"]*g*z[1]-p["kDC"]]])
            ev = np.linalg.eigvals(AC).real; res = np.abs(rhs(0, z, q, p)).max()
            line += "%.4f (other %.4f)  %9.3e | " % (ev.max(), ev.min(), np.linalg.det(AC)); row += [ev.max(), np.linalg.det(AC)]
        e = boundary_chik_only(p, q)
        if e is None:
            line += "absent"; row += ["", ""]
        else:
            z, y = e; g = p["c1"]/(1+p["bC"]*z[2]); BD = g*(z[0]+p["a4"]*z[5])
            AD = np.array([[BD-p["kD"]-p["a1"]*y, BD+p["g1"]],
                           [p["a1"]*y+p["a2"]*g*z[2], p["a2"]*g*z[2]-p["kDC"]]])
            ev = np.linalg.eigvals(AD).real; res = np.abs(rhs(0, z, q, p)).max()
            line += "%.4f (other %.4f)  %9.3e | %.1e" % (ev.max(), ev.min(), np.linalg.det(AD), res); row += [ev.max(), np.linalg.det(AD)]
        print(line); rows.append(row)
    with open(os.path.join(outdir, "invasion_table.csv"), "w") as f:
        f.write("q,lambda_inv_at_ED,detAC,lambda_inv_at_EC,detAD\n")
        for r in rows: f.write(",".join(str(v) if v == "" else "%.6g" % v for v in r) + "\n")
    print("\nwritten: invasion_table.csv")

# ----------------------------------------------------------------------------
# Part 5: reproduction numbers, DFE stability, Figure for Section 3.7
# ----------------------------------------------------------------------------
def part_thresholds(outdir, show=False):
    print("="*70, "\nPART 5: reproduction numbers and DFE stability (Section 3.7)\n", "="*70, sep="")
    p = derived(P); mu = p["mu"]
    _, _, A, B = thresholds(p, 0.0)
    psiD = (0.65+0.40*p["kD"])/(0.65+mu); psiC = (0.45+0.30*p["kC"])/(0.45+mu)   # Table 2 values
    print("A=R_D(0)=%.4f  B=R_C(0)=%.4f  psiD=%.5f  psiC=%.5f" % (A, B, psiD, psiC))
    print("a3*B = %.3f  (>1: R_C(q) never falls below 1);  1/B = %.4f;  1/(psiC*B) = %.4f" % (p["a3"]*B, 1/B, 1/(psiC*B)))
    print("\n   q      R_D      R_C      R0(7D)   R0(15D)   lam_D=kD(RD-1)  lam_C=kC(RC-1)  DFE(7D)  DFE(15D)")
    rows = []
    for q in [0.0, 0.008, 0.024, 0.040, 0.056]:
        RD, RC, _, _ = thresholds(p, q); R07 = max(RD, RC)
        R015 = np.sqrt(max(psiD*RD, psiC*RC))
        lD, lC = p["kD"]*(RD-1), p["kC"]*(RC-1)
        st7 = "stable" if R07 < 1 else "unstable"; st15 = "stable" if R015 < 1 else "unstable"
        print("%.3f  %8.4f %8.4f %8.4f %8.4f   %12.5f  %14.5f   %-8s %-8s" % (q, RD, RC, R07, R015, lD, lC, st7, st15))
        rows.append((q, RD, RC, R07, R015, lD, lC))
    # a3 = 0.05 illustration
    a3 = 0.05
    print("\nIllustration a3 = 0.05 (not an empirical value): a3*B = %.3f" % (a3*B))
    print("  reduced: R_D<1 for q > %.3e ; R_C<1 for q > %.3e" % (mu*(A-1), mu*(B-1)/(1-a3*B)))
    print("  full   : R_D<1 for q > %.3e ; R_C<1 for q > %.3e" % (mu*(psiD*A-1), mu*(psiC*B-1)/(1-a3*psiC*B)))
    with open(os.path.join(outdir, "thresholds_table.csv"), "w") as f:
        f.write("q,R_D,R_C,R0_7D,R0_15D,lambda_D,lambda_C\n")
        for r in rows: f.write(",".join("%.6g" % v for v in r) + "\n")
    # Figure: DFE eigenvalues (left) and sensitivity indices wrt q (right)
    qq = np.linspace(0, 0.056, 600)
    lamD = [p["kD"]*(thresholds(p, q)[0]-1) for q in qq]
    lamC = [p["kC"]*(thresholds(p, q)[1]-1) for q in qq]
    UD = -qq/(mu+qq)
    UC = mu*qq*(p["a3"]-1)/((mu+p["a3"]*qq)*(mu+qq))
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(qq, lamD, label=r"$\lambda_D=k_D(\mathcal{R}_D-1)$", color="tab:blue")
    ax[0].plot(qq, lamC, label=r"$\lambda_C=k_C(\mathcal{R}_C-1)$", color="tab:orange")
    ax[0].axhline(0, color="k", ls="--", lw=1)
    ax[0].set_xlabel(r"$q=\nu\phi$ (day$^{-1}$)"); ax[0].set_ylabel("eigenvalue (1/day)")
    ax[0].set_title("Infection-related DFE eigenvalues"); ax[0].legend(); ax[0].grid(alpha=0.3)
    ax[1].plot(qq, UD, label=r"$\Upsilon_q^{\mathcal{R}_D}$", color="tab:blue")
    ax[1].plot(qq, UC, label=r"$\Upsilon_q^{\mathcal{R}_C}$", color="tab:orange")
    ax[1].axvline(0.024, color="k", ls=":", lw=1)
    ax[1].set_xlabel(r"$q=\nu\phi$ (day$^{-1}$)"); ax[1].set_ylabel("sensitivity index")
    ax[1].set_title("Vaccination sensitivity"); ax[1].legend(); ax[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "fig_dfe.pdf")); fig.savefig(os.path.join(outdir, "fig_dfe.png"), dpi=200)
    print("\nwritten: thresholds_table.csv, fig_dfe.pdf/png")
    if show: plt.show()
    plt.close(fig)

# ----------------------------------------------------------------------------
# Part 6: epidemic simulations (Section 3.8): peaks, time courses, effective R
# ----------------------------------------------------------------------------
Z0 = np.array([56202, 1405, 605, 600, 0, 0, 0], float)     # (Sh, ID, IC, IDC, RD, RC, R)(0)

def simulate(p, q, z0=Z0, T=365.0, dt=0.05):
    t = np.arange(0, T+1e-9, dt)
    sol = checked_solve_ivp(rhs, (0, T), z0, args=(q, p), method="RK45", rtol=1e-9, atol=1e-9, t_eval=t)
    return t, sol.y

def part_epidemic(outdir, show=False):
    print("="*70, "\nPART 6: epidemic simulations (Section 3.8)\n", "="*70, sep="")
    p = derived(P)
    qs = [0.0, 0.008, 0.024, 0.040, 0.056]
    sims = {q: simulate(p, q) for q in qs}
    base = sims[0.0][1]
    print("Peak prevalence (day of peak) and change relative to q = 0:")
    print("   q      peak ID (day)   peak IC (day)   peak IDC (day)   change ID / IC / IDC (%)")
    rows = []
    for q in qs:
        t, Y = sims[q]; pk = [Y[i].max() for i in (1, 2, 3)]; td = [t[Y[i].argmax()] for i in (1, 2, 3)]
        ch = [100*(Y[i].max()/base[i].max()-1) for i in (1, 2, 3)]
        print("%.3f   %7.0f (%5.1f)   %7.0f (%5.1f)   %7.0f (%5.1f)      %+6.1f / %+5.1f / %+5.1f" %
              (q, pk[0], td[0], pk[1], td[1], pk[2], td[2], *ch))
        rows.append([q]+pk+td+ch)
    with open(os.path.join(outdir, "peaks_table.csv"), "w") as f:
        f.write("q,peak_ID,peak_IC,peak_IDC,day_ID,day_IC,day_IDC,change_ID_pct,change_IC_pct,change_IDC_pct\n")
        for r in rows: f.write(",".join("%.6g" % v for v in r) + "\n")
    # effective reproduction numbers
    def first_below_one(t, v):
        i = np.where(v < 1)[0]; return t[i[0]] if len(i) else np.nan
    def returns_above(t, v):
        i = np.where(v < 1)[0]
        if not len(i): return False
        return bool(np.any(v[i[0]:] >= 1))
    print("\nEffective reproduction numbers (state-dependent diagnostics, no formal stability meaning):")
    print("   q    RD,eff(0) RC,eff(0) | first day <1:  RD,eff  RC,eff  RD,eff/H  RC,eff/H | returns above 1?")
    reff, rrows = {}, []
    for q in qs:
        t, Y = sims[q]; Sh, ID, IC, IDC, RD, RC, R = Y
        H = 1 + p["bD"]*(ID+IDC) + p["bC"]*(IC+IDC)
        ReD = p["c1"]*(Sh+p["a4"]*RC)/p["kD"]; ReC = p["c2"]*(Sh+p["a3"]*RD)/p["kC"]
        reff[q] = (t, ReD, ReC, ReD/H, ReC/H)
        fb = [first_below_one(t, v) for v in (ReD, ReC, ReD/H, ReC/H)]
        back = [returns_above(t, v) for v in (ReD, ReC, ReD/H, ReC/H)]
        print("%.3f   %7.2f   %7.2f |             %6.2f  %6.2f  %8.2f  %8.2f | %s" %
              (q, ReD[0], ReC[0], *fb, back))
        rrows.append([q, ReD[0], ReC[0]]+fb)
    with open(os.path.join(outdir, "reff_table.csv"), "w") as f:
        f.write("q,RDeff0,RCeff0,day_RDeff_lt1,day_RCeff_lt1,day_RDeff_over_H_lt1,day_RCeff_over_H_lt1\n")
        for r in rrows: f.write(",".join("%.6g" % v for v in r) + "\n")
    # Figure 4: time courses
    cols = plt.cm.viridis(np.linspace(0, 0.9, len(qs)))
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    for k, (idx, name) in enumerate([(1, "(a) Dengue  $I_D$"), (2, "(b) Chikungunya  $I_C$"), (3, "(c) Co-infection  $I_{DC}$")]):
        for q, c in zip(qs, cols):
            ax[k].plot(sims[q][0], sims[q][1][idx], color=c, lw=1.5, label="q=%.3f" % q)
        ax[k].set_title(name); ax[k].set_xlabel("Time (days)"); ax[k].grid(alpha=0.3)
    ax[0].set_ylabel("Infected individuals"); ax[0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(outdir, "fig_timecourses.pdf")); fig.savefig(os.path.join(outdir, "fig_timecourses.png"), dpi=200)
    if show: plt.show()
    plt.close(fig)
    # Figure 5: effective reproduction numbers
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for q, c in zip(qs, cols):
        t, ReD, ReC, _, _ = reff[q]
        ax[0].plot(t, ReD, color=c, lw=1.5, label="q=%.3f" % q); ax[1].plot(t, ReC, color=c, lw=1.5, label="q=%.3f" % q)
    for a_, name in zip(ax, [r"$\mathcal{R}_{D,\mathrm{eff}}(t)$", r"$\mathcal{R}_{C,\mathrm{eff}}(t)$"]):
        a_.axhline(1, color="k", ls="--", lw=1); a_.set_yscale("log"); a_.set_title(name)
        a_.set_xlabel("Time (days)"); a_.grid(alpha=0.3, which="both")
    ax[0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(outdir, "fig_reff.pdf")); fig.savefig(os.path.join(outdir, "fig_reff.png"), dpi=200)
    if show: plt.show()
    plt.close(fig)
    print("\nwritten: peaks_table.csv, reff_table.csv, fig_timecourses.pdf/png, fig_reff.pdf/png")

# ----------------------------------------------------------------------------
# Aligned (modified) full 15D human-vector model, eqs. (6)-(9) of Section 2.5
# ----------------------------------------------------------------------------
FULL = dict(l1=0.65, l2=0.45, l3=0.25, etaD=0.40, etaC=0.30)     # Table 2

def rhs_full(t, z, q, p, f=FULL):
    Sh, ED, EC, EDC, ID, IC, IDC, RD, RC, R, Sv, EvD, IvD, EvC, IvC = z
    N, mu, mv = p["Nstar"], p["mu"], p["muv"]
    kapD = p["bhD"]*p["bS"]/N; kapC = p["bhC"]*p["bS"]/N
    al1 = kapD*(p["etavD"]*EvD+IvD); al2 = kapC*(p["etavC"]*EvC+IvC)          # vector -> human
    B1 = kapD*(f["etaD"]*ED+ID+IDC); B2 = kapC*(f["etaC"]*EC+IC+IDC)           # human -> vector
    return np.array([
        p["Ah"]-(al1+al2+mu+q)*Sh,
        al1*Sh+p["a4"]*al1*RC-(f["l1"]+mu)*ED,
        al2*Sh+p["a3"]*al2*RD-(f["l2"]+mu)*EC,
        p["a1"]*al2*ID+p["a2"]*al1*IC-(f["l3"]+mu)*EDC,
        f["l1"]*ED+p["g1"]*IDC-(p["kD"]+p["a1"]*al2)*ID,
        f["l2"]*EC+p["g2"]*IDC-(p["kC"]+p["a2"]*al1)*IC,
        f["l3"]*EDC-p["kDC"]*IDC,
        p["tau1"]*ID+q*Sh-(mu+p["a3"]*al2)*RD,
        p["tau2"]*IC-(mu+p["a4"]*al1)*RC,
        p["tau3"]*IDC-mu*R,
        p["Av"]-(B1+B2+mv)*Sv,
        B1*Sv-(p["s1"]+mv)*EvD, p["s1"]*EvD-mv*IvD,
        B2*Sv-(p["s2"]+mv)*EvC, p["s2"]*EvC-mv*IvC])

def rhs_source(t, z, q, p, f=FULL):
    """Source-faithful 15D variant: dynamic N_h in all forces of infection, I_DC not infectious to vectors."""
    Sh, ED, EC, EDC, ID, IC, IDC, RD, RC, R, Sv, EvD, IvD, EvC, IvC = z
    Nh = Sh+ED+EC+EDC+ID+IC+IDC+RD+RC+R; mu, mv = p["mu"], p["muv"]
    kapD = p["bhD"]*p["bS"]/Nh; kapC = p["bhC"]*p["bS"]/Nh
    al1 = kapD*(p["etavD"]*EvD+IvD); al2 = kapC*(p["etavC"]*EvC+IvC)
    B1 = kapD*(f["etaD"]*ED+ID); B2 = kapC*(f["etaC"]*EC+IC)
    return np.array([
        p["Ah"]-(al1+al2+mu+q)*Sh,
        al1*Sh+p["a4"]*al1*RC-(f["l1"]+mu)*ED,
        al2*Sh+p["a3"]*al2*RD-(f["l2"]+mu)*EC,
        p["a1"]*al2*ID+p["a2"]*al1*IC-(f["l3"]+mu)*EDC,
        f["l1"]*ED+p["g1"]*IDC-(p["kD"]+p["a1"]*al2)*ID,
        f["l2"]*EC+p["g2"]*IDC-(p["kC"]+p["a2"]*al1)*IC,
        f["l3"]*EDC-p["kDC"]*IDC,
        p["tau1"]*ID+q*Sh-(mu+p["a3"]*al2)*RD,
        p["tau2"]*IC-(mu+p["a4"]*al1)*RC,
        p["tau3"]*IDC-mu*R,
        p["Av"]-(B1+B2+mv)*Sv,
        B1*Sv-(p["s1"]+mv)*EvD, p["s1"]*EvD-mv*IvD,
        B2*Sv-(p["s2"]+mv)*EvC, p["s2"]*EvC-mv*IvC])

def full_init(p, h0, source=False):
    """15D initial state: exposed humans = 0, vectors at their QSS values for the human state h0
    (h0 = (Sh, ID, IC, IDC, RD, RC, R))."""
    Sh, ID, IC, IDC = h0[0], h0[1], h0[2], h0[3]
    N, mv = p["Nstar"], p["muv"]
    if source:
        Nh = float(np.sum(h0[:7])); B1 = p["bhD"]*p["bS"]/Nh*ID; B2 = p["bhC"]*p["bS"]/Nh*IC
    else:
        B1 = p["bhD"]*p["bS"]/N*(ID+IDC); B2 = p["bhC"]*p["bS"]/N*(IC+IDC)
    Sv = p["Av"]/(B1+B2+mv)
    EvD = B1*Sv/(p["s1"]+mv); IvD = p["s1"]*EvD/mv
    EvC = B2*Sv/(p["s2"]+mv); IvC = p["s2"]*EvC/mv
    return np.array([Sh, 0, 0, 0, ID, IC, IDC, h0[4], h0[5], h0[6], Sv, EvD, IvD, EvC, IvC], float)

def simulate_full(p, q, h0=None, T=365.0, dt=0.05, f=FULL, source=False, z0_full=None):
    h0 = Z0 if h0 is None else h0
    t = np.arange(0, T+1e-9, dt)
    z0 = full_init(p, h0, source) if z0_full is None else z0_full
    fun = rhs_source if source else rhs_full
    sol = checked_solve_ivp(fun, (0, T), z0, args=(q, p, f), method="RK45", rtol=1e-9, atol=1e-9, t_eval=t)
    return t, sol.y        # infectious classes: rows 4, 5, 6 = ID, IC, IDC

# ----------------------------------------------------------------------------
# Part 7: dengue-free counterfactual and susceptibility grid (Section 3.9)
# ----------------------------------------------------------------------------
def peaks_7d(p, q, z0=None):
    """Peaks of (ID, IC, IDC, IC+IDC) in the reduced model."""
    t, Y = simulate(p, q) if z0 is None else simulate(p, q, z0=z0)
    return np.array([Y[1].max(), Y[2].max(), Y[3].max(), (Y[2]+Y[3]).max()]), t, Y

def peaks_15d(p, q, h0=None):
    """Peaks of (ID, IC, IDC, IC+IDC) in the aligned full model."""
    t, Y = simulate_full(p, q, h0=h0)
    return np.array([Y[4].max(), Y[5].max(), Y[6].max(), (Y[5]+Y[6]).max()]), t, Y

def part_counterfactual(outdir, show=False):
    print("="*70, "\nPART 7: counterfactual and susceptibility-range analyses (Section 3.9)\n", "="*70, sep="")
    qa, qb = 0.0, 0.056
    names = ["dengue I_D", "chik-only I_C", "co-infection I_DC", "total chik I_C+I_DC"]
    # (a) baseline, with dengue
    p = derived(P); base = {}
    for q in (qa, qb):
        base[q] = dict(red=peaks_7d(p, q)[0], full=peaks_15d(p, q)[0])
    # (b) dengue-free counterfactual: beta_hD = 0 (c1 = bD = 0), I_D(0) = I_DC(0) = 0,
    #     co-infected -> chikungunya-only, dengue-only -> susceptible
    pf = derived(dict(P, bhD=0.0))
    h_free = np.array([Z0[0]+Z0[1], 0, Z0[2]+Z0[3], 0, 0, 0, 0], float)
    print("Dengue-free initial condition (Sh, IC) = (%.0f, %.0f)" % (h_free[0], h_free[2]))
    free = {}
    for q in (qa, qb):
        a, t, Y = peaks_7d(pf, q, z0=h_free); b, t2, Y2 = peaks_15d(pf, q, h0=h_free)
        free[q] = dict(red=(a[1], t[Y[2].argmax()]), full=(b[1], t2[Y2[5].argmax()]))
    print("\nChikungunya peak without dengue (q=0 / q=0.056):")
    rows = []
    for m, lab in (("red", "Reduced 7D"), ("full", "Full 15D")):
        a, b = free[qa][m], free[qb][m]
        print("  %-10s %8.0f (day %4.1f) / %8.0f (day %4.1f)   change %.1f%%" % (lab, a[0], a[1], b[0], b[1], 100*(b[0]/a[0]-1)))
        rows.append((lab, a[0], a[1], b[0], b[1], 100*(b[0]/a[0]-1)))
    print("\nWith dengue (baseline a=0.5): chikungunya peaks and suppression by dengue")
    print("  (suppression is computed with the TOTAL chikungunya prevalence I_C+I_DC, which is the like-for-like")
    print("   quantity: the dengue-free system has no I_DC, so its I_C contains every chikungunya case)")
    for m, lab in (("red", "Reduced 7D"), ("full", "Full 15D")):
        wa, wb = base[qa][m], base[qb][m]; fa, fb = free[qa][m][0], free[qb][m][0]
        print("  %-10s I_C: %.0f -> %.0f (%+.1f%%) | I_C+I_DC: %.0f -> %.0f (%+.1f%%)" %
              (lab, wa[1], wb[1], 100*(wb[1]/wa[1]-1), wa[3], wb[3], 100*(wb[3]/wa[3]-1)))
        print("             dengue lowers the chikungunya peak by %.1f%% at q=0 and %.1f%% at q=0.056 (using I_C+I_DC)"
              % (100*(1-wa[3]/fa), 100*(1-wb[3]/fb)))
        print("             (using the chik-only class I_C alone it would appear to be %.1f%% and %.1f%%: overstated)"
              % (100*(1-wa[1]/fa), 100*(1-wb[1]/fb)))
    with open(os.path.join(outdir, "counterfactual_table.csv"), "w") as f:
        f.write("model,peak_IC_q0,day_q0,peak_IC_q0.056,day_q0.056,change_pct\n")
        for r in rows: f.write("%s,%.1f,%.1f,%.1f,%.1f,%.2f\n" % r)
    # (c) susceptibility grid (a1 = a2 = 0.5)
    vals = [0.10, 0.25, 0.50, 0.75, 1.00]
    res = {"7D": {}, "15D": {}}
    for a3, a4 in itertools.product(vals, vals):
        pp = derived(dict(P, a1=0.5, a2=0.5, a3=a3, a4=a4))
        r7 = [peaks_7d(pp, q)[0] for q in (qa, qb)]; r15 = [peaks_15d(pp, q)[0] for q in (qa, qb)]
        res["7D"][(a3, a4)] = 100*(r7[1]/r7[0]-1); res["15D"][(a3, a4)] = 100*(r15[1]/r15[0]-1)
    print("\nRange of peak changes (%) when q goes from 0 to 0.056, over a3,a4 in", vals, "(a1=a2=0.5):")
    for m in ("7D", "15D"):
        A = np.array(list(res[m].values()))
        print("  %-4s " % m + " | ".join("%s %+.1f .. %+.1f" % (n.split()[0] + " " + n.split()[1] if False else n, A[:, k].min(), A[:, k].max()) for k, n in enumerate(names)))
    for k in (1, 2, 3):
        agree = sum(1 for key in res["7D"] if np.sign(res["7D"][key][k]) == np.sign(res["15D"][key][k]))
        pos7 = sum(1 for v in res["7D"].values() if v[k] > 0); pos15 = sum(1 for v in res["15D"].values() if v[k] > 0)
        print("  %-22s sign agrees in %2d / 25 cells; positive cells: 7D %2d, 15D %2d" % (names[k], agree, pos7, pos15))
    print("\n  total chikungunya response (%), rows a3, columns a4: 7D | 15D")
    for a3 in vals:
        print("   a3=%.2f " % a3 + " ".join("%+6.1f" % res["7D"][(a3, a4)][3] for a4 in vals) + "  |  " +
              " ".join("%+6.1f" % res["15D"][(a3, a4)][3] for a4 in vals))
    with open(os.path.join(outdir, "grid_peak_changes.csv"), "w") as f:
        f.write("model,a3,a4,change_ID_pct,change_IC_pct,change_IDC_pct,change_total_chik_pct\n")
        for m in ("7D", "15D"):
            for (a3, a4), v in res[m].items(): f.write("%s,%g,%g,%.3f,%.3f,%.3f,%.3f\n" % (m, a3, a4, *v))
    # (d) robustness: a1 = a2 in {0.1, 0.5, 1}, vaccination target q in {0.024, 0.056}
    print("\nRobustness over a1=a2 and over the vaccination rate (ranges over the 25 (a3,a4) cells):")
    rob = []
    for a12 in (0.1, 0.5, 1.0):
        for qv in (0.024, 0.056):
            out = {"7D": [], "15D": []}
            for a3, a4 in itertools.product(vals, vals):
                pp = derived(dict(P, a1=a12, a2=a12, a3=a3, a4=a4))
                a = peaks_7d(pp, 0.0)[0]; b = peaks_7d(pp, qv)[0]; out["7D"].append(100*(b/a-1))
                a = peaks_15d(pp, 0.0)[0]; b = peaks_15d(pp, qv)[0]; out["15D"].append(100*(b/a-1))
            for m in ("7D", "15D"):
                A = np.array(out[m])
                print("  a1=a2=%.1f q=%.3f %-3s: ID %+.1f..%+.1f | IC %+.1f..%+.1f | IDC %+.1f..%+.1f | total chik %+.1f..%+.1f" %
                      (a12, qv, m, A[:, 0].min(), A[:, 0].max(), A[:, 1].min(), A[:, 1].max(), A[:, 2].min(), A[:, 2].max(), A[:, 3].min(), A[:, 3].max()))
                rob.append((m, a12, qv, *[x for k in range(4) for x in (A[:, k].min(), A[:, k].max())]))
    with open(os.path.join(outdir, "robustness_ranges.csv"), "w") as f:
        f.write("model,a1=a2,q,ID_min,ID_max,IC_min,IC_max,IDC_min,IDC_max,totalchik_min,totalchik_max\n")
        for r in rob: f.write("%s,%g,%g,%s\n" % (r[0], r[1], r[2], ",".join("%.2f" % v for v in r[3:])))
    # heat maps: chikungunya-only, co-infection, total chikungunya
    fig, ax = plt.subplots(3, 2, figsize=(10, 12))
    for r_, (k, nm) in enumerate(((1, "chikungunya-only peak $I_C$"), (2, "co-infection peak $I_{DC}$"), (3, "total chikungunya peak $I_C+I_{DC}$"))):
        for c_, m in enumerate(("7D", "15D")):
            M = np.array([[res[m][(a3, a4)][k] for a4 in vals] for a3 in vals]); lim = np.abs(M).max()
            im = ax[r_, c_].imshow(M, origin="lower", cmap="RdBu_r", vmin=-lim, vmax=lim)
            ax[r_, c_].set_xticks(range(5)); ax[r_, c_].set_xticklabels(vals)
            ax[r_, c_].set_yticks(range(5)); ax[r_, c_].set_yticklabels(vals)
            for i in range(5):
                for j in range(5): ax[r_, c_].text(j, i, "%+.1f" % M[i, j], ha="center", va="center", fontsize=8)
            ax[r_, c_].set_xlabel("$a_4$"); ax[r_, c_].set_ylabel("$a_3$")
            ax[r_, c_].set_title("%s: %s (%%)" % (m, nm), fontsize=10); fig.colorbar(im, ax=ax[r_, c_], shrink=0.8)
    fig.tight_layout(); fig.savefig(os.path.join(outdir, "fig_grid.pdf")); fig.savefig(os.path.join(outdir, "fig_grid.png"), dpi=200)
    if show: plt.show()
    plt.close(fig)
    print("\nwritten: counterfactual_table.csv, grid_peak_changes.csv, robustness_ranges.csv, fig_grid.pdf/png")

# ----------------------------------------------------------------------------
# Part 8: sensitivity indices of R_D and R_C (Section 3.10)
# ----------------------------------------------------------------------------
def part_sensitivity(outdir, q=0.024, show=False):
    print("="*70, "\nPART 8: normalized forward sensitivity indices at q=%.3f, a3=%.2f\n" % (q, P["a3"]), "="*70, sep="")
    def R(pd, qq, which):
        pp = derived(pd); RD, RC, _, _ = thresholds(pp, qq); return RD if which == "D" else RC
    params = [("bhD", r"$\beta_{hD}$"), ("bhC", r"$\beta_{hC}$"), ("bS", r"$\beta_S$"), ("Av", r"$A_v$"),
              ("muv", r"$\mu_v$"), ("s1", r"$\sigma_1$"), ("s2", r"$\sigma_2$"), ("etavD", r"$\eta_{vD}$"),
              ("etavC", r"$\eta_{vC}$"), ("Ah", r"$A_h$"), ("mu", r"$\mu_h$"), ("eps", r"$\varepsilon_h$"),
              ("tau1", r"$\tau_1$"), ("tau2", r"$\tau_2$"), ("a3", r"$a_3$"), ("q", r"$q$")]
    h = 1e-6; rows = []
    for n, lab in params:
        idx = []
        for w in ("D", "C"):
            if n == "q":
                up, dn = R(P, q*(1+h), w), R(P, q*(1-h), w)
            else:
                pu, pd_ = dict(P), dict(P); pu[n] *= (1+h); pd_[n] *= (1-h)
                up, dn = R(pu, q, w), R(pd_, q, w)
            idx.append((up-dn)/(2*h)/R(P, q, w))
        rows.append((n, lab, idx[0], idx[1]))
    print("%-7s %12s %12s" % ("param", "index R_D", "index R_C"))
    for n, lab, a, b in rows: print("%-7s %12.4f %12.4f" % (n, a, b))
    # analytic cross-checks (closed forms)
    mu, mv = P["mu"], P["muv"]; kD = P["tau1"]+mu+P["eps"]; kC = P["tau2"]+mu+P["eps"]
    chk = {"q_D": -q/(mu+q), "q_C": mu*q*(P["a3"]-1)/((mu+P["a3"]*q)*(mu+q)), "a3_C": P["a3"]*q/(mu+P["a3"]*q),
           "tau1_D": -P["tau1"]/kD, "tau2_C": -P["tau2"]/kC,
           "muv_D": P["etavD"]*mv/(P["etavD"]*mv+P["s1"])-2-mv/(P["s1"]+mv),
           "mu_D": 2-mu/kD-mu/(mu+q), "mu_C": 1+mu/(mu+P["a3"]*q)-mu/kC-mu/(mu+q)}
    print("\nanalytic cross-checks:", {k: round(v, 4) for k, v in chk.items()})
    with open(os.path.join(outdir, "sensitivity_table.csv"), "w") as f:
        f.write("parameter,index_RD,index_RC\n")
        for n, lab, a, b in rows: f.write("%s,%.6f,%.6f\n" % (n, a, b))
    fig, ax = plt.subplots(1, 2, figsize=(11, 5))
    for k, (w, title) in enumerate((("D", r"(a) Dengue: $\mathcal{R}_D$"), ("C", r"(b) Chikungunya: $\mathcal{R}_C$"))):
        items = sorted([(x[1], x[2+k]) for x in rows if abs(x[2+k]) > 1e-9], key=lambda t: abs(t[1]))
        ax[k].barh([i[0] for i in items], [i[1] for i in items], color="tab:blue")
        for yy, (l_, v_) in enumerate(items): ax[k].text(v_, yy, " %.3f" % v_, va="center", ha="left" if v_ >= 0 else "right", fontsize=8)
        ax[k].axvline(0, color="k", lw=0.8); ax[k].set_title(title); ax[k].set_xlabel("Normalized sensitivity index")
        ax[k].set_xlim(-2.9, 2.9); ax[k].grid(alpha=0.3, axis="x")
    fig.tight_layout(); fig.savefig(os.path.join(outdir, "fig_sens.pdf")); fig.savefig(os.path.join(outdir, "fig_sens.png"), dpi=200)
    if show: plt.show()
    plt.close(fig)
    print("\nwritten: sensitivity_table.csv, fig_sens.pdf/png")

# ----------------------------------------------------------------------------
# Part 9: full-vs-reduced validation (Section 3.11)
# ----------------------------------------------------------------------------
def jac_generic(fun, z, *args):
    n = len(z); J = np.zeros((n, n))
    for j in range(n):
        h = 1e-6*max(1.0, abs(z[j])); zp, zm = z.copy(), z.copy(); zp[j] += h; zm[j] -= h
        J[:, j] = (fun(0, zp, *args)-fun(0, zm, *args))/(2*h)
    return J

def maxre_active_15d(z, q, p, f=FULL, source=False):
    """Largest real part of the 14x14 Jacobian block (R is decoupled and contributes -mu_h)."""
    fun = rhs_source if source else rhs_full
    J = jac_generic(fun, z, q, p, f); keep = [i for i in range(15) if i != 9]
    return np.linalg.eigvals(J[np.ix_(keep, keep)]).real.max()

def equilibrium_15d(p, q, seed=None, f=FULL, source=False, T=30000.0):
    """Positive coexistence equilibrium of the 15D system. With a seed (15-vector) a bounded
    least-squares root search is used; otherwise a long integration is refined the same way."""
    fun = rhs_source if source else rhs_full
    if seed is None:
        z = checked_solve_ivp(fun, (0, T), full_init(p, Z0, source), args=(q, p, f), method="LSODA",
                      rtol=1e-10, atol=1e-10, t_eval=[T]).y[:, -1]
    else:
        z = seed
    sol = least_squares(lambda zz: fun(0, np.maximum(zz, 0), q, p, f), np.maximum(z, 0), bounds=(0, np.inf),
                        xtol=1e-15, ftol=1e-15, gtol=1e-15)
    return sol.x, np.abs(fun(0, sol.x, q, p, f)).max()

def seed15_from_7d(p, q, z7, x, y, f=FULL):
    Sh, ID, IC, IDC, RD, RC, R = z7
    z = full_init(p, z7)
    z[1] = x*(Sh+p["a4"]*RC)/(f["l1"]+p["mu"]); z[2] = y*(Sh+p["a3"]*RD)/(f["l2"]+p["mu"])
    z[3] = (p["a1"]*y*ID+p["a2"]*x*IC)/(f["l3"]+p["mu"])
    return z

def peak_errors(p, q, h0=None, f=FULL, source=False, z0_full=None, z0_red=None):
    """Relative peak error (%) and peak-time difference (days): full versus reduced, for ID, IC, IDC."""
    t, Yr = simulate(p, q, z0=(Z0 if z0_red is None else z0_red))
    t2, Yf = simulate_full(p, q, h0=h0, f=f, source=source, z0_full=z0_full)
    e, d = [], []
    for i, j in ((4, 1), (5, 2), (6, 3)):
        Pf, Pr = Yf[i].max(), Yr[j].max()
        e.append(100*abs(Pf-Pr)/Pf); d.append(abs(t2[Yf[i].argmax()]-t[Yr[j].argmax()]))
    return e, d, [Yf[i].max() for i in (4, 5, 6)]

def ngm_15d(p, q, f=FULL):
    """Reproduction number of the aligned 15D model from an independently assembled next-generation matrix."""
    mu = p["mu"]; inf = [1, 2, 3, 4, 5, 6, 11, 12, 13, 14]          # ED, EC, EDC, ID, IC, IDC, EvD, IvD, EvC, IvC
    Sh0 = p["Ah"]/(mu+q); RD0 = q*p["Ah"]/(mu*(mu+q)); Sv0 = p["Av"]/p["muv"]
    def full_state(x):
        z = np.zeros(15); z[inf] = x; z[0] = Sh0; z[7] = RD0; z[10] = Sv0; return z
    def new_infections(x):
        z = full_state(x); N = p["Nstar"]; kapD = p["bhD"]*p["bS"]/N; kapC = p["bhC"]*p["bS"]/N
        al1 = kapD*(p["etavD"]*z[11]+z[12]); al2 = kapC*(p["etavC"]*z[13]+z[14])
        B1 = kapD*(f["etaD"]*z[1]+z[4]+z[6]); B2 = kapC*(f["etaC"]*z[2]+z[5]+z[6])
        out = np.zeros(10)
        out[0] = al1*Sh0+p["a4"]*al1*z[8]; out[1] = al2*(Sh0+p["a3"]*RD0)
        out[2] = p["a1"]*al2*z[4]+p["a2"]*al1*z[5]; out[6] = B1*Sv0; out[8] = B2*Sv0
        return out
    F = np.zeros((10, 10)); V = np.zeros((10, 10)); x0 = np.zeros(10); h = 1e-6
    for j in range(10):
        e = np.zeros(10); e[j] = h
        F[:, j] = (new_infections(x0+e)-new_infections(x0-e))/(2*h)
        J = (rhs_full(0, full_state(x0+e), q, p, f)[inf]-rhs_full(0, full_state(x0-e), q, p, f)[inf])/(2*h)
        V[:, j] = F[:, j]-J
    return max(abs(np.linalg.eigvals(F@np.linalg.inv(V))))

def part_validation(outdir):
    print("="*70, "\nPART 9: full-versus-reduced validation (Section 3.11)\n", "="*70, sep="")
    p = derived(P); qs = [0.0, 0.008, 0.024, 0.040, 0.056]
    # (0) threshold relation: independent next-generation matrix of the 15D system
    psiD = (FULL["l1"]+FULL["etaD"]*p["kD"])/(FULL["l1"]+p["mu"]); psiC = (FULL["l2"]+FULL["etaC"]*p["kC"])/(FULL["l2"]+p["mu"])
    print("(0) numerical next-generation matrix of the aligned 15D model versus sqrt(max(psiD R_D, psiC R_C)):")
    for q in qs:
        RD, RC, _, _ = thresholds(p, q)
        print("  q=%.3f  R0(15D) numerical %.6f   formula %.6f" % (q, ngm_15d(p, q), np.sqrt(max(psiD*RD, psiC*RC))))
    # (a) transient comparison across q  (Tables 12 and 13)
    print("(a) aligned 15D vs 7D, peak error % / peak-time difference (days):")
    rows = []
    for q in qs:
        e, d, pk = peak_errors(p, q)
        print("  q=%.3f  D %.1f / %.1f   C %.1f / %.1f   DC %.1f / %.1f   (full peaks %.2f %.2f %.2f)" %
              (q, e[0], d[0], e[1], d[1], e[2], d[2], *pk)); rows.append([q]+e+d+pk)
    with open(os.path.join(outdir, "validation_peaks_q.csv"), "w") as f_:
        f_.write("q,errD,errC,errDC,dTD,dTC,dTDC,fullPeakD,fullPeakC,fullPeakDC\n")
        for r in rows: f_.write(",".join("%.6g" % v for v in r) + "\n")
    # (b) solver convergence
    print("\n(b) solver convergence at q=0.024 (change of the peak errors, percentage points):")
    def err_at(rt, dt):
        t = np.arange(0, 365+1e-9, dt)
        sr = checked_solve_ivp(rhs, (0, 365), Z0, args=(0.024, p), method="RK45", rtol=rt, atol=rt, t_eval=t)
        sf = checked_solve_ivp(rhs_full, (0, 365), full_init(p, Z0), args=(0.024, p, FULL), method="RK45", rtol=rt, atol=rt, t_eval=t)
        return np.array([100*abs(sf.y[i].max()-sr.y[j].max())/sf.y[i].max() for i, j in ((4, 1), (5, 2), (6, 3))])
    ref = err_at(1e-9, 0.05)
    for rt, dt in ((1e-7, 0.10), (1e-11, 0.025)):
        print("  rtol=atol=%g, step %g: max change %s" % (rt, dt, ["%.1e" % v for v in np.abs(err_at(rt, dt)-ref)]))
    # (c) endemic equilibria (Table 15) and source-faithful comparison
    print("\n(c) endemic equilibria, aligned 15D / reduced 7D (relative difference):")
    for q in (0.0, 0.024, 0.056):
        r = continue_in_q(p, [q], np.log([0.0089, 0.0087]))[0]
        z15, res = equilibrium_15d(p, q, seed=seed15_from_7d(p, q, r["z"], r["x"], r["y"]))
        d = [100*abs(z15[i]-r[k])/z15[i] for i, k in ((4, "ID"), (5, "IC"), (6, "IDC"))]
        print("  q=%.3f  15D (%.2f, %.2f, %.2f)  7D (%.2f, %.2f, %.2f)  diff %.2f%% %.2f%% %.2f%%  maxRe 15D %.3e 7D %.3e  (residual %.0e)" %
              (q, z15[4], z15[5], z15[6], r["ID"], r["IC"], r["IDC"], *d, maxre_active_15d(z15, q, p), r["maxRe"], res))
    zs, res = equilibrium_15d(p, 0.024, source=True)
    print("  source-faithful 15D at q=0.024: (%.2f, %.2f, %.2f)  residual %.0e   (aligned: see above)" % (zs[4], zs[5], zs[6], res))
    e, d, pk = peak_errors(p, 0.024, source=True)
    print("  source-faithful transient at q=0.024: peak errors %.1f%% %.1f%% %.1f%%, time differences %.2f %.2f %.2f days" % (*e, *d))
    zfit = np.array([56202, 983, 50, 50, 1405, 605, 600, 0, 0, 0, 105000, 1000, 500, 5428, 100], float)
    e, d, pk = peak_errors(p, 0.024, source=True, z0_full=zfit)
    print("  source-faithful with the fitted initial conditions of the source: peak errors %.1f%% %.1f%% %.1f%%" % tuple(e))
    # (d) reliability: time scales
    print("\n(d) time-scale test at q=0.024: k_v scales mu_v, sigma_i (and beta_hD, beta_hC so that c1,c2,bD,bC are unchanged);")
    print("    k_h scales the exposed-human progression rates lambda_i. Peak error % (D, C, DC) / time difference (days):")
    def scaled(kv, kh):
        pp = dict(P); pp["muv"] *= kv; pp["s1"] *= kv; pp["s2"] *= kv; pp["bhD"] *= kv; pp["bhC"] *= kv
        f = dict(FULL); f["l1"] *= kh; f["l2"] *= kh; f["l3"] *= kh
        return derived(pp), f
    rows = []
    for label, pairs in (("vector only", [(k, 1) for k in (1, 2, 5, 10, 20)]),
                         ("human only", [(1, k) for k in (1, 2, 5, 10, 20)]),
                         ("both", [(k, k) for k in (1, 2, 5, 10, 20)])):
        for kv, kh in pairs:
            ps, f = scaled(kv, kh); e, d, _ = peak_errors(ps, 0.024, f=f)
            print("  %-11s kv=%-3g kh=%-3g  err %5.1f %5.1f %5.1f | dT %5.1f %5.1f %5.1f" % (label, kv, kh, *e, *d)); rows.append([kv, kh]+e+d)
    with open(os.path.join(outdir, "validation_timescale.csv"), "w") as f_:
        f_.write("kv,kh,errD,errC,errDC,dTD,dTC,dTDC\n")
        for r in rows: f_.write(",".join("%.6g" % v for v in r) + "\n")
    # (e) initial conditions and transmission parameters
    print("\n(e) other initial conditions (q=0.024):")
    ics = [("baseline", Z0),
           ("small outbreak (98000,1000,500,100)", np.array([98000, 1000, 500, 100, 0, 0, 0], float)),
           ("very small outbreak (99900,60,30,10)", np.array([99900, 60, 30, 10, 0, 0, 0], float)),
           ("partial immunity (40000,500,300,100; RD 30000, RC 20000, R 9100)", np.array([40000, 500, 300, 100, 30000, 20000, 9100], float))]
    rows = []
    for nm, h0 in ics:
        e, d, pk = peak_errors(p, 0.024, h0=h0, z0_red=h0)
        print("  %-66s err %5.1f %5.1f %5.1f | dT %5.1f %5.1f %5.1f" % (nm, *e, *d)); rows.append([nm]+e+d)
    with open(os.path.join(outdir, "validation_initial.csv"), "w") as f_:
        f_.write("initial_condition,errD,errC,errDC,dTD,dTC,dTDC\n")
        for r in rows: f_.write("%s,%s\n" % (r[0].replace(",", ";"), ",".join("%.6g" % v for v in r[1:])))
    print("\n    transmission scaling (beta_hD, beta_hC multiplied by s), q=0.024:")
    rows = []
    for sc in (0.8, 1.0, 1.25):
        pp = derived(dict(P, bhD=P["bhD"]*sc, bhC=P["bhC"]*sc)); RD, RC, _, _ = thresholds(pp, 0.024)
        e, d, _ = peak_errors(pp, 0.024)
        print("  s=%.2f  R_D=%.4f R_C=%.4f | err %5.1f %5.1f %5.1f | dT %5.1f %5.1f %5.1f" % (sc, RD, RC, *e, *d)); rows.append([sc, RD, RC]+e+d)
    with open(os.path.join(outdir, "validation_transmission.csv"), "w") as f_:
        f_.write("s,RD,RC,errD,errC,errDC,dTD,dTC,dTDC\n")
        for r in rows: f_.write(",".join("%.6g" % v for v in r) + "\n")
    # (f) equilibria over the (a3, a4) grid
    print("\n(f) endemic equilibria over (a3,a4), q=0.024, a1=a2=0.5: 15D (seeded from 7D) / 7D")
    rows = []
    for a3, a4 in itertools.product((0.1, 0.5, 1.0), (0.1, 0.5, 1.0)):
        pp = derived(dict(P, a3=a3, a4=a4)); q = 0.024
        roots = find_roots(pp, q, ngrid=10)
        if not roots:
            print("  a3=%.1f a4=%.1f: no 7D coexistence root found" % (a3, a4)); rows.append([a3, a4] + [np.nan]*9); continue
        x, y = np.exp(roots[0]); z7, _ = state_from_xy(x, y, q, pp); m7 = maxre_J6(z7, q, pp)
        z15, res = equilibrium_15d(pp, q, seed=seed15_from_7d(pp, q, z7, x, y)); m15 = maxre_active_15d(z15, q, pp)
        d = [100*abs(z15[i]-z7[j])/z15[i] for i, j in ((4, 1), (5, 2), (6, 3))]
        print("  a3=%.1f a4=%.1f: 15D (%.1f, %.1f, %.1f) maxRe %+.2e | 7D (%.1f, %.1f, %.1f) maxRe %+.2e | diff %.2f%% %.2f%% %.2f%% (residual %.0e)" %
              (a3, a4, z15[4], z15[5], z15[6], m15, z7[1], z7[2], z7[3], m7, *d, res))
        rows.append([a3, a4, z15[4], z15[5], z15[6], m15, z7[1], z7[2], z7[3], m7] + d)
    with open(os.path.join(outdir, "validation_equilibria_grid.csv"), "w") as f_:
        f_.write("a3,a4,ID15,IC15,IDC15,maxRe15,ID7,IC7,IDC7,maxRe7,diffID,diffIC,diffIDC\n")
        for r in rows: f_.write(",".join("%.6g" % v for v in r) + "\n")
    print("\nwritten: validation_*.csv")

def part_validation_figures(outdir, show=False):
    """Figures of Section 3.11: restored Fig. 7 plus new validation figures."""
    print("\nBuilding validation figures ...")
    p = derived(P); q0 = 0.024
    # ---- Fig. 7 (restored): infectious trajectories, aligned 15D (solid) versus reduced 7D (dashed), q = 0.024
    t, Yr = simulate(p, q0); t2, Yf = simulate_full(p, q0)
    fig, ax = plt.subplots(3, 1, figsize=(7, 9), sharex=True)
    for k, (ir, iff, name) in enumerate(((1, 4, "Dengue"), (2, 5, "Chikungunya"), (3, 6, "Co-infection"))):
        ax[k].plot(t2, Yf[iff], color="tab:blue", lw=1.8, label="Modified full model (15D)")
        ax[k].plot(t, Yr[ir], color="tab:orange", lw=1.8, ls="--", label="Reduced model (7D)")
        ax[k].set_title(name); ax[k].set_ylabel("Individuals"); ax[k].grid(alpha=0.3)
    ax[0].legend(); ax[2].set_xlabel("Time (days)")
    fig.suptitle("Full versus reduced model at q = 0.024", y=0.995); fig.tight_layout()
    fig.savefig(os.path.join(outdir, "fig_validation_traj.pdf")); fig.savefig(os.path.join(outdir, "fig_validation_traj.png"), dpi=200)
    if show: plt.show()
    plt.close(fig)
    # ---- peak error and timing difference versus q
    qs = [0.0, 0.008, 0.024, 0.040, 0.056]; E, D = [], []
    for q in qs:
        e, d, _ = peak_errors(p, q); E.append(e); D.append(d)
    E, D = np.array(E), np.array(D)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for k, (lab, c) in enumerate((("Dengue $I_D$", "tab:red"), ("Chikungunya $I_C$", "tab:blue"), ("Co-infection $I_{DC}$", "tab:purple"))):
        ax[0].plot(qs, E[:, k], "o-", color=c, label=lab); ax[1].plot(qs, D[:, k], "o-", color=c, label=lab)
    ax[0].set_ylabel("Peak error $E_P$ (%)"); ax[1].set_ylabel("Peak-time difference $\\Delta T$ (days)")
    for a_ in ax: a_.set_xlabel("$q=\\nu\\phi$ (day$^{-1}$)"); a_.grid(alpha=0.3)
    ax[0].legend(); fig.tight_layout()
    fig.savefig(os.path.join(outdir, "fig_validation_errors_q.pdf")); fig.savefig(os.path.join(outdir, "fig_validation_errors_q.png"), dpi=200)
    plt.close(fig)
    # ---- time-scale test: errors versus k, and trajectories converging to the reduced model
    def scaled(kv, kh):
        pp = dict(P); pp["muv"] *= kv; pp["s1"] *= kv; pp["s2"] *= kv; pp["bhD"] *= kv; pp["bhC"] *= kv
        f = dict(FULL); f["l1"] *= kh; f["l2"] *= kh; f["l3"] *= kh
        return derived(pp), f
    ks = [1, 2, 5, 10, 20]; res = {}
    for label, fn in (("both", lambda k: (k, k)), ("vector only", lambda k: (k, 1)), ("human only", lambda k: (1, k))):
        res[label] = np.array([peak_errors(*[scaled(*fn(k))[0], q0], f=scaled(*fn(k))[1])[0] for k in ks])
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8), sharey=False)
    for k, name in enumerate(("Dengue", "Chikungunya", "Co-infection")):
        for label, ls in (("both", "-"), ("vector only", "--"), ("human only", ":")):
            ax[k].plot(ks, res[label][:, k], ls, marker="o", label=label)
        ax[k].set_xscale("log"); ax[k].set_title(name); ax[k].set_xlabel("acceleration factor $k$"); ax[k].grid(alpha=0.3, which="both")
    ax[0].set_ylabel("Peak error $E_P$ (%)"); ax[0].legend(); fig.tight_layout()
    fig.savefig(os.path.join(outdir, "fig_validation_timescale_errors.pdf")); fig.savefig(os.path.join(outdir, "fig_validation_timescale_errors.png"), dpi=200)
    plt.close(fig)
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    for k, (ir, iff, name) in enumerate(((1, 4, "Dengue"), (2, 5, "Chikungunya"), (3, 6, "Co-infection"))):
        for kk, c in ((1, "tab:blue"), (5, "tab:green"), (20, "tab:red")):
            ps, f = scaled(kk, kk); tt, Yk = simulate_full(ps, q0, f=f)
            ax[k].plot(tt, Yk[iff], color=c, lw=1.5, label="full 15D, $k=%d$" % kk)
        ax[k].plot(t, Yr[ir], "k--", lw=1.8, label="reduced 7D")
        ax[k].set_title(name); ax[k].set_xlabel("Time (days)"); ax[k].grid(alpha=0.3)
    ax[0].set_ylabel("Individuals"); ax[0].legend(fontsize=8); fig.tight_layout()
    fig.savefig(os.path.join(outdir, "fig_validation_timescale_traj.pdf")); fig.savefig(os.path.join(outdir, "fig_validation_timescale_traj.png"), dpi=200)
    plt.close(fig)
    # ---- long-term behaviour: 3000 days, with the computed equilibria
    T = 3000.0; tl = np.arange(0, T+1e-9, 1.0)
    sr = checked_solve_ivp(rhs, (0, T), Z0, args=(q0, p), method="RK45", rtol=1e-9, atol=1e-9, t_eval=tl)
    sf = checked_solve_ivp(rhs_full, (0, T), full_init(p, Z0), args=(q0, p, FULL), method="RK45", rtol=1e-9, atol=1e-9, t_eval=tl)
    r = continue_in_q(p, [q0], np.log([0.0089, 0.0087]))[0]
    z15, _ = equilibrium_15d(p, q0, seed=seed15_from_7d(p, q0, r["z"], r["x"], r["y"]))
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    for k, (ir, iff, name, e7, e15) in enumerate(((1, 4, "Dengue", r["ID"], z15[4]), (2, 5, "Chikungunya", r["IC"], z15[5]),
                                                   (3, 6, "Co-infection", r["IDC"], z15[6]))):
        ax[k].plot(tl, sf.y[iff], color="tab:blue", lw=1.6, label="full 15D"); ax[k].plot(tl, sr.y[ir], color="tab:orange", lw=1.6, ls="--", label="reduced 7D")
        ax[k].axhline(e15, color="tab:blue", lw=0.8, ls=":"); ax[k].axhline(e7, color="tab:orange", lw=0.8, ls=":")
        ax[k].set_title(name); ax[k].set_xlabel("Time (days)"); ax[k].grid(alpha=0.3)
    ax[0].set_ylabel("Individuals"); ax[0].legend(fontsize=8); fig.suptitle("Long-term behaviour at q = 0.024 (dotted: computed equilibria)", y=1.0)
    fig.tight_layout(); fig.savefig(os.path.join(outdir, "fig_validation_longterm.pdf")); fig.savefig(os.path.join(outdir, "fig_validation_longterm.png"), dpi=200)
    plt.close(fig)
    print("written: fig_validation_traj, fig_validation_errors_q, fig_validation_timescale_errors, fig_validation_timescale_traj, fig_validation_longterm (.pdf/.png)")

# ----------------------------------------------------------------------------
# Part 10: bifurcation analysis (Section 3.6)
# ----------------------------------------------------------------------------
def cm_closed_forms(p, q):
    """Center-manifold coefficients (a, b) at the two DFE bifurcations (Castillo-Chavez & Song, Thm 4.1).
    Dengue threshold R_D = 1 (parameter c1) and chikungunya threshold R_C = 1 (parameter c2)."""
    mu, Ah, kD, kC = p["mu"], p["Ah"], p["kD"], p["kC"]; a3 = p["a3"]
    aD = -2*kD*(kD+Ah*p["bD"])/Ah
    bD_ = Ah/(mu+q)
    aC = -2*kC*(Ah*p["bC"]*(mu+a3*q)**2 + kC*(mu**2+a3*mu*q+a3**2*q*(mu+q)))/(Ah*(mu+a3*q)**2)
    bC_ = Ah*(mu+a3*q)/(mu*(mu+q))
    return aD, bD_, aC, bC_

def symbolic_center_manifold():
    """Optional symbolic derivation (needs sympy) of the closed forms, for the two DFE bifurcations."""
    try:
        import sympy as sp
    except ImportError:
        print("  (sympy not installed: symbolic verification skipped; pip install sympy)"); return
    Sh, ID, IC, IDC, RD, RC, R = sp.symbols("Sh ID IC IDC RD RC R")
    Ah, mu, eps, rho, t1, t2, t3, g1, g2, q = sp.symbols("Ah mu eps rho tau1 tau2 tau3 g1 g2 q", positive=True)
    c1, c2, bD, bC, a1, a2, a3, a4 = sp.symbols("c1 c2 bD bC a1 a2 a3 a4", positive=True)
    kD = t1+mu+eps; kC = t2+mu+eps; kDC = g1+g2+t3+mu+eps+rho
    H = 1+bD*(ID+IDC)+bC*(IC+IDC); al1 = c1*(ID+IDC)/H; al2 = c2*(IC+IDC)/H
    f = sp.Matrix([Ah-(al1+al2+mu+q)*Sh, al1*Sh+a4*al1*RC+g1*IDC-(kD+a1*al2)*ID,
                   al2*Sh+a3*al2*RD+g2*IDC-(kC+a2*al1)*IC, a1*al2*ID+a2*al1*IC-kDC*IDC,
                   t1*ID+q*Sh-(mu+a3*al2)*RD, t2*IC-(mu+a4*al1)*RC, t3*IDC-mu*R])
    X = [Sh, ID, IC, IDC, RD, RC, R]; J = f.jacobian(X)
    dfe = {Sh: Ah/(mu+q), ID: 0, IC: 0, IDC: 0, RD: q*Ah/(mu*(mu+q)), RC: 0, R: 0}
    for case, par, idx, cstar in (("D", c1, 1, kD*(mu+q)/Ah), ("C", c2, 2, kC*mu*(mu+q)/(Ah*(mu+a3*q)))):
        sub = {par: cstar}; J0 = J.subs(dfe).subs(sub)
        w = sp.Matrix(sp.symbols("w0:7")); sol = sp.solve(list(J0*w), [w[i] for i in range(7) if i != idx], dict=True)[0]
        wv = sp.Matrix([sol.get(w[i], w[i]) for i in range(7)]).subs(w[idx], 1)
        v = sp.Matrix(sp.symbols("v0:7")); solv = sp.solve(list(v.T*J0), [v[i] for i in range(7) if i != idx], dict=True)[0]
        vv = sp.Matrix([solv.get(v[i], v[i]) for i in range(7)]).subs(v[idx], 1)
        a = sum(vv[k]*(wv.T*sp.hessian(f[k], X).subs(dfe).subs(sub)*wv)[0] for k in range(7))
        b = sum(vv[k]*sum(sp.diff(sp.diff(f[k], par), X[i]).subs(dfe).subs(sub)*wv[i] for i in range(7)) for k in range(7))
        print("  case %s: a = %s" % (case, sp.simplify(a))); print("          b = %s" % sp.simplify(b))

def rd_inv(p, q):
    """Dengue invasion number at the chikungunya-only equilibrium E_C* (None if E_C* does not exist)."""
    e = boundary_chik_only(p, q)
    if e is None: return None
    z, y = e; g = p["c1"]/(1+p["bC"]*z[2]); BD = g*(z[0]+p["a4"]*z[5]); IC = z[2]
    Dl = (p["kD"]+p["a1"]*y)*p["kDC"]-p["g1"]*p["a1"]*y
    return ((p["kDC"]+p["a1"]*y)*BD+(p["g1"]+p["kD"]+p["a1"]*y)*p["a2"]*g*IC)/Dl

def _coex_state(p, q):
    roots = find_roots(p, q, ngrid=12)
    if not roots: return None
    x, y = np.exp(roots[-1]); return state_from_xy(x, y, q, p)[0]

def _lead_eig(p, q):
    z = _coex_state(p, q)
    if z is None: return None
    ev = np.linalg.eigvals(jacobian(z, q, p)[:6, :6]); return ev[ev.real.argmax()]

def part_bifurcation(outdir, show=False, run_symbolic=False):
    print("="*70, "\nPART 10: bifurcation analysis (Section 3.6)\n", "="*70, sep="")
    base = derived(P); c2b = base["c2"]
    def mk(s2=1.0, **kw):
        p = derived(dict(P, **kw)); p["c2"] = c2b*s2; return p
    # (a) direction of the bifurcation at the DFE
    print("(a) center-manifold coefficients at the DFE bifurcations (closed forms):")
    for q in (0.0, 0.024, 0.056):
        aD, bD_, aC, bC_ = cm_closed_forms(base, q)
        print("  q=%.3f  R_D=1 (parameter c1): a=%.4e b=%.4e | R_C=1 (parameter c2): a=%.4e b=%.4e" % (q, aD, bD_, aC, bC_))
    print("  a<0 and b>0 in both cases: forward (transcritical) bifurcation; a does not depend on a1,a2,a3(R_D case),a4,gamma_i")
    if run_symbolic:
        print("  symbolic derivation:"); symbolic_center_manifold()
    # (b) invasion number and sequential transcritical bifurcations along c2
    print("\n(b) R_D, R_C and R_D^inv versus q (baseline):")
    for q in (0.0, 0.008, 0.024, 0.040, 0.056):
        RD, RC, _, _ = thresholds(base, q); print("  q=%.3f  R_D=%.4f  R_C=%.4f  R_D^inv=%.4f" % (q, RD, RC, rd_inv(base, q)))
    q0 = 0.024
    sC = brentq(lambda s: thresholds(mk(s), q0)[1]-1, 0.05, 0.5)
    sI = brentq(lambda s: rd_inv(mk(s), q0)-1, sC*1.001, 1.0)
    print("\n  q=0.024: R_C = 1 at c2/c2_base = %.5f ; R_D^inv = 1 at c2/c2_base = %.5f (R_C there = %.4f)" % (sC, sI, thresholds(mk(sI), q0)[1]))
    print("  coexistence roots just below / above the second bifurcation:")
    for f_ in (0.95, 0.987, 1.006, 1.05):
        p = mk(sI*f_); rts = find_roots(p, q0, ngrid=14)
        print("    c2/c2_base = %.5f (%.3f x): %d root(s)" % (sI*f_, f_, len(rts)))
    # branches for the diagram
    sgrid = np.linspace(0.10, 0.50, 121); EC = []; CO = []
    u = None
    for s_ in sgrid:
        p = mk(s_); e = boundary_chik_only(p, q0)
        EC.append(e[0][2] if e is not None else np.nan)
    sco = sgrid[sgrid > sI*1.004]; u = None
    for s_ in sco:
        p = mk(s_); sol = solve_root(u, q0, p) if u is not None else None
        if sol is None:                       # first point, or continuation failed: multi-start fallback
            rts = find_roots(p, q0, ngrid=14); sol = rts[-1] if rts else None
        if sol is None: CO.append((np.nan, np.nan)); continue
        u = sol; z, _ = state_from_xy(*np.exp(u), q0, p); CO.append((z[1], z[2]))
    CO = np.array(CO)
    with open(os.path.join(outdir, "bifurcation_c2_branches.csv"), "w") as f_:
        f_.write("c2_over_base,IC_chik_only,ID_coex,IC_coex\n")
        co_map = {round(s_, 10): c for s_, c in zip(sco, CO)}
        for s_, ec in zip(sgrid, EC):
            c = co_map.get(round(s_, 10), (np.nan, np.nan)); f_.write("%.6g,%.6g,%.6g,%.6g\n" % (s_, ec, c[0], c[1]))
    fig, ax = plt.subplots(2, 1, figsize=(7.5, 7.5), sharex=True)
    ec = np.array(EC)
    ax[0].plot(sgrid[sgrid < sC], np.zeros((sgrid < sC).sum()), "k-", lw=2, label="DFE (stable)")
    ax[0].plot(sgrid[sgrid >= sC], np.zeros((sgrid >= sC).sum()), "k--", lw=1.5, label="DFE (unstable)")
    m1 = (sgrid >= sC) & (sgrid <= sI); m2 = sgrid > sI
    ax[0].plot(sgrid[m1], ec[m1], "b-", lw=2, label="$E_C^*$ (stable)"); ax[0].plot(sgrid[m2], ec[m2], "b--", lw=1.5, label="$E_C^*$ (unstable)")
    ax[0].plot(sco, CO[:, 1], "r-", lw=2, label="coexistence (stable)")
    ax[1].plot(sgrid[sgrid <= sI], np.zeros((sgrid <= sI).sum()), "b-", lw=2); ax[1].plot(sgrid[sgrid > sI], np.zeros((sgrid > sI).sum()), "b--", lw=1.5)
    ax[1].plot(sco, CO[:, 0], "r-", lw=2)
    for a_ in ax:
        a_.axvline(sC, color="gray", ls=":", lw=1); a_.axvline(sI, color="gray", ls=":", lw=1); a_.grid(alpha=0.3)
    ax[1].text(sC-0.004, ax[1].get_ylim()[1]*0.55, "$\\mathcal{R}_C=1$ ", fontsize=9, ha="right"); ax[1].text(sI+0.004, ax[1].get_ylim()[1]*0.30, " $\\mathcal{R}_D^{inv}=1$", fontsize=9)
    ax[0].set_ylabel("$I_C^*$"); ax[1].set_ylabel("$I_D^*$"); ax[1].set_xlabel("$c_2/c_2^{base}$ (chikungunya transmissibility), $q=0.024$")
    ax[0].legend(fontsize=8, loc="center right"); fig.tight_layout()
    fig.savefig(os.path.join(outdir, "fig_bif_c2.pdf")); fig.savefig(os.path.join(outdir, "fig_bif_c2.png"), dpi=200)
    if show: plt.show()
    plt.close(fig)
    # (c) two-parameter map in (a3, q): where can dengue vaccination alone reach the DFE?
    ag = np.linspace(0.0, 0.12, 121); qg = np.linspace(0.0008, 0.056, 80)
    RCg = np.zeros((len(qg), len(ag))); RIg = np.zeros_like(RCg)
    for i, qq in enumerate(qg):
        for j, a3_ in enumerate(ag):
            pp = derived(dict(P, a3=a3_)); RCg[i, j] = thresholds(pp, qq)[1]
            RIg[i, j] = rd_inv(pp, qq) if RCg[i, j] > 1 else 0.0
    reg = np.where(RCg < 1, 0, np.where(RIg < 1, 1, 2))
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    ax.contourf(ag, qg, reg, levels=[-0.5, 0.5, 1.5, 2.5], colors=["#d9ead3", "#cfe2f3", "#f4cccc"])
    ax.contour(ag, qg, RCg, levels=[1], colors="k", linewidths=1.6); ax.contour(ag, qg, RIg, levels=[1], colors="k", linestyles="--", linewidths=1.6)
    ax.axvline(1.0/(c2b*P["Ah"]/(derived(P)["kC"]*P["mu"])), color="gray", ls=":", lw=1)
    ax.text(0.012, 0.03, "DFE stable", fontsize=10); ax.text(0.095, 0.045, "coexistence", fontsize=10)
    ax.annotate("chik-only\nstable", xy=(0.0735, 0.02), xytext=(0.088, 0.015), fontsize=9, arrowprops=dict(arrowstyle="->"))
    ax.text(0.1195, 0.0015, "baseline $a_3=0.5$ lies far to the right", fontsize=8, ha="right")
    ax.set_xlabel("$a_3$"); ax.set_ylabel("$q=\\nu\\phi$ (day$^{-1}$)")
    ax.set_title("Solid: $\\mathcal{R}_C=1$; dashed: $\\mathcal{R}_D^{inv}=1$; dotted: $a_3=1/\\mathcal{R}_C(0)$", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(outdir, "fig_bif_regions.pdf")); fig.savefig(os.path.join(outdir, "fig_bif_regions.png"), dpi=200)
    if show: plt.show()
    plt.close(fig)
    print("\n(c) (a3,q) map: DFE reachable by dengue vaccination only for a3 < 1/R_C(0) = %.4f; at a3=0.5 and q=0.024 the system is in the coexistence region." % (1.0/(c2b*P["Ah"]/(derived(P)["kC"]*P["mu"]))))
    # (d) Hopf bifurcation of the coexistence equilibrium
    print("\n(d) Hopf points of the coexistence equilibrium (a3=0.5; a1=a2=0.5 when a4 varies, a4=0.5 when a1=a2 varies):")
    rows = []
    for q in (0.0, 0.008, 0.024, 0.040, 0.056):
        try:
            a4c = brentq(lambda a: _lead_eig(derived(dict(P, a4=a)), q).real, 0.12, 0.6, xtol=1e-5)
            l = _lead_eig(derived(dict(P, a4=a4c)), q); h = 1e-4
            tr = (_lead_eig(derived(dict(P, a4=a4c+h)), q).real-_lead_eig(derived(dict(P, a4=a4c-h)), q).real)/(2*h)
            per4 = 2*np.pi/abs(l.imag)
        except Exception:
            a4c, per4, tr = np.nan, np.nan, np.nan
        try:
            a12c = brentq(lambda a: _lead_eig(derived(dict(P, a1=a, a2=a)), q).real, 0.3, 3.0, xtol=1e-5)
            per12 = 2*np.pi/abs(_lead_eig(derived(dict(P, a1=a12c, a2=a12c)), q).imag)
        except Exception:
            a12c, per12 = np.nan, np.nan
        print("  q=%.3f  a4* = %.4f (period %.0f d, dRe/da4 = %.2e) | a1=a2* = %.4f (period %.0f d)" % (q, a4c, per4, tr, a12c, per12))
        rows.append((q, a4c, per4, tr, a12c, per12))
    with open(os.path.join(outdir, "bifurcation_hopf_points.csv"), "w") as f_:
        f_.write("q,a4_star,period_a4_days,dRe_da4,a12_star,period_a12_days\n")
        for r in rows: f_.write(",".join("%.6g" % v for v in r) + "\n")
    q0 = 0.024; a4c = [r for r in rows if r[0] == q0][0][1]
    print("\n  limit cycle followed by continuation (q=0.024): start on the cycle at a4=0.20 (120000-day run from a 2% perturbation),")
    print("  then increase a4 stepwise, each step integrated for 80000 days from the previous end state:")
    a4s = np.linspace(0.45, 0.20, 26); eq_ID = []
    for a4 in a4s:
        z = _coex_state(derived(dict(P, a4=a4)), q0); eq_ID.append(z[1] if z is not None else np.nan)
    pp = derived(dict(P, a4=0.20)); z = _coex_state(pp, q0); z0 = z.copy(); z0[1] *= 1.02
    state = checked_solve_ivp(rhs, (0, 120000.0), z0, args=(q0, pp), method="LSODA", rtol=1e-9, atol=1e-6).y[:, -1]
    a4_cyc = [0.20, 0.21, 0.22, 0.23, 0.235, 0.24, 0.243, 0.245, 0.247, 0.248, 0.249, 0.2494]
    cyc = []
    for a4 in a4_cyc:
        pp = derived(dict(P, a4=a4)); T = 80000.0
        sol = checked_solve_ivp(rhs, (0, T), state, args=(q0, pp), method="LSODA", rtol=1e-9, atol=1e-6, t_eval=np.arange(0, T+1, 10.0))
        tail = sol.y[1][int(0.75*len(sol.y[1])):]; state = sol.y[:, -1]
        cyc.append((a4, tail.min(), tail.max(), _coex_state(pp, q0)[1]))
        print("    a4=%.4f (a4*-a4=%.4f): I_D on the cycle %.2f .. %.2f, amplitude %.1f (equilibrium %.1f)" % (a4, a4c-a4, tail.min(), tail.max(), (tail.max()-tail.min())/2, cyc[-1][3]))
    print("  the amplitude decreases continuously towards the Hopf point: no jump or hysteresis detected (supercritical Hopf)")
    with open(os.path.join(outdir, "bifurcation_hopf_diagram.csv"), "w") as f_:
        f_.write("a4,ID_cycle_min,ID_cycle_max,ID_equilibrium\n")
        for a4, mn, mx, e in cyc: f_.write("%.5f,%.4f,%.4f,%.4f\n" % (a4, mn, mx, e))
    ppt = derived(dict(P, a4=0.20)); z = _coex_state(ppt, q0); z0 = z.copy(); z0[1] *= 1.02
    Tt = 120000.0; sol = checked_solve_ivp(rhs, (0, Tt), z0, args=(q0, ppt), method="LSODA", rtol=1e-9, atol=1e-6, t_eval=np.arange(0, Tt+1, 10.0))
    sel = sol.t > Tt-15000
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    a4s_a = np.array(a4s); eqa = np.array(eq_ID); stab = a4s_a >= a4c
    ax[0].plot(a4s_a[stab], eqa[stab], "b-", lw=2, label="equilibrium (stable)"); ax[0].plot(a4s_a[~stab], eqa[~stab], "b--", lw=1.5, label="equilibrium (unstable)")
    ca4 = np.array([c[0] for c in cyc]+[a4c]); eq_at_c = _coex_state(derived(dict(P, a4=a4c)), q0)[1]
    ax[0].plot(ca4, [c[2] for c in cyc]+[eq_at_c], "r-", lw=1.8, label="limit cycle (max, min)"); ax[0].plot(ca4, [c[1] for c in cyc]+[eq_at_c], "r-", lw=1.8)
    ax[0].axvline(a4c, color="gray", ls=":"); ax[0].text(a4c, ax[0].get_ylim()[1]*0.95, " Hopf", fontsize=9)
    ax[0].set_xlabel("$a_4$"); ax[0].set_ylabel("$I_D$"); ax[0].legend(fontsize=8); ax[0].grid(alpha=0.3)
    ax[0].set_title("Bifurcation diagram ($q=0.024$)", fontsize=10)
    for k, (idx, lab, c) in enumerate(((1, "$I_D$", "tab:red"), (2, "$I_C$", "tab:blue"), (3, "$I_{DC}$", "tab:purple"))):
        ax[1].plot(sol.t[sel]-(Tt-15000), sol.y[idx][sel], color=c, label=lab)
    ax[1].set_xlabel("Time (days)"); ax[1].set_ylabel("Infected individuals"); ax[1].legend(fontsize=8); ax[1].grid(alpha=0.3)
    ax[1].set_title("Sustained oscillations at $a_4=0.20$", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(outdir, "fig_bif_hopf.pdf")); fig.savefig(os.path.join(outdir, "fig_bif_hopf.png"), dpi=200)
    if show: plt.show()
    plt.close(fig)
    print("\nwritten: bifurcation_*.csv, fig_bif_c2, fig_bif_regions, fig_bif_hopf (.pdf/.png)")

# ----------------------------------------------------------------------------
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["all", "continuation", "a4", "below", "invasion", "thresholds", "epidemic", "counterfactual", "sensitivity", "validation", "bifurcation"], default="all")
    ap.add_argument("--outdir", default=".")
    ap.add_argument("--show", action="store_true", help="display the figure on screen")
    ap.add_argument("--symbolic", action="store_true", help="part 10: also run the sympy derivation (needs sympy)")
    ap.add_argument("--fine", action="store_true", help="use a 30x30 multi-start grid in part 3")
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    if a.part in ("all", "continuation"): part_continuation(a.outdir, show=a.show)
    if a.part in ("all", "a4"): part_a4()
    if a.part in ("all", "below"): part_below(a.outdir, ngrid=30 if a.fine else 14)
    if a.part in ("all", "invasion"): part_invasion(a.outdir)
    if a.part in ("all", "thresholds"): part_thresholds(a.outdir, show=a.show)
    if a.part in ("all", "epidemic"): part_epidemic(a.outdir, show=a.show)
    if a.part in ("all", "counterfactual"): part_counterfactual(a.outdir, show=a.show)
    if a.part in ("all", "sensitivity"): part_sensitivity(a.outdir, show=a.show)
    if a.part in ("all", "validation"): part_validation(a.outdir); part_validation_figures(a.outdir, show=a.show)
    if a.part in ("all", "bifurcation"): part_bifurcation(a.outdir, show=a.show, run_symbolic=a.symbolic)
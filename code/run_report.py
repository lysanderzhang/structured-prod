"""
run_report.py -- reproduces every number, table and figure in the report.

    python run_report.py [workbook]       (about two minutes)

workbook defaults to ../data/bloomberg_pull_20261130_values.xlsx. Every other bloomberg_pull_*_values.xlsx in the
same folder is also priced, for the valuation-date comparison. Writes ../figures/*.pdf and ../results/results.json,
and prints the results to the screen.
"""
import json
import sys
from dataclasses import replace
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm

from pricer import (B, BP, CALIBRATION_TENORS, DiscountCurve, _quadrature_core, build_setup, load_market_data,
                    monte_carlo_values, price)

ROOT = Path(__file__).resolve().parent.parent
FIGURES, RESULTS = ROOT / "figures", ROOT / "results"
FIGURES.mkdir(exist_ok=True); RESULTS.mkdir(exist_ok=True)
WORKBOOK = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "bloomberg_pull_20261130_values.xlsx"
TERMS = dict(T=3.0, delta=0.25, k=1.00, L_min=0.02, L_max=0.05, n=12)
NOTIONAL = 1_000_000.0

BLUE, ORANGE, AQUA, INK, MUTED = "#257de0", "#f47230", "#00b894", "#191919", "#666666"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.labelcolor": INK, "legend.frameon": False, "lines.linewidth": 1.8,
                     "font.family": "DejaVu Sans"})


def value(md, **changes):
    return price(**(TERMS | changes), market_data=md).price


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIGURES / f"{name}.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------------------- validation
def brute_force_risk_neutral(md, n_paths=400_000, steps_per_quarter=20, seed=11):
    """
    Independent check. Euler simulation of (x, ln S) under the USD *risk-neutral* measure, pathwise
    discounting with the simulated bank account, and P(T,T+delta) applied at T. None of the
    forward-measure formulas of pricer.py are used.
    """
    T, delta, k, n = TERMS["T"], TERMS["delta"], TERMS["k"], TERMS["n"]
    rng, hw, curve = np.random.default_rng(seed), md.hull_white, md.curve
    sigma_s, sigma_x = md.equity_vol(k), md.fx_vol(T)
    drift_s = (np.log(md.equity_forward(T) / md.spot) / T - md.rho_equity_fx * sigma_s * sigma_x
               - 0.5 * sigma_s**2)
    h = delta / steps_per_quarter
    x, log_s, int_x, y = (np.zeros(n_paths) for _ in range(4))
    y = 0.0
    alive = np.ones(n_paths, bool)
    for step in range(n * steps_per_quarter):
        sig = hw.sigma((step + 0.5) * h)
        half = rng.standard_normal((2, n_paths // 2))
        g1, g2 = np.concatenate([half, -half], axis=1)                   # antithetic pairs
        dw_s = np.sqrt(h) * (md.rho_equity_rate * g1 + np.sqrt(1 - md.rho_equity_rate**2) * g2)
        y_next = y + (sig**2 - 2 * hw.a * y) * h
        x_next = x + (0.5 * (y + y_next) - hw.a * x) * h + sig * np.sqrt(h) * g1
        int_x += 0.5 * (x + x_next) * h
        log_s += drift_s * h + sigma_s * dw_s
        x, y = x_next, y_next
        if (step + 1) % steps_per_quarter == 0:
            t = (step + 1) * h
            b = B(hw.a, delta)
            bond = curve.discount(t + delta) / curve.discount(t) * np.exp(-b * x - 0.5 * b**2 * y)
            fixing = (1 / bond - 1) / delta
            alive &= (fixing >= TERMS["L_min"]) & (fixing <= TERMS["L_max"])
    # after the loop "bond" is P(T, T+delta)
    discount = curve.discount(T) * np.exp(-int_x) * bond
    pv = NOTIONAL * discount * np.maximum(k - np.exp(log_s), 0) * alive
    pv = 0.5 * (pv[:n_paths // 2] + pv[n_paths // 2:])
    df = 0.5 * (discount[:n_paths // 2] + discount[n_paths // 2:])
    return pv.mean(), pv.std() / np.sqrt(len(pv)), df.mean(), df.std() / np.sqrt(len(df))


def smile_copula_price(md, n_paths=2_000_000, seed=5):
    """
    Skew check. S(T) gets the full SVI marginal; a Gaussian copula with the headline correlations
    links it to the rate path. Uses the flat-vol headline as a control on identical random numbers.
    """
    setup, smile, k = build_setup(**TERMS, md=md), md.smile, TERMS["k"]
    x = np.linspace(-2.5, 1.5, 8001)                                     # ln(K/F)
    strikes = np.exp(x)
    total_vol = smile.svi_vol(x) * np.sqrt(TERMS["T"])
    d2 = -x / total_vol - 0.5 * total_vol
    put = strikes * norm.cdf(-d2) - norm.cdf(-d2 - total_vol)
    cdf = np.gradient(put, strikes)
    assert cdf.min() > -1e-6 and np.all(np.diff(cdf) > -1e-9), "SVI smile admits butterfly arbitrage"
    cdf = np.clip(cdf, 1e-12, 1 - 1e-12)
    keep = np.concatenate([[True], np.diff(np.maximum.accumulate(cdf)) > 1e-13])
    z_nodes, x_nodes = norm.ppf(cdf[keep]), x[keep]
    forward_ratio = np.exp(setup.log_mean + 0.5 * setup.total_vol**2)    # quanto/forward-measure forward / S(0)
    rng = np.random.default_rng(seed)
    g = rng.standard_normal((n_paths, TERMS["n"] + 1))
    loading = setup.step_cov / np.sqrt(setup.step_var)
    sd = np.sqrt(setup.total_vol**2 - np.sum(loading**2))
    z_s = (g[:, :-1] @ loading + sd * g[:, -1]) / setup.total_vol
    flat, alive = monte_carlo_values(setup, k, g, conditional=False)
    ratio = forward_ratio * np.exp(np.interp(z_s, z_nodes, x_nodes))
    skewed = alive * np.maximum(k - ratio, 0)
    diff = (skewed - flat) * NOTIONAL * setup.discount
    vanilla = np.maximum(k - ratio, 0).mean() * NOTIONAL * setup.discount
    return value(md) + diff.mean(), diff.std() / np.sqrt(n_paths), vanilla


def date_summary(path):
    """Headline numbers for one valuation date, for the comparison table."""
    m = load_market_data(path)
    res = price(**TERMS, market_data=m)
    row = {"price": res.price, "survival": res.survival_probability, "vanilla": res.vanilla_quanto_put,
           "spot": m.spot, "sigma_s": m.equity_vol(TERMS["k"]), "forward_ratio": m.smile.forward / m.spot,
           "max_fwd": float(m.curve.simple_forward(0.25 * np.arange(1, 13), 0.25).max()), "hw_a": m.hull_white.a,
           "calib_rmse_bp": m.calibration_report["rmse_bp"], "rho_sx": m.rho_equity_fx, "rho_sr": m.rho_equity_rate,
           "n_strikes": len(m.raw["options"])}
    if m.raw["ovdv"] is not None:
        o = m.raw["ovdv"]
        row |= {"ovdv_forward_ratio": o["forward"] / o["spot"], "ovdv_vol": o["vol"]}
    return str(m.raw["valuation_date"]), row


# ---------------------------------------------------------------------------------------- main
md = load_market_data(WORKBOOK)
valuation = pd.Timestamp(md.raw["valuation_date"])
hw, curve, smile = md.hull_white, md.curve, md.smile
setup = build_setup(**TERMS, md=md)
base = price(**TERMS, market_data=md)
out = {"headline": base.__dict__, "independent_approx": base.vanilla_quanto_put * base.survival_probability}

# --- calibrated inputs
quotes, changes = md.raw["quotes"], md.raw["changes"]
grid = 0.25 * np.arange(0, 13)
corr_window = lambda start: changes[changes.index > valuation - pd.DateOffset(years=start)]
corr = {y: corr_window(y)[["SX5E", "EURUSD", "USOSFR1", "USOSFR2"]].corr().round(6) for y in (1, 3, 5, 10)}
out["inputs"] = {
    "spot": md.spot, "option_expiry": smile.expiry, "forward_option_expiry": smile.forward,
    "eur_discount": smile.discount_eur, "forward_T": md.equity_forward(3.0), "sigma_s": md.equity_vol(1.0),
    "sigma_x": md.fx_vol(3.0), "rho_sx": md.rho_equity_fx, "rho_sr": md.rho_equity_rate,
    "n_weeks": md.raw["n_weeks"], "hw_a": hw.a, "hw_sigmas_bp": (hw.sigmas / BP).tolist(),
    "calib_rmse_bp": md.calibration_report["rmse_bp"],
    "calib_errors_bp": ((md.calibration_report["model"] - md.calibration_report["market"]) / BP).round(1).tolist(),
    "discount_T_plus_delta": setup.discount, "forwards": curve.simple_forward(grid, 0.25).tolist(),
    "discounts": curve.discount(0.25 * np.arange(0, 14)).tolist(),
    "node_times": curve.node_times.tolist(), "node_discounts": curve.discount(curve.node_times).tolist(),
    "svi": list(smile.svi), "svi_max_err": float(np.abs(smile.svi_vol(np.log(smile.strikes / smile.forward)) - smile.implied_vols).max()),
    "log_mean": setup.log_mean, "quanto_drift_total": md.rho_equity_fx * md.equity_vol(1) * md.fx_vol(3) * 3,
    "fwd_measure_drift_total": md.rho_equity_rate * md.equity_vol(1) * hw.bond_vol_integral(3, 3.25),
    "curve_max_repricing_error": float(np.abs(curve._repricing_errors(-np.log(curve.discount(curve.node_times)))).max()),
    "correlations": {str(y): {"sx": c.loc["SX5E", "EURUSD"], "sr": c.loc["SX5E", "USOSFR1"], "sr2": c.loc["SX5E", "USOSFR2"],
                              "n": len(corr_window(y))} for y, c in corr.items()},
    "hist_rate_vol_bp": {str(y): float(corr_window(y)["USOSFR1"].std() * np.sqrt(52) * 100) for y in (1, 3, 5)},
    "hist_equity_vol": {str(y): float(corr_window(y)["SX5E"].std() * np.sqrt(52)) for y in (1, 3, 5)},
    "x_mean": setup.x_mean.tolist(), "y": setup.y.tolist()}

# --- validation
mc = price(**TERMS, market_data=md, method="mc")
bf = brute_force_risk_neutral(md)
wide = price(**(TERMS | dict(L_min=-3.0, L_max=3.0)), market_data=md)
out["validation"] = {"mc": mc.__dict__, "brute_force": bf, "exact_discount": setup.discount,
                     "wide_range": wide.price, "wide_range_closed_form": wide.vanilla_quanto_put}
# quadrature settings: the headline uses 96 nodes and 128 frequencies
scale = NOTIONAL * setup.discount
out["validation"]["quadrature_settings"] = {
    name: scale * _quadrature_core(setup, TERMS["k"], **kw)[0] - base.price
    for name, kw in {"48 nodes": dict(n_nodes=48), "200 nodes": dict(n_nodes=200),
                     "256 frequencies": dict(n_freq=256), "h = 3": dict(eta=3.0)}.items()}
options = md.raw["options"]
parity = options["call_settle"] - options["put_settle"] - smile.discount_eur * (smile.forward - options["strike"])
out["inputs"]["parity_max_residual"] = float(parity.abs().max())

# --- plain vs conditional Monte Carlo convergence (fixed seed)
rng = np.random.default_rng(2026)
normals = rng.standard_normal((2**19, TERMS["n"] + 1))
scale = NOTIONAL * setup.discount
sizes = 2 ** np.arange(10, 20)
plain, _ = monte_carlo_values(setup, 1.0, normals, conditional=False)
cond, _ = monte_carlo_values(setup, 1.0, normals, conditional=True)
out["validation"]["plain_se"] = float(scale * plain.std() / np.sqrt(len(plain)))
out["validation"]["plain"] = float(scale * plain.mean())
out["validation"]["cond"] = float(scale * cond.mean())
out["validation"]["cond_se"] = float(scale * cond.std() / np.sqrt(len(cond)))

# --- large-sample check: 40 million conditional paths
rng = np.random.default_rng(99)
batches = [scale * monte_carlo_values(setup, 1.0, rng.standard_normal((1_000_000, TERMS["n"])))[0].mean() for _ in range(40)]
out["validation"]["mc_40m"] = [float(np.mean(batches)), float(np.std(batches) / np.sqrt(40))]

# --- sensitivities (central differences; noise-free because the pricer is deterministic)
shifted = lambda bp: replace(md, curve=DiscountCurve(curve.ois_quotes, curve.valuation_date, zero_shift=bp * BP))
fwd = md.equity_forward(3.0)
bumps = {
    "equity_fwd_1pct": (replace(md, forward_override=fwd * 1.01), replace(md, forward_override=fwd * 0.99)),
    "equity_vol_1pt": (replace(md, equity_vol_shift=0.01), replace(md, equity_vol_shift=-0.01)),
    "curve_10bp": (shifted(10), shifted(-10)), "curve_25bp": (shifted(25), shifted(-25)),
    "curve_50bp": (shifted(50), shifted(-50)), "curve_100bp": (shifted(100), shifted(-100)),
    "rate_vol_10pct": (replace(md, hull_white=hw.scaled(1.1)), replace(md, hull_white=hw.scaled(0.9))),
    "rho_sr_0.1": (replace(md, rho_equity_rate=md.rho_equity_rate + 0.1), replace(md, rho_equity_rate=md.rho_equity_rate - 0.1)),
    "rho_sx_0.1": (replace(md, rho_equity_fx=md.rho_equity_fx + 0.1), replace(md, rho_equity_fx=md.rho_equity_fx - 0.1)),
    "fx_vol_1pt": (replace(md, fx_vols=(md.fx_vols[0], tuple(v + 0.01 for v in md.fx_vols[1]))),
                   replace(md, fx_vols=(md.fx_vols[0], tuple(v - 0.01 for v in md.fx_vols[1])))),
}
out["sensitivities"] = {name: [value(u) - base.price, value(d) - base.price] for name, (u, d) in bumps.items()}

# --- alternative modelling choices
bootstrap = md.calibration_report["bootstrap"]
act360 = 365 / 360
copula, copula_se, copula_vanilla = smile_copula_price(md)
hist_vol = out["inputs"]["hist_rate_vol_bp"]["3"] * BP
flat_hw = replace(hw, sigmas=np.full_like(hw.sigmas, hist_vol))
ovdv = md.raw["ovdv"]
no_div_fwd = smile.forward * np.exp(-np.log(1 + quotes["EESWE3 Curncy"] / 100) * (smile.expiry - 3.0))
c = out["inputs"]["correlations"]
out["alternatives"] = {
    "smile_copula": copula, "smile_copula_se": copula_se, "smile_copula_vanilla": copula_vanilla,
    "no_quanto": value(replace(md, rho_equity_fx=0.0)), "rho_sr_zero": value(replace(md, rho_equity_rate=0.0)),
    "loglinear_curve": value(replace(md, curve=DiscountCurve(curve.ois_quotes, curve.valuation_date, "loglinear"))),
    "loglinear_recalibrated": value(load_market_data(WORKBOOK, "loglinear")),
    "a_zero": value(replace(md, hull_white=bootstrap(1e-9))), "a_10pct": value(replace(md, hull_white=bootstrap(0.10))),
    "corr_3y": value(replace(md, rho_equity_fx=c["3"]["sx"], rho_equity_rate=c["3"]["sr"])),
    "corr_10y": value(replace(md, rho_equity_fx=c["10"]["sx"], rho_equity_rate=c["10"]["sr"])),
    "historical_rate_vol": value(replace(md, hull_white=flat_hw)), "historical_rate_vol_bp": hist_vol / BP,
    "rate_vol_minus20": value(replace(md, hull_white=hw.scaled(0.8))),
    "act360_fixing": value(md, L_min=0.02 * act360, L_max=0.05 * act360),
    "no_div_forward": value(replace(md, forward_override=no_div_fwd)),
    "deterministic_rates": value(replace(md, hull_white=hw.scaled(1e-3))),
}
if ovdv is not None:
    # OVDV is an intraday snapshot, so carry its forward/spot ratio to T rather than its forward level
    ovdv_fwd = md.spot * (ovdv["forward"] / ovdv["spot"]) ** (3.0 / smile.expiry)
    out["alternatives"]["ovdv_equity"] = value(replace(md, forward_override=ovdv_fwd, equity_vol_override=ovdv["vol"]))

out["valuation_dates"] = dict(date_summary(p) for p in sorted(WORKBOOK.parent.glob("bloomberg_pull_*_values.xlsx")))

# --- knock-out decomposition by date, (T+delta)-forward measure
rng = np.random.default_rng(1)
g = rng.standard_normal((2_000_000, TERMS["n"]))
z, alive = np.zeros(len(g)), np.ones(len(g), bool)
ko_up, ko_down, rates_q = [], [], []
b = B(hw.a, 0.25)
growth = curve.discount(setup.obs) / curve.discount(setup.obs + 0.25)
for i in range(TERMS["n"]):
    z = setup.decay * z + np.sqrt(setup.step_var[i]) * g[:, i]
    fixing = (growth[i] * np.exp(b * (z + setup.x_mean[i]) + 0.5 * b**2 * setup.y[i]) - 1) / 0.25
    rates_q.append(np.quantile(fixing, [0.05, 0.25, 0.5, 0.75, 0.95]))
    up, down = alive & (z > setup.z_high[i]), alive & (z < setup.z_low[i])
    ko_up.append(up.mean()); ko_down.append(down.mean())
    alive &= ~(up | down)
rates_q = np.array(rates_q)
loading = setup.step_cov / np.sqrt(setup.step_var)
out["knockout"] = {"up": ko_up, "down": ko_down, "survive_mc": alive.mean(),
                   "forward_ratio": float(np.exp(setup.log_mean + setup.total_vol**2 / 2)),
                   "mean_shift_given_survival": float((g[alive] @ loading).mean())}

# --- deal-term grid
strikes, uppers = (0.80, 0.90, 1.00, 1.10), (0.045, 0.0475, 0.05, 0.055, 0.06, 0.07)
out["grid"] = {"k": strikes, "L_max": uppers, "price": [[value(md, k=k, L_max=u) for u in uppers] for k in strikes]}
out["lmin"] = {str(l): value(md, L_min=l) for l in (0.0, 0.01, 0.02, 0.03, 0.04)}

# ---------------------------------------------------------------------------------------- figures
# 1. curve and barriers
fig, ax = plt.subplots(figsize=(6.2, 2.9))
t = np.linspace(0, 3.25, 400)
ax.plot(t, 100 * curve.simple_forward(t, 0.25), color=BLUE, label="3M forward, cubic spline (used)")
loglin = DiscountCurve(curve.ois_quotes, curve.valuation_date, "loglinear")
ax.plot(t, 100 * loglin.simple_forward(t, 0.25), color=ORANGE, lw=1.2, ls="--", label="3M forward, log-linear (check)")
ax.plot(grid[1:], 100 * curve.simple_forward(grid[1:], 0.25), "o", color=BLUE, ms=5, mec="white")
ax.axhline(5, color=INK, lw=1); ax.text(3.25, 5.02, "upper barrier 5%", ha="right", va="bottom", color=INK)
ax.set(xlabel="Fixing date $T_i$ (years)", ylabel="$L(0,T_i,T_i+\\Delta)$, %", ylim=(4.0, 5.2)); ax.legend(loc="lower center", ncol=2, fontsize=8)
save(fig, "fig_curve")

# 2. swaption calibration
fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.8), sharey=True)
rep = md.calibration_report
for ax, j, title in zip(axes, (0, 1), ("Expiry × 1Y (exact by construction)", "Expiry × 2Y (fitted through $a$ only)")):
    ax.plot(range(6), rep["market"][:, j] / BP, "o", color=BLUE, ms=6, label="Market (VCUB)")
    ax.plot(range(6), rep["model"][:, j] / BP, color=ORANGE, label="Hull–White")
    ax.set_xticks(range(6), rep["labels"]); ax.set_title(title, fontsize=9); ax.set_xlabel("Swaption expiry")
axes[0].set_ylabel("Normal vol, bp/√yr"); axes[0].legend(loc="lower center")
save(fig, "fig_swaptions")

# 3. equity smile
fig, ax = plt.subplots(figsize=(6.2, 2.8))
kk = np.linspace(3300, 9000, 300)
ax.plot(smile.strikes, 100 * smile.implied_vols, "o", color=BLUE, ms=3.5, label="Eurex settlements (OTM)")
ax.plot(kk, 100 * smile.svi_vol(np.log(kk / smile.forward)), color=ORANGE, lw=1.3, label="SVI fit (skew check only)")
ax.axvline(md.spot, color=MUTED, lw=1, ls=":")
ax.annotate(f"strike $kS(0)$ = {md.spot:,.0f}\n$\\sigma_S$ = {100*md.equity_vol(1):.2f}%", (md.spot, 100 * md.equity_vol(1)),
            xytext=(6500, 21.5), arrowprops=dict(arrowstyle="-", color=MUTED), color=INK)
ax.set(xlabel="Strike (index points)", ylabel="Implied vol, %"); ax.legend()
save(fig, "fig_smile")

# 4. rolling correlations
fig, ax = plt.subplots(figsize=(6.2, 2.8))
recent = changes[changes.index > valuation - pd.DateOffset(years=11)]
for col, colour, label in (("EURUSD", BLUE, "SX5E vs EURUSD"), ("USOSFR1", ORANGE, "SX5E vs 1Y SOFR OIS")):
    roll = changes["SX5E"].rolling(104).corr(changes[col])
    ax.plot(roll.loc[recent.index], color=colour, label=label)
    ax.hlines(corr[5].loc["SX5E", col], valuation - pd.DateOffset(years=5), valuation, color=colour, ls=":", lw=1.4)
ax.axhline(0, color=MUTED, lw=0.8); ax.set(ylabel="Correlation (104 weeks)"); ax.set_ylim(-0.7, 0.75); ax.legend(loc="lower right", ncol=2)
save(fig, "fig_correlation")

# 5. fixing distribution and knock-out timing
fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.6, 3.0))
obs = setup.obs
a1.fill_between(obs, 100 * rates_q[:, 0], 100 * rates_q[:, 4], color=BLUE, alpha=0.15, lw=0, label="5–95%")
a1.fill_between(obs, 100 * rates_q[:, 1], 100 * rates_q[:, 3], color=BLUE, alpha=0.30, lw=0, label="25–75%")
a1.plot(obs, 100 * rates_q[:, 2], color=BLUE, label="median")
for lvl in (2, 5): a1.axhline(lvl, color=INK, lw=1)
a1.set(xlabel="$T_i$ (years)", ylabel="$L(T_i,T_i,T_i+\\Delta)$, %", title="Fixing distribution"); a1.legend(fontsize=7.5, loc="upper left")
a2.bar(obs, 100 * np.array(ko_up), 0.19, color=ORANGE, label="above 5%")
a2.bar(obs, 100 * np.array(ko_down), 0.19, bottom=100 * np.array(ko_up), color=BLUE, label="below 2%")
a2.set(xlabel="$T_i$ (years)", ylabel="First knock-out probability, %", title="When the contract dies"); a2.legend(); a2.set_ylim(0, 25)
for a in (a1, a2): a.title.set_fontsize(9)
save(fig, "fig_knockout")

# 6. convergence
fig, ax = plt.subplots(figsize=(6.2, 2.8))
for vals, colour, label, shift in ((plain, ORANGE, "plain MC", 1.06), (cond, BLUE, "conditional MC", 0.94)):
    m = np.array([scale * vals[:s].mean() for s in sizes]); e = np.array([1.96 * scale * vals[:s].std() / np.sqrt(s) for s in sizes])
    ax.errorbar(sizes * shift, m / 1e3, e / 1e3, fmt="o", ms=4, color=colour, capsize=2, label=f"{label} (95% CI)")
ax.axhline(base.price / 1e3, color=INK, lw=1); ax.text(sizes[-1] * 1.1, base.price / 1e3 - 1.2, "line: quadrature price", ha="right")
ax.set_xscale("log", base=2); ax.set(xlabel="Number of paths", ylabel="Price, USD thousand"); ax.legend()
save(fig, "fig_convergence")

# 7. price against main drivers
fig, axes = plt.subplots(1, 3, figsize=(6.8, 2.6), sharey=True)
shifts = np.linspace(-150, 100, 26); axes[0].plot(shifts, [value(shifted(s)) / 1e3 for s in shifts], color=BLUE); axes[0].set_xlabel("Parallel curve shift, bp")
facs = np.linspace(0.5, 1.5, 21); axes[1].plot(100 * facs, [value(replace(md, hull_white=hw.scaled(f))) / 1e3 for f in facs], color=BLUE); axes[1].set_xlabel("Rate vol, % of calibrated")
rhos = np.linspace(-0.4, 0.6, 21); axes[2].plot(rhos, [value(replace(md, rho_equity_rate=r)) / 1e3 for r in rhos], color=BLUE); axes[2].set_xlabel("Equity–rate correlation")
for ax, x0 in zip(axes, (0, 100, md.rho_equity_rate)): ax.plot([x0], [base.price / 1e3], "o", color=ORANGE, ms=7, mec="white", zorder=5)
axes[0].set_ylabel("Price, USD thousand"); axes[0].set_ylim(0)
save(fig, "fig_sensitivity")

(RESULTS / "results.json").write_text(json.dumps(out, indent=1, default=float))
print(json.dumps(out, indent=1, default=float))
print(f"\nHEADLINE PRICE: {base.price:,.2f} USD")

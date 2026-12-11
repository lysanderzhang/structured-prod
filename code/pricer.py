"""
pricer.py -- Quanto SX5E put with a range knock-out on the 3-month USD SOFR forward rate.

Payoff, fixed at T and paid in USD at T + delta:

    N * max(0, k - S(T)/S(0)) * prod_{i=1..n} 1{ L_min <= L(T_i, T_i, T_i+delta) <= L_max },   T_i = i*delta

Model (Sections 3-5 of the report)
----------------------------------
* USD rates : one-factor Hull-White (Cheyette form), fitted to the SOFR OIS curve and to ATM swaptions.
* Equity    : lognormal SX5E, with the forward and the strike volatility taken from Eurex options.
* Quanto    : drift correction -rho_SX * sigma_S * sigma_X  (X = USD per EUR).
* Measure   : everything is simulated/integrated under the USD (T+delta)-forward measure.

Quick start
-----------
    from pricer import load_market_data, price
    market_data = load_market_data("../data/bloomberg_pull_20261130_values.xlsx")
    result = price(T=3, delta=0.25, k=1.00, L_min=0.02, L_max=0.05, n=12, market_data=market_data)
    print(result.price)

Units: rates, volatilities and correlations are decimals (0.05 = 5%); times are years (ACT/365 from valuation).
"""
from __future__ import annotations

import datetime as dt
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq, fsolve, least_squares, minimize_scalar
from scipy.special import ndtri
from scipy.stats import norm, qmc

BP = 1e-4
HISTORY_YEARS = 5                          # look-back of the weekly correlation estimates
CALIBRATION_EXPIRIES = {"3M": 0.25, "6M": 0.5, "9M": 0.75, "1Y": 1.0, "2Y": 2.0, "3Y": 3.0}
CALIBRATION_TENORS = (1, 2, 3, 4, 5)


# =====================================================================================================
# 1. USD SOFR discount curve
# =====================================================================================================
def year_fraction(date: dt.date, valuation_date: dt.date) -> float:
    """ACT/365 time in years from the valuation date."""
    return (date - valuation_date).days / 365.0


def add_business_days(date: dt.date, days: int) -> dt.date:
    """Weekends only; no holiday calendar, so a US holiday inside the settlement lag is not skipped."""
    while days > 0:
        date += dt.timedelta(days=1)
        if date.weekday() < 5:
            days -= 1
    return date


def add_months(date: dt.date, months: int) -> dt.date:
    """Shift by whole months, then roll to a business day (modified following, weekends only)."""
    month_index = date.month - 1 + months
    year, month = date.year + month_index // 12, month_index % 12 + 1
    last_day = (dt.date(year + month // 12, month % 12 + 1, 1) - dt.timedelta(days=1)).day
    unadjusted = dt.date(year, month, min(date.day, last_day))
    adjusted = unadjusted
    while adjusted.weekday() >= 5:
        adjusted += dt.timedelta(days=1)
    if adjusted.month != unadjusted.month:
        adjusted = unadjusted
        while adjusted.weekday() >= 5:
            adjusted -= dt.timedelta(days=1)
    return adjusted


class DiscountCurve:
    """
    SOFR curve bootstrapped from OIS quotes (ACT/360, T+2 start; one payment up to 1Y, annual afterwards).

    interpolation = "spline"    : natural cubic spline on -ln P(0,t)  -> continuous forward rates (default)
                    "loglinear" : linear on -ln P(0,t)                -> piecewise-constant forwards
    zero_shift is a parallel shift of the continuously compounded zero rate (used for sensitivities).
    """

    def __init__(self, ois_quotes: dict[int, float], valuation_date: dt.date, interpolation: str = "spline",
                 zero_shift: float = 0.0):
        self.ois_quotes, self.valuation_date, self.interpolation, self.zero_shift = (
            ois_quotes, valuation_date, interpolation, 0.0)
        spot_date = add_business_days(valuation_date, 2)
        self._schedules = []
        for months in sorted(ois_quotes):
            pay_months = [months] if months <= 12 else range(12, months + 1, 12)
            dates = [spot_date] + [add_months(spot_date, m) for m in pay_months]
            times = np.array([year_fraction(d, valuation_date) for d in dates])
            accruals = np.diff([d.toordinal() for d in dates]) / 360.0
            self._schedules.append((times, accruals, ois_quotes[months]))
        self.node_times = np.array([s[0][-1] for s in self._schedules])

        initial_guess = np.array([s[2] for s in self._schedules]) * self.node_times
        solution, _, flag, message = fsolve(self._repricing_errors, initial_guess, full_output=True, xtol=1e-13)
        if flag != 1 and np.abs(self._repricing_errors(solution)).max() > 1e-10:
            raise RuntimeError(f"curve bootstrap failed: {message}")
        self._set_nodes(solution)
        self.zero_shift = zero_shift

    def _set_nodes(self, minus_log_discounts):
        t = np.concatenate([[0.0], self.node_times])
        v = np.concatenate([[0.0], minus_log_discounts])
        if self.interpolation == "spline":
            self._minus_log_p = CubicSpline(t, v, bc_type="natural")
        else:
            self._minus_log_p = lambda x: np.interp(x, t, v)

    def _repricing_errors(self, minus_log_discounts):
        """par_rate * annuity - (P(start) - P(end)) for every input OIS; zero at the solution."""
        self._set_nodes(minus_log_discounts)
        errors = []
        for times, accruals, quote in self._schedules:
            p = self.discount(times)
            errors.append(quote * np.dot(accruals, p[1:]) - (p[0] - p[-1]))
        return np.array(errors)

    def discount(self, t):
        t = np.asarray(t, dtype=float)
        return np.exp(-self._minus_log_p(t) - self.zero_shift * t)

    def simple_forward(self, t, tau):
        """Simply compounded forward L(0,t,t+tau) with accrual exactly tau, as defined in the project."""
        return (self.discount(t) / self.discount(np.asarray(t) + tau) - 1.0) / tau

    def instantaneous_forward(self, t, h=1e-4):
        t = np.asarray(t, dtype=float)
        lo, hi = np.maximum(t - h, 0.0), t + h
        return np.log(self.discount(lo) / self.discount(hi)) / (hi - lo)


# =====================================================================================================
# 2. Hull-White one-factor model (Cheyette form)
# =====================================================================================================
def B(a, tau):
    """Hull-White loading B(tau) = (1 - exp(-a tau))/a."""
    tau = np.asarray(tau, dtype=float)
    return tau if abs(a) < 1e-10 else -np.expm1(-a * tau) / a


@dataclass(frozen=True)
class HullWhite:
    """Mean reversion a and piecewise-constant sigma: sigmas[j] applies on (knots[j], knots[j+1]]."""
    a: float
    knots: np.ndarray          # knots[0] = 0; the last sigma is extended beyond knots[-1]
    sigmas: np.ndarray

    def _pieces(self, start, end):
        edges = np.append(self.knots[:-1], np.inf)
        lo, hi = np.maximum(edges[:-1], start), np.minimum(edges[1:], end)
        keep = hi > lo
        return lo[keep], hi[keep], self.sigmas[keep]

    def variance(self, start, end):
        """int_start^end sigma(u)^2 exp(-2a(end-u)) du ; variance(0,t) is y(t) = Var[x(t)]."""
        lo, hi, s = self._pieces(start, end)
        return float(np.sum(s**2 * np.exp(-2 * self.a * (end - hi)) * B(2 * self.a, hi - lo)))

    def vol_integral(self, start, end):
        """int_start^end sigma(u) exp(-a(end-u)) du ; enters Cov[x, ln S]."""
        lo, hi, s = self._pieces(start, end)
        return float(np.sum(s * np.exp(-self.a * (end - hi)) * B(self.a, hi - lo)))

    def bond_vol_integral(self, end, maturity):
        """int_0^end sigma(u) B(maturity-u) du ; rate/equity drift term of the forward measure."""
        grid, weights = np.polynomial.legendre.leggauss(20)
        lo, hi, s = self._pieces(0.0, end)
        total = 0.0
        for l, h, sig in zip(lo, hi, s):
            u = 0.5 * (h - l) * grid + 0.5 * (h + l)
            total += 0.5 * (h - l) * sig * np.dot(weights, B(self.a, maturity - u))
        return float(total)

    def sigma(self, t):
        """sigma(t) for a scalar t."""
        j = int(np.clip(np.searchsorted(self.knots, t, side="left") - 1, 0, len(self.sigmas) - 1))
        return self.sigmas[j]

    def scaled(self, factor):
        return replace(self, sigmas=self.sigmas * factor)


def swaption_normal_vol(curve, a, y_expiry, expiry, tenor):
    """
    Bachelier vol of an ATM payer swaption in Hull-White, by Jamshidian's decomposition.
    y_expiry = Var[x(expiry)]. The swap pays annually, ACT/360 (accrual 365/360).
    """
    accrual = 365.0 / 360.0
    pay_times = expiry + np.arange(1, tenor + 1)
    p0 = curve.discount(expiry)
    ratios = curve.discount(pay_times) / p0
    annuity = accrual * p0 * ratios.sum()
    strike = (1 - ratios[-1]) * p0 / annuity
    coupons = np.full(tenor, strike * accrual)
    coupons[-1] += 1.0
    loadings = B(a, pay_times - expiry)
    bonds = lambda x: ratios * np.exp(-loadings * x - 0.5 * loadings**2 * y_expiry)
    x_star = brentq(lambda x: np.dot(coupons, bonds(x)) - 1.0, -0.5, 0.5, xtol=1e-14)
    bond_strikes = bonds(x_star)
    s = np.sqrt(y_expiry) * loadings
    h = np.log(ratios / bond_strikes) / s + 0.5 * s
    payer = p0 * np.dot(coupons, bond_strikes * norm.cdf(-h + s) - ratios * norm.cdf(-h))
    return payer / annuity * np.sqrt(2 * np.pi / expiry)                # ATM Bachelier inversion


def calibrate_hull_white(curve, swaption_vols: pd.DataFrame):
    """
    For a given a, bootstrap sigma(t) so every expiry x 1Y swaption is matched exactly;
    then choose a by least squares on the expiry x (1Y..5Y) block.
    """
    labels, expiries = list(CALIBRATION_EXPIRIES), np.array(list(CALIBRATION_EXPIRIES.values()))
    market = swaption_vols.loc[labels, [f"{m}Y" for m in CALIBRATION_TENORS]].to_numpy() * BP

    def bootstrap(a):
        sigmas, y_prev, t_prev = [], 0.0, 0.0
        for t, target in zip(expiries, market[:, 0]):
            y = brentq(lambda v: swaption_normal_vol(curve, a, v, t, 1) - target, 1e-8, 5e-3, xtol=1e-16)
            dt_ = t - t_prev
            sigma2 = (y - y_prev * np.exp(-2 * a * dt_)) / B(2 * a, dt_)
            if sigma2 <= 0:
                raise ValueError("negative forward variance in swaption strip")
            sigmas.append(np.sqrt(sigma2))
            y_prev, t_prev = y, t
        return HullWhite(a, np.concatenate([[0.0], expiries]), np.array(sigmas))

    def model_vols(hw):
        return np.array([[swaption_normal_vol(curve, hw.a, hw.variance(0, t), t, m)
                          for m in CALIBRATION_TENORS] for t in expiries])

    objective = lambda a: np.sum((model_vols(bootstrap(a)) - market) ** 2) / BP**2
    best = minimize_scalar(objective, bounds=(-0.02, 0.30), method="bounded", options={"xatol": 1e-7})
    hw = bootstrap(best.x)
    fitted = model_vols(hw)
    report = {"labels": labels, "market": market, "model": fitted, "bootstrap": bootstrap,
              "rmse_bp": float(np.sqrt(np.mean((fitted - market) ** 2)) / BP)}
    return hw, report


# =====================================================================================================
# 3. SX5E options and historical correlations
# =====================================================================================================
def black_price(forward, strike, total_vol, sign):
    """Undiscounted Black price; sign=+1 call, -1 put."""
    d1 = np.log(forward / strike) / total_vol + 0.5 * total_vol
    return sign * (forward * norm.cdf(sign * d1) - strike * norm.cdf(sign * (d1 - total_vol)))


@dataclass(frozen=True)
class EquitySmile:
    expiry: float               # option expiry in years
    forward: float              # parity-implied forward
    discount_eur: float         # parity-implied EUR discount factor
    strikes: np.ndarray
    implied_vols: np.ndarray    # from out-of-the-money settlements
    svi: tuple                  # raw SVI (a, b, rho, m, s) in total variance vs ln(K/F)

    def vol(self, strike):
        return float(CubicSpline(self.strikes, self.implied_vols)(strike))

    def svi_vol(self, log_moneyness):
        a, b, rho, m, s = self.svi
        x = log_moneyness - m
        return np.sqrt((a + b * (rho * x + np.sqrt(x**2 + s**2))) / self.expiry)


def build_equity_smile(options: pd.DataFrame, expiry: float) -> EquitySmile:
    """Put-call parity regression C-P = D(F-K), then Black implied vols of the OTM options, then SVI.

    expiry is the option expiry in years from the valuation date.
    """
    strikes = options["strike"].to_numpy(float)
    calls, puts = options["call_settle"].to_numpy(float), options["put_settle"].to_numpy(float)
    slope, intercept = np.polyfit(strikes, calls - puts, 1)
    discount_eur, forward = -slope, intercept / -slope
    vols = []
    for strike, call, put in zip(strikes, calls, puts):
        sign, premium = (1, call) if strike > forward else (-1, put)
        f = lambda v: discount_eur * black_price(forward, strike, v * np.sqrt(expiry), sign) - premium
        vols.append(brentq(f, 0.01, 1.0))
    vols = np.array(vols)
    x = np.log(strikes / forward)
    svi_w = lambda p: p[0] + p[1] * (p[2] * (x - p[3]) + np.sqrt((x - p[3]) ** 2 + p[4] ** 2))
    fit = least_squares(lambda p: svi_w(p) - vols**2 * expiry, [0.03, 0.15, -0.5, 0.1, 0.3],
                        bounds=([-1, 0, -0.999, -2, 1e-3], [1, 5, 0.999, 2, 5]), x_scale=0.1,
                        xtol=1e-14, ftol=1e-14, gtol=1e-14)
    return EquitySmile(expiry, forward, discount_eur, strikes, vols, tuple(fit.x))


def weekly_changes(history: pd.DataFrame) -> pd.DataFrame:
    """Wednesday-to-Wednesday log returns (SX5E, EURUSD) and changes (rates); incomplete last week dropped."""
    levels = history.pivot(index="date", columns="ticker", values="px_last").ffill()
    weekly = levels.resample("W-WED").last()
    weekly = weekly[weekly.index <= levels.index[-1]]
    out = pd.DataFrame(index=weekly.index)
    for c in weekly:
        out[c.split()[0]] = np.log(weekly[c]).diff() if c in ("SX5E Index", "EURUSD Curncy") else weekly[c].diff()
    return out


# =====================================================================================================
# 4. Market-data container
# =====================================================================================================
@dataclass(frozen=True)
class MarketData:
    """Everything price() needs. Use dataclasses.replace(market_data, ...) to bump an input."""
    spot: float                     # S(0), SX5E close
    curve: DiscountCurve            # USD SOFR curve
    hull_white: HullWhite           # calibrated rate model
    smile: EquitySmile              # SX5E forward and smile
    fx_vols: tuple                  # ((maturities), (EURUSD ATM vols))
    rho_equity_fx: float            # corr(SX5E, EURUSD), X = USD per EUR
    rho_equity_rate: float          # corr(SX5E, USD short rate)
    equity_vol_override: float | None = None
    equity_vol_shift: float = 0.0
    forward_override: float | None = None
    calibration_report: dict | None = None
    raw: dict | None = None

    def equity_forward(self, T):
        """EUR forward of SX5E for date T: the option-implied carry held constant."""
        if self.forward_override is not None:
            return self.forward_override
        carry = np.log(self.smile.forward / self.smile_spot) / self.smile.expiry
        return self.spot * np.exp(carry * T)

    @property
    def smile_spot(self):
        return self.raw["spot"]

    def equity_vol(self, k):
        """Implied vol at strike k*S(0) of the Dec-2029 options (flat extrapolation outside the quotes)."""
        if self.equity_vol_override is not None:
            return self.equity_vol_override + self.equity_vol_shift
        strike = np.clip(k * self.raw["spot"], self.smile.strikes[0], self.smile.strikes[-1])
        return self.smile.vol(strike) + self.equity_vol_shift

    def fx_vol(self, T):
        return float(np.interp(T, *self.fx_vols))


def read_bloomberg_workbook(path) -> dict:
    """
    Read one values-only Bloomberg pull (one valuation date) laid out as in data/bloomberg_pull_*_values.xlsx:

    "USD EUR"     valuation date, history start and option expiry, then one ticker/value row per quote (percent)
    "Option"      STRIKE, CALL_PX, PUT_PX settlements of one SX5E expiry; rows Bloomberg returned as N/A are dropped
    "History"     one TICKER / DATE / VALUE column triple per series
    "VCUB"        ATM normal swaption vols (bp), expiries down, tenors across
    "OVDV_check"  optional OVDV snapshot used only as a cross-check
    """
    sheets = pd.read_excel(path, sheet_name=None, header=None)

    def table(name):
        """Every data sheet has a title in row 1 and its column header in row 2."""
        frame = sheets[name].iloc[2:].reset_index(drop=True)
        frame.columns = sheets[name].iloc[1].astype(str)
        return frame

    settings, quotes = {}, {}
    for label, value in sheets["USD EUR"].iloc[:, :2].itertuples(index=False):
        if isinstance(value, (dt.datetime, pd.Timestamp)):
            settings[label] = pd.Timestamp(value).date()
        elif isinstance(label, str) and pd.api.types.is_number(value) and not pd.isna(value):
            quotes[label] = float(value)

    options = table("Option")
    options = pd.DataFrame({"strike": pd.to_numeric(options["STRIKE"]),
                            "call_settle": pd.to_numeric(options["CALL_PX"], errors="coerce"),
                            "put_settle": pd.to_numeric(options["PUT_PX"], errors="coerce")}).dropna()

    frames = []
    history_sheet = sheets["History"].iloc[2:]
    for col in range(0, history_sheet.shape[1] - 2, 3):
        ticker = history_sheet.iloc[0, col]          # written once, on the first data row of its block
        block = history_sheet.iloc[:, col + 1:col + 3].dropna()
        if pd.isna(ticker) or block.empty:
            continue
        frames.append(pd.DataFrame({"date": pd.to_datetime(block.iloc[:, 0]), "ticker": ticker,
                                    "px_last": block.iloc[:, 1].astype(float)}))
    history = pd.concat(frames, ignore_index=True)

    swaptions = table("VCUB").set_index("EXPIRY").astype(float)

    ovdv = None
    if "OVDV_check" in sheets:
        items = table("OVDV_check").set_index("item")["value"]
        ovdv = {"spot": float(items["SX5E spot shown on OVDV"]),
                "forward": float(items["Implied forward at the option expiry row"]),
                "vol": float(items["100% moneyness vol at the option expiry row"]) / 100}

    return {"valuation_date": settings["Valuation Date"], "option_expiry": settings["SX5E Option Expiry"],
            "quotes": pd.Series(quotes), "options": options, "history": history, "swaptions": swaptions,
            "ovdv": ovdv}


def load_market_data(workbook, interpolation="spline") -> MarketData:
    """Read one Bloomberg pull, bootstrap the curve, calibrate the models, estimate correlations."""
    data = read_bloomberg_workbook(workbook)
    valuation_date, quotes = data["valuation_date"], data["quotes"]
    # History may run past the valuation date (one pull reused for several dates); nothing later may leak in.
    history = data["history"][data["history"]["date"] <= pd.Timestamp(valuation_date)]

    ois_quotes = {1: quotes["USOSFRA Curncy"], 3: quotes["USOSFRC Curncy"], 6: quotes["USOSFRF Curncy"],
                  9: quotes["USOSFRI Curncy"]}
    ois_quotes |= {12 * y: quotes[f"USOSFR{y} Curncy"] for y in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10)}
    curve = DiscountCurve({m: q / 100 for m, q in ois_quotes.items()}, valuation_date, interpolation)
    hull_white, report = calibrate_hull_white(curve, data["swaptions"])

    changes = weekly_changes(history)
    window = changes[changes.index > pd.Timestamp(valuation_date) - pd.DateOffset(years=HISTORY_YEARS)]
    correlation = window[["SX5E", "EURUSD", "USOSFR1"]].corr()
    sx5e = history[history["ticker"] == "SX5E Index"].set_index("date")["px_last"]
    if pd.Timestamp(valuation_date) not in sx5e.index:
        raise ValueError(f"no SX5E close on the valuation date {valuation_date} in the History sheet")
    spot = float(sx5e[pd.Timestamp(valuation_date)])

    smile = build_equity_smile(data["options"], year_fraction(data["option_expiry"], valuation_date))
    return MarketData(
        spot=spot, curve=curve, hull_white=hull_white, smile=smile,
        fx_vols=((1, 2, 3, 5), tuple(quotes[f"EURUSDV{y}Y Curncy"] / 100 for y in (1, 2, 3, 5))),
        rho_equity_fx=float(correlation.loc["SX5E", "EURUSD"]),
        rho_equity_rate=float(correlation.loc["SX5E", "USOSFR1"]),
        calibration_report=report,
        raw={"spot": spot, "valuation_date": valuation_date, "option_expiry": data["option_expiry"],
             "changes": changes, "n_weeks": len(window), "quotes": quotes, "history": history,
             "swaptions": data["swaptions"], "options": data["options"], "ovdv": data["ovdv"]})


# =====================================================================================================
# 5. Pricing
# =====================================================================================================
@dataclass(frozen=True)
class GaussianSetup:
    """Joint law of (x(T_1..T_n), ln S(T)/S(0)) under the USD (T+delta)-forward measure, in centred form."""
    discount: float             # P(0, T+delta)
    decay: float                # exp(-a delta): AR(1) coefficient of z_i = x(T_i) - E[x(T_i)]
    step_var: np.ndarray        # Var of the i-th rate innovation
    step_cov: np.ndarray        # Cov(i-th rate innovation, i-th equity innovation)
    step_eq_var: float          # sigma_S^2 * delta
    z_low: np.ndarray           # barriers mapped to z_i
    z_high: np.ndarray
    log_mean: float             # E[ln S(T)/S(0)]
    total_vol: float            # sigma_S sqrt(T)
    x_mean: np.ndarray          # E[x(T_i)]
    y: np.ndarray               # Var[x(T_i)]
    obs: np.ndarray             # T_1..T_n


@dataclass(frozen=True)
class PriceResult:
    price: float                    # USD
    std_error: float                # 0 for quadrature
    survival_probability: float     # P(all fixings in range) under the (T+delta)-forward measure
    vanilla_quanto_put: float       # same put without the range condition, USD
    method: str


def build_setup(T, delta, k, L_min, L_max, n, md: MarketData) -> GaussianSetup:
    if T <= 0 or delta <= 0 or k <= 0 or n < 1:
        raise ValueError("T, delta, k and n must be positive")
    if abs(n * delta - T) > 1e-9:
        raise ValueError("observation dates are T_i = i*delta, so n*delta must equal T")
    if L_min >= L_max:
        raise ValueError("L_min must be below L_max")
    hw, curve, a = md.hull_white, md.curve, md.hull_white.a
    obs, pay = delta * np.arange(1, n + 1), T + delta
    sigma_s, sigma_x, rho_r = md.equity_vol(k), md.fx_vol(T), md.rho_equity_rate

    # --- rate factor: E[x(T_i)] = -B(T_i, pay) y(T_i) under the pay-forward measure
    y = np.array([hw.variance(0, t) for t in obs])
    x_mean = -B(a, pay - obs) * y
    starts = obs - delta
    step_var = np.array([hw.variance(s, t) for s, t in zip(starts, obs)])
    step_cov = rho_r * sigma_s * np.array([hw.vol_integral(s, t) for s, t in zip(starts, obs)])

    # --- barriers on L mapped to the factor: 1+delta*L = P(0,t)/P(0,t+delta) * exp(b x + b^2 y / 2)
    b = B(a, delta)
    growth = curve.discount(obs) / curve.discount(obs + delta)
    def x_bound(level):
        ratio = 1 + delta * level
        return np.full(n, -np.inf) if ratio <= 0 else (np.log(ratio / growth) - 0.5 * b**2 * y) / b
    # --- equity: EUR forward, quanto drift, forward-measure drift, Ito term
    log_mean = (np.log(md.equity_forward(T) / md.spot) - md.rho_equity_fx * sigma_s * sigma_x * T
                - rho_r * sigma_s * hw.bond_vol_integral(T, pay) - 0.5 * sigma_s**2 * T)
    return GaussianSetup(float(curve.discount(pay)), float(np.exp(-a * delta)), step_var, step_cov,
                         sigma_s**2 * delta, x_bound(L_min) - x_mean, x_bound(L_max) - x_mean,
                         log_mean, sigma_s * np.sqrt(T), x_mean, y, obs)


def _normal_put(k, mean, sd):
    """E[(k - exp(Y))^+] for Y ~ N(mean, sd^2)."""
    d = (np.log(k) - mean) / sd
    return k * norm.cdf(d) - np.exp(mean + 0.5 * sd**2) * norm.cdf(d - sd)


def _quadrature_core(setup: GaussianSetup, k, n_nodes=96, n_freq=128, eta=1.5, w_max=None):
    """
    Deterministic pricer. phi(s) = E[exp(-sY) 1{all fixings in range}] is computed by a forward
    one-dimensional recursion over the rate factor (Gauss-Legendre); the put is then a Fourier integral.
    Returns (E[(k-e^Y)^+ 1], survival probability).
    """
    n = len(setup.step_var)
    w_max = w_max or 8.5 / setup.total_vol
    w = (np.arange(n_freq) + 0.5) * w_max / n_freq
    s = np.concatenate([[0.0 + 0j], eta - 1j * w])                       # first entry gives the survival prob.
    gl_x, gl_w = np.polynomial.legendre.leggauss(n_nodes)
    sd = np.sqrt(np.array([np.sum(setup.step_var[:i + 1] * setup.decay ** (2 * np.arange(i, -1, -1)))
                           for i in range(n)]))
    z_prev, density = np.array([0.0]), np.ones((1, len(s)), dtype=complex)
    for i in range(n):
        lo, hi = max(setup.z_low[i], -8.5 * sd[i]), min(setup.z_high[i], 8.5 * sd[i])
        if hi <= lo:
            return 0.0, 0.0
        z = 0.5 * (hi - lo) * gl_x + 0.5 * (hi + lo)
        weight = 0.5 * (hi - lo) * gl_w
        v, c = setup.step_var[i], setup.step_cov[i]
        eps = z[:, None] - setup.decay * z_prev[None, :]                 # rate innovation
        kernel = np.exp(-0.5 * eps**2 / v) / np.sqrt(2 * np.pi * v)
        beta, resid = c / v, setup.step_eq_var - c**2 / v                # equity | rate innovation
        density = np.stack([(kernel * np.exp(-sj * beta * eps)) @ density[:, j]
                            for j, sj in enumerate(s)], axis=1)
        density *= np.exp(0.5 * s**2 * resid)[None, :]
        density *= weight[:, None]
        z_prev = z
    phi = density.sum(axis=0)
    survival = phi[0].real
    phi = phi[1:] * np.exp(-s[1:] * setup.log_mean)
    transform = k ** (1 + s[1:]) / (s[1:] * (1 + s[1:]))
    value = np.sum((transform * phi).real) * (w_max / n_freq) / np.pi
    return float(value), float(survival)


def _sample_alive(setup, normals):
    """Exact AR(1) sampling of z(T_1..T_n); returns True for paths whose n fixings all stay in range."""
    z, alive = np.zeros(len(normals)), np.ones(len(normals), bool)
    for i in range(len(setup.step_var)):
        z = setup.decay * z + np.sqrt(setup.step_var[i]) * normals[:, i]
        alive &= (z >= setup.z_low[i]) & (z <= setup.z_high[i])
    return alive


def monte_carlo_values(setup, k, normals, conditional=True):
    """Undiscounted payoff per path. conditional=True integrates the equity out with a Black formula."""
    alive = _sample_alive(setup, normals)
    loading = setup.step_cov / np.sqrt(setup.step_var)
    mean = setup.log_mean + normals[:, :len(loading)] @ loading
    sd = np.sqrt(setup.total_vol**2 - np.sum(loading**2))
    if conditional:
        return alive * _normal_put(k, mean, sd), alive
    return alive * np.maximum(k - np.exp(mean + sd * normals[:, len(loading)]), 0.0), alive


def price(T, delta, k, L_min, L_max, n, market_data: MarketData, notional=1_000_000.0,
          method="quadrature", n_paths=2**17, n_randomisations=16, seed=4735) -> PriceResult:
    """
    Price the contract in USD.

    T, delta, n   maturity (years), rate tenor (years), number of observation dates; requires n*delta = T
    k             strike relative to S(0)
    L_min, L_max  range for the 3-month rate (decimals)
    market_data   output of load_market_data()
    method        "quadrature" : deterministic, default (report headline)
                  "mc"         : randomised quasi-Monte Carlo, n_randomisations x n_paths, with standard error
    """
    setup = build_setup(T, delta, k, L_min, L_max, n, market_data)
    scale = notional * setup.discount
    vanilla = float(scale * _normal_put(k, setup.log_mean, setup.total_vol))
    if method == "quadrature":
        value, survival = _quadrature_core(setup, k)
        return PriceResult(float(scale * value), 0.0, survival, vanilla, method)
    if method == "mc":
        means, survivals = [], []
        for seq in np.random.SeedSequence(seed).spawn(n_randomisations):
            sobol = qmc.Sobol(n, scramble=True, seed=np.random.default_rng(seq))
            uniforms = np.clip(sobol.random(n_paths), 1e-12, 1 - 1e-12)
            values, alive = monte_carlo_values(setup, k, ndtri(uniforms))
            means.append(values.mean()); survivals.append(alive.mean())
        std_error = np.std(means, ddof=1) / np.sqrt(n_randomisations)
        return PriceResult(float(scale * np.mean(means)), float(scale * std_error), float(np.mean(survivals)), vanilla, method)
    raise ValueError("method must be 'quadrature' or 'mc'")


if __name__ == "__main__":
    default = Path(__file__).resolve().parent.parent / "data" / "bloomberg_pull_20261130_values.xlsx"
    market = load_market_data(sys.argv[1] if len(sys.argv) > 1 else default)
    terms = dict(T=3, delta=0.25, k=1.00, L_min=0.02, L_max=0.05, n=12)
    for how in ("quadrature", "mc"):
        res = price(**terms, market_data=market, method=how)
        print(f"{how:>10}: price = {res.price:,.2f} USD  (s.e. {res.std_error:.2f}),  "
              f"survival probability = {res.survival_probability:.4%},  vanilla put = {res.vanilla_quanto_put:,.2f}")

# Quanto SX5E put with a SOFR range knock-out

Example-terms price on 30 November 2026: **USD 17,917.05** for USD 1 million notional.

## Run it

    cd code
    pip install -r requirements.txt
    python pricer.py          # headline price, a few seconds
    python run_report.py      # every figure and number in the report, about one minute

Needs Python 3.10+ and openpyxl (pandas uses it to read the workbooks).

## Data

One values-only Bloomberg workbook per valuation date: `../data/bloomberg_pull_<yyyymmdd>_values.xlsx`.
The valuation date, history start and option expiry are read from the `USD EUR` sheet, so nothing in the code
is tied to a date. Cell comments in each workbook give the Bloomberg formula behind every block.
The pricer reads nothing else from `../data`.

## Price other terms or dates

    from dataclasses import replace
    from pricer import load_market_data, price

    md = load_market_data("../data/bloomberg_pull_20261130_values.xlsx")
    price(T=3, delta=0.25, k=1.00, L_min=0.02, L_max=0.05, n=12, market_data=md)
    price(T=2, delta=0.25, k=0.90, L_min=0.02, L_max=0.06, n=8,  market_data=md)            # other terms
    price(3, 0.25, 1.0, 0.02, 0.05, 12, replace(md, rho_equity_rate=0.0))                   # bump an input
    price(3, 0.25, 1.0, 0.02, 0.05, 12, md, method="mc")                                    # Monte Carlo
    price(3, 0.25, 1.0, 0.02, 0.05, 12, load_market_data("../data/bloomberg_pull_20261123_values.xlsx"))

`n * delta` must equal `T`. The equity volatility comes from one option expiry (Dec 2029 here) and the rate
model is calibrated to expiries up to 3Y, so prices for T far from 3 years are extrapolations.

## Known limits

- Business days skip weekends only; there is no US holiday calendar.
- The workbook layout (sheet names, labels in `USD EUR` and `OVDV_check`, column headers) is what
  `read_bloomberg_workbook` expects; rename a sheet or label and loading fails with a KeyError naming it.

## Files

| File | Purpose |
|---|---|
| `pricer.py` | workbook reader, curve, calibration and the single pricing function `price(...)` |
| `pricing_notebook.ipynb` | how to use the module: loading, pricing, scenarios, other dates; executed |
| `run_report.py` | validation, sensitivities, figures -> `../figures`, `../results/results.json` |

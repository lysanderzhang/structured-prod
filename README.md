# IEOR 4735 Final Project: Quanto SX5E Put with SOFR Range Knock-Out

Price on 30 November 2026 for the example terms (N = USD 1m, T = 3, Δ = 0.25, k = 1, L_min = 2%, L_max = 5%, n = 12):
**USD 17,917.05**.

| Folder | Contents |
|---|---|
| `report/` | `main.pdf` (the report) and its source `main.tex`; figures are read from `../figures` |
| `code/` | `pricer.py` with `price(T, delta, k, L_min, L_max, n, market_data)`, and a usage notebook `pricer.ipynb`; see `code/README.md` |
| `data/` | not in this repo (Bloomberg licence); place `bloomberg_pull_<yyyymmdd>_values.xlsx` files here to run the code |
| `figures/` | figures used in the report |

To reproduce:

    cd code
    pip install -r requirements.txt
    python pricer.py

The code expects `data/bloomberg_pull_20261130_values.xlsx`. The workbooks are Bloomberg data (Bloomberg L.P., accessed via
Columbia Business School library), licensed for course use only, so they are submitted with the course upload and
not published here.

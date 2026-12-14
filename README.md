# Dengue–Chikungunya Co-infection Model: Reproducibility Code

This repository contains the Python script used for the numerical analyses of the reduced seven-dimensional (7D) Dengue–Chikungunya co-infection model with dengue vaccination, together with comparisons involving the aligned and source-faithful 15D models.

## Files

- `coexistence_analysis.py` — main script for the numerical experiments and figures reported in the manuscript.
- `requirements.txt` — required Python packages.

## Requirements

- Python 3
- NumPy
- SciPy
- Matplotlib

Install the required packages with:

```bash
python -m pip install -r requirements.txt
```

The optional symbolic calculation in the bifurcation analysis requires SymPy. Install it separately if you want to run that optional calculation:

```bash
python -m pip install sympy
```

## Running the code

Run all analysis parts:

```bash
python coexistence_analysis.py
```

Run one analysis part by specifying `--part`:

```bash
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
```

Save generated tables and figures in a separate directory:

```bash
python coexistence_analysis.py --outdir results
```

To display figures while running a selected part:

```bash
python coexistence_analysis.py --part continuation --show
```

The optional symbolic calculation can be enabled with:

```bash
python coexistence_analysis.py --part bifurcation --symbolic
```

## Numerical implementation

The script contains the model parameter values, initial conditions, numerical procedures, and solver configurations used in the computations. Numerical integration is performed with SciPy's `solve_ivp`; nonlinear systems and root-finding calculations use SciPy optimization routines, including `fsolve`, `brentq`, and `least_squares`.

Solver methods, tolerances, integration intervals, and other settings are specified in the relevant sections of the source code because they differ between experiments. The script writes numerical tables in CSV format and figures in PDF and PNG formats.

Some analyses involve numerical searches over specified parameter grids. Their results should be interpreted as numerical findings over the tested ranges, not as general mathematical proofs beyond those ranges.

## Reproducibility note

The numerical results are generated from the parameter values and modelling assumptions encoded in the script. The code is provided to support inspection and reproduction of the reported numerical experiments. Small differences may occur with different Python, NumPy, SciPy, Matplotlib versions, or computational environments.

# ChemEco-Py

> A lightweight Python toolkit for chemical process evaluation — reactor sizing, economic analysis, and process-network optimization, with **no commercial dependencies**.

[![Python](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Dependencies](https://img.shields.io/badge/deps-numpy%20%7C%20scipy-orange.svg)](requirements.txt)

---

## What is ChemEco-Py?

A lightweight Python toolkit designed for chemical process evaluation. It provides
essential modules for **reactor sizing** (Plug Flow Reactors and Continuous Stirred
Tank Reactors) and includes robust calculators for **economic metrics** like Return on
Investment (ROI) and Present Value Ratio (PVR) based on the **Turton methodology**, plus
a **Mixed-Integer Linear Programming (MILP)** solver for process-network synthesis.

## Why we built this

Commercial process simulators and optimization solvers (e.g. UniSim, GAMS) are incredibly
powerful but prohibitively expensive for students, independent researchers, and small-scale
labs. This project democratizes chemical engineering analysis by providing a free,
accessible Python alternative for MILP process-network optimization and preliminary
economic evaluations. The entire toolkit runs on `numpy` and `scipy` alone — the MILP
solver uses the open-source [HiGHS](https://highs.dev/) engine bundled with SciPy, so there
is nothing to license and nothing to install beyond two ubiquitous scientific packages.

## Who is it for?

Chemical engineering undergraduate students, academic researchers, and process engineers
looking for quick, reliable, and accessible simulation and economic-evaluation tools.

---

## Features

| Module | What it does |
| --- | --- |
| `chemeco.reactors` | CSTR & PFR sizing (volume, space time) for power-law or custom rate laws; Arrhenius rate constants; CSTR-vs-PFR comparison. |
| `chemeco.economics` | NPV, Present Value Ratio (PVR), DCFROR/IRR, ROI/ROROI, payback period, CEPCI cost escalation, six-tenths capacity scaling, straight-line & MACRS depreciation, and a full after-tax cash-flow project model. |
| `chemeco.optimization` | MILP process-network / superstructure synthesis: choose which candidate units to build and at what throughput to minimize cost or maximize profit, subject to demand, raw-material supply, and capacity constraints. |

---

## Installation

```bash
git clone https://github.com/<your-username>/chemeco-py.git
cd chemeco-py
pip install -e .
```

This installs `numpy` and `scipy` if they are not already present. Python 3.9 or newer is
required.

---

## Quick start

### 1. Reactor sizing

```python
from chemeco.reactors import CSTR, PFR, arrhenius

k = arrhenius(pre_exponential=1.0e10, activation_energy=72_000, temperature=350)  # 1/s

cstr = CSTR(k=k, order=1)
pfr  = PFR(k=k, order=1)

C_A0, F_A0, X = 2.0, 0.10, 0.85   # mol/m^3, mol/s, fractional conversion

print(cstr.volume(F_A0, C_A0, X))   # m^3 needed in a CSTR
print(pfr.volume(F_A0, C_A0, X))    # m^3 needed in a PFR (smaller!)
```

Custom (non-power-law) kinetics are supported by passing a `rate_law` callable:

```python
# Langmuir–Hinshelwood: -r_A = k*C_A / (1 + K*C_A)
pfr = PFR(rate_law=lambda C: k * C / (1 + 0.5 * C))
pfr.space_time(C_A0=2.0, X=0.85)
```

### 2. Economic evaluation (Turton methodology)

```python
from chemeco.economics import ProjectCashFlow, macrs_depreciation, cepci_adjust

fci = cepci_adjust(80.0, cepci_base=500, cepci_target=800)   # escalate $80MM to today

project = ProjectCashFlow(
    fixed_capital=fci,
    working_capital=0.15 * fci,
    revenue=90.0,                 # $MM/yr
    manufacturing_cost=55.0,      # $MM/yr (excludes depreciation)
    tax_rate=0.25,
    project_life=10,
    discount_rate=0.12,
    depreciation=macrs_depreciation(fci, recovery_period=7),
)

print(project.summary())
# {'NPV': ..., 'PVR': ..., 'DCFROR': ..., 'ROI': ...,
#  'payback_years': ..., 'discounted_payback_years': ...}
```

The individual metrics are also available as standalone functions that operate on any
cash-flow stream:

```python
from chemeco.economics import net_present_value, present_value_ratio

cash_flows = [-1000, 300, 400, 500, 300]
net_present_value(cash_flows, 0.10)
present_value_ratio(cash_flows, 0.10)   # > 1 means "accept"
```

### 3. MILP process-network optimization

```python
from chemeco.optimization import ProcessNetwork

net = ProcessNetwork(sense="minimize")

net.add_process("Catalytic", fixed_cost=120, variable_cost=0.8, capacity=80,
                produces={"P": 1.0}, consumes={"R1": 1.2})
net.add_process("Thermal",   fixed_cost=60,  variable_cost=1.5, capacity=80,
                produces={"P": 1.0}, consumes={"R2": 1.0})

net.set_demand("P", 100)     # must produce 100 units of P
net.set_supply("R1", 90)     # limited raw materials
net.set_supply("R2", 70)

result = net.solve()
print(result)                # which units are built, and their throughputs
print(result.objective)      # minimum total cost
```

Set `sense="maximize"` and `set_price(product, price)` to maximize profit instead of
minimizing cost.

---

## Examples

Runnable scripts live in [`examples/`](examples/):

```bash
python examples/01_reactor_sizing.py
python examples/02_economic_evaluation.py
python examples/03_milp_optimization.py
```

---

## Running the tests

```bash
pip install pytest
pytest
```

---

## Method references

- **Reactor design:** H. S. Fogler, *Elements of Chemical Reaction Engineering*.
- **Economics:** R. Turton et al., *Analysis, Synthesis, and Design of Chemical Processes* —
  for the definitions of PVR, DCFROR, ROROI, the CEPCI cost index, and the after-tax
  cash-flow convention used in `ProjectCashFlow`.
- **MILP / process synthesis:** L. T. Biegler, I. E. Grossmann, A. W. Westerberg,
  *Systematic Methods of Chemical Process Design*.

> **Disclaimer.** ChemEco-Py is intended for education and **preliminary** screening.
> It uses ideal-reactor assumptions and order-of-magnitude economic models, and is not a
> substitute for a rigorous process simulator or a detailed engineering cost estimate.

---

## Contributing

Issues and pull requests are welcome. Good first contributions include additional reactor
models (e.g. PFR-with-recycle, batch reactors), more cost-correlation utilities, or richer
superstructure topologies (intermediate streams, multi-product networks).

## License

Released under the [MIT License](LICENSE).

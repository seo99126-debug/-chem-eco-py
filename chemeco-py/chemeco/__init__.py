"""
ChemEco-Py
==========

A lightweight Python toolkit for chemical process evaluation:

* **Reactor sizing** -- CSTR and PFR design equations (:mod:`chemeco.reactors`)
* **Economic analysis** -- NPV, PVR, DCFROR, ROI and a full after-tax
  cash-flow model based on the Turton methodology
  (:mod:`chemeco.economics`)
* **MILP optimisation** -- process-network / superstructure synthesis
  solved with the open-source HiGHS solver (:mod:`chemeco.optimization`)

The package depends only on ``numpy`` and ``scipy`` -- no commercial
simulators or solvers required.

Quick start
-----------
>>> from chemeco.reactors import PFR
>>> tau = PFR(k=0.5, order=1).space_time(C_A0=2.0, X=0.8)
>>> print(f"{tau:.2f} s")
3.22 s

>>> from chemeco.economics import ProjectCashFlow
>>> proj = ProjectCashFlow(fixed_capital=100, working_capital=20,
...                        revenue=60, manufacturing_cost=25,
...                        tax_rate=0.30, project_life=10)
>>> proj.pvr() > 1            # a profitable project
True
"""

from __future__ import annotations

from . import economics, optimization, reactors
from .economics import (
    ProjectCashFlow,
    cepci_adjust,
    discounted_cash_flow_rate_of_return,
    net_present_value,
    payback_period,
    present_value_ratio,
    rate_of_return_on_investment,
    return_on_investment,
    six_tenths_rule,
)
from .optimization import OptimizationResult, Process, ProcessNetwork
from .reactors import CSTR, PFR, arrhenius, compare_reactors

__version__ = "0.1.0"

__all__ = [
    "__version__",
    # submodules
    "reactors",
    "economics",
    "optimization",
    # reactors
    "CSTR",
    "PFR",
    "arrhenius",
    "compare_reactors",
    # economics
    "net_present_value",
    "present_value_ratio",
    "discounted_cash_flow_rate_of_return",
    "payback_period",
    "return_on_investment",
    "rate_of_return_on_investment",
    "cepci_adjust",
    "six_tenths_rule",
    "ProjectCashFlow",
    # optimization
    "ProcessNetwork",
    "Process",
    "OptimizationResult",
]

"""
optimization.py
===============

Mixed-Integer Linear Programming (MILP) for process-network synthesis.

This module provides a small, readable modelling layer for the classic
*process superstructure* / *technology-selection* problem: given a set of
candidate process units (each with a capital "fixed" cost incurred only
if the unit is built, plus a throughput-proportional "variable" cost),
choose which units to build and how hard to run them in order to meet
product demand from limited raw materials at minimum total cost (or
maximum profit).

The optimisation is expressed as

    minimise   sum_p ( fixed_cost_p * y_p + variable_cost_p * x_p )
    subject to sum_p yield_{p,prod}   * x_p  >= demand_prod      (all products)
               sum_p consume_{p,raw}  * x_p  <= supply_raw       (all raws)
               0 <= x_p <= capacity_p * y_p                      (link/cap)
               y_p in {0, 1}                                     (build or not)

where ``x_p`` is the (continuous) throughput of unit ``p`` and ``y_p`` is
the binary build decision.

The model is solved with :func:`scipy.optimize.milp`, which wraps the
open-source HiGHS solver -- so there are **no commercial dependencies**,
in keeping with the goals of ChemEco-Py.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

__all__ = ["Process", "ProcessNetwork", "OptimizationResult"]


@dataclass
class Process:
    """A single candidate process unit in the superstructure.

    Parameters
    ----------
    name : str
        Unique identifier for the unit.
    fixed_cost : float
        Cost incurred only if the unit is selected (capital / annualised
        fixed cost). Applied to the binary variable.
    variable_cost : float
        Cost per unit of throughput (operating cost). Applied to the
        continuous throughput variable.
    capacity : float
        Maximum throughput when the unit is built. Also serves as the
        big-M linking the continuous and binary variables.
    produces : dict, optional
        Mapping ``{product_name: yield_per_unit_throughput}``.
    consumes : dict, optional
        Mapping ``{raw_material_name: amount_per_unit_throughput}``.
    """

    name: str
    fixed_cost: float = 0.0
    variable_cost: float = 0.0
    capacity: float = 1.0e6
    produces: Dict[str, float] = field(default_factory=dict)
    consumes: Dict[str, float] = field(default_factory=dict)


@dataclass
class OptimizationResult:
    """Outcome of a :class:`ProcessNetwork` solve.

    Attributes
    ----------
    status : str
        Human-readable solver status.
    success : bool
        ``True`` if an optimal solution was found.
    objective : float
        Optimal objective value (total cost, or negative profit).
    selected : dict
        ``{process_name: bool}`` -- whether each unit is built.
    throughput : dict
        ``{process_name: float}`` -- optimal throughput of each unit.
    """

    status: str
    success: bool
    objective: float
    selected: Dict[str, bool]
    throughput: Dict[str, float]

    def __str__(self) -> str:  # pragma: no cover - cosmetic
        lines = [f"OptimizationResult(success={self.success}, "
                 f"objective={self.objective:.4g})", f"  status: {self.status}"]
        if self.success:
            built = [n for n, b in self.selected.items() if b]
            lines.append(f"  units built: {built if built else 'none'}")
            for name, flow in self.throughput.items():
                if flow > 1e-9:
                    lines.append(f"    {name}: throughput = {flow:.4g}")
        return "\n".join(lines)


class ProcessNetwork:
    """Build and solve a process-network MILP.

    Examples
    --------
    >>> net = ProcessNetwork(sense="minimize")
    >>> _ = net.add_process("A", fixed_cost=100, variable_cost=2,
    ...                     capacity=50, produces={"P": 1.0})
    >>> _ = net.add_process("B", fixed_cost=40, variable_cost=5,
    ...                     capacity=50, produces={"P": 1.0})
    >>> _ = net.set_demand("P", 30)
    >>> result = net.solve()
    >>> result.success
    True
    """

    def __init__(self, name: str = "process_network",
                 sense: str = "minimize") -> None:
        if sense not in ("minimize", "maximize"):
            raise ValueError("sense must be 'minimize' or 'maximize'")
        self.name = name
        self.sense = sense
        self._processes: "Dict[str, Process]" = {}
        self._demand: Dict[str, float] = {}
        self._supply: Dict[str, float] = {}
        self._revenue: Dict[str, float] = {}  # price per unit of a product

    # -- model construction --------------------------------------------- #
    def add_process(self, name: str, **kwargs) -> "ProcessNetwork":
        """Add a candidate unit. Accepts the fields of :class:`Process`."""
        if name in self._processes:
            raise ValueError(f"duplicate process name: {name!r}")
        self._processes[name] = Process(name=name, **kwargs)
        return self

    def set_demand(self, product: str, amount: float) -> "ProcessNetwork":
        """Require at least ``amount`` of ``product`` to be produced."""
        self._demand[product] = amount
        return self

    def set_supply(self, raw_material: str, amount: float) -> "ProcessNetwork":
        """Limit available ``raw_material`` to ``amount``."""
        self._supply[raw_material] = amount
        return self

    def set_price(self, product: str, price: float) -> "ProcessNetwork":
        """Set a sales price for ``product`` (used when maximising profit)."""
        self._revenue[product] = price
        return self

    # -- solve ----------------------------------------------------------- #
    def solve(self) -> OptimizationResult:
        """Assemble and solve the MILP, returning an OptimizationResult."""
        if not self._processes:
            raise ValueError("no processes have been added to the network")

        names = list(self._processes)
        procs = [self._processes[n] for n in names]
        n = len(procs)

        # Decision vector: [x_0..x_{n-1}  (throughput), y_0..y_{n-1} (binary)]
        # Objective coefficients.
        c = np.zeros(2 * n)
        for j, p in enumerate(procs):
            c[j] = p.variable_cost            # variable cost on throughput
            c[n + j] = p.fixed_cost           # fixed cost on build decision

        # milp() always minimises. To maximise profit we instead minimise
        # (cost - revenue): subtract each unit's per-throughput revenue from
        # its variable-cost coefficient. The reported objective is negated
        # back to a profit at the end.
        if self.sense == "maximize":
            for j, p in enumerate(procs):
                unit_revenue = sum(
                    self._revenue.get(prod, 0.0) * yld
                    for prod, yld in p.produces.items()
                )
                c[j] -= unit_revenue

        constraints: List[LinearConstraint] = []

        # Demand constraints: sum_p yield * x_p >= demand  ->  -sum <= -demand
        for product, required in self._demand.items():
            row = np.zeros(2 * n)
            for j, p in enumerate(procs):
                row[j] = p.produces.get(product, 0.0)
            constraints.append(LinearConstraint(row, lb=required, ub=np.inf))

        # Supply constraints: sum_p consume * x_p <= supply
        for raw, available in self._supply.items():
            row = np.zeros(2 * n)
            for j, p in enumerate(procs):
                row[j] = p.consumes.get(raw, 0.0)
            constraints.append(LinearConstraint(row, lb=-np.inf, ub=available))

        # Linking constraints: x_p - capacity_p * y_p <= 0
        for j, p in enumerate(procs):
            row = np.zeros(2 * n)
            row[j] = 1.0
            row[n + j] = -p.capacity
            constraints.append(LinearConstraint(row, lb=-np.inf, ub=0.0))

        # Variable bounds: 0 <= x_p, 0 <= y_p <= 1.
        lower = np.zeros(2 * n)
        upper = np.concatenate([
            np.array([p.capacity for p in procs], dtype=float),  # x upper
            np.ones(n),                                          # y upper
        ])
        bounds = Bounds(lower, upper)

        # Integrality: throughputs continuous (0), build decisions binary (1).
        integrality = np.concatenate([np.zeros(n), np.ones(n)])

        res = milp(c=c, constraints=constraints, integrality=integrality,
                   bounds=bounds)

        if not res.success or res.x is None:
            return OptimizationResult(
                status=res.message, success=False, objective=float("nan"),
                selected={}, throughput={},
            )

        x = res.x
        throughput = {names[j]: float(x[j]) for j in range(n)}
        selected = {names[j]: bool(round(x[n + j])) for j in range(n)}

        # Report the *natural* objective (cost for minimise, profit for
        # maximise) rather than the internal minimised value.
        objective = float(res.fun)
        if self.sense == "maximize":
            objective = -objective  # profit = -(minimised cost - revenue)

        return OptimizationResult(
            status=res.message, success=True, objective=objective,
            selected=selected, throughput=throughput,
        )

"""
economics.py
============

Profitability analysis for ChemEco-Py, following Turton et al.,
*Analysis, Synthesis, and Design of Chemical Processes*.

The module is split into three layers:

1. **Cash-flow metrics** -- pure functions that operate on a stream of
   yearly cash flows: :func:`net_present_value`, :func:`present_value_ratio`,
   :func:`discounted_cash_flow_rate_of_return`, :func:`payback_period`,
   and :func:`return_on_investment`.

2. **Capital-cost helpers** -- :func:`cepci_adjust` (escalate cost to a
   different year) and :func:`six_tenths_rule` (scale cost with capacity).

3. **Project model** -- the :class:`ProjectCashFlow` class builds a full
   after-tax discounted-cash-flow table from high-level project inputs
   (fixed capital, working capital, revenue, manufacturing cost, tax
   rate, depreciation schedule, project life) and exposes the metrics
   above as convenience methods.

Sign convention: cash flows are positive for income and negative for
expenditure. The first element of a cash-flow stream is year 0.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Union

import numpy as np
from scipy.optimize import brentq

__all__ = [
    "net_present_value",
    "present_value_ratio",
    "discounted_cash_flow_rate_of_return",
    "payback_period",
    "return_on_investment",
    "rate_of_return_on_investment",
    "cepci_adjust",
    "six_tenths_rule",
    "straight_line_depreciation",
    "macrs_depreciation",
    "ProjectCashFlow",
]


# --------------------------------------------------------------------------- #
# 1. Cash-flow metrics
# --------------------------------------------------------------------------- #
def net_present_value(cash_flows: Sequence[float], discount_rate: float) -> float:
    """Net Present Value of a yearly cash-flow stream.

    ``NPV = sum_t CF_t / (1 + i)**t`` for ``t = 0, 1, ..., N``.

    Parameters
    ----------
    cash_flows : sequence of float
        Cash flow in each year, starting at year 0.
    discount_rate : float
        Effective annual discount rate (e.g. ``0.10`` for 10 %).

    Returns
    -------
    float
        The net present value, in the same currency as ``cash_flows``.
    """
    cf = np.asarray(cash_flows, dtype=float)
    t = np.arange(cf.size)
    return float(np.sum(cf / (1.0 + discount_rate) ** t))


def present_value_ratio(cash_flows: Sequence[float], discount_rate: float) -> float:
    """Turton's Present Value Ratio (PVR).

    ``PVR = PV(positive cash flows) / |PV(negative cash flows)|``

    Interpretation:

    * ``PVR > 1`` -- the project earns more than the discount rate (accept)
    * ``PVR = 1`` -- the project earns exactly the discount rate
    * ``PVR < 1`` -- the project earns less than the discount rate (reject)

    Returns ``inf`` if there are no negative (discounted) cash flows.
    """
    cf = np.asarray(cash_flows, dtype=float)
    t = np.arange(cf.size)
    discounted = cf / (1.0 + discount_rate) ** t
    pv_positive = discounted[discounted > 0].sum()
    pv_negative = -discounted[discounted < 0].sum()
    if pv_negative == 0:
        return float("inf")
    return float(pv_positive / pv_negative)


def discounted_cash_flow_rate_of_return(
    cash_flows: Sequence[float],
    bracket: tuple = (-0.9999, 10.0),
) -> float:
    """Discounted Cash Flow Rate of Return (DCFROR), a.k.a. the IRR.

    This is the discount rate at which the NPV equals zero, found by a
    bracketed root search.

    Parameters
    ----------
    cash_flows : sequence of float
        Yearly cash-flow stream. Must contain at least one sign change.
    bracket : tuple, optional
        ``(low, high)`` rates that bracket the root.

    Returns
    -------
    float
        The internal rate of return as a decimal fraction.

    Raises
    ------
    ValueError
        If no rate in ``bracket`` produces a zero NPV (e.g. the cash
        flows never change sign).
    """
    cf = np.asarray(cash_flows, dtype=float)
    if np.all(cf >= 0) or np.all(cf <= 0):
        raise ValueError("cash flows must change sign for a DCFROR to exist")

    def npv_at(rate: float) -> float:
        return net_present_value(cf, rate)

    f_low, f_high = npv_at(bracket[0]), npv_at(bracket[1])
    if np.sign(f_low) == np.sign(f_high):
        raise ValueError(
            "DCFROR not found in the given bracket; widen `bracket` or "
            "check the cash-flow pattern"
        )
    return float(brentq(npv_at, bracket[0], bracket[1]))


def payback_period(
    cash_flows: Sequence[float],
    discount_rate: float = 0.0,
) -> Optional[float]:
    """Payback period in years (discounted if a rate is supplied).

    Returns the (possibly fractional) year at which cumulative cash flow
    first becomes non-negative, using linear interpolation within the
    crossover year. Returns ``None`` if the project never pays back.

    With ``discount_rate=0`` (default) this is the simple payback period;
    with a positive rate it is the discounted payback period.
    """
    cf = np.asarray(cash_flows, dtype=float)
    t = np.arange(cf.size)
    flows = cf / (1.0 + discount_rate) ** t if discount_rate else cf
    cumulative = np.cumsum(flows)

    for i in range(1, cumulative.size):
        if cumulative[i] >= 0 and cumulative[i - 1] < 0:
            span = cumulative[i] - cumulative[i - 1]
            fraction = -cumulative[i - 1] / span if span != 0 else 0.0
            return float((i - 1) + fraction)
    return None


def return_on_investment(annual_net_profit: float,
                         total_investment: float) -> float:
    """Simple Return on Investment as a decimal fraction.

    ``ROI = annual net profit / total investment``
    """
    if total_investment <= 0:
        raise ValueError("total_investment must be positive")
    return annual_net_profit / total_investment


def rate_of_return_on_investment(
    annual_net_profits: Sequence[float],
    fixed_capital_investment: float,
) -> float:
    """Turton's Rate of Return on Investment (ROROI).

    ``ROROI = average annual net profit / fixed capital investment``

    The average is taken over the operating years supplied in
    ``annual_net_profits``. Fixed capital investment excludes land.
    """
    if fixed_capital_investment <= 0:
        raise ValueError("fixed_capital_investment must be positive")
    profits = np.asarray(annual_net_profits, dtype=float)
    return float(profits.mean() / fixed_capital_investment)


# --------------------------------------------------------------------------- #
# 2. Capital-cost helpers
# --------------------------------------------------------------------------- #
def cepci_adjust(cost: float, cepci_base: float, cepci_target: float) -> float:
    """Escalate a capital cost to a different year using the CEPCI.

    ``cost_target = cost_base * (CEPCI_target / CEPCI_base)``

    The Chemical Engineering Plant Cost Index (CEPCI) is published
    monthly by *Chemical Engineering* magazine.
    """
    if cepci_base <= 0:
        raise ValueError("cepci_base must be positive")
    return cost * (cepci_target / cepci_base)


def six_tenths_rule(cost_known: float, capacity_known: float,
                    capacity_new: float, exponent: float = 0.6) -> float:
    """Scale equipment cost with capacity (the "six-tenths" rule).

    ``cost_new = cost_known * (capacity_new / capacity_known) ** n``

    The default exponent ``n = 0.6`` is the classic average; use a
    component-specific value when one is available.
    """
    if capacity_known <= 0:
        raise ValueError("capacity_known must be positive")
    return cost_known * (capacity_new / capacity_known) ** exponent


# --------------------------------------------------------------------------- #
# 3. Depreciation schedules
# --------------------------------------------------------------------------- #
def straight_line_depreciation(fixed_capital: float, life: int,
                               salvage: float = 0.0) -> List[float]:
    """Straight-line depreciation schedule.

    ``d = (FCI - salvage) / life`` for each of ``life`` years.
    """
    if life <= 0:
        raise ValueError("life must be a positive integer")
    annual = (fixed_capital - salvage) / life
    return [annual] * life


# IRS MACRS GDS percentages (half-year convention), as decimal fractions.
_MACRS_TABLES = {
    3: [0.3333, 0.4445, 0.1481, 0.0741],
    5: [0.2000, 0.3200, 0.1920, 0.1152, 0.1152, 0.0576],
    7: [0.1429, 0.2449, 0.1749, 0.1249, 0.0893, 0.0892, 0.0893, 0.0446],
    10: [0.1000, 0.1800, 0.1440, 0.1152, 0.0922, 0.0737,
         0.0655, 0.0655, 0.0656, 0.0655, 0.0328],
}


def macrs_depreciation(fixed_capital: float, recovery_period: int) -> List[float]:
    """MACRS depreciation schedule (US tax accounting).

    Parameters
    ----------
    fixed_capital : float
        Depreciable basis (MACRS ignores salvage value).
    recovery_period : int
        One of ``3``, ``5``, ``7`` or ``10`` years.

    Returns
    -------
    list of float
        Yearly depreciation amounts (length = recovery_period + 1, due to
        the half-year convention).
    """
    if recovery_period not in _MACRS_TABLES:
        raise ValueError(
            f"recovery_period must be one of {sorted(_MACRS_TABLES)}"
        )
    return [fixed_capital * frac for frac in _MACRS_TABLES[recovery_period]]


# --------------------------------------------------------------------------- #
# 4. Full project cash-flow model
# --------------------------------------------------------------------------- #
@dataclass
class ProjectCashFlow:
    """After-tax discounted-cash-flow model of a chemical process project.

    The model follows the standard Turton convention:

    * Fixed capital investment (FCI) is spent during construction
      (year 0 .. ``construction_years - 1``), split evenly by default.
    * Working capital is invested at start-up and recovered at the end.
    * During each operating year the after-tax cash flow is

          ATCF = (R - COM_d - d) * (1 - t) + d

      where ``R`` is revenue, ``COM_d`` is the cost of manufacture
      excluding depreciation, ``d`` is the annual depreciation, and
      ``t`` is the tax rate.
    * Salvage value (if any) is recovered in the final year.

    Parameters
    ----------
    fixed_capital : float
        Total fixed capital investment (FCI), a positive number.
    working_capital : float
        Working capital, a positive number.
    revenue : float
        Annual sales revenue during operation.
    manufacturing_cost : float
        Annual cost of manufacture *excluding* depreciation (``COM_d``).
    tax_rate : float
        Combined income-tax rate as a decimal fraction.
    project_life : int
        Number of operating years (after construction).
    discount_rate : float, optional
        Discount rate for present-value metrics. Default ``0.10``.
    construction_years : int, optional
        Years over which the FCI is spent. Default ``1``.
    depreciation : sequence of float, optional
        Per-year depreciation during operation. If omitted, straight-line
        over the project life (net of salvage) is used.
    salvage : float, optional
        Salvage value recovered at end of life. Default ``0``.
    """

    fixed_capital: float
    working_capital: float
    revenue: float
    manufacturing_cost: float
    tax_rate: float
    project_life: int
    discount_rate: float = 0.10
    construction_years: int = 1
    depreciation: Optional[Sequence[float]] = None
    salvage: float = 0.0

    _cash_flows: List[float] = field(default_factory=list, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.construction_years < 1:
            raise ValueError("construction_years must be at least 1")
        if self.project_life < 1:
            raise ValueError("project_life must be at least 1")
        if not (0.0 <= self.tax_rate < 1.0):
            raise ValueError("tax_rate must be in [0, 1)")
        self._build()

    # -- internal -------------------------------------------------------- #
    def _depreciation_schedule(self) -> List[float]:
        if self.depreciation is not None:
            sched = list(self.depreciation)
        else:
            sched = straight_line_depreciation(
                self.fixed_capital, self.project_life, self.salvage
            )
        # Pad/truncate to exactly project_life operating years.
        if len(sched) < self.project_life:
            sched = sched + [0.0] * (self.project_life - len(sched))
        return sched[: self.project_life]

    def _build(self) -> None:
        flows: List[float] = []

        # Construction phase: spread FCI evenly across the construction years
        # (years 0 .. construction_years - 1).
        fci_per_year = self.fixed_capital / self.construction_years
        for _ in range(self.construction_years):
            flows.append(-fci_per_year)

        # Working capital is invested at the end of construction, i.e. in the
        # final construction year, so that production begins the next year.
        flows[-1] -= self.working_capital
        startup_index = len(flows)  # first operating year index

        depreciation = self._depreciation_schedule()
        for year in range(self.project_life):
            d = depreciation[year]
            atcf = (self.revenue - self.manufacturing_cost - d) * (
                1.0 - self.tax_rate
            ) + d
            flows.append(atcf)

        # Recover working capital + salvage in the final operating year.
        flows[-1] += self.working_capital + self.salvage

        self._cash_flows = flows
        self._startup_index = startup_index

    # -- public API ------------------------------------------------------ #
    @property
    def cash_flows(self) -> List[float]:
        """The yearly after-tax cash-flow stream (year 0 first)."""
        return list(self._cash_flows)

    def npv(self) -> float:
        """Net present value at the project discount rate."""
        return net_present_value(self._cash_flows, self.discount_rate)

    def pvr(self) -> float:
        """Present value ratio at the project discount rate."""
        return present_value_ratio(self._cash_flows, self.discount_rate)

    def dcfror(self) -> float:
        """Discounted cash flow rate of return (IRR)."""
        return discounted_cash_flow_rate_of_return(self._cash_flows)

    def payback(self, discounted: bool = False) -> Optional[float]:
        """Payback period in years (set ``discounted=True`` to discount)."""
        rate = self.discount_rate if discounted else 0.0
        return payback_period(self._cash_flows, rate)

    def roi(self) -> float:
        """Simple ROI on total capital using average annual net profit.

        Net profit here is ``(R - COM_d - d_avg) * (1 - t)`` averaged over
        the project life, divided by total capital (FCI + working capital).
        """
        d_avg = float(np.mean(self._depreciation_schedule()))
        net_profit = (self.revenue - self.manufacturing_cost - d_avg) * (
            1.0 - self.tax_rate
        )
        total_capital = self.fixed_capital + self.working_capital
        return return_on_investment(net_profit, total_capital)

    def summary(self) -> dict:
        """Return all headline profitability metrics in one dict."""
        try:
            dcfror = self.dcfror()
        except ValueError:
            dcfror = float("nan")
        return {
            "NPV": self.npv(),
            "PVR": self.pvr(),
            "DCFROR": dcfror,
            "ROI": self.roi(),
            "payback_years": self.payback(),
            "discounted_payback_years": self.payback(discounted=True),
        }

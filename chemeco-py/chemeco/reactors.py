"""
reactors.py
===========

Ideal reactor sizing for ChemEco-Py.

This module implements the classic design equations for two ideal,
isothermal, constant-density (liquid-phase) reactors:

* ``CSTR`` -- Continuous Stirred Tank Reactor
* ``PFR``  -- Plug Flow Reactor

Design equations follow Fogler, *Elements of Chemical Reaction
Engineering*:

    CSTR :  V = F_A0 * X / (-r_A)|_exit
    PFR  :  V = F_A0 * integral_0^X dX / (-r_A)

For a power-law rate ``-r_A = k * C_A**n`` with ``C_A = C_A0 * (1 - X)``
(constant volumetric flow), both reactors have closed-form solutions for
common reaction orders; the PFR also supports arbitrary user-supplied
rate laws through numerical integration.

All quantities are in coherent SI-like units. Pick a consistent set,
e.g.:

    k       reaction-rate constant (units depend on the order)
    C_A0    mol/m**3   inlet concentration of the limiting reactant A
    v0      m**3/s     inlet volumetric flow rate
    F_A0    mol/s      inlet molar flow rate of A (= v0 * C_A0)
    V       m**3       reactor volume
    tau     s          space time (= V / v0)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
from scipy.integrate import quad

__all__ = [
    "arrhenius",
    "CSTR",
    "PFR",
    "compare_reactors",
]

R_GAS = 8.314462618  # J / (mol K) -- universal gas constant


def arrhenius(pre_exponential: float, activation_energy: float,
              temperature: float, R: float = R_GAS) -> float:
    """Arrhenius rate constant ``k = A * exp(-Ea / (R * T))``.

    Parameters
    ----------
    pre_exponential : float
        Pre-exponential (frequency) factor ``A`` (same units as ``k``).
    activation_energy : float
        Activation energy ``Ea`` in J/mol.
    temperature : float
        Absolute temperature ``T`` in K.
    R : float, optional
        Gas constant, J/(mol K). Defaults to the universal value.

    Returns
    -------
    float
        Rate constant ``k``.
    """
    if temperature <= 0:
        raise ValueError("temperature must be a positive absolute value (K)")
    return pre_exponential * np.exp(-activation_energy / (R * temperature))


def _validate_conversion(X: float) -> None:
    if not (0.0 < X < 1.0):
        raise ValueError("conversion X must lie strictly between 0 and 1")


@dataclass
class _PowerLawReactor:
    """Shared state for power-law ideal reactors.

    Parameters
    ----------
    k : float
        Reaction-rate constant.
    order : float, optional
        Reaction order ``n`` in ``-r_A = k * C_A**n``. Default ``1``.
    rate_law : callable, optional
        Custom rate law ``f(C_A) -> -r_A``. If provided it overrides
        ``order`` and ``k`` is ignored. Must be positive for
        ``0 <= C_A <= C_A0``.
    """

    k: float = 1.0
    order: float = 1.0
    rate_law: Optional[Callable[[float], float]] = None

    def rate(self, concentration: float) -> float:
        """Reaction rate ``-r_A`` evaluated at a given concentration."""
        if self.rate_law is not None:
            return float(self.rate_law(concentration))
        if self.k <= 0:
            raise ValueError("rate constant k must be positive")
        return self.k * concentration ** self.order


class CSTR(_PowerLawReactor):
    """Continuous Stirred Tank Reactor (perfectly mixed).

    The reactor is assumed isothermal with constant volumetric flow.
    The reaction rate is evaluated at the *exit* (i.e. tank) condition,
    which is the defining feature of an ideal CSTR.

    Examples
    --------
    >>> reactor = CSTR(k=0.5, order=1)        # first order, k = 0.5 1/s
    >>> round(reactor.space_time(C_A0=2.0, X=0.8), 3)
    8.0
    """

    def volume(self, F_A0: float, C_A0: float, X: float) -> float:
        """Reactor volume required to reach conversion ``X``.

        ``V = F_A0 * X / (-r_A)|_exit``
        """
        _validate_conversion(X)
        C_exit = C_A0 * (1.0 - X)
        rate_exit = self.rate(C_exit)
        if rate_exit <= 0:
            raise ValueError("exit reaction rate is non-positive; check inputs")
        return float(F_A0 * X / rate_exit)

    def space_time(self, C_A0: float, X: float) -> float:
        """Space time ``tau = V / v0`` (independent of throughput).

        ``tau = C_A0 * X / (-r_A)|_exit``
        """
        _validate_conversion(X)
        C_exit = C_A0 * (1.0 - X)
        rate_exit = self.rate(C_exit)
        if rate_exit <= 0:
            raise ValueError("exit reaction rate is non-positive; check inputs")
        return float(C_A0 * X / rate_exit)


class PFR(_PowerLawReactor):
    """Plug Flow Reactor (no axial mixing).

    Isothermal, constant volumetric flow. The design integral is solved
    in closed form for power-law kinetics where possible, and falls back
    to adaptive numerical quadrature for custom rate laws.

    Examples
    --------
    >>> reactor = PFR(k=0.5, order=1)
    >>> round(reactor.space_time(C_A0=2.0, X=0.8), 4)
    3.2189
    """

    def _design_integral(self, C_A0: float, X: float) -> float:
        """Evaluate ``integral_0^X dX / (-r_A)`` per unit C_A0.

        Returns ``tau / C_A0`` so callers can scale to volume or tau.
        """
        # Closed-form shortcuts for the most common power-law orders.
        if self.rate_law is None:
            if self.order == 1:
                return float(-np.log(1.0 - X) / (self.k * C_A0))
            if self.order == 0:
                return float(X / self.k)
            if self.order == 2:
                return float(X / (self.k * C_A0 ** 2 * (1.0 - X)))

        # General case: numerically integrate 1 / (-r_A) over conversion.
        def integrand(x: float) -> float:
            C_A = C_A0 * (1.0 - x)
            rate = self.rate(C_A)
            if rate <= 0:
                raise ValueError(
                    "reaction rate became non-positive during integration"
                )
            return 1.0 / rate

        value, _abserr = quad(integrand, 0.0, X, limit=200)
        return value

    def volume(self, F_A0: float, C_A0: float, X: float) -> float:
        """Reactor volume required to reach conversion ``X``.

        ``V = F_A0 * integral_0^X dX / (-r_A)``
        """
        _validate_conversion(X)
        return float(F_A0 * self._design_integral(C_A0, X))

    def space_time(self, C_A0: float, X: float) -> float:
        """Space time ``tau = V / v0`` to reach conversion ``X``.

        ``tau = C_A0 * integral_0^X dX / (-r_A)``
        """
        _validate_conversion(X)
        return float(C_A0 * self._design_integral(C_A0, X))


def compare_reactors(k: float, C_A0: float, X: float, order: float = 1.0,
                     F_A0: float = 1.0) -> dict:
    """Size a CSTR and a PFR for the same duty and compare them.

    For positive reaction orders a PFR is always at least as small as a
    CSTR for the same conversion; the returned ``volume_ratio`` makes
    that explicit.

    Parameters
    ----------
    k : float
        Rate constant.
    C_A0 : float
        Inlet concentration of A.
    X : float
        Target fractional conversion (0 < X < 1).
    order : float, optional
        Reaction order. Default ``1``.
    F_A0 : float, optional
        Inlet molar flow of A. Default ``1`` (sizes per unit feed).

    Returns
    -------
    dict
        Volumes, space times, and the CSTR/PFR volume ratio.
    """
    cstr = CSTR(k=k, order=order)
    pfr = PFR(k=k, order=order)

    v_cstr = cstr.volume(F_A0, C_A0, X)
    v_pfr = pfr.volume(F_A0, C_A0, X)

    return {
        "cstr_volume": v_cstr,
        "pfr_volume": v_pfr,
        "cstr_space_time": cstr.space_time(C_A0, X),
        "pfr_space_time": pfr.space_time(C_A0, X),
        "volume_ratio_cstr_over_pfr": v_cstr / v_pfr,
    }

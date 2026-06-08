"""
Example 1 -- Reactor sizing
===========================

Size a CSTR and a PFR for the same liquid-phase reaction and compare the
volumes required to reach a target conversion.

Run with:  python examples/01_reactor_sizing.py
"""

from chemeco.reactors import CSTR, PFR, arrhenius, compare_reactors


def main() -> None:
    # --- Reaction data (first-order, liquid phase) --------------------- #
    # A -> B,  -r_A = k * C_A
    # Rate constant from the Arrhenius expression at the reactor temperature.
    A_pre = 1.0e10        # 1/s
    Ea = 72_000.0         # J/mol
    T = 350.0             # K
    k = arrhenius(A_pre, Ea, T)

    C_A0 = 2.0            # mol/m^3, inlet concentration of A
    v0 = 0.05            # m^3/s, inlet volumetric flow
    F_A0 = v0 * C_A0      # mol/s, inlet molar flow of A
    X = 0.85              # target fractional conversion

    print(f"Rate constant k        = {k:.4f} 1/s")
    print(f"Inlet molar flow F_A0  = {F_A0:.4f} mol/s")
    print(f"Target conversion X    = {X:.0%}\n")

    cstr = CSTR(k=k, order=1)
    pfr = PFR(k=k, order=1)

    print("CSTR")
    print(f"  volume      = {cstr.volume(F_A0, C_A0, X):.4f} m^3")
    print(f"  space time  = {cstr.space_time(C_A0, X):.2f} s\n")

    print("PFR")
    print(f"  volume      = {pfr.volume(F_A0, C_A0, X):.4f} m^3")
    print(f"  space time  = {pfr.space_time(C_A0, X):.2f} s\n")

    comparison = compare_reactors(k=k, C_A0=C_A0, X=X, order=1, F_A0=F_A0)
    ratio = comparison["volume_ratio_cstr_over_pfr"]
    print(f"A CSTR needs {ratio:.2f}x the volume of a PFR for this duty.")

    # --- Custom rate law: Langmuir-Hinshelwood style ------------------- #
    # -r_A = k * C_A / (1 + K_ads * C_A)
    K_ads = 0.5
    pfr_lh = PFR(rate_law=lambda C: k * C / (1.0 + K_ads * C))
    print(f"\nPFR with adsorption-inhibited kinetics:")
    print(f"  space time  = {pfr_lh.space_time(C_A0, X):.2f} s")


if __name__ == "__main__":
    main()

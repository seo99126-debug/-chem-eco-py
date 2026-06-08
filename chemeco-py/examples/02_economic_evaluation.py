"""
Example 2 -- Economic evaluation (Turton methodology)
=====================================================

Build an after-tax discounted-cash-flow model for a small chemical
process and report the headline profitability metrics: NPV, PVR,
DCFROR, ROI and payback period.

Run with:  python examples/02_economic_evaluation.py
"""

from chemeco.economics import ProjectCashFlow, cepci_adjust, macrs_depreciation


def main() -> None:
    # --- Capital cost escalation --------------------------------------- #
    # A correlation gives a fixed capital investment of $80 MM in a year
    # when the CEPCI was 500. Escalate it to a target year (CEPCI = 800).
    fci_base = 80.0          # $MM, in the correlation's base year
    fci = cepci_adjust(fci_base, cepci_base=500, cepci_target=800)
    print(f"Escalated fixed capital investment = ${fci:.1f} MM\n")

    # --- Project economics --------------------------------------------- #
    working_capital = 0.15 * fci   # 15% of FCI is a common rule of thumb
    revenue = 90.0                 # $MM/yr
    manufacturing_cost = 55.0      # $MM/yr (excludes depreciation)
    tax_rate = 0.25
    project_life = 10              # operating years
    discount_rate = 0.12

    # Use a 7-year MACRS depreciation schedule on the FCI.
    depreciation = macrs_depreciation(fci, recovery_period=7)

    project = ProjectCashFlow(
        fixed_capital=fci,
        working_capital=working_capital,
        revenue=revenue,
        manufacturing_cost=manufacturing_cost,
        tax_rate=tax_rate,
        project_life=project_life,
        discount_rate=discount_rate,
        depreciation=depreciation,
        salvage=0.0,
    )

    # --- Cash-flow table ----------------------------------------------- #
    print("Year   Cash flow ($MM)   Cumulative ($MM)")
    cumulative = 0.0
    for year, cf in enumerate(project.cash_flows):
        cumulative += cf
        print(f"{year:>3}   {cf:>14.2f}   {cumulative:>16.2f}")

    # --- Headline metrics ---------------------------------------------- #
    summary = project.summary()
    print("\nProfitability summary")
    print(f"  NPV (@ {discount_rate:.0%})      = ${summary['NPV']:.2f} MM")
    print(f"  PVR                  = {summary['PVR']:.3f}")
    print(f"  DCFROR (IRR)         = {summary['DCFROR']:.1%}")
    print(f"  ROI                  = {summary['ROI']:.1%}")
    print(f"  Payback period       = {summary['payback_years']:.2f} yr")
    print(f"  Discounted payback   = {summary['discounted_payback_years']:.2f} yr")

    verdict = "ACCEPT" if summary["PVR"] > 1 else "REJECT"
    print(f"\n  Decision (PVR > 1?)  -> {verdict}")


if __name__ == "__main__":
    main()

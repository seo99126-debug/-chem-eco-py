"""
Example 3 -- MILP process-network optimisation
==============================================

A small process-synthesis problem: a plant must supply 100 kt/yr of a
product P. Three candidate technologies are available, each with its own
capital ("fixed") cost, operating ("variable") cost, capacity, and raw-
material requirements. Two raw materials (R1, R2) are in limited supply.

The optimiser chooses which units to build and how hard to run them so
that demand is met at minimum total annualised cost.

Run with:  python examples/03_milp_optimization.py
"""

from chemeco.optimization import ProcessNetwork


def main() -> None:
    net = ProcessNetwork(name="P_plant", sense="minimize")

    # Technology 1: cheap to run but expensive to build; uses R1.
    net.add_process(
        "Catalytic",
        fixed_cost=120.0,      # $MM, annualised
        variable_cost=0.8,     # $MM per kt of P
        capacity=80.0,         # kt/yr
        produces={"P": 1.0},
        consumes={"R1": 1.2},
    )

    # Technology 2: cheaper to build, costlier to run; uses R2.
    net.add_process(
        "Thermal",
        fixed_cost=60.0,
        variable_cost=1.5,
        capacity=80.0,
        produces={"P": 1.0},
        consumes={"R2": 1.0},
    )

    # Technology 3: flexible "swing" unit, moderate on both axes; uses R1+R2.
    net.add_process(
        "Hybrid",
        fixed_cost=90.0,
        variable_cost=1.1,
        capacity=60.0,
        produces={"P": 1.0},
        consumes={"R1": 0.5, "R2": 0.6},
    )

    # Market and supply chain.
    net.set_demand("P", 100.0)     # must produce 100 kt/yr of P
    net.set_supply("R1", 90.0)     # only 90 kt/yr of R1 available
    net.set_supply("R2", 70.0)     # only 70 kt/yr of R2 available

    result = net.solve()

    print(result)
    print()
    if result.success:
        print(f"Minimum total annualised cost = ${result.objective:.2f} MM")
        produced = sum(result.throughput.values())
        print(f"Total P produced              = {produced:.1f} kt/yr")
    else:
        print(f"No feasible solution: {result.status}")


if __name__ == "__main__":
    main()

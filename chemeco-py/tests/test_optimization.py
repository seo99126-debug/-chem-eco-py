"""Tests for chemeco.optimization."""

import pytest

from chemeco.optimization import ProcessNetwork


def test_minimize_picks_cheapest_to_meet_demand():
    # Two technologies make product P. With demand 30 and both capable of
    # 50 units, the optimiser should pick the lower total-cost option.
    #   A: fixed 100 + variable 2*30 = 160
    #   B: fixed  40 + variable 5*30 = 190
    # So A is cheaper here.
    net = ProcessNetwork(sense="minimize")
    net.add_process("A", fixed_cost=100, variable_cost=2,
                    capacity=50, produces={"P": 1.0})
    net.add_process("B", fixed_cost=40, variable_cost=5,
                    capacity=50, produces={"P": 1.0})
    net.set_demand("P", 30)

    result = net.solve()
    assert result.success
    assert result.selected["A"] is True
    assert result.selected["B"] is False
    assert result.throughput["A"] == pytest.approx(30)
    assert result.objective == pytest.approx(160)


def test_fixed_cost_can_flip_the_choice():
    # If demand is small, the unit with the smaller fixed cost wins.
    #   A: 100 + 2*5 = 110 ; B: 40 + 5*5 = 65  -> choose B
    net = ProcessNetwork(sense="minimize")
    net.add_process("A", fixed_cost=100, variable_cost=2,
                    capacity=50, produces={"P": 1.0})
    net.add_process("B", fixed_cost=40, variable_cost=5,
                    capacity=50, produces={"P": 1.0})
    net.set_demand("P", 5)

    result = net.solve()
    assert result.selected["B"] is True
    assert result.selected["A"] is False
    assert result.objective == pytest.approx(65)


def test_capacity_forces_multiple_units():
    # Demand exceeds any single unit's capacity, so both must be built.
    net = ProcessNetwork(sense="minimize")
    net.add_process("A", fixed_cost=10, variable_cost=1,
                    capacity=30, produces={"P": 1.0})
    net.add_process("B", fixed_cost=10, variable_cost=1,
                    capacity=30, produces={"P": 1.0})
    net.set_demand("P", 45)

    result = net.solve()
    assert result.success
    assert result.selected["A"] and result.selected["B"]
    total = result.throughput["A"] + result.throughput["B"]
    assert total == pytest.approx(45)


def test_supply_constraint_limits_throughput():
    # A consumes raw R; supply of R caps how much P can be made.
    net = ProcessNetwork(sense="minimize")
    net.add_process("A", fixed_cost=10, variable_cost=1, capacity=100,
                    produces={"P": 1.0}, consumes={"R": 2.0})
    net.add_process("B", fixed_cost=10, variable_cost=3, capacity=100,
                    produces={"P": 1.0})
    net.set_demand("P", 50)
    net.set_supply("R", 40)  # only enough R for 20 units via A

    result = net.solve()
    assert result.success
    # A is limited to 20 units of P (40 / 2); B must cover the remaining 30.
    assert result.throughput["A"] == pytest.approx(20)
    assert result.throughput["B"] == pytest.approx(30)


def test_maximize_profit():
    # Single unit, price 10/unit, variable cost 4/unit, fixed 50, cap 100.
    # Profit = (10 - 4) * 100 - 50 = 550 at full capacity.
    net = ProcessNetwork(sense="maximize")
    net.add_process("A", fixed_cost=50, variable_cost=4,
                    capacity=100, produces={"P": 1.0})
    net.set_price("P", 10)
    net.set_demand("P", 0)  # no minimum; run because it is profitable

    result = net.solve()
    assert result.success
    assert result.throughput["A"] == pytest.approx(100)
    assert result.objective == pytest.approx(550)


def test_empty_network_raises():
    with pytest.raises(ValueError):
        ProcessNetwork().solve()


def test_duplicate_process_raises():
    net = ProcessNetwork()
    net.add_process("A", produces={"P": 1.0})
    with pytest.raises(ValueError):
        net.add_process("A", produces={"P": 1.0})

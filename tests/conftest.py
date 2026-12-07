"""Gemeinsame Fixtures: das Winzbeispiel (die Mini-Instanz, an der jede Einheit von Hand geprüft wird, DEMO-PLAYBOOK §1b) und eine kleine Zufallsinstanz."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from zks_scenario import baue_baum, erzeuge_instanz, winzbeispiel  # noqa: E402


@pytest.fixture
def winz():
    """Winzbeispiel: T = 2, Q = 2, h = 1, b = 3, Nachfrage 0 oder 1 mit je 1/2. Handrechnung: Plan (15/16, 1/16, 13/16), Pfad-CVaR₀,₅ = 23/16."""
    return winzbeispiel(3.0, 0.5)


@pytest.fixture(scope="session")
def zufall3():
    """Zufallsinstanz mit T = 3 (40 Knoten), Lieferverzug 0, ρ = 0,5."""
    inst = erzeuge_instanz(1007, T=3, L=0, rho=0.5, cv=0.3)
    return inst, baue_baum(inst, 0)

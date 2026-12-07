"""Kriterien: CVaR gegen die Definition (Minimum über η), Randfälle, Pfadkosten gegen Handwerte (Lieferverzug 0 und 1)."""

import numpy as np
import pytest

import zks_criteria as K
import zks_scenario as S


def cvar_ueber_eta(werte, gewichte, alpha):
    """CVaR als Minimum über η von η + E[(X − η)⁺]/(1 − α); die Funktion ist stückweise linear, das Minimum liegt an einem der Werte."""
    werte, gewichte = np.asarray(werte, float), np.asarray(gewichte, float)
    return min(e + float(np.sum(gewichte * np.maximum(werte - e, 0.0))) / (1 - alpha) for e in werte)


def test_cvar_stimmt_mit_der_minimum_definition_ueber_viele_zufallsverteilungen():
    rng = np.random.default_rng(3)
    for _ in range(300):
        n = int(rng.integers(1, 12))
        werte = rng.uniform(0, 10, n)
        gew = rng.uniform(0.1, 1, n)
        gew /= gew.sum()
        alpha = float(rng.choice([0.0, 0.1, 0.5, 0.8, 0.9, 0.99]))
        assert K.cvar_diskret(werte, gew, alpha) == pytest.approx(cvar_ueber_eta(werte, gew, alpha), abs=1e-9)


def test_cvar_randfaelle_erwartungswert_maximum_anteiliger_rand():
    v, p = [1.0, 2.0, 10.0], [0.5, 0.375, 0.125]
    assert K.cvar_diskret(v, p, 0.0) == pytest.approx(0.5 * 1 + 0.375 * 2 + 0.125 * 10)    # α = 0: Erwartungswert
    assert K.cvar_diskret(v, p, 0.99) == pytest.approx(10.0)                               # Tail kleiner als die Masse des Maximums: Maximum
    assert K.cvar_diskret(v, p, 0.875) == pytest.approx(10.0)                              # Tail genau so groß wie die Masse des Maximums
    assert K.cvar_diskret(v, p, 0.75) == pytest.approx(6.0)                                # (1/8 · 10 + 1/8 · 2) / (1/4)
    assert K.cvar_diskret([4.0], [1.0], 0.9) == pytest.approx(4.0)                         # ein einziger Wert
    assert K.cvar_diskret([3.0, 3.0, 3.0], [0.2, 0.3, 0.5], 0.5) == pytest.approx(3.0)     # alle Werte gleich
    assert K.cvar_diskret([5.0, 1.0], [0.0, 1.0], 0.5) == pytest.approx(1.0)               # Gewicht 0 zählt nicht


def test_cvar_haengt_nicht_von_der_reihenfolge_der_werte_ab():
    v, p = np.array([3.0, 7.0, 7.0, 1.0]), np.array([0.2, 0.3, 0.1, 0.4])
    o = np.array([2, 0, 3, 1])
    assert K.cvar_diskret(v, p, 0.6) == pytest.approx(K.cvar_diskret(v[o], p[o], 0.6))


def test_pfadkosten_des_plans_im_winzbeispiel_von_hand(winz):
    inst, tr = winz
    x = np.array([15 / 16, 1 / 16, 13 / 16] + [np.nan] * 4)
    ye, inc, w = K.bewerte_politik(inst, tr, x, 0.0, 0.0)
    assert np.allclose(w[3:] * 16, [31, 15, 15, 15])
    assert K.kriterium(inst, tr, x, 0.0, 0.0, "pfad", 0.5) == pytest.approx(23 / 16)
    assert K.kriterium(inst, tr, x, 0.0, 0.0, "mittel", 0.5) == pytest.approx(19 / 16)
    assert K.kriterium(inst, tr, x, 0.0, 0.0, "max", 0.5) == pytest.approx(31 / 16)
    assert K.kriterium(inst, tr, x, 0.0, 0.0, "verschachtelt", 0.5) == pytest.approx(31 / 16)   # in diesem Winzbeispiel das Maximum


def test_bestandsverlauf_im_winzbeispiel_von_hand(winz):
    inst, tr = winz
    x = np.array([15 / 16, 1 / 16, 13 / 16] + [np.nan] * 4)
    ye, _, _ = K.bewerte_politik(inst, tr, x, 0.0, 0.0)
    # Knoten 1 (d1 = 0): 15/16; Knoten 2 (d1 = 1): −1/16; Blätter: 16/16, 0, 12/16 − 1/16·0..., von Hand
    assert ye[1] == pytest.approx(15 / 16) and ye[2] == pytest.approx(-1 / 16)
    assert np.allclose(ye[3:], [15 / 16 + 1 / 16, 15 / 16 + 1 / 16 - 1, -1 / 16 + 13 / 16, -1 / 16 + 13 / 16 - 1])


def test_lieferverzug_1_die_bestellung_der_wurzel_kommt_erst_in_stufe_2_an(winz):
    inst, tr = winz
    inst.L = 1
    x = np.array([1.0, 0.7, 0.2] + [np.nan] * 4)
    # p0 = 0,5 ist unterwegs: Stufe 1 bekommt p0, Stufe 2 die Wurzelbestellung; die Bestellungen x[1], x[2] kämen erst nach dem Horizont
    ye, inc, w = K.bewerte_politik(inst, tr, x, 0.0, 0.5)
    assert ye[1] == pytest.approx(0.5) and ye[2] == pytest.approx(-0.5)
    assert np.allclose(ye[3:], [1.5, 0.5, 0.5, -0.5])
    assert np.allclose(w[3:], [0.5 + 1.5, 0.5 + 0.5, 3 * 0.5 + 0.5, 3 * 0.5 + 3 * 0.5])


def test_unbekanntes_kriterium_ist_ein_fehler(winz):
    inst, tr = winz
    with pytest.raises(ValueError):
        K.kriterium(inst, tr, np.zeros(7), 0.0, 0.0, "median", 0.5)


def test_bestellkosten_gehen_in_die_pfadkosten_ein():
    inst = S.erzeuge_instanz(1007, T=2, L=0, rho=0.0, cv=0.2)
    tr = S.baue_baum(inst, 0)
    x = np.zeros(tr.n)
    x[tr.depth == tr.R] = np.nan
    x[0], x[1:4] = 1.0, 2.0
    _, inc, w = K.bewerte_politik(inst, tr, x, inst.y0, inst.p0)
    k = int(np.where(tr.depth == 2)[0][0])
    q = tr.parent[k]
    assert w[k] == pytest.approx(inc[q] + inst.c[0] * 1.0 + inc[k] + inst.c[1] * 2.0)

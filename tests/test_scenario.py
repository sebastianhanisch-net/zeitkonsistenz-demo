"""Szenario: Zufallsinstanz, Baum, Teilbaum, Winzbeispiel-Baum (Einheiten gegen Handwerte)."""

import numpy as np
import pytest

import zks_scenario as S


def test_gleicher_zufalls_seed_gleiche_instanz_und_anderer_seed_andere():
    a, b, c = S.erzeuge_instanz(1001), S.erzeuge_instanz(1001), S.erzeuge_instanz(1002)
    assert (a.T, a.L, a.rho, a.cv, a.U, a.y0) == (b.T, b.L, b.rho, b.cv, b.U, b.y0) and np.array_equal(a.mu, b.mu)
    assert (a.U, a.cv) != (c.U, c.cv)


def test_jede_einzelvariation_verschiebt_die_uebrigen_parameter_nicht():
    """Jeder Parameter verbraucht genau einen Zufallswert: T, L, ρ oder δ zu überschreiben ändert Kosten, Bestellgrenze und Anfangsbestand nicht."""
    basis = S.erzeuge_instanz(1007)
    for kw in ({"T": 4}, {"L": 1}, {"rho": 0.9}, {"cv": 0.45}):
        v = S.erzeuge_instanz(1007, **kw)
        assert v.U == basis.U and v.y0 == basis.y0 and v.p0 * 0 == 0 and np.array_equal(v.h[:1], basis.h[:1]) and np.array_equal(v.b[:1], basis.b[:1])
    assert S.erzeuge_instanz(1007, T=4).T == 4 and S.erzeuge_instanz(1007, L=1).L == 1


def test_wertebereiche_der_gezogenen_parameter_ueber_viele_seeds():
    for s in range(1001, 1201):
        i = S.erzeuge_instanz(s)
        assert i.T in (3, 4) and i.L in (0, 1) and (i.rho == 0 or 0.3 <= i.rho <= 0.9) and 0.15 <= i.cv <= 0.45
        assert 0.1 <= i.h[0] <= 0.6 and 1.0 <= i.b[0] <= 4.0 and 0.75 <= i.c.min() and i.c.max() <= 1.25 and i.U > 0


@pytest.mark.parametrize("form", [0, 1])
@pytest.mark.parametrize("T", [1, 2, 3, 4])
def test_baum_groesse_wahrscheinlichkeiten_und_struktur(form, T):
    inst = S.erzeuge_instanz(1007, T=T, L=0, rho=0.5, cv=0.3)
    tr = S.baue_baum(inst, form)
    assert tr.n == sum(3 ** s for s in range(T + 1))
    assert tr.prob[tr.depth == T].sum() == pytest.approx(1.0) and np.all(tr.parent[1:] < np.arange(1, tr.n))
    for k in range(tr.n):
        assert len(tr.ch[k]) == (3 if tr.depth[k] < T else 0)
        if tr.ch[k]:
            assert tr.prob[tr.ch[k]].sum() == pytest.approx(tr.prob[k])


def test_beide_dreipunktverteilungen_haben_gleiches_mittel_und_gleiche_varianz():
    for z, w in (S.GAUSS_HERMITE, S.GLEICHE_GEWICHTE):
        assert w.sum() == pytest.approx(1.0) and (w * z).sum() == pytest.approx(0.0, abs=1e-12) and (w * z * z).sum() == pytest.approx(1.0)
    assert not np.allclose(S.GAUSS_HERMITE[1], S.GLEICHE_GEWICHTE[1])


def test_nachfrage_am_ersten_knoten_ist_mittel_plus_streuung():
    inst = S.erzeuge_instanz(1007, T=1, L=0, rho=0.5, cv=0.3)
    tr = S.baue_baum(inst, 0)
    erwartet = [max(inst.mu[0] + inst.cv * inst.mu[0] * z, 0.0) for z in S.GAUSS_HERMITE[0]]
    assert np.allclose(tr.dem[1:4], erwartet)


def test_teilbaum_hat_bedingte_wahrscheinlichkeiten_und_die_richtige_tiefe():
    inst = S.erzeuge_instanz(1007, T=3, L=0, rho=0.5, cv=0.3)
    tr = S.baue_baum(inst)
    sub = S.teilbaum(tr, 2)                    # ein Knoten der Stufe 1
    assert sub.R == 2 and sub.n == 1 + 3 + 9 and sub.prob[0] == 1.0 and sub.prob[sub.depth == 2].sum() == pytest.approx(1.0)
    assert sub.map[0] == 2 and np.allclose(sub.dem, tr.dem[sub.map])


def test_winzbeispiel_baum_hat_sieben_knoten_und_die_pfadwahrscheinlichkeiten_von_hand():
    inst, tr = S.winzbeispiel(3.0, 0.5)
    assert tr.n == 7 and list(tr.depth) == [0, 1, 1, 2, 2, 2, 2] and np.allclose(tr.prob[3:], 0.25)
    assert (inst.T, inst.L, inst.U, inst.h[0], inst.b[0], inst.c.sum(), inst.y0) == (2, 0, 2.0, 1.0, 3.0, 0.0, 0.0)
    _, tr7 = S.winzbeispiel(3.0, 0.7)
    assert np.allclose(tr7.prob[3:], [0.09, 0.21, 0.21, 0.49]) and tr7.prob[3:].sum() == pytest.approx(1.0)

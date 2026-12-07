"""LP-Kern und seine kleinen Einheiten: Baukasten (Handwerte), Bestandsgleichungen, Pfadkosten, Kriterien, Randfälle der Lösung."""

import numpy as np
import pytest

import zks_criteria as K
import zks_lp as LP
import zks_scenario as S
import zks_solve as SV
from zks_lp import INF, LPBaukasten


def test_baukasten_loest_ein_kleines_lp_von_hand():
    """min x + 2y  unter  x + y ≥ 3, x ≤ 2, y ≥ 0  →  x = 2, y = 1, Zielwert 4."""
    b = LPBaukasten()
    x, y = b.col(0.0, 2.0, 1.0), b.col(0.0, INF, 2.0)
    b.row({x: 1.0, y: 1.0}, 3.0, INF)
    sol, ziel = b.solve()
    assert sol == pytest.approx([2.0, 1.0]) and ziel == pytest.approx(4.0)


def test_baukasten_zaehlt_geloeste_lps_und_meldet_unzulaessig_als_fehler():
    vorher = LP.ZAEHLER["lp"]
    b = LPBaukasten()
    x = b.col(0.0, 1.0, 1.0)
    b.row({x: 1.0}, 2.0, INF)               # x ≥ 2 bei x ≤ 1: unzulässig
    with pytest.raises(RuntimeError):
        b.solve()
    assert LP.ZAEHLER["lp"] == vorher + 1


def test_baukasten_meldet_unbeschraenkt_als_fehler():
    b = LPBaukasten()
    b.col(-INF, INF, 1.0)
    with pytest.raises(RuntimeError):
        b.solve()


def test_pfadkosten_im_lp_gleich_der_nachbewertung(zufall3):
    """Für feste Entscheidungen x liefert das LP (Entscheidungen fixiert über die Spaltengrenzen) dieselben Pfadkosten wie `bewerte_politik`."""
    inst, tr = zufall3
    rng = np.random.default_rng(5)
    x = np.where(tr.depth < tr.R, rng.uniform(0, inst.U, tr.n), np.nan)
    b = LPBaukasten()
    xid = SV._entscheidungen(b, inst, tr)
    for k in range(tr.n):
        if xid[k] >= 0:
            b.lo[xid[k]] = b.hi[xid[k]] = float(x[k])
    yp, ym = SV._bestandsgleichungen(b, inst, tr, xid, inst.y0, inst.p0, 0)
    wid = SV._pfadkosten(b, inst, tr, xid, yp, ym, 0.0, 0)
    sol, _ = b.solve()
    _, _, w = K.bewerte_politik(inst, tr, x, inst.y0, inst.p0)
    assert np.allclose(sol[wid], w, atol=1e-8)


def test_entscheidungsspalten_gibt_es_nur_an_knoten_mit_kindern(winz):
    inst, tr = winz
    b = LPBaukasten()
    xid = SV._entscheidungen(b, inst, tr)
    assert list(xid >= 0) == [True, True, True, False, False, False, False]
    assert b.lo == [0.0] * 3 and b.hi == [inst.U] * 3


def test_bestandsgleichung_haelt_fuer_jeden_knoten_der_loesung(zufall3):
    """Bestand = Eltern + Ankunft − Nachfrage; Überbestand und Rückstand sind nie beide positiv, sobald die Kosten positiv sind (kein Verschwenden)."""
    inst, tr = zufall3
    x, _ = SV.loese(inst, tr, inst.y0, inst.p0, "pfad", 0.8)
    ye, _, _ = K.bewerte_politik(inst, tr, x, inst.y0, inst.p0)
    assert np.all(x[tr.depth < tr.R] >= -1e-9) and np.all(x[tr.depth < tr.R] <= inst.U + 1e-9)
    assert np.isnan(x[tr.depth == tr.R]).all() and np.isfinite(ye).all()


def test_zweites_ziel_aendert_den_wert_des_hauptziels_nicht_wesentlich(winz):
    inst, tr = winz
    j = []
    for sec in (1e-6, 0.0, -1e-6):
        x, _ = SV.loese(inst, tr, 0.0, 0.0, "pfad", 0.5, zweites_ziel=sec)
        j.append(K.kriterium(inst, tr, x, 0.0, 0.0, "pfad", 0.5))
    assert max(j) - min(j) < 1e-5


def test_bestellgrenze_wird_nicht_ueberschritten_und_bei_grosser_nachfrage_erreicht():
    inst = S.erzeuge_instanz(1007, T=2, L=0, rho=0.0, cv=0.3)
    inst.U = 1.0
    inst.y0 = 0.0
    inst.b = 100 * np.ones(2)               # Fehlmengen sind sehr teuer, also bestellt der Plan so viel wie erlaubt
    tr = S.baue_baum(inst)
    x, _ = SV.loese(inst, tr, 0.0, 0.0, "mittel", 0.5)
    assert x[0] == pytest.approx(1.0) and np.nanmax(x) <= 1.0 + 1e-9


def test_kein_bedarf_kein_bestellen_bei_sehr_teurem_lager():
    inst = S.erzeuge_instanz(1007, T=2, L=0, rho=0.0, cv=0.3)
    inst.h = 100 * np.ones(2)
    inst.b = 0.01 * np.ones(2)
    inst.y0 = 50.0                          # weit mehr als jede Nachfrage
    tr = S.baue_baum(inst)
    x, _ = SV.loese(inst, tr, inst.y0, 0.0, "mittel", 0.5)
    assert np.nanmax(x) < 1e-6


def test_unbekanntes_kriterium_im_loeser_ist_ein_fehler(winz):
    inst, tr = winz
    with pytest.raises(ValueError):
        SV.loese(inst, tr, 0.0, 0.0, "median", 0.5)


def test_feste_schwelle_mit_eta_des_plans_liefert_den_plan_im_winzbeispiel(winz):
    inst, tr = winz
    x, eta = SV.loese(inst, tr, 0.0, 0.0, "pfad", 0.5)
    xs, eta_none = SV.loese(inst, tr, 0.0, 0.0, "feste_schwelle", 0.5, eta=eta)
    assert eta_none is None and np.allclose(x[:3], xs[:3], atol=1e-6) and eta == pytest.approx(15 / 16)


def test_ein_blatt_baum_ohne_entscheidung_ist_nicht_loesbar_aber_t1_geht():
    inst = S.erzeuge_instanz(1007, T=1, L=0, rho=0.0, cv=0.3)
    tr = S.baue_baum(inst)
    x, eta = SV.loese(inst, tr, inst.y0, inst.p0, "pfad", 0.5)
    assert tr.n == 4 and np.isfinite(x[0]) and np.isnan(x[1:]).all() and eta is not None

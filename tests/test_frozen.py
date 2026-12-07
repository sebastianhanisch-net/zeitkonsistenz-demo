"""Eingefrorene Messreihen: Aufbau, innere Stimmigkeit, Stichprobe gegen Neurechnung, Vergleichsfunktion des Erzeugers.

Die vollständige Prüfung (alle 450 + 120 + 120 Instanzen neu rechnen und vergleichen) ist `python tools/zks_make_tables.py --check` (einige Minuten, nicht Teil der Tests);
hier wird eine feste Stichprobe live neu gerechnet."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

import zks_constants as C
import zks_evaluation as E

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def d():
    return E.lade_eingefroren()


@pytest.fixture(scope="module")
def werkzeug():
    spec = importlib.util.spec_from_file_location("zks_make_tables", ROOT / "tools" / "zks_make_tables.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_dateiaufbau_und_schluessel(d):
    assert set(d) == {"meta", "raster", "sweep", "formen"}
    assert [r["seed"] for r in d["raster"]] == list(C.RASTER_SEEDS)
    assert {(r["seed"], r["T"]) for r in d["sweep"]} == {(s, T) for s in C.SWEEP_SEEDS for T in C.SWEEP_T}
    assert {(r["seed"], r["form"]) for r in d["formen"]} == {(s, f) for s in C.FORMEN_SEEDS for f in (0, 1)}
    for r in d["raster"]:
        assert set(r["a"]) == {str(a) for a in C.ALPHAS_RASTER} and set(r["kontrolle"]) == {"mittel", "max", "mean_opt"}
    for r in d["sweep"]:
        assert set(r["g"]) == {str(a) for a in C.SWEEP_ALPHAS}


def test_raster_parameter_sind_die_der_erzeugung(d):
    """T, L, ρ, δ im Raster sind aus dem Zufalls-Seed gezogen: neu erzeugte Instanz und gespeicherte Werte stimmen überein."""
    from zks_scenario import erzeuge_instanz
    for r in d["raster"][::37]:
        i = erzeuge_instanz(r["seed"])
        assert (r["T"], r["L"]) == (i.T, i.L) and r["rho"] == pytest.approx(i.rho, abs=1e-4) and r["cv"] == pytest.approx(i.cv, abs=1e-4)


def test_stichprobe_gegen_neurechnung_im_band(d, werkzeug):
    """Fünf Instanzen des Rasters (kleine Bäume zuerst), je ein Satz des Sweeps (T = 2 und 3) und der Verteilungsform neu gerechnet und im Band verglichen."""
    index = {r["seed"]: r for r in d["raster"]}
    kleine = [s for s in C.RASTER_SEEDS if index[s]["T"] == 3][:5]
    schlecht = []
    for s in kleine:
        neu = werkzeug.runde(E.messe_instanz_raster(s))
        schlecht += werkzeug.abweichungen(neu, index[s])
    for T in (2, 3):
        neu = werkzeug.runde(E.messe_instanz_sweep(C.SWEEP_SEEDS[0], T))
        ref = next(r for r in d["sweep"] if r["seed"] == C.SWEEP_SEEDS[0] and r["T"] == T)
        schlecht += werkzeug.abweichungen(neu, ref)
    for f in (0, 1):
        neu = werkzeug.runde(E.messe_instanz_form(C.FORMEN_SEEDS[0], f))
        ref = next(r for r in d["formen"] if r["seed"] == C.FORMEN_SEEDS[0] and r["form"] == f)
        schlecht += werkzeug.abweichungen(neu, ref)
    assert not schlecht, schlecht[:5]


def test_vergleichsfunktion_findet_abweichungen_und_toleriert_rundung(werkzeug):
    ref = {"a": [1.0, 2.0], "b": {"c": 3.0}, "n": 4, "pd": 1.0}
    assert werkzeug.abweichungen({"a": [1.0, 2.0 + 1e-9], "b": {"c": 3.0}, "n": 4, "pd": 99.0}, ref) == []         # Rundung und das nicht verglichene Feld pd
    assert werkzeug.abweichungen({"a": [1.0, 2.1], "b": {"c": 3.0}, "n": 4}, ref)
    assert werkzeug.abweichungen({"a": [1.0], "b": {"c": 3.0}, "n": 4}, ref)
    assert werkzeug.abweichungen({"a": [1.0, 2.0], "b": {"c": 3.0}, "n": 5}, ref)


def test_runde_wandelt_numpy_und_kuerzt_auf_neun_stellen(werkzeug):
    out = werkzeug.runde({"x": np.float64(1 / 3), "n": np.int64(3), "l": (np.float64(2.0), 7)})
    assert out == {"x": 0.333333333, "n": 3, "l": [2.0, 7]} and isinstance(out["n"], int)
    json.dumps(out)


def test_innere_stimmigkeit_der_felder(d):
    for r in d["raster"]:
        for a in C.ALPHAS_RASTER:
            x = r["a"][str(a)]
            assert x["opt"] > 0 and x["nopt"] > 0 and len(x["g"]) == 2 and len(x["sn"]) == 2 and len(x["dm"]) == 2
            assert x["nopt"] >= x["n_in_p"] - 1e-9 >= x["opt"] - 2e-9   # verschachtelt ≥ Pfad-CVaR derselben Politik ≥ Pfad-Optimum
            assert x["n_in_p"] >= x["opt"] - 1e-9                # der Pfad-Plan ist im Pfad-Kriterium optimal
            assert x["p_in_n"] >= x["nopt"] - 1e-9               # der verschachtelte Plan ist im verschachtelten Kriterium optimal
    for r in d["sweep"]:
        assert r["kleinste_blatt"] == pytest.approx((1 / 6) ** r["T"], rel=1e-6) and r["nodes"] == sum(3 ** s for s in range(r["T"] + 1))


def test_statistik_luecken_randfaelle():
    assert E.statistik_luecken([])["n"] == 0 and E.statistik_luecken([])["betroffen"] == 0
    s = E.statistik_luecken([0.0, 1e-6, 0.02, 0.06])
    assert (s["n"], s["betroffen"], s["ueber1"], s["ueber5"]) == (4, 2, 2, 1) and s["max"] == pytest.approx(6.0) and s["median"] == pytest.approx(4.0)
    assert E.statistik_luecken([0.0, 0.0])["median"] is None                  # keine betroffenen: kein Median
    assert E.statistik_luecken([2e-6])["betroffen"] == 1                       # knapp über der Schwelle zählt, genau auf der Schwelle nicht


def test_raster_luecken_filter_und_minimum_beider_aufloesungen(d):
    alle = E.raster_luecken(d, 0.9)
    assert len(alle) == 450 and len(E.raster_luecken(d, 0.9, T=3)) == 225 and len(E.raster_luecken(d, 0.9, L=1)) == 213
    assert len(E.raster_luecken(d, 0.9, rho_null=True)) == 232 and len(E.raster_luecken(d, 0.9, T=4, L=0, rho_null=False)) == sum(
        r["T"] == 4 and r["L"] == 0 and r["rho"] > 0 for r in d["raster"])
    assert all(a == min(r["a"]["0.9"]["g"]) for a, r in zip(alle, d["raster"]))

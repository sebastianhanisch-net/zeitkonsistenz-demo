"""Jede Zahl aus README und App-Text wird hier nachgerechnet.

Zwei Quellen: die eingefrorenen Messreihen (`data/zks_frozen.json`; dass sie stimmen, prüft `tests/test_frozen.py` an einer Stichprobe und `tools/zks_make_tables.py --check`
vollständig) und Neurechnungen (Winzbeispiel, Reglerkarte). Zahlen stehen als Rundungsband (±halbe letzte angegebene Stelle), nicht als exakte Gleitkommawerte."""

import numpy as np
import pytest

import zks_constants as C
import zks_evaluation as E


@pytest.fixture(scope="module")
def d():
    return E.lade_eingefroren()


def stat(d, a, **kw):
    return E.statistik_luecken(E.raster_luecken(d, a, **kw))


# ------------------------------------------------------------------------------------------------------------------------------ Umfang
def test_umfang_der_messreihen(d):
    assert len(d["raster"]) == 450 and len(d["sweep"]) == 120 and len(d["formen"]) == 120
    assert d["meta"]["raster_seeds"] == [1001, 1450] and d["meta"]["sweep_seeds"] == [2001, 2030] and d["meta"]["formen_seeds"] == [4001, 4060]
    assert d["meta"]["lps"] == 319839 and C.ALPHAS_RASTER == (0.5, 0.8, 0.9) and C.SWEEP_T == (2, 3, 4, 5)
    assert sum(r["T"] == 3 for r in d["raster"]) == 225 and sum(r["T"] == 4 for r in d["raster"]) == 225
    assert {r["T"] for r in d["raster"]} == {3, 4} and {r["L"] for r in d["raster"]} == {0, 1}
    assert sum(r["rho"] == 0 for r in d["raster"]) == 232 and sum(r["rho"] > 0 for r in d["raster"]) == 218
    assert min(r["rho"] for r in d["raster"] if r["rho"] > 0) >= 0.3 and max(r["rho"] for r in d["raster"]) <= 0.9
    assert 0.15 <= min(r["cv"] for r in d["raster"]) and max(r["cv"] for r in d["raster"]) <= 0.45
    assert sorted({r["nodes"] for r in d["raster"]}) == [40, 121] and sorted({r["nodes"] for r in d["sweep"]}) == [13, 40, 121, 364]


# ------------------------------------------------------------------------------------------------------------------------------ Häufigkeit und Größe (E2)
def test_anzahl_betroffener_instanzen(d):
    assert [stat(d, a)["betroffen"] for a in C.ALPHAS_RASTER] == [444, 443, 426]
    assert all(stat(d, a)["n"] == 450 for a in C.ALPHAS_RASTER)


def test_groesse_der_betroffenen_median_q90_maximum(d):
    s = [stat(d, a) for a in C.ALPHAS_RASTER]
    assert [round(x["median"], 2) for x in s] == [0.85, 3.16, 2.16]
    assert [round(x["q90"], 2) for x in s] == [2.39, 6.64, 4.57]
    assert [round(x["max"], 2) for x in s] == [6.07, 13.49, 12.34]


def test_hauptfassung_und_kontrollfassung_der_persistenz(d):
    mit = [stat(d, a, rho_null=False) for a in C.ALPHAS_RASTER]
    ohne = [stat(d, a, rho_null=True) for a in C.ALPHAS_RASTER]
    assert [x["n"] for x in mit] == [218] * 3 and [x["n"] for x in ohne] == [232] * 3
    assert [x["betroffen"] for x in mit] == [213, 214, 197] and [x["betroffen"] for x in ohne] == [231, 229, 229]
    assert [round(x["median"], 2) for x in mit] == [0.85, 3.35, 2.27] and [round(x["median"], 2) for x in ohne] == [0.84, 2.72, 2.01]


def test_die_luecke_ist_nie_wesentlich_negativ_und_kein_fall_ist_offen(d):
    for r in d["raster"]:
        for a in C.ALPHAS_RASTER:
            g = r["a"][str(a)]["g"]
            assert min(g) >= -1e-9 and E.urteil_luecke(g) in ("luecke", "keine")


# ------------------------------------------------------------------------------------------------------------------------------ Kontrollen (E4)
def test_kontrollen_haben_keine_luecke(d):
    ctl = [r["kontrolle"] for r in d["raster"]]
    assert max(abs(g) for c in ctl for g in c["mittel"]) < 2e-15 and max(abs(g) for c in ctl for g in c["max"]) < 2e-15
    ngap = sorted(((abs(r["a"][str(a)]["ngap"]), r["seed"], a) for r in d["raster"] for a in C.ALPHAS_RASTER), reverse=True)
    assert ngap[0][1:] == (1044, 0.5) and round(ngap[0][0] / 1e-8, 1) == 3.0      # der eine Ausreißer: Toleranz des LP-Lösers
    assert ngap[1][0] < 8e-16
    assert max(max(r["a"][str(a)]["sn"]) for r in d["raster"] for a in C.ALPHAS_RASTER) < 2e-15
    # Gegenprobe: dieselbe Messung zeigt in der Pfad-Spalte Lücken (keine Nullspalte, die nur Rechenfehler misst)
    assert all(stat(d, a)["betroffen"] > 400 for a in C.ALPHAS_RASTER)


def test_preis_der_konsistenz_ist_kein_einzelner_wert(d):
    pk = [E.preis_der_konsistenz(d, a) for a in C.ALPHAS_RASTER]
    assert [round(p["nopt_ueber_opt_median"], 1) for p in pk] == [5.3, 18.1, 15.9]
    assert [round(p["nopt_ueber_opt_min"], 1) for p in pk] == [1.0, 3.8, 3.4]
    assert [round(p["nplan_pfad_median"], 1) for p in pk] == [1.2, 5.2, 6.9]
    assert all(p["n"] == 450 for p in pk) and all(p["sn_max"] < 2e-15 for p in pk)


# ------------------------------------------------------------------------------------------------------------------------------ Gleichstände (E5)
def test_gleichstaende_verschiedene_plaene_gleiche_luecke(d):
    r5 = {a: [r["a"][str(a)] for r in d["raster"]] for a in C.ALPHAS_RASTER}
    assert [sum(r["pd"] > 1e-6 for r in r5[a]) for a in C.ALPHAS_RASTER] == [317, 428, 438]
    assert max(abs(r["g"][0] - r["g"][1]) for a in C.ALPHAS_RASTER for r in r5[a]) < 3e-16
    med = {a: [float(np.median([r["dm"][i] for r in r5[a]])) * 100 for i in (0, 1)] for a in C.ALPHAS_RASTER}
    assert round(med[0.8][0], 1) == 1.2 and round(med[0.8][1], 2) == -0.03
    assert med[0.5][0] < 0 and med[0.9][0] > 0 and min(min(m) for m in med.values()) < 0 < max(max(m) for m in med.values())   # die Vorzeichen wechseln


# ------------------------------------------------------------------------------------------------------------------------------ Regler α und T (E3)
def test_tail_kleiner_als_die_kleinste_blattmasse_keine_luecke(d):
    z = E.sweep_zeile(d, 2, 0.99)
    assert (z["betroffen"], z["n"]) == (0, 30) and z["kleinste_blatt"] == pytest.approx(1 / 36)
    assert [E.sweep_zeile(d, T, 0.99)["betroffen"] for T in (3, 4, 5)] == [17, 24, 26]
    assert all(E.sweep_zeile(d, T, 0.99)["kleinste_blatt"] < 0.01 for T in (3, 4, 5))
    assert 1 - 0.99 < E.sweep_zeile(d, 2, 0.99)["kleinste_blatt"]


def test_sweep_zellen_und_nicht_monotonie(d):
    t2 = {a: E.sweep_zeile(d, 2, a) for a in C.SWEEP_ALPHAS}
    assert (t2[0.5]["betroffen"], t2[0.5]["n"]) == (16, 30)          # 14 von 30 sind also konsistent
    assert [t2[a]["betroffen"] for a in (0.25, 0.75, 0.9)] == [12, 18, 18]
    for T, a_max, m in ((2, 0.9, 3.5), (3, 0.75, 3.4), (4, 0.95, 2.7), (5, 0.9, 2.4)):
        mediane = {a: E.sweep_zeile(d, T, a)["median"] for a in C.SWEEP_ALPHAS if E.sweep_zeile(d, T, a)["median"] is not None}
        assert max(mediane, key=mediane.get) == a_max and round(mediane[a_max], 1) == m
        werte = [mediane[a] for a in sorted(mediane)]
        assert werte != sorted(werte)                                # nicht monoton in α
    assert [E.sweep_zeile(d, 4, a)["betroffen"] for a in C.SWEEP_ALPHAS][1:4] == [30, 30, 30]


def test_mit_t_waechst_der_anteil_der_betroffenen(d):
    for a in (0.25, 0.5, 0.75):
        anteil = [E.sweep_zeile(d, T, a)["betroffen"] for T in C.SWEEP_T]
        assert anteil[0] < anteil[1] <= anteil[2] <= anteil[3]


# ------------------------------------------------------------------------------------------------------------------------------ Verteilungsform
def test_verteilungsform_mediane_und_anzahl(d):
    gh = [E.formen_zeile(d, 0, a) for a in C.ALPHAS_RASTER]
    gl = [E.formen_zeile(d, 1, a) for a in C.ALPHAS_RASTER]
    assert [round(x["median"], 2) for x in gh] == [0.88, 2.78, 2.15] and [round(x["median"], 2) for x in gl] == [0.90, 1.53, 0.63]
    assert [x["betroffen"] for x in gh] == [58, 57, 55] and [x["betroffen"] for x in gl] == [57, 57, 54] and gh[0]["n"] == gl[0]["n"] == 60
    assert [round(g["median"] / h["median"], 1) for g, h in zip(gh, gl)] == [1.0, 1.8, 3.4]


# ------------------------------------------------------------------------------------------------------------------------------ Winzbeispiel (E1), neu gerechnet
def test_winzbeispiel_voreinstellung():
    a = E.analysiere_winzbeispiel(0.5, 3, 0.5)
    assert a["urteil"] == "luecke" and round(100 * min(a["g"]), 1) == 4.3 and min(a["g"]) == pytest.approx(1 / 23, abs=1e-9)
    assert a["j_plan"] * 16 == pytest.approx(23) and a["j_tn"] * 16 == pytest.approx(24) and a["eta"] * 16 == pytest.approx(15)
    assert a["mean_plan"] * 16 == pytest.approx(19) and a["j_nested_opt"] * 16 == pytest.approx(24)


@pytest.mark.parametrize("p, n", [(0.5, 16), (0.7, 20), (0.3, 10)])
def test_winzbeispiel_karte_zaehlt_luecken(p, n):
    k = E.winzbeispiel_karte(p)
    assert len(k["b"]) * len(k["alpha"]) == 45 and sum(u == "luecke" for z in k["urteil"] for u in z) == n and sum(u == "offen" for z in k["urteil"] for u in z) == 0


def test_winzbeispiel_karte_p_halb_je_zeile():
    k = E.winzbeispiel_karte(0.5)
    zeilen = {b: [a for a, u in zip(k["alpha"], z) if u == "luecke"] for b, z in zip(k["b"], k["urteil"])}
    assert zeilen == {1: [], 2: [0.2, 0.3, 0.4], 3: [0.2, 0.3, 0.4, 0.5], 4: [0.2, 0.3, 0.4, 0.5, 0.6], 5: [0.3, 0.4, 0.5, 0.6]}
    assert 45 - 16 == 29


def test_winzbeispiel_p07_und_p03_bei_b3():
    k7, k3 = E.winzbeispiel_karte(0.7), E.winzbeispiel_karte(0.3)
    i = k7["b"].index(3)
    assert [a for a, u in zip(k7["alpha"], k7["urteil"][i]) if u == "luecke"] == [0.5, 0.6, 0.7, 0.8]
    assert [round(100 * k7["luecke"][i][k7["alpha"].index(a)], 1) for a in (0.5, 0.6, 0.7, 0.8)] == [9.3, 5.4, 9.1, 5.4]
    assert [a for a, u in zip(k3["alpha"], k3["urteil"][i]) if u == "luecke"] == [0.1] and round(100 * k3["luecke"][i][0], 2) == 0.66


def test_im_winzbeispiel_ist_der_cvar_fuer_alpha_ueber_drei_viertel_das_maximum_bei_p_halb():
    for a in (0.8, 0.9):
        r = E.analysiere_winzbeispiel(a, 3, 0.5)
        assert r["j_plan"] == pytest.approx(max(r["k_plan"]))


# ------------------------------------------------------------------------------------------------------------------------------ Texte der App
def test_kennzahlen_in_app_und_readme_sind_die_geprueften():
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    app, readme = (root / "app.py").read_text(encoding="utf-8"), (root / "README.md").read_text(encoding="utf-8")
    for z in ("450", "444 / 443 / 426", "0,85 / 3,16 / 2,16", "4,3 %", "16 von 45", "0 von 30", "5,3 / 18,1 / 15,9", "317 / 428 / 438"):
        assert z in readme, z
    assert "**450 Zufallsinstanzen**" in app and "α = 0,5, b = 3, p = ½" in app and "T = 3 oder 4" in app
    assert "höchstens 5" in app and "T = 4 (121 Knoten)" in app

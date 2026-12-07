"""Messungen und Kennzahlen: Lücke der Neuplanung, Kontrollen, Preis der Konsistenz, Winzbeispiel; Statistik über die eingefrorenen Instanzen; Verdikte.

Verdikte sind reine Funktionen `verdict_*(...) -> (Art, Text)`; die App ruft `getattr(st, Art)(Text)`. Jedes Verdikt ist ein Satz aus gerechneten Zahlen, auch bei „keine Lücke“."""

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

import zks_constants as C
from zks_criteria import bewerte_politik, cvar_diskret, kriterium
from zks_replan import neuplanung, pfadkosten_der_politik, relative_luecke
from zks_scenario import baue_baum, erzeuge_instanz, winzbeispiel
from zks_solve import loese

ROOT = Path(__file__).resolve().parent


def de(x: float, nd: int = 1) -> str:
    """Zahl mit Dezimalkomma und nd Nachkommastellen."""
    return f"{x:.{nd}f}".replace(".", ",")


def pct(x: float, nd: int = 1) -> str:
    """Anteil (0,043) als Prozentangabe mit Komma („4,3 %“)."""
    return de(100.0 * x, nd) + " %"


@dataclass(frozen=True)
class Einstellungen:
    """Alle Regler der Seitenleiste: Winzbeispiel (w_*) und Zufallsinstanz."""
    w_alpha: float = C.DEFAULT_W_ALPHA
    w_b: int = C.DEFAULT_W_B
    w_p: float = C.DEFAULT_W_P
    seed: int = C.DEFAULT_SEED
    T: int = C.DEFAULT_T
    L: int = C.DEFAULT_L
    rho: float = C.DEFAULT_RHO
    cv: float = C.DEFAULT_CV
    form: int = C.DEFAULT_FORM
    alpha: float = C.DEFAULT_ALPHA


# ------------------------------------------------------------------------------------------------------------------------------ Lücke einer Instanz
def urteil_luecke(gaps, tol: float = C.TOL_LUECKE) -> str:
    """"luecke": beide Gleichstandsauflösungen zeigen eine Lücke über tol; "keine": beide höchstens tol; sonst "offen" (die Auflösungen widersprechen sich:
    dann ist nicht entschieden, ob der Plan befolgt wird)."""
    if min(gaps) > tol:
        return "luecke"
    if max(gaps) <= tol:
        return "keine"
    return "offen"


def messe_pfad(inst, tr, alpha: float, mit_sn: bool = False) -> dict:
    """Pfad-CVaR-Plan und Teilbaum-Neuplanung (TN) mit beiden Gleichstandsauflösungen (zweites Ziel +1e-6 und −1e-6).
    Rückgabe: opt (Pfad-CVaR des Plans), g (Lücken [+, −]), pd (größter Unterschied der beiden Pläne), x_plan, x_tn (jeweils für +), eta; mit_sn: auch SN-Lücken."""
    plaene, politiken, gaps, sn = [], [], [], []
    for sec in (C.ZWEITES_ZIEL, -C.ZWEITES_ZIEL):
        x, eta = loese(inst, tr, inst.y0, inst.p0, "pfad", alpha, zweites_ziel=sec)
        plaene.append((x, eta))
        xr = neuplanung(inst, tr, x, "pfad", alpha, sec)
        politiken.append(xr)
        gaps.append(relative_luecke(inst, tr, x, xr, "pfad", alpha))
        if mit_sn:
            xs = neuplanung(inst, tr, x, "feste_schwelle", alpha, sec, eta=eta)
            sn.append(relative_luecke(inst, tr, x, xs, "pfad", alpha))
    x_plus, eta_plus = plaene[0]
    opt = kriterium(inst, tr, x_plus, inst.y0, inst.p0, "pfad", alpha)
    opt_minus = kriterium(inst, tr, plaene[1][0], inst.y0, inst.p0, "pfad", alpha)
    innen = ~np.isnan(x_plus)
    out = {"opt": opt, "opt_diff": abs(opt - opt_minus) / opt, "g": gaps, "pd": float(np.max(np.abs(x_plus[innen] - plaene[1][0][innen]))),
           "x_plan": x_plus, "x_tn": politiken[0], "eta": eta_plus, "x_plaene": [p[0] for p in plaene], "x_tns": politiken}
    if mit_sn:
        out["sn"] = sn
    return out


def messe_kontrollen(inst, tr) -> dict:
    """Erwartungswert und Worst-Fall: Lücke der Neuplanung im eigenen Kriterium (je Gleichstandsauflösung); Optimum des Erwartungswerts."""
    out = {}
    for krit in ("mittel", "max"):
        gaps = []
        for sec in (C.ZWEITES_ZIEL, -C.ZWEITES_ZIEL):
            x, _ = loese(inst, tr, inst.y0, inst.p0, krit, 0.5, zweites_ziel=sec)
            xr = neuplanung(inst, tr, x, krit, 0.5, sec)
            gaps.append(relative_luecke(inst, tr, x, xr, krit, 0.5))
        out[krit] = gaps
    x, _ = loese(inst, tr, inst.y0, inst.p0, "mittel", 0.5)
    out["mean_opt"] = kriterium(inst, tr, x, inst.y0, inst.p0, "mittel", 0.5)
    return out


def messe_verschachtelt(inst, tr, alpha: float, pfad: dict) -> dict:
    """Verschachteltes CVaR: Optimum, Lücke seiner Neuplanung, und die Kreuzwerte (Plan des einen Kriteriums im anderen)."""
    xn, _ = loese(inst, tr, inst.y0, inst.p0, "verschachtelt", alpha, zweites_ziel=C.ZWEITES_ZIEL)
    nopt = kriterium(inst, tr, xn, inst.y0, inst.p0, "verschachtelt", alpha)
    xnr = neuplanung(inst, tr, xn, "verschachtelt", alpha, C.ZWEITES_ZIEL)
    xp = pfad["x_plan"]
    return {
        "nopt": nopt,
        "ngap": relative_luecke(inst, tr, xn, xnr, "verschachtelt", alpha),
        "n_in_p": kriterium(inst, tr, xn, inst.y0, inst.p0, "pfad", alpha),
        "p_in_n": kriterium(inst, tr, xp, inst.y0, inst.p0, "verschachtelt", alpha),
        "n_mean": kriterium(inst, tr, xn, inst.y0, inst.p0, "mittel", alpha),
        "p_mean": kriterium(inst, tr, xp, inst.y0, inst.p0, "mittel", alpha),
        "x_nested": xn,
    }


def kreuztabelle(inst, tr, alpha: float, pfad: dict) -> dict:
    """Vier Politiken, je mit dem Wert im Pfad-Kriterium und im verschachtelten Kriterium (beide bei α): Pfad-Plan, TN, SN, verschachtelter Plan.
    `pfad` ist das Ergebnis von `messe_pfad` (mit SN)."""
    xn, _ = loese(inst, tr, inst.y0, inst.p0, "verschachtelt", alpha, zweites_ziel=C.ZWEITES_ZIEL)
    x_sn = neuplanung(inst, tr, pfad["x_plan"], "feste_schwelle", alpha, C.ZWEITES_ZIEL, eta=pfad["eta"])
    politiken = {"Pfad-Plan": pfad["x_plan"], "Teilbaum-Neuplanung (TN)": pfad["x_tn"], "Schwellen-Neuplanung (SN)": x_sn, "verschachtelter Plan": xn}
    return {name: {"pfad": kriterium(inst, tr, x, inst.y0, inst.p0, "pfad", alpha), "verschachtelt": kriterium(inst, tr, x, inst.y0, inst.p0, "verschachtelt", alpha),
                   "mittel": kriterium(inst, tr, x, inst.y0, inst.p0, "mittel", alpha)}
            for name, x in politiken.items()}


def messe_alpha_voll(inst, tr, alpha: float) -> dict:
    """Alles zu einem α (die Felder des eingefrorenen Rasters): TN, SN, verschachtelt, Kreuzwerte, erwartete Kosten der TN gegen den Plan."""
    p = messe_pfad(inst, tr, alpha, mit_sn=True)
    v = messe_verschachtelt(inst, tr, alpha, p)
    mean_opt = kriterium(inst, tr, loese(inst, tr, inst.y0, inst.p0, "mittel", alpha)[0], inst.y0, inst.p0, "mittel", alpha)
    # erwartete Kosten der TN minus die des Plans, je Gleichstandsauflösung, in Anteilen des Optimums des Erwartungswerts
    dm = [(kriterium(inst, tr, xt, inst.y0, inst.p0, "mittel", alpha) - kriterium(inst, tr, xp, inst.y0, inst.p0, "mittel", alpha)) / mean_opt
          for xp, xt in zip(p["x_plaene"], p["x_tns"])]
    return {"g": p["g"], "opt": p["opt"], "sn": p["sn"], "pd": p["pd"], "nopt": v["nopt"], "ngap": v["ngap"], "n_in_p": v["n_in_p"], "p_in_n": v["p_in_n"],
            "n_mean": v["n_mean"], "p_mean": v["p_mean"], "dm": dm}


def messe_instanz_raster(seed: int, alphas=C.ALPHAS_RASTER, form: int = 0) -> dict:
    """Ein Satz des eingefrorenen Rasters: die Instanz aus dem Zufalls-Seed (T, L, rho, cv gezogen), Kontrollen und alle α."""
    inst = erzeuge_instanz(seed)
    tr = baue_baum(inst, form)
    rec = {"seed": seed, "T": int(inst.T), "L": int(inst.L), "rho": round(float(inst.rho), 4), "cv": round(float(inst.cv), 4), "nodes": int(tr.n),
           "kontrolle": messe_kontrollen(inst, tr), "a": {}}
    for a in alphas:
        rec["a"][str(a)] = messe_alpha_voll(inst, tr, a)
    return rec


def messe_instanz_sweep(seed: int, T: int, alphas=C.SWEEP_ALPHAS) -> dict:
    """Ein Satz des α-T-Sweeps: Lücken je α und die kleinste Blattmasse (Instanz mit festem T)."""
    inst = erzeuge_instanz(seed, T=T)
    tr = baue_baum(inst)
    blatt = tr.prob[tr.depth == tr.R]
    return {"seed": seed, "T": T, "L": int(inst.L), "rho": round(float(inst.rho), 4), "nodes": int(tr.n), "kleinste_blatt": float(blatt.min()),
            "g": {str(a): messe_pfad(inst, tr, a)["g"] for a in alphas}}


def messe_instanz_form(seed: int, form: int, alphas=C.ALPHAS_RASTER) -> dict:
    """Ein Satz des Formenvergleichs (Gauß-Hermite gegen gleiche Gewichte): kleinste Lücke beider Auflösungen je α."""
    inst = erzeuge_instanz(seed)
    tr = baue_baum(inst, form)
    return {"seed": seed, "form": form, "g": {str(a): messe_pfad(inst, tr, a)["g"] for a in alphas}}


# ------------------------------------------------------------------------------------------------------------------------------ Winzbeispiel (E1)
def analysiere_winzbeispiel(alpha: float, b: float, p: float) -> dict:
    """Plan, Teilbaum-Neuplanung (TN), Schwellen-Neuplanung (SN) und verschachtelter Plan im Winzbeispiel; alle Werte neu bewertet.
    Pfad-Reihenfolge der Blätter: (d1,d2) = (0,0), (0,1), (1,0), (1,1). Entscheidungen: x[0] = x1, x[1] = x2 nach d1 = 0, x[2] = x2 nach d1 = 1."""
    inst, tr = winzbeispiel(b, p)
    pfad = messe_pfad(inst, tr, alpha, mit_sn=True)
    x_plan, x_tn = pfad["x_plan"], pfad["x_tn"]
    x_sn = neuplanung(inst, tr, x_plan, "feste_schwelle", alpha, C.ZWEITES_ZIEL, eta=pfad["eta"])
    xn, _ = loese(inst, tr, inst.y0, inst.p0, "verschachtelt", alpha, zweites_ziel=C.ZWEITES_ZIEL)
    k_plan, wp = pfadkosten_der_politik(inst, tr, x_plan)
    k_tn, _ = pfadkosten_der_politik(inst, tr, x_tn)
    k_sn, _ = pfadkosten_der_politik(inst, tr, x_sn)
    k_n, _ = pfadkosten_der_politik(inst, tr, xn)
    return {
        "alpha": alpha, "b": b, "p": p, "probs": wp, "x_plan": x_plan[:3], "x_tn": x_tn[:3], "x_sn": x_sn[:3], "x_nested": xn[:3], "eta": pfad["eta"],
        "k_plan": k_plan, "k_tn": k_tn, "k_sn": k_sn, "k_nested": k_n,
        "j_plan": pfad["opt"], "j_tn": kriterium(inst, tr, x_tn, 0.0, 0.0, "pfad", alpha), "j_sn": kriterium(inst, tr, x_sn, 0.0, 0.0, "pfad", alpha),
        "j_nested_in_pfad": kriterium(inst, tr, xn, 0.0, 0.0, "pfad", alpha), "j_nested_opt": kriterium(inst, tr, xn, 0.0, 0.0, "verschachtelt", alpha),
        "g": pfad["g"], "sn_g": pfad["sn"], "urteil": urteil_luecke(pfad["g"]),
        "mean_plan": float(np.dot(wp, k_plan)), "mean_tn": float(np.dot(wp, k_tn)), "tail": 1 - alpha,
    }


@lru_cache(maxsize=None)
def winzbeispiel_karte(p: float, alphas=C.W_ALPHA_OPTIONS, bs=tuple(range(C.W_B_MIN, C.W_B_MAX + 1))) -> dict:
    """Lücke der TN im Winzbeispiel über alle (b, α) bei festem p: {"luecke": Matrix in Anteilen (kleinste der beiden Auflösungen), "urteil": Matrix}."""
    luecke, urteil = [], []
    for b in bs:
        zeile_l, zeile_u = [], []
        for a in alphas:
            inst, tr = winzbeispiel(b, p)
            g = messe_pfad(inst, tr, a)["g"]
            zeile_l.append(min(g))
            zeile_u.append(urteil_luecke(g))
        luecke.append(zeile_l)
        urteil.append(zeile_u)
    return {"b": list(bs), "alpha": list(alphas), "luecke": luecke, "urteil": urteil}


# ------------------------------------------------------------------------------------------------------------------------------ eingefrorene Daten
@lru_cache(maxsize=1)
def lade_eingefroren(pfad: str | None = None) -> dict:
    """Das eingefrorene Messraster (data/zks_frozen.json); Erzeuger: tools/zks_make_tables.py."""
    p = Path(pfad) if pfad else ROOT / C.FROZEN_DATEI
    return json.loads(p.read_text(encoding="utf-8"))


def statistik_luecken(luecken, tol: float = C.TOL_LUECKE) -> dict:
    """Kennzahlen der Lücken (Anteile): wie viele betroffen (über tol), Median, Q10, Q90, Maximum der betroffenen in Prozent, Zahl über 1 % und über 5 %."""
    luecken = np.asarray(luecken, float)
    betr = luecken[luecken > tol] * 100.0
    n = int(len(luecken))
    if len(betr) == 0:
        return {"n": n, "betroffen": 0, "median": None, "q10": None, "q90": None, "max": None, "ueber1": 0, "ueber5": 0}
    return {"n": n, "betroffen": int(len(betr)), "median": float(np.median(betr)), "q10": float(np.percentile(betr, 10)), "q90": float(np.percentile(betr, 90)),
            "max": float(betr.max()), "ueber1": int((betr > 1).sum()), "ueber5": int((betr > 5).sum())}


def raster_luecken(daten: dict, alpha: float, T=None, L=None, rho_null=None) -> list[float]:
    """Kleinste Lücke beider Auflösungen je Instanz des Rasters bei α; Filter: T, L, rho_null (True: nur rho = 0, False: nur rho > 0, None: alle).
    Zählung „betroffen“ heißt: beide Auflösungen zeigen eine Lücke über der Schwelle, also das Minimum der beiden."""
    out = []
    for r in daten["raster"]:
        if (T is not None and r["T"] != T) or (L is not None and r["L"] != L):
            continue
        if rho_null is not None and (r["rho"] == 0) != rho_null:
            continue
        out.append(min(r["a"][str(alpha)]["g"]))
    return out


def sweep_zeile(daten: dict, T: int, alpha: float) -> dict:
    """Betroffen und Median der betroffenen für (T, α) aus dem eingefrorenen Sweep, dazu die kleinste Blattmasse (Minimum über die Instanzen)."""
    recs = [r for r in daten["sweep"] if r["T"] == T]
    st = statistik_luecken([min(r["g"][str(alpha)]) for r in recs])
    st["kleinste_blatt"] = min(r["kleinste_blatt"] for r in recs)
    return st


def formen_zeile(daten: dict, form: int, alpha: float) -> dict:
    return statistik_luecken([min(r["g"][str(alpha)]) for r in daten["formen"] if r["form"] == form])


def preis_der_konsistenz(daten: dict, alpha: float) -> dict:
    """Optimum des verschachtelten gegen das Pfad-Optimum (nicht vergleichbar, nur Abstand), Pfad-CVaR des verschachtelten Plans über dem Pfad-Optimum,
    SN-Lücke: Median, Minimum über die Instanzen, in Prozent."""
    recs = [r["a"][str(alpha)] for r in daten["raster"]]
    opt = np.array([r["opt"] for r in recs])
    nopt = np.array([r["nopt"] for r in recs])
    n_in_p = np.array([r["n_in_p"] for r in recs])
    return {"nopt_ueber_opt_median": float(np.median(nopt / opt - 1) * 100), "nopt_ueber_opt_min": float((nopt / opt - 1).min() * 100),
            "nplan_pfad_median": float(np.median(n_in_p / opt - 1) * 100), "sn_max": float(max(max(r["sn"]) for r in recs)),
            "n": len(recs)}


# ------------------------------------------------------------------------------------------------------------------------------ Verdikte
def verdict_winzbeispiel(a: dict) -> tuple[str, str]:
    """E1: Plan gegen TN im Winzbeispiel; „stimmen überein“ ist für einen großen Teil des Reglerbereichs das Verdikt (16 von 45 Zellen mit Lücke bei p = ½)."""
    kopf = f"Plan (x₁; x₂ nach d₁ = 0; x₂ nach d₁ = 1) = ({de(a['x_plan'][0], 4)}; {de(a['x_plan'][1], 4)}; {de(a['x_plan'][2], 4)}), Pfad-CVaR {de(a['j_plan'], 4)}."
    if a["urteil"] == "luecke":
        g = min(a["g"])
        return "warning", (kopf + f" Die Teilbaum-Neuplanung wählt nach d₁ = 0 stattdessen {de(a['x_tn'][1], 4)} und nach d₁ = 1 {de(a['x_tn'][2], 4)}; ihre Politik hat im Wurzelkriterium "
                           f"den Pfad-CVaR {de(a['j_tn'], 4)}, das sind **{pct(g)}** mehr als der Plan. Die Schwellen-Neuplanung bleibt beim Plan ({pct(max(a['sn_g']), 4)} Abstand).")
    if a["urteil"] == "keine":
        return "success", (kopf + f" Plan und Teilbaum-Neuplanung stimmen überein: Die Politik der Neuplanung hat denselben Pfad-CVaR (Unterschied höchstens "
                           f"{max(a['g']):.1e}), hier gibt es nichts zu bereuen.")
    return "info", kopf + " Die beiden Gleichstandsauflösungen widersprechen sich: Hier ist nicht entschieden, ob die Neuplanung den Plan befolgt."


def verdict_haeufigkeit(stat: dict, alpha: float, gruppe: str) -> tuple[str, str]:
    """E2: wie oft weicht die TN mit Wertverlust ab (eingefrorene Instanzen, Gruppe beschrieben)?"""
    if stat["n"] == 0:
        return "info", "Für diese Auswahl liegt keine Instanz im eingefrorenen Raster."
    if stat["betroffen"] == 0:
        return "success", f"In 0 von {stat['n']} Instanzen ({gruppe}, α = {de(alpha, 2)}) weicht die Teilbaum-Neuplanung mit Wertverlust ab."
    return "warning", (f"In **{stat['betroffen']} von {stat['n']}** Instanzen ({gruppe}, α = {de(alpha, 2)}) weicht die Teilbaum-Neuplanung mit Wertverlust ab; "
                       f"im Median der betroffenen um {de(stat['median'], 2)} % des Optimums (Q90 {de(stat['q90'], 2)} %, Maximum {de(stat['max'], 2)} %), nach dem Wurzelkriterium gemessen.")


def verdict_luecke_instanz(g: list, alpha: float) -> tuple[str, str]:
    """E2 live: die gewählte Instanz."""
    u = urteil_luecke(g)
    if u == "luecke":
        return "warning", f"Für diese Instanz weicht die Teilbaum-Neuplanung bei α = {de(alpha, 2)} mit Wertverlust ab: **{pct(min(g), 2)}** über dem Pfad-CVaR-Optimum."
    if u == "keine":
        return "success", f"Für diese Instanz stimmen Plan und Teilbaum-Neuplanung bei α = {de(alpha, 2)} überein (Lücke höchstens {max(g):.1e})."
    return "info", f"Für diese Instanz ist bei α = {de(alpha, 2)} nicht entschieden, ob die Neuplanung den Plan befolgt: die Gleichstandsauflösungen widersprechen sich."


def verdict_sweep(daten: dict, alpha: float) -> tuple[str, str]:
    """E3: Anzahl der betroffenen Instanzen gegen T bei α und die Aussage zur Monotonie in α (Median der betroffenen über das Gitter)."""
    zeilen = {T: sweep_zeile(daten, T, alpha) for T in C.SWEEP_T}
    teile = [f"T = {T}: {z['betroffen']} von {z['n']}" for T, z in zeilen.items()]
    mediane = [(a, sweep_zeile(daten, 4, a)["median"]) for a in C.SWEEP_ALPHAS]
    mediane = [(a, m) for a, m in mediane if m is not None]
    a_max, m_max = max(mediane, key=lambda t: t[1])
    werte = [m for _, m in mediane]
    monoton = all(x <= y for x, y in zip(werte, werte[1:]))
    z2 = sweep_zeile(daten, 2, 0.99)
    return "info", (f"Bei α = {de(alpha, 2)} weicht die Teilbaum-Neuplanung mit Wertverlust ab in: " + "; ".join(teile) + ". "
                    f"Bei T = 4 ist der Median der betroffenen am größten bei α = {de(a_max, 2)} ({de(m_max, 2)} %); über das α-Gitter steigt er "
                    + ("monoton." if monoton else "**nicht** monoton.")
                    + f" Bei T = 2 und α = 0,99 (Tail kleiner als die kleinste Blattmasse) sind es {z2['betroffen']} von {z2['n']}: mehr Risikoscheu bedeutet also nicht in jedem Bereich mehr Inkonsistenz.")


def verdict_konsistenz(stat_pfad: dict, alpha: float) -> tuple[str, str]:
    """E4: der Preis ist kein einzelner Wert."""
    return "info", (f"Bei α = {de(alpha, 1)} liegt das verschachtelte Optimum im Median {de(stat_pfad['nopt_ueber_opt_median'], 1)} % über dem Pfad-CVaR-Optimum "
                    f"(kleinster Wert {de(stat_pfad['nopt_ueber_opt_min'], 1)} %): dieselbe α-Zahl misst ein anderes Risiko. "
                    "Die Schwellen-Neuplanung kostet im Wurzelkriterium nichts, aber einen Zusatzzustand.")


def verdict_gleichstand(pd: float, g: list) -> tuple[str, str]:
    """E5: beide Auflösungen, gleiche Lücke, verschiedene Pläne?"""
    diff_g = abs(g[0] - g[1])
    gleich = "dieselbe Lücke" if diff_g <= C.TOL_LUECKE else "**verschiedene Lücken**: Hier ist nicht entschieden, ob der Plan befolgt wird"
    if pd > 1e-6:
        return "info", (f"Die beiden Gleichstandsauflösungen geben **verschiedene Pläne** (größter Unterschied einer Entscheidung {de(pd, 3)}), aber {gleich} "
                        f"(Unterschied der Lücken {diff_g:.1e}).")
    return "info", f"Die beiden Gleichstandsauflösungen geben hier denselben Plan (größter Unterschied einer Entscheidung {pd:.1e}) und {gleich} (Unterschied {diff_g:.1e})."

"""Zeitkonsistenz – ein Plan, den man später selbst nicht mehr befolgt: interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Erweiterung „Mehrere Stufen“ der Linie „Optimierung unter Unsicherheit“. Aufbau nach DEMO-PLAYBOOK §2: fester Kopf, Schnellstart in der Seitenleiste,
„So funktioniert …“, Experimente mit Verdikt (E1 bis E5), „Wo die Annahmen enden“, zuletzt „Mathematische Formulierung“.

Lauffähig mit: streamlit run app.py
"""

import numpy as np
import streamlit as st

import zks_constants as C
import zks_evaluation as E
from zks_evaluation import de, pct
from zks_layout import dunkles_design, kopf_css
from zks_presets import (
    bounds,
    init_session_state_defaults,
    load_permalink_settings,
    randomize_seed,
    sidebar_presets,
    sync_query_params,
)
from zks_replan import pfadkosten_der_politik
from zks_scenario import FORM_NAMEN, baue_baum, erzeuge_instanz
from zks_visualization import (
    build_alpha_kurve,
    build_blaetter,
    build_formen,
    build_haeufigkeit,
    build_sweep,
    build_winz_baum,
    build_winz_karte,
    build_winz_pfade,
)

st.set_page_config(page_title="Zeitkonsistenz – Sebastian Hanisch", layout="wide")


@st.cache_data(show_spinner=False)
def _daten():
    return E.lade_eingefroren()


@st.cache_data(show_spinner=False)
def _winz(alpha, b, p):
    return E.analysiere_winzbeispiel(alpha, b, p)


@st.cache_data(show_spinner=False)
def _karte(p):
    return E.winzbeispiel_karte(p)


def _instanz_bauen(seed, T, L, rho, cv, form):
    inst = erzeuge_instanz(seed, T=T, L=L, rho=rho, cv=cv)
    return inst, baue_baum(inst, form)


@st.cache_data(show_spinner=False)
def _pfad(seed, T, L, rho, cv, form, alpha):
    inst, tr = _instanz_bauen(seed, T, L, rho, cv, form)
    return E.messe_pfad(inst, tr, alpha, mit_sn=True), int(tr.n)


@st.cache_data(show_spinner=False)
def _gitter(seed, T, L, rho, cv, form):
    inst, tr = _instanz_bauen(seed, T, L, rho, cv, form)
    return {a: E.messe_pfad(inst, tr, a)["g"] for a in C.ALPHA_OPTIONS}


@st.cache_data(show_spinner=False)
def _konsistenz(seed, T, L, rho, cv, form, alpha):
    inst, tr = _instanz_bauen(seed, T, L, rho, cv, form)
    pfad = E.messe_pfad(inst, tr, alpha, mit_sn=True)
    return E.kreuztabelle(inst, tr, alpha, pfad), E.messe_kontrollen(inst, tr), E.messe_verschachtelt(inst, tr, alpha, pfad)["ngap"]


# Fester Kopf: nur der Titel bleibt beim Scrollen oben (Stylesheet in zks_layout.py).
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("⏳ Zeitkonsistenz – ein Plan, den man später selbst nicht mehr befolgt")
st.markdown(
    """
Ein **Plan** legt für jede mögliche Zukunft eine Entscheidung fest: die erste vor dem Start, die späteren je nach dem, was bis dahin eingetreten ist. Wer das **Risiko über den
ganzen Verlauf** bewertet (den **Pfad-CVaR**: den Mittelwert der teuersten Pfade, den **Tail**) und nach jeder Beobachtung die Restaufgabe mit **demselben Kriterium** neu löst
(**Teilbaum-Neuplanung**, TN), tut in diesem Ein-Artikel-Vehikel mit vollen Dreipunktbäumen in 426 bis 444 von 450 Zufallsinstanzen (α = 0,5 bis 0,9) nicht mehr, was der Plan vorsah. Die Demo rechnet das an einem **Winzbeispiel** von Hand nach und misst es an **450 Zufallsinstanzen**
eines Ein-Artikel-Bestands. Sie zeigt auch, wann es **nicht** passiert und welche zwei Auswege es gibt, und was sie kosten.

Alle Daten sind **erfunden**; die Demo zeigt, was die Verfahren unter diesen Annahmen leisten, und ist **keine Beratung**. Weiter unten: die Experimente **E1 bis E5**,
**🚧 Wo die Annahmen enden** und der Expander **📐 Mathematische Formulierung**. Eine Erklärung ohne Formeln steht im Expander **💬 In einfachen Worten**.
"""
)

# erklaerseite:einfach:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/zeitkonsistenz-erklaert.json, nicht von Hand ändern)
with st.expander("💬 In einfachen Worten"):
    st.markdown(
        """
Ein **Plan** legt für jede mögliche Zukunft eine Bestellung fest und bewertet das Risiko über den ganzen Verlauf: Der Durchschnitt der teuersten Verläufe (der **Tail**) soll klein sein. Wer nach jeder Beobachtung die Restaufgabe mit demselben Maß neu löst (**Teilbaum-Neuplanung**), tut bei fast allen zufällig erzeugten Aufgaben der Messung nicht mehr, was der Plan vorsah, und steht im Maß vom Anfang schlechter da. Die Demo rechnet das an einem Winzbeispiel von Hand nach, misst es an zufälligen Bestandsaufgaben und zeigt, wann es nicht passiert und welche zwei Auswege es gibt: die Schwelle des Plans mitführen oder ein anderes Maß wählen (verschachteltes CVaR). Der Haken: Das gilt für diese Art der Neuplanung und einen erfundenen Ein-Artikel-Bestand, nicht für den CVaR im Allgemeinen.

[Ausführlich und verständlich erklärt, mit Fachteil](https://sebastianhanisch.net/zeitkonsistenz-erklaert.html)
        """
    )
# erklaerseite:einfach:end

with st.expander("So funktioniert Zeitkonsistenz", expanded=True):
    st.markdown(
        """
1. **Der Baum ist die Verteilung.** Zwischen zwei Entscheidungen wird die Nachfrage beobachtet; jeder Knoten hat höchstens drei Ausprägungen. Ein **Plan** gibt für jeden Knoten
   eine Bestellmenge an; sie darf nur von dem abhängen, was bis dahin beobachtet wurde (**Nichtantizipativität**).
2. **Der Plan** minimiert den **Pfad-CVaR** der gesamten Pfadkosten: den Mittelwert der teuersten (1 − α)-Masse aller Pfade (α ist das Konfidenzniveau; α = 0,9 heißt: die
   teuersten 10 %). Als lineares Programm lösbar (Rockafellar/Uryasev), ein LP über den ganzen Baum.
3. **Die Teilbaum-Neuplanung (TN)** setzt die erste Entscheidung des Plans um. Nach jeder Beobachtung löst sie die **Restaufgabe** als mehrstufiges Problem mit **demselben
   Kriterium auf der bedingten Verteilung der Restkosten** und setzt nur deren erste Entscheidung um.
4. **Die Lücke** misst, was das kostet: (Pfad-CVaR der TN-Politik − Pfad-CVaR des Plans) / Pfad-CVaR des Plans. Sie ist immer **nach dem Kriterium der Wurzel** gemessen und nie
   negativ (bis auf Rundung und Löser-Toleranz). „Weicht ab“ heißt hier **„weicht mit Wertverlust ab“** (Lücke über 1e-6 bei beiden Gleichstandsauflösungen); Abweichen ohne Wertverlust zählt nicht, die Zählung ist
   eine Untergrenze.
5. **Warum das passiert** (Deutung am Winzbeispiel, nachgerechnet): Der Pfad-CVaR gewichtet jeden Zweig nach seinem Anteil am Tail des **ganzen** Baums, die TN nur nach dem Tail
   **im Zweig**. Der Plan nimmt deshalb für einen Pfad etwas in Kauf, damit ein anderer billiger wird; im Zweig allein lohnt das nicht mehr. Ob dieselbe Ursache die Lücken der
   Zufallsinstanzen erklärt, ist nicht einzeln geprüft.
6. **Zwei Auswege.** Die **Schwellen-Neuplanung (SN)** führt die Schwelle η* des Plans und die bisherigen Kosten mit und bleibt per Konstruktion beim Plan; sie braucht einen
   Zusatzzustand. Das **verschachtelte CVaR** (Knotenwert = Kosten + CVaR über die Kinder, rekursiv) ist zeitkonsistent, aber ein **anderes Kriterium** mit anderem Zahlenwert,
   nicht „derselbe CVaR, richtig gerechnet“.

**Was nicht gesagt wird:** „Der CVaR ist zeitinkonsistent“ als Allaussage. Ob eine Politik konsistent ist, hängt an der **Definition** und am Kriterium; Erwartungswert und Worst-Fall
sind es im Vehikel dieser Demo (E4). Die **Neuplanung zweistufig (NZ)** ist der Name, den die Schwesterdemos zu mehreren Stufen für ein anderes Verfahren verwenden (nach jeder Beobachtung ein zweistufiges LP, spätere Bestellungen je Pfad frei); die `rolling-horizon-demo` bestellt aus dem bedingten Quantil ohne CVaR und nennt es nicht so. Es wird hier nicht gemessen.
        """
    )

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen.")

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    sidebar_presets()  # Schnellstart oben, das aktive Preset ist hervorgehoben
    st.header("🔬 Winzbeispiel (E1)")
    w_alpha = st.select_slider("Konfidenzniveau α", options=C.W_ALPHA_OPTIONS, key="w_alpha", format_func=lambda v: de(v, 1),
                               help="Der Tail sind die teuersten (1 − α) der Masse der vier Pfade.")
    w_b = st.slider("Fehlmengenkosten b je Einheit Rückstand", *bounds("w_b"), key="w_b", help="Lagerkosten sind 1 je Einheit Überbestand.")
    w_p = st.select_slider("Wahrscheinlichkeit der Nachfrage 1 je Stufe, p", options=C.W_P_OPTIONS, key="w_p", format_func=lambda v: de(v, 1),
                           help="Die Nachfrage je Stufe ist 0 oder 1; 1 mit Wahrscheinlichkeit p, unabhängig zwischen den Stufen.")
    st.header("🎲 Zufallsinstanz (E2 bis E5)")
    seed = st.number_input("Zufalls-Seed der Instanz", *bounds("seed_input"), key="seed_input", step=1,
                           help="Der Zufalls-Seed bestimmt Grundnachfrage, Kosten, Bestellgrenze und Anfangsbestand.")
    st.button("🎲 Neue Instanz generieren", width="stretch", on_click=randomize_seed)
    T = st.slider("Stufen T", *bounds("t_slider"), key="t_slider", help="Live nur bis T = 4 (121 Knoten); das eingefrorene Raster reicht bis T = 5.")
    L = st.slider("Lieferverzug L (Perioden)", *bounds("l_slider"), key="l_slider", help="Eine Bestellung trifft L Perioden später ein.")
    rho = st.select_slider("Persistenz ρ der Nachfrage", options=C.RHO_OPTIONS, key="rho_select", format_func=lambda v: de(v, 1),
                           help="ρ = 0: die Nachfrage ist von Stufe zu Stufe unabhängig; ρ > 0: sie hängt vom Vorgänger ab (Markov).")
    cv = st.select_slider("Streuung δ (Variationskoeffizient)", options=C.CV_OPTIONS, key="cv_select", format_func=lambda v: de(v, 2))
    form = st.radio("Verteilung je Knoten", options=[0, 1], key="form_radio", format_func=lambda f: FORM_NAMEN[f],
                    help="Beide Dreipunktverteilungen haben dasselbe Mittel und dieselbe Varianz; sie unterscheiden sich in den Gewichten.")
    alpha = st.select_slider("Konfidenzniveau α der Instanz", options=C.ALPHA_OPTIONS, key="alpha_select", format_func=lambda v: de(v, 2),
                             help="Für E2, E4 und E5; E3 rechnet alle Werte des Gitters.")

sync_query_params({"w_alpha": w_alpha, "w_b": int(w_b), "w_p": w_p, "seed_input": int(seed), "t_slider": int(T), "l_slider": int(L), "rho_select": rho,
                   "cv_select": cv, "form_radio": int(form), "alpha_select": alpha})

daten = _daten()
alpha_w, b_w, p_w = round(float(w_alpha), 2), int(w_b), round(float(w_p), 2)
inst_args = (int(seed), int(T), int(L), float(rho), float(cv), int(form))

# --- E1: Winzbeispiel ----------------------------------------------------------------------------------------------------------------------------

st.markdown("## 🔬 E1 · Der Plan, den man nicht befolgt (Winzbeispiel)")
st.markdown(
    """
**Aufgabe:** zwei Stufen, Anfangsbestand 0. Vor jeder Stufe wird bestellt (0 bis 2 Einheiten, kostenlos), dann kommt die Nachfrage: **0 oder 1** je Stufe. Lager kostet 1 je
Einheit Überbestand, Rückstand wird nachgeliefert und kostet b je Einheit. Vier Pfade, deren Kosten der Plan über das Pfad-CVaR bewertet. Die Zahlen für die Voreinstellung
(α = 0,5, b = 3, p = ½) stehen unten im Expander zum Nachrechnen.
"""
)
a_w = _winz(alpha_w, b_w, p_w)
m1, m2, m3, m4 = st.columns(4)
m1.metric("Pfad-CVaR des Plans", de(a_w["j_plan"], 4))
m2.metric("Pfad-CVaR der TN-Politik", de(a_w["j_tn"], 4), delta=f"{a_w['j_tn'] - a_w['j_plan']:+.4f}".replace(".", ",") + " gegen den Plan", delta_color="inverse")
m3.metric("Lücke der TN", pct(min(a_w["g"]), 1) if a_w["urteil"] == "luecke" else ("0 %" if a_w["urteil"] == "keine" else "nicht entschieden"))
m4.metric("Lücke der SN", pct(max(a_w["sn_g"]), 4) if abs(max(a_w["sn_g"])) > 1e-12 else "0 %")
c1, c2 = st.columns(2)
with c1:
    st.plotly_chart(build_winz_baum(a_w), width="stretch", key="winz_baum")
    st.caption("Entscheidungsbaum: erste Bestellung x₁, zweite Bestellung x₂ je nach beobachteter Nachfrage d₁; an den Blättern die Pfadkosten von Plan und TN.")
with c2:
    st.plotly_chart(build_winz_pfade(a_w), width="stretch", key="winz_pfade")
    st.caption("Pfadkosten der vier Pfade. Der Tail des Plans sind seine teuersten Pfade; die TN verschiebt Kosten zwischen den Pfaden.")
st.markdown("### ❓ Kernfrage: Befolgt die Neuplanung den Plan?")
kind, text = E.verdict_winzbeispiel(a_w)
getattr(st, kind)(text)

with st.expander("Wo gibt es überhaupt eine Lücke? Karte über Fehlmengenkosten b und Konfidenzniveau α (live, p wie eingestellt)"):
    karte = _karte(p_w)
    st.plotly_chart(build_winz_karte(karte, b_w, alpha_w, p_w), width="stretch", key="winz_karte")
    n_l = sum(u == "luecke" for z in karte["urteil"] for u in z)
    n_k = sum(u == "keine" for z in karte["urteil"] for u in z)
    n_o = sum(u == "offen" for z in karte["urteil"] for u in z)
    st.markdown(
        f"Bei p = {de(p_w, 1)} zeigen **{n_l} von {n_l + n_k + n_o}** Zellen eine Lücke der TN (Zahl in Prozent), **{n_k}** keine („–“)"
        + (f", **{n_o}** sind nicht entschieden („?“)" if n_o else "")
        + ". Die Lücke tritt nur in einem Teil der Karte auf; ob die Voreinstellung (α = 0,5, b = 3) darin liegt, hängt von p ab"
        + (" (bei p = ½ ist es eine zusammenhängende **Insel**)" if abs(p_w - 0.5) < 1e-9 else "")
        + ". Für α über 0,75 ist der Pfad-CVaR im Winzbeispiel das Maximum der "
        "vier gleich wahrscheinlichen Pfade, wenn p = ½ ist."
    )

with st.expander("Von Hand nachgerechnet (α = 0,5, b = 3, p = ½; alle Werte in Einheiten von 1/16)"):
    st.markdown(
        """
- **Plan:** x₁ = 15/16, nach d₁ = 0: x₂ = 1/16, nach d₁ = 1: x₂ = 13/16. Pfadkosten **31, 15, 15, 15** für (0,0), (0,1), (1,0), (1,1). Pfad-CVaR₀,₅ = (31 + 15)/2 = **23/16**.
  Auf dem Gitter 1/16 (35 937 Pläne) ist das Optimum eindeutig; das stetige LP (`highspy` und `scipy.linprog`) gibt dieselbe Lösung.
- **TN nach d₁ = 0:** Bestand 15/16, die Vorkosten 15/16 sind versunken. x₂ = 1/16 hat im bedingten CVaR der Restkosten 16/16, x₂ = 0 nur 15/16: Die TN wählt **x₂ = 0**
  und fährt die Pfadkosten **30, 18, 15, 15**, im Wurzelkriterium **24/16**, das sind **+1/23 = 4,3 %**. Nach d₁ = 1 wählt sie 13/16 wie der Plan.
- **Mechanismus:** Der Plan nimmt für den Pfad (0,0) 1/16 mehr (30 → 31) und für (0,1) 3/16 weniger (18 → 15) in Kauf, weil der zweite Platz im Tail des **ganzen** Baums zählt; im
  Zweig d₁ = 0 allein zählt nur der schlechtere von zwei Fällen.
- **SN:** η* = 15/16 (eindeutig); mit festgehaltener Schwelle wählt sie 1/16 und 13/16 wie der Plan: Wurzelwert 23/16.
- **Verschachtelt** (zwei gleich wahrscheinliche Kinder, α = ½: das CVaR ist das Maximum; **eine Eigenschaft dieses Winzbeispiels**): Optimum 24/16 bei (3/4; 0; 1). Der Pfad-CVaR dieses
  Plans ist ebenfalls 24/16, seine erwarteten Kosten 24/16 gegen 19/16 beim Pfad-Plan.
        """
    )

st.markdown("---")

# --- E2: Wie oft? --------------------------------------------------------------------------------------------------------------------------------

st.markdown("## 🔬 E2 · Wie oft weicht die Teilbaum-Neuplanung ab?")
alle = {a: E.statistik_luecken(E.raster_luecken(daten, a)) for a in C.ALPHAS_RASTER}
T_filter = int(T) if int(T) in (3, 4) else None
rho_null = float(rho) == 0.0
gruppe = f"{'T = ' + str(T_filter) if T_filter else 'T = 3 und 4'}, L = {int(L)}, ρ {'= 0' if rho_null else '> 0'}"
gr = {a: E.statistik_luecken(E.raster_luecken(daten, a, T=T_filter, L=int(L), rho_null=rho_null)) for a in C.ALPHAS_RASTER}
st.markdown(
    f"**Eingefroren:** {len(daten['raster'])} Zufallsinstanzen (Zufalls-Seeds {daten['meta']['raster_seeds'][0]} bis {daten['meta']['raster_seeds'][1]}; T = 3 oder 4, Lieferverzug 0 oder 1, "
    "Persistenz ρ = 0 oder 0,3 bis 0,9, Streuung 0,15 bis 0,45, Gauß-Hermite-Verteilung), je α der Pfad-CVaR-Plan und die TN. Die zweite Gruppe unten folgt Ihren Einstellungen für T, L und ρ."
)
alpha_stat = float(alpha) if float(alpha) in C.ALPHAS_RASTER else 0.9


def _zeile(name, a, s):
    if s["betroffen"] == 0:
        return {"Gruppe": name, "α": de(a, 1), "betroffen": f"0 von {s['n']}", "Median der betroffenen": "–", "Q10 bis Q90": "–", "Maximum": "–", "über 1 %": "0", "über 5 %": "0"}
    return {"Gruppe": name, "α": de(a, 1), "betroffen": f"{s['betroffen']} von {s['n']}", "Median der betroffenen": de(s["median"], 2) + " %",
            "Q10 bis Q90": f"{de(s['q10'], 2)} bis {de(s['q90'], 2)} %", "Maximum": de(s["max"], 2) + " %", "über 1 %": str(s["ueber1"]), "über 5 %": str(s["ueber5"])}


zeilen = [_zeile("alle Instanzen", a, alle[a]) for a in C.ALPHAS_RASTER] + [_zeile(gruppe, a, gr[a]) for a in C.ALPHAS_RASTER]
st.dataframe(list(zeilen), hide_index=True, width="stretch")
st.caption("Betroffen: die Lücke liegt bei **beiden** Gleichstandsauflösungen über 1e-6, in Prozent des Optimums nach dem Wurzelkriterium; „über 1 %“ und „über 5 %“ zählen die betroffenen. "
           "Die Größen gelten für α, Verteilungsform und T wie beschrieben, nie für „den“ CVaR.")
st.plotly_chart(build_haeufigkeit({"alle Instanzen": {a: alle[a] for a in C.ALPHAS_RASTER}, gruppe: {a: gr[a] for a in C.ALPHAS_RASTER}}), width="stretch", key="haeufigkeit")
kind, text = E.verdict_haeufigkeit(alle[alpha_stat], alpha_stat, "alle eingefrorenen Instanzen")
getattr(st, kind)(text)
if alpha_stat != float(alpha):
    st.caption(f"Eingefroren sind nur α = 0,5, 0,8 und 0,9; das Verdikt nennt {de(alpha_stat, 1)}. E3 zeigt alle Werte des Gitters.")

st.markdown("**Live: diese Instanz**")
with st.spinner("Rechnet Plan und Teilbaum-Neuplanung (T ≤ 4: unter einer Sekunde bis einige Sekunden) …"):
    res, n_knoten = _pfad(*inst_args, float(alpha))
inst_live, tr_live = _instanz_bauen(*inst_args)
st.caption(f"Zufalls-Seed {int(seed)}: T = {int(T)}, Lieferverzug {int(L)}, ρ = {de(rho, 1)}, δ = {de(cv, 2)}, Bestellgrenze Q = {de(inst_live.U, 2)}, Lagerkosten h = {de(inst_live.h[0], 2)}, "
           f"Fehlmengenkosten b = {de(inst_live.b[0], 2)}, Bestellkosten c = {de(inst_live.c[0], 2)} (Stufe 1), {n_knoten} Knoten, {len(tr_live.dem[tr_live.depth == tr_live.R])} Pfade.")
l1, l2, l3 = st.columns(3)
l1.metric("Pfad-CVaR des Plans", de(res["opt"], 2))
j_tn = res["opt"] * (1 + min(res["g"]))
l2.metric("Pfad-CVaR der TN-Politik", de(j_tn, 2), delta=f"{j_tn - res['opt']:+.2f}".replace(".", ",") + " gegen den Plan", delta_color="inverse")
l3.metric("Lücke der TN", pct(min(res["g"]), 2) if E.urteil_luecke(res["g"]) == "luecke" else "0 %")
k_plan, probs_live = pfadkosten_der_politik(inst_live, tr_live, res["x_plan"])
k_tn, _ = pfadkosten_der_politik(inst_live, tr_live, res["x_tn"])
st.plotly_chart(build_blaetter(k_plan, k_tn, probs_live, float(alpha)), width="stretch", key="blaetter")
kind, text = E.verdict_luecke_instanz(res["g"], float(alpha))
getattr(st, kind)(text)

st.markdown("---")

# --- E3: Regler α und T --------------------------------------------------------------------------------------------------------------------------

st.markdown("## 🔬 E3 · „Mehr Risikoscheu ist mehr Inkonsistenz“? Regler α und T")
st.markdown(
    f"**Eingefroren:** je T = 2 bis 5 {len(daten['sweep']) // len(C.SWEEP_T)} Zufallsinstanzen (Zufalls-Seeds {daten['meta']['sweep_seeds'][0]} bis {daten['meta']['sweep_seeds'][1]}), "
    "sieben Werte α. Links der Anteil der Instanzen mit Wertverlust, rechts die Größe der Lücke der betroffenen (Median)."
)
st.plotly_chart(build_sweep(daten), width="stretch", key="sweep")
st.caption(f"Jeder Punkt beruht auf nur {len(daten['sweep']) // len(C.SWEEP_T)} Instanzen: Kleine Unterschiede zwischen benachbarten Punkten sind Stichprobenschwankung.")
kind, text = E.verdict_sweep(daten, float(alpha))
getattr(st, kind)(text)
blatt_zeilen = []
for T_ in C.SWEEP_T:
    kb = min(r["kleinste_blatt"] for r in daten["sweep"] if r["T"] == T_)
    knoten = next(r["nodes"] for r in daten["sweep"] if r["T"] == T_)
    blatt_zeilen.append({"T": T_, "Knoten": knoten, "kleinste Blattmasse": pct(kb, 2),
                         "α = 0,99": f"{E.sweep_zeile(daten, T_, 0.99)['betroffen']} von {E.sweep_zeile(daten, T_, 0.99)['n']} betroffen"})
st.dataframe(list(blatt_zeilen), hide_index=True, width="stretch")
st.caption("Ist der Tail (1 − α) kleiner als die kleinste Blattmasse, ist der CVaR das Maximum der Pfadkosten: Der Plan ist dann ein Worst-Fall-Plan, und die Lücke ist 0. "
           "Bei T = 2 und α = 0,99 ist das so, bei größerem T gibt es Pfade mit noch kleinerer Masse, und die Lücken kehren zurück.")
st.markdown("**Live: diese Instanz über das α-Gitter**")
with st.spinner("Rechnet Plan und Teilbaum-Neuplanung für sieben Werte α (T = 4: einige Sekunden) …"):
    gitter = _gitter(*inst_args)
st.plotly_chart(build_alpha_kurve(gitter, float(alpha)), width="stretch", key="alpha_kurve")
n_l_g = sum(E.urteil_luecke(g) == "luecke" for g in gitter.values())
st.caption(f"Bei {n_l_g} von {len(gitter)} Werten α weicht die TN für diese Instanz mit Wertverlust ab; rot der eingestellte Wert.")

st.markdown("---")

# --- E4: zwei Wege zur Konsistenz ----------------------------------------------------------------------------------------------------------------

st.markdown("## 🔬 E4 · Zwei Wege zur Konsistenz und ihr Preis")
with st.spinner("Rechnet vier Politiken und die Kontrollen für diese Instanz (T = 4: einige Sekunden) …"):
    kreuz, kontr, ngap = _konsistenz(*inst_args, float(alpha))
tabelle = [{"Politik": name, "Pfad-CVaR": de(v["pfad"], 2), "verschachteltes CVaR": de(v["verschachtelt"], 2)} for name, v in kreuz.items()]
st.dataframe(list(tabelle), hide_index=True, width="stretch")
st.caption(f"Diese Instanz, α = {de(alpha, 2)}. Jede Politik ist in **beiden** Kriterien bewertet. Das Minimum der ersten Spalte hat der Pfad-Plan, das der zweiten der verschachtelte Plan; "
           "die SN erreicht im Pfad-Kriterium den Wert des Plans. Die beiden Spalten sind verschiedene Risikomaße und nicht gegeneinander aufzurechnen. "
           "Zu erwarteten Kosten sagt die Tabelle nichts (E5). Der verschachtelte Plan ist nicht eindeutig: Die Zeile „verschachtelter Plan“ gilt für die Gleichstandsauflösung +1e-6.")
pk = {a: E.preis_der_konsistenz(daten, a) for a in C.ALPHAS_RASTER}
alle_sn = max(pk[a]["sn_max"] for a in C.ALPHAS_RASTER)
ctl = [r["kontrolle"] for r in daten["raster"]]
max_mittel = max(abs(g) for c in ctl for g in c["mittel"])
max_wf = max(abs(g) for c in ctl for g in c["max"])
max_nested = max(abs(r["a"][str(a)]["ngap"]) for r in daten["raster"] for a in C.ALPHAS_RASTER)
st.dataframe(list([
    {"Kriterium der Neuplanung": "Erwartungswert", "größte |Lücke| über die Instanzen": f"{max_mittel:.1e}"},
    {"Kriterium der Neuplanung": "Worst-Fall", "größte |Lücke| über die Instanzen": f"{max_wf:.1e}"},
    {"Kriterium der Neuplanung": "verschachteltes CVaR", "größte |Lücke| über die Instanzen": f"{max_nested:.1e}"},
    {"Kriterium der Neuplanung": "Pfad-CVaR mit Schwellen-Neuplanung (SN)", "größte |Lücke| über die Instanzen": f"{alle_sn:.1e}"},
]), hide_index=True, width="stretch")
st.caption(f"Kontrollzeile: {len(daten['raster'])} eingefrorene Instanzen (verschachtelt und SN: je drei Werte α). Diese Instanz live: Erwartungswert {max(abs(g) for g in kontr['mittel']):.1e}, "
           f"Worst-Fall {max(abs(g) for g in kontr['max']):.1e}, verschachtelt {abs(ngap):.1e}. Ein Wert um 1e-15 ist Rechengenauigkeit, ein Wert um 1e-8 die Toleranz des LP-Lösers (beim verschachtelten CVaR gibt es eine solche Instanz); die SN ist per Konstruktion konsistent (Rockafellar/Uryasev), "
           "die Messung ist nur eine Zahlenprobe.")
kind, text = E.verdict_konsistenz(pk[0.8], 0.8)
getattr(st, kind)(text)
st.dataframe(list([
    {"α": de(a, 1), "verschachteltes Optimum über dem Pfad-Optimum (Median)": de(pk[a]["nopt_ueber_opt_median"], 1) + " %", "kleinster Wert": de(pk[a]["nopt_ueber_opt_min"], 1) + " %",
     "Pfad-CVaR des verschachtelten Plans über dem Pfad-Optimum (Median)": de(pk[a]["nplan_pfad_median"], 1) + " %"} for a in C.ALPHAS_RASTER]), hide_index=True, width="stretch")
st.caption(f"{len(daten['raster'])} eingefrorene Instanzen (verschachtelter Plan bei Gleichstandsauflösung +1e-6; der verschachtelte Plan ist nicht eindeutig, sein Pfad-CVaR hängt an der Gleichstandsauflösung; Betrag und Richtung dieser Abhängigkeit sind hier nicht eingefroren). Einen einzelnen „Preis der Konsistenz“ gibt es nicht: Es sind drei verschiedene Größen; mit der SN ist der Preis im Wurzelkriterium 0, "
           "er besteht aus mehr Zustand (η* und die bisherigen Kosten; im Baum kostenlos, in einer dynamischen Programmierung über den Bestand ein stetiger Zusatzzustand, nicht gemessen).")

st.markdown("---")

# --- E5: Gleichstände (Reiter) -------------------------------------------------------------------------------------------------------------------

with st.expander("🔬 E5 · Gleichstände: gleiche Lücke, verschiedene Pläne"):
    st.markdown(
        "Außerhalb des Tails ist der Plan nicht eindeutig: Es gibt viele Pläne mit demselben Pfad-CVaR. Die TN übernimmt vom Plan nur die Wurzelentscheidung x₁ und löst alle Entscheidungen darunter neu; "
        "Unterschiede der Pläne unterhalb der Wurzel ändern die Lücke deshalb nicht. Die Demo löst den Gleichstand mit einem zweiten Ziel, den erwarteten Kosten mit Gewicht "
        "**+1e-6** und **−1e-6**, und zählt eine Abweichung nur, wenn **beide** Auflösungen eine Lücke zeigen. Der Plan wird danach mit der Kriteriumsfunktion neu bewertet."
    )
    x_p, x_m = res["x_plaene"]
    zeilen5 = [{"Auflösung": "+1e-6", "x₁ (Wurzel)": de(x_p[0], 3), "Lücke der TN": f"{res['g'][0] * 100:.4f} %".replace(".", ",")},
               {"Auflösung": "−1e-6", "x₁ (Wurzel)": de(x_m[0], 3), "Lücke der TN": f"{res['g'][1] * 100:.4f} %".replace(".", ",")}]
    st.dataframe(list(zeilen5), hide_index=True, width="stretch")
    kind, text = E.verdict_gleichstand(res["pd"], res["g"])
    getattr(st, kind)(text)
    r5 = [r["a"][str(a)] for r in daten["raster"] for a in C.ALPHAS_RASTER]
    n_diff = sum(r["pd"] > 1e-6 for r in r5)
    st.markdown(
        f"**Eingefroren ({len(daten['raster'])} Instanzen × 3 Werte α = {len(r5)} Fälle):** In {n_diff} Fällen unterscheiden sich die beiden Pläne (um mehr als 1e-6). "
        f"Der Pfad-CVaR der beiden Pläne unterscheidet sich höchstens um {max(abs(r['g'][0] - r['g'][1]) for r in r5):.1e} (relativ). "
        "Die **erwarteten Kosten** der TN-Politik gegen die des Plans haben je nach Auflösung verschiedene Vorzeichen (im Median bei α = 0,8 und 0,9, bei α = 0,5 nur in einzelnen Instanzen); deshalb macht die Demo **keine Aussage über Mittelkosten**."
    )
    dm = {a: [r["a"][str(a)]["dm"] for r in daten["raster"]] for a in C.ALPHAS_RASTER}
    st.dataframe(list([
        {"α": de(a, 1), "Median der Differenz der erwarteten Kosten, Auflösung +1e-6": de(100 * float(np.median([d[0] for d in dm[a]])), 2) + " %",
         "Auflösung −1e-6": de(100 * float(np.median([d[1] for d in dm[a]])), 2) + " %"} for a in C.ALPHAS_RASTER]), hide_index=True, width="stretch")
    st.caption("Differenz = erwartete Kosten der TN-Politik minus die des Plans, in Prozent des Optimums des Erwartungswerts; Median über alle eingefrorenen Instanzen.")

with st.expander("Verteilungsform: bei α = 0,8 und 0,9 hängt die Größe an den Gewichten, die Häufigkeit kaum"):
    form_stat = {f: {a: E.formen_zeile(daten, f, a) for a in C.ALPHAS_RASTER} for f in (0, 1)}
    st.plotly_chart(build_formen(daten), width="stretch", key="formen")
    st.caption(f"{form_stat[0][0.5]['n']} Instanzen (Zufalls-Seeds {daten['meta']['formen_seeds'][0]} bis {daten['meta']['formen_seeds'][1]}), beide Dreipunktverteilungen mit gleichem Mittel und gleicher Varianz. "
               "Betroffen: " + "; ".join(f"α = {de(a, 1)}: {form_stat[0][a]['betroffen']} (Gauß-Hermite) gegen {form_stat[1][a]['betroffen']} (gleiche Gewichte)" for a in C.ALPHAS_RASTER) +
               ". Darum steht die Größe der Lücke immer mit α und Verteilungsform da, nie als eine Zahl „der“ Inkonsistenz.")

st.markdown("---")

# --- Grenzen -------------------------------------------------------------------------------------------------------------------------------------

st.subheader("🚧 Wo die Annahmen enden")
st.markdown(
    """
| Annahme | Was passiert, wenn sie verletzt ist | Wer setzt an |
|---|---|---|
| **Volle Bäume mit drei Ausprägungen, T höchstens 5** (live höchstens 4) | Für größere Bäume, stetige Verteilungen (etwa einen stetigen AR(1)-Prozess) und andere Stufenzahlen ist die Lücke nicht gemessen. | `baum-verzweigung-demo` fragt, wie groß ein Baum sein muss; hier ist der volle Baum gegeben |
| **Ein-Artikel-Bestand mit Rückstand, Lieferverzug 0 oder 1, stetige Mengen** | Andere Aufgaben (ganzzahlige Mengen, mehrere Artikel, Kapazitätsausbau) sind nicht gemessen. | – |
| **Die TN ist eine von mehreren möglichen Definitionen der Neuplanung** | Andere Neuplaner (zum Beispiel eine zweistufige Näherung wie die NZ der Schwesterdemos) können andere Lücken haben; sie sind nicht gemessen. | `rolling-horizon-demo` (bedingte Quantilregel, ohne CVaR) |
| **„Weicht ab“ heißt „weicht mit Wertverlust ab“** | Abweichen ohne Wertverlust zählt nicht; die Zählung ist eine Untergrenze. | – |
| **Der Pfad-CVaR als Kriterium** | Erwartungswert und Worst-Fall haben im Vehikel dieser Demo keine Lücke (E4); das verschachtelte CVaR ist konsistent, aber ein anderes Kriterium. | `cvar-demo` (eine Entscheidung vor der Nachfrage, danach nur ein Ausgleich ohne Restunsicherheit) |
| **Modell bekannt, Verteilung gegeben** | Parameter, Streuung und Persistenz sind bekannt; die Schätzung aus Daten kommt in der Praxis hinzu. | – |
    """
)
with st.expander("⚠️ Annahmen, Grenzen und bekannte Probleme"):
    st.markdown(
        f"""
**Annahmen.** Ein-Artikel-Bestand mit Nachlieferung des Rückstands; Bestellmenge stetig, 0 ≤ q ≤ Q; Nachfrage je Knoten mit drei Ausprägungen (bei 0 abgeschnitten); der Baum ist die
Verteilung (keine Stichprobe, keine Fortsetzungsregel). Alle Daten sind erfunden.

**Grenzen.**
- Die Zahlen sind **Messungen dieser Demo** für das beschriebene Vehikel und die beschriebene Neuplanung; die Größe gilt je α und Verteilungsform (E2, E3), nicht für „den“ CVaR.
- Die Zählung „betroffen“ ist eine Untergrenze (Abweichen ohne Wertverlust zählt nicht).
- Das Winzbeispiel hat nur in einem Teil des Reglerbereichs eine Lücke (Karte in E1); „Plan und TN stimmen überein“ ist dort das richtige Verdikt.
- Es gibt keine Aussage über erwartete Kosten (E5) und keinen einzelnen „Preis der Konsistenz“ (E4).

**Bekannte Probleme und Unsicherheiten.**
- Die Messzahlen stammen vom **Generator dieser Demo** (SplitMix64) und von `highspy` 1.16.1 mit einem Thread; eine frühere Vormessung mit anderem Generator fand dieselbe **Zahl** betroffener Instanzen,
  aber **kleinere Lücken** (Median unter 0,5 % statt 0,85 bis 3,2 %); die Ursache dieses Größenunterschieds ist **nicht geklärt**.
- Die Lücken sind bis auf Rundung und Löser-Toleranz gegen die eingefrorene Datei stabil (`tools/zks_make_tables.py --check`; eine Nachrechnung mit zweitem Löser oder auf anderer Plattform ist nicht gemessen); Größen, die an Gleichständen des verschachtelten Plans hängen (Pfad-CVaR des verschachtelten Plans, erwartete Kosten, Unterschied der Pläne), sind es nicht. Linux-CI und Streamlit-Cloud sind für die Rechenzeiten **nicht gemessen**.
- Die Literaturangaben unter „Mathematische Formulierung“ sind nicht im Volltext gelesen und **vor einer Veröffentlichung am Original zu prüfen**.
- Nicht mit einem echten Mausklick im Browser getestet: Die Oberfläche ist mit dem AppTest geprüft; die Sichtprüfung steht aus.
        """
    )

st.markdown("---")

with st.expander("📐 Mathematische Formulierung"):
    # erklaerseite:lesehilfe:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/zeitkonsistenz-erklaert.json, nicht von Hand ändern)
    st.markdown(
        r"""
**Lesehilfe.** Gegeben sind ein Nachfragebaum mit Knoten $k$ (Elternknoten $q(k)$, Wahrscheinlichkeit $p_k$ des Pfades bis $k$, Nachfrage $d_k$) und die Kosten. Gesucht ist ein Plan $x$ (eine Bestellmenge je Knoten mit Kindern), der nur von der Beobachtung bis zum Knoten abhängt, und die Frage, wie weit eine Neuplanung nach einer Beobachtung dem Plan folgt.

| Symbol | Bedeutung |
|---|---|
| $T$ | Zahl der Stufen (Entscheidungen) |
| $x_k$ | Bestellmenge am Knoten $k$, $0 \le x_k \le Q$ |
| $y_k = y_k^+ - y_k^-$ | Bestand am Ende des Knotens $k$ (Überbestand $y^+$, Rückstand $y^-$) |
| $h, b, c$ | Lager-, Fehlmengen-, Bestellkosten je Einheit |
| $C_\ell$, $p_\ell$ | Pfadkosten des Blatts $\ell$ (alle Kosten von der Wurzel bis $\ell$) und seine Wahrscheinlichkeit |
| $\alpha$ | Konfidenzniveau; der Tail ist die teuerste Masse $1-\alpha$ |
| $\eta$, $\eta^*$ | Schwelle (Value at Risk) in der Rockafellar/Uryasev-Darstellung; $\eta^*$ ist die Schwelle des Plans |
| $s_k$ | bisherige Kosten bis zum Knoten $k$ (versunken) |
| $J_{\text{Pfad}}$ | Pfad-CVaR einer Politik, im Kriterium der Wurzel gemessen |
| $V_k$ | Knotenwert des verschachtelten CVaR |

[Schritt für Schritt erklärt, mit Herleitung und Literatur](https://sebastianhanisch.net/zeitkonsistenz-erklaert.html#fachleute)
        """
    )
    # erklaerseite:lesehilfe:end
    st.markdown(
        r"""
**Lesehilfe.** Gegeben sind ein Nachfragebaum mit Knoten $k$ (Elternknoten $q(k)$, Wahrscheinlichkeit $p_k$ des Pfades bis $k$, Nachfrage $d_k$) und die Kosten. Gesucht ist ein Plan $x$
(eine Bestellmenge je Knoten mit Kindern), der nur von der Beobachtung bis zum Knoten abhängt.

| Symbol | Bedeutung |
|---|---|
| $T$ | Zahl der Stufen (Entscheidungen) |
| $x_k$ | Bestellmenge am Knoten $k$, $0 \le x_k \le Q$ |
| $y_k = y_k^+ - y_k^-$ | Bestand am Ende des Knotens $k$ (Überbestand $y^+$, Rückstand $y^-$) |
| $h, b, c$ | Lager-, Fehlmengen-, Bestellkosten je Einheit |
| $C_\ell$ | Pfadkosten des Blatts $\ell$ (alle Kosten von der Wurzel bis $\ell$) |
| $\alpha$ | Konfidenzniveau; der Tail ist die teuerste Masse $1-\alpha$ |
| $\eta$ | Schwelle (Value at Risk) in der Rockafellar/Uryasev-Darstellung |

**Bestand (Lieferverzug 0):**
$$y_k = y_{q(k)} + x_{q(k)} - d_k, \qquad y_k = y_k^+ - y_k^-, \qquad y_k^+, y_k^- \ge 0$$

**Pfadkosten:**
$$C_\ell = \sum_{k \in \mathrm{Pfad}(\ell)} \bigl(c\,x_{q(k)} + h\,y_k^+ + b\,y_k^-\bigr)$$

**Pfad-CVaR und Plan** (Rockafellar/Uryasev: ein LP über den ganzen Baum):
$$\min_{x,\,\eta}\ \eta + \frac{1}{1-\alpha} \sum_{\ell} p_\ell\,(C_\ell - \eta)^+$$

**Teilbaum-Neuplanung (TN)** am Knoten $k$ mit den bisherigen Kosten $s_k$ (versunken): die erste Entscheidung von
$$\arg\min_{x}\ \mathrm{CVaR}_\alpha\bigl(s_k + C_{\text{Rest}} \mid k\bigr)$$
**Lücke** (immer im Kriterium der Wurzel):
$$\text{Lücke} = \frac{J_{\text{Pfad}}(\text{Politik der TN}) - J_{\text{Pfad}}(\text{Plan})}{J_{\text{Pfad}}(\text{Plan})} \ \ge\ 0$$

(mathematisch, weil der Plan optimal ist; in den Rechnungen bis auf Rundung und Löser-Toleranz)

**Schwellen-Neuplanung (SN):** bei festgehaltener Schwelle $\eta^*$ des Plans ist die Aufgabe ein Erwartungswertproblem in (Knoten, bisherige Kosten):
$$\min_{x}\ \mathbb{E}\bigl[(C - \eta^*)^+\bigr]$$

**Verschachteltes CVaR:** $V_k = \text{Kosten}_k + \mathrm{CVaR}_\alpha\bigl(V_{\text{Kinder}(k)}\bigr)$, rekursiv; ein anderes Kriterium mit anderem Zahlenwert.

**Das Winzbeispiel** ($T = 2$, $Q = 2$, $h = 1$, $b = 3$, Nachfrage $0$ oder $1$ mit je $\tfrac12$, $\alpha = \tfrac12$): Plan $(\tfrac{15}{16}, \tfrac{1}{16}, \tfrac{13}{16})$ mit
Pfad-CVaR $\tfrac{23}{16}$; die TN fährt $(\tfrac{15}{16}, 0, \tfrac{13}{16})$ mit $\tfrac{24}{16}$.

**Hinweis zu anderen Risikomaßen.** Das entropische Maß (Exponentialnutzen) ist über Stufen „verschachtelt gleich statisch“ (Turmeigenschaft); das haben die Tests der Demo am Winzbeispiel
numerisch geprüft. Das gilt nicht für den CVaR.

**Literatur** (kein Original im Volltext gelesen; Stufen: Abstract oder Suchtreffer; Angaben ohne Titel, weil Titel und Seitenzahlen **vor einer Veröffentlichung am Original zu prüfen** sind):

- Rockafellar & Uryasev, *Optimization of Conditional Value-at-Risk*, Journal of Risk 2(3), 2000, S. 21–41 (LP-Darstellung; Angabe aus der `cvar-demo` übernommen);
- Boda & Filar 2006, Math. Methods Oper. Res. 63(1), S. 169–186 (ein Beispiel, dass der CVaR im mehrstufigen Fall nicht zeitkonsistent sein muss; Suchtreffer);
- Shapiro 2009, Operations Research Letters (Zeitkonsistenz als Optimierungsfrage: manche risikoaversen Ansätze sind konsistent, andere nicht; Abstract);
- Homem-de-Mello & Pagnoncelli 2016, EJOR 249(1) (eigene Definition der Zeitkonsistenz, verschachtelte Form mit algorithmischen Nachteilen; Abstract);
- Bäuerle & Ott 2011, Math. Methods Oper. Res. 74(3) (Zustand um die Schwelle erweitert; Suchtreffer);
- Rudloff, Street & Valladão 2014, EJOR 234(3), S. 743–750 (die rekursive Zielfunktion hat keine unmittelbare Deutung; Maß für die Lücke zeitinkonsistenter Politiken; Suchtreffer);
- Pflug & Pichler 2016, Math. Oper. Res. 41(2), S. 682–699 (Zerlegungssatz; ohne Maßwechsel sind nur Erwartungswert und essentielles Supremum zeitkonsistent, Rahmenbedingungen nicht gelesen; Suchtreffer);
- Shapiro & Ugurlu, *Decomposability and time consistency of risk averse multistage programs* (arXiv 1806.01497; zwei Wege zur Zeitkonsistenz; Abstract). Das Winzbeispiel ist eigen.
        """
    )

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zur Reihe: [Unsicherheit: von EVPI bis rollierend](https://sebastianhanisch.net/konzepte-optimierung-unsicherheit.html)."
)

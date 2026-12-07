"""Plotly-Abbildungen. Alle Achsen sind gesperrt (fixedrange), damit Touch-Geräte beim Scrollen nicht am Diagramm hängen bleiben.
Zahlen mit Dezimalkomma (`separators=",."`); Beschriftungen als Annotationen, nicht als Text-Spuren (DEMO-PLAYBOOK §3)."""

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import zks_constants as C
import zks_evaluation as E
from zks_scenario import FORM_NAMEN


def lock_axes(fig):
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    return fig


def _base(fig, height=360):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=-0.22), plot_bgcolor="rgba(0,0,0,0)", separators=",.")
    return lock_axes(fig)


def build_winz_baum(a: dict):
    """Entscheidungsbaum des Winzbeispiels: Wurzel links, Beobachtung d₁ (0 oder 1), danach die zweite Bestellung nach Plan, TN und SN."""
    fig = go.Figure()
    kanten = [((0, 0), (1, 1)), ((0, 0), (1, -1)), ((1, 1), (2, 1.5)), ((1, 1), (2, 0.5)), ((1, -1), (2, -0.5)), ((1, -1), (2, -1.5))]
    for (x0, y0), (x1, y1) in kanten:
        fig.add_trace(go.Scatter(x=[x0, x1], y=[y0, y1], mode="lines", line=dict(color="rgba(128,128,128,0.7)", width=2), hoverinfo="skip", showlegend=False))
    kn = [(0, 0), (1, 1), (1, -1), (2, 1.5), (2, 0.5), (2, -0.5), (2, -1.5)]
    fig.add_trace(go.Scatter(x=[k[0] for k in kn], y=[k[1] for k in kn], mode="markers", marker=dict(size=11, color=C.COLOR_PLAN), hoverinfo="skip", showlegend=False))
    p, q = a["p"], 1 - a["p"]
    xp, xt, xs = a["x_plan"], a["x_tn"], a["x_sn"]

    def ann(x, y, text, anchor="left"):
        fig.add_annotation(x=x, y=y, text=text, showarrow=False, xanchor=anchor, align="left", bgcolor="rgba(255,255,255,0.85)", font=dict(color="#222", size=12))

    ann(-0.08, 0.0, f"Plan: x₁ = {E.de(xp[0], 4)}", anchor="right")
    ann(1.05, 1.0, f"Nachfrage d₁ = 0 (Wahrsch. {E.de(q, 2)})<br>Plan x₂ = {E.de(xp[1], 4)}<br>TN x₂ = {E.de(xt[1], 4)}<br>SN x₂ = {E.de(xs[1], 4)}")
    ann(1.05, -1.0, f"Nachfrage d₁ = 1 (Wahrsch. {E.de(p, 2)})<br>Plan x₂ = {E.de(xp[2], 4)}<br>TN x₂ = {E.de(xt[2], 4)}<br>SN x₂ = {E.de(xs[2], 4)}")
    for y, name, kp, kt in zip([1.5, 0.5, -0.5, -1.5], ["(0,0)", "(0,1)", "(1,0)", "(1,1)"], a["k_plan"], a["k_tn"]):
        ann(2.05, y, f"{name}: Plan {E.de(kp, 3)} · TN {E.de(kt, 3)}")
    fig.update_xaxes(visible=False, range=[-0.9, 3.7])
    fig.update_yaxes(visible=False, range=[-2.0, 2.0])
    return _base(fig, 330)


def build_winz_pfade(a: dict):
    """Pfadkosten der vier Pfade je Politik (Plan, TN) mit der Wahrscheinlichkeit im Namen; die Pfade mit den höchsten Kosten bilden den Tail."""
    namen = [f"({d1},{d2})<br>Wahrsch. {E.de(w, 3)}" for (d1, d2), w in zip([(0, 0), (0, 1), (1, 0), (1, 1)], a["probs"])]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=namen, y=list(a["k_plan"]), name="Plan (Pfad-CVaR-Optimum)", marker_color=C.COLOR_PLAN))
    fig.add_trace(go.Bar(x=namen, y=list(a["k_tn"]), name="Teilbaum-Neuplanung", marker_color=C.COLOR_TN))
    fig.update_layout(barmode="group", yaxis_title="Pfadkosten", xaxis_title="Pfad (Nachfrage Stufe 1, Stufe 2)")
    return _base(fig, 330)


def build_winz_karte(karte: dict, b: int, alpha: float, p: float):
    """Karte der Lücke (Prozent des Optimums) über (b, α) bei festem p; die eingestellte Zelle ist umrandet. Zellen ohne Lücke zeigen „–“."""
    z = [[(100.0 * v if u == "luecke" else 0.0) for v, u in zip(zl, zu)] for zl, zu in zip(karte["luecke"], karte["urteil"])]
    text = [["–" if u == "keine" else ("?" if u == "offen" else E.de(100.0 * v, 1)) for v, u in zip(zl, zu)] for zl, zu in zip(karte["luecke"], karte["urteil"])]
    fig = go.Figure(go.Heatmap(z=z, x=[E.de(a_, 1) for a_ in karte["alpha"]], y=[str(b_) for b_ in karte["b"]], text=text, texttemplate="%{text}",
                               colorscale=[[0, "rgba(240,240,240,1)"], [1, "#C0504D"]], zmin=0, showscale=False, hoverinfo="skip"))
    if alpha in karte["alpha"] and b in karte["b"]:
        i, j = karte["alpha"].index(alpha), karte["b"].index(b)
        fig.add_shape(type="rect", x0=i - 0.5, x1=i + 0.5, y0=j - 0.5, y1=j + 0.5, line=dict(color="#222", width=3))
    fig.update_layout(xaxis_title="Konfidenzniveau α", yaxis_title="Fehlmengenkosten b")
    return _base(fig, 320)


def build_haeufigkeit(zeilen: dict):
    """Median der betroffenen (Balken) mit Q10 bis Q90 (Fehlerbalken) je α und Gruppe; `zeilen`: {Gruppenname: {α: Statistik}}."""
    fig = go.Figure()
    farben = [C.COLOR_PLAN, C.COLOR_TN]
    for (name, st_), farbe in zip(zeilen.items(), farben):
        xs = [E.de(a, 1) for a in st_ if st_[a]["median"] is not None]
        med = [st_[a]["median"] for a in st_ if st_[a]["median"] is not None]
        oben = [st_[a]["q90"] - st_[a]["median"] for a in st_ if st_[a]["median"] is not None]
        unten = [st_[a]["median"] - st_[a]["q10"] for a in st_ if st_[a]["median"] is not None]
        fig.add_trace(go.Bar(x=xs, y=med, name=name, marker_color=farbe, error_y=dict(type="data", symmetric=False, array=oben, arrayminus=unten)))
    fig.update_layout(barmode="group", xaxis_title="Konfidenzniveau α", yaxis_title="Lücke der betroffenen, % des Optimums (Median, Q10 bis Q90)")
    return _base(fig, 330)


def build_blaetter(k_plan, k_tn, probs, alpha: float):
    """Pfadkosten je Blatt (Pfad), sortiert nach den Plankosten absteigend: links der Tail des Plans (die teuerste (1 − α)-Masse), rechts der Rest."""
    k_plan, k_tn, probs = np.asarray(k_plan), np.asarray(k_tn), np.asarray(probs)
    o = np.argsort(-k_plan, kind="stable")
    x = np.arange(len(o))
    fig = go.Figure()
    fig.add_trace(go.Bar(x=x, y=k_plan[o], name="Plan", marker_color=C.COLOR_PLAN))
    fig.add_trace(go.Bar(x=x, y=k_tn[o], name="Teilbaum-Neuplanung", marker_color=C.COLOR_TN))
    kum = np.cumsum(probs[o])
    grenze = int(np.searchsorted(kum, 1 - alpha - 1e-12))
    fig.add_vline(x=grenze + 0.5, line=dict(color="#222", dash="dot"))
    fig.add_annotation(x=grenze + 0.5, y=1.0, yref="paper", text=f"Tail des Plans: die teuersten {E.pct(1 - alpha, 1)} der Masse", showarrow=False, xanchor="right", yanchor="top",
                       bgcolor="rgba(255,255,255,0.85)", font=dict(color="#222", size=12))
    fig.update_layout(barmode="group", xaxis_title="Pfade, sortiert nach den Plankosten (teuerster links)", yaxis_title="Pfadkosten")
    return _base(fig, 330)


def build_alpha_kurve(g_je_alpha: dict, alpha_aktiv: float):
    """Lücke der TN in Prozent für die eine Instanz über das α-Gitter; Balken ohne Lücke bleiben leer (Höhe 0)."""
    xs = [E.de(a, 2) for a in g_je_alpha]
    ys = [100.0 * max(min(g), 0.0) if E.urteil_luecke(g) == "luecke" else 0.0 for g in g_je_alpha.values()]
    farben = [C.COLOR_TN if a == alpha_aktiv else C.COLOR_NEUTRAL for a in g_je_alpha]
    fig = go.Figure(go.Bar(x=xs, y=ys, marker_color=farben))
    fig.update_layout(xaxis_title="Konfidenzniveau α", yaxis_title="Lücke der TN, % des Optimums", showlegend=False)
    return _base(fig, 300)


def build_sweep(daten: dict):
    """Zwei Felder: Zahl der betroffenen Instanzen (von 30) und Median der betroffenen über α, je T."""
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Anteil der Instanzen mit Wertverlust, %", "Median der Lücke der betroffenen, %"))
    farben = {2: "#8c8c8c", 3: "#4c78a8", 4: C.COLOR_PLAN, 5: C.COLOR_TN}
    for T in C.SWEEP_T:
        zeilen = [E.sweep_zeile(daten, T, a) for a in C.SWEEP_ALPHAS]
        xs = [E.de(a, 2) for a in C.SWEEP_ALPHAS]
        fig.add_trace(go.Scatter(x=xs, y=[100.0 * z["betroffen"] / z["n"] for z in zeilen], mode="lines+markers", name=f"T = {T}", line=dict(color=farben[T]),
                                 legendgroup=f"T{T}"), row=1, col=1)
        fig.add_trace(go.Scatter(x=xs, y=[z["median"] if z["median"] is not None else None for z in zeilen], mode="lines+markers", name=f"T = {T}",
                                 line=dict(color=farben[T]), legendgroup=f"T{T}", showlegend=False), row=1, col=2)
    fig.update_xaxes(title_text="Konfidenzniveau α")
    return _base(fig, 360)


def build_formen(daten: dict):
    """Median der Lücke der betroffenen je α und Verteilungsform (60 Instanzen)."""
    fig = go.Figure()
    for form, farbe in ((0, C.COLOR_PLAN), (1, C.COLOR_TN)):
        zeilen = [E.formen_zeile(daten, form, a) for a in C.ALPHAS_RASTER]
        fig.add_trace(go.Bar(x=[E.de(a, 1) for a in C.ALPHAS_RASTER], y=[z["median"] for z in zeilen], name=FORM_NAMEN[form], marker_color=farbe))
    fig.update_layout(barmode="group", xaxis_title="Konfidenzniveau α", yaxis_title="Median der Lücke der betroffenen, %")
    return _base(fig, 300)

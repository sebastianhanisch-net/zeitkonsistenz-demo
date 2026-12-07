"""Szenario: Instanzen des Vehikels (Ein-Artikel-Bestand mit Rückstand und Lieferverzug, alle Daten erfunden) und ihr Nachfragebaum.

Der Baum IST die Verteilung (volle Aufzählung, höchstens drei Ausprägungen je Knoten): es gibt keine Stichprobe und keine Fortsetzungsregel.
Jeder Parameter der Zufallsinstanz verbraucht genau einen Zufallswert, damit eine Einzelvariation die übrigen nicht verschiebt."""

import numpy as np

from zks_rng import SplitMix64

# Dreipunkt-Verteilung je Knoten: (Abstände in Standardabweichungen, Gewichte); Mittel und Varianz sind in beiden Fällen exakt.
GAUSS_HERMITE = (np.array([-np.sqrt(3.0), 0.0, np.sqrt(3.0)]), np.array([1 / 6, 2 / 3, 1 / 6]))
GLEICHE_GEWICHTE = (np.array([-np.sqrt(1.5), 0.0, np.sqrt(1.5)]), np.array([1 / 3, 1 / 3, 1 / 3]))
FORMEN = {0: GAUSS_HERMITE, 1: GLEICHE_GEWICHTE}
FORM_NAMEN = {0: "Gauß-Hermite (Gewichte 1/6, 2/3, 1/6)", 1: "gleiche Gewichte (je 1/3)"}


class Instanz:
    """Parameter eines Bestandsproblems über T Stufen (siehe README-Tabelle): Lieferverzug L, Persistenz rho, Streuung cv, Bestellgrenze U, Kosten c, h, b."""


class Baum:
    """Nachfragebaum in Knotenform (Eltern vor Kindern): parent, depth, dem (Nachfrage am Knoten), prob (Pfadwahrscheinlichkeit), ch (Kinderlisten)."""


def erzeuge_instanz(seed, T=None, L=None, rho=None, cv=None) -> Instanz:
    """Zufallsinstanz aus dem Zufalls-Seed; wer T, L, rho oder cv angibt, überschreibt den gezogenen Wert (die übrigen Werte bleiben gleich)."""
    r = SplitMix64(seed * 1000003 + 17)
    u = [r.random() for _ in range(16)]
    i = Instanz()
    i.T = T if T is not None else 3 + int(u[0] * 2)
    i.L = L if L is not None else int(u[1] * 2)
    i.rho = rho if rho is not None else (0.0 if u[2] < 0.5 else 0.3 + 0.6 * u[3])
    i.cv = cv if cv is not None else 0.15 + 0.30 * u[4]
    base = 5 + 4 * u[5]
    amp = 0.2 * u[6]
    i.mu = np.array([base * (1 + amp * np.sin(2 * np.pi * (t / 4 + u[7]))) for t in range(i.T)])
    camp = 0.25 * u[8]
    i.c = np.array([1.0 * (1 + camp * (2 * ((u[9] * 7 + t * 0.37) % 1) - 1)) for t in range(i.T)])
    i.h = np.full(i.T, 0.1 + 0.5 * u[10])
    i.b = np.full(i.T, 1.0 + 3.0 * u[11])
    i.U = (1.3 + 1.2 * u[12]) * base
    i.y0 = 1.5 * u[13] * base
    i.p0 = i.L * base * u[14]
    i.seed = seed
    return i


def baue_baum(inst: Instanz, form: int = 0) -> Baum:
    """Voller Baum mit T Stufen und drei Kindern je Knoten (3 + 9 + ... Knoten unter der Wurzel); Nachfrage bei 0 abgeschnitten.
    Der Mittelwert der Stufe s folgt dem Markov-Muster m = mu_s + rho · (Vorgängernachfrage − mu_(s−1)); die Streuung wird mit sqrt(1 − rho²) gedämpft."""
    z, w = FORMEN[form]
    parent, depth, dem, prob = [-1], [0], [0.0], [1.0]
    ebene = [0]
    for s in range(1, inst.T + 1):
        naechste = []
        for q in ebene:
            dprev = dem[q] if s > 1 else inst.mu[0]
            mu_prev = inst.mu[s - 2] if s > 1 else inst.mu[0]
            m = inst.mu[s - 1] + inst.rho * (dprev - mu_prev)
            sd = inst.cv * inst.mu[s - 1] * (np.sqrt(1 - inst.rho ** 2) if s > 1 else 1.0)
            for zi, wi in zip(z, w):
                parent.append(q)
                depth.append(s)
                dem.append(max(m + sd * zi, 0.0))
                prob.append(prob[q] * wi)
                naechste.append(len(parent) - 1)
        ebene = naechste
    return _baum_aus_listen(parent, depth, dem, prob, inst.T)


def _baum_aus_listen(parent, depth, dem, prob, R) -> Baum:
    t = Baum()
    t.parent = np.array(parent)
    t.depth = np.array(depth)
    t.dem = np.array(dem, float)
    t.prob = np.array(prob, float)
    t.n = len(parent)
    t.R = R
    t.ch = [[] for _ in range(t.n)]
    for n in range(1, t.n):
        t.ch[t.parent[n]].append(n)
    return t


def teilbaum(tr: Baum, m: int) -> Baum:
    """Der Teilbaum unter dem Knoten m als eigener Baum (Wurzel = m, Wahrscheinlichkeiten bedingt auf m); `map` gibt die Knoten des Ursprungsbaums an."""
    nodes = [m]
    i = 0
    while i < len(nodes):
        nodes.extend(tr.ch[nodes[i]])
        i += 1
    nodes = sorted(nodes, key=lambda n: (tr.depth[n], n))
    idx = {n: k for k, n in enumerate(nodes)}
    s = _baum_aus_listen([-1] + [idx[tr.parent[n]] for n in nodes[1:]], tr.depth[nodes] - tr.depth[m], tr.dem[nodes], tr.prob[nodes] / tr.prob[m], tr.R - int(tr.depth[m]))
    s.map = nodes
    return s


def winzbeispiel(b: float = 3.0, p: float = 0.5):
    """Das Winzbeispiel: T = 2, Lieferverzug 0, Anfangsbestand 0, Bestellkosten 0, Q = 2, Lagerkosten 1, Fehlmengenkosten b, Nachfrage je Stufe 0 oder 1
    (1 mit Wahrscheinlichkeit p). Rückgabe (Instanz, Baum mit 7 Knoten: Wurzel, zwei Kinder, vier Blätter)."""
    inst = Instanz()
    inst.T, inst.L, inst.rho, inst.cv = 2, 0, 0.0, 0.0
    inst.mu = np.array([p, p])
    inst.c = np.zeros(2)
    inst.h = np.ones(2)
    inst.b = b * np.ones(2)
    inst.U, inst.y0, inst.p0, inst.seed = 2.0, 0.0, 0.0, 0
    q = 1 - p
    tr = _baum_aus_listen([-1, 0, 0, 1, 1, 2, 2], [0, 1, 1, 2, 2, 2, 2], [0, 0, 1, 0, 1, 0, 1], [1, q, p, q * q, q * p, p * q, p * p], 2)
    return inst, tr

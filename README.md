# Zeitkonsistenz – ein Plan, den man später selbst nicht mehr befolgt – Streamlit-Demo

**[→ Demo live ausprobieren](https://sebastianhanisch-zeitkonsistenz-demo.streamlit.app/)**
Quellcode: [github.com/sebastianhanisch-net/zeitkonsistenz-demo](https://github.com/sebastianhanisch-net/zeitkonsistenz-demo)

Viertes Stück des Abschnitts „Mehrere Stufen“ der **Optimierung-unter-Unsicherheit-Linie** der „Konzepte“-Reihe für die Website „Sebastian Hanisch – Operations Research und Machine Learning“.
**Kante in der Linie:** Sie führt die Frage der `cvar-demo` weiter: Dort fällt eine Entscheidung vor der Nachfrage; danach folgt nur ein Ausgleich (Umlagerung und Zukauf) ohne Restunsicherheit, es bleibt also keine Beobachtung zwischen zwei
Entscheidungen. Hier kommt die **Reihenfolge** dazu: Entscheidungen, Beobachtungen, Entscheidungen. Die `rolling-horizon-demo` rechnet ein anderes Neuplanungsverfahren (Bestellung aus dem bedingten Quantil, ohne CVaR; die „Neuplanung zweistufig“ der Schwesterdemos ist ein weiteres, hier nicht gemessenes Verfahren); die
`baum-waechst-demo` fragt, warum der Baum so schnell wächst und was stattdessen rechnet; hier ist der volle Baum gegeben und die Frage gilt dem **Kriterium**. Weitere Stücke desselben Abschnitts sind `baum-verzweigung-demo`, `sddp-demo` und
`entscheidungsregel-demo`.
Das Vehikel ist ein Ein-Artikel-Bestand mit Rückstand und stetigen Bestellmengen, alle Daten sind erfunden.

## Warum dieses Problem

Wer den CVaR der **gesamten Pfadkosten** minimiert, bekommt einen **Plan**: für jede mögliche Zukunft eine Entscheidung. Löst er nach jeder Beobachtung die **Restaufgabe** mit demselben Kriterium neu
(**Teilbaum-Neuplanung**, TN) und setzt nur deren erste Entscheidung um, tut er in diesem Ein-Artikel-Vehikel mit vollen Dreipunktbäumen (T = 3 oder 4, α = 0,5 bis 0,9) in 426 bis 444 von 450 Zufallsinstanzen nicht mehr, was der Plan vorsah, und fährt im Kriterium der Wurzel schlechter. Die Demo rechnet das an einem
Winzbeispiel von Hand nach, misst es an 450 Zufallsinstanzen und zeigt, wann es **nicht** passiert und welche zwei Auswege es gibt.

## Befunde und Korrekturen gegenüber dem Plan

Beim Bau wurde alles neu gemessen (Zufalls-Seeds, Generator und Löser des Plans, `highspy` 1.16.1). Abweichungen von den Vormessungen im Plan:

- **Anzahl und Größe bestätigt** (444 / 443 / 426 von 450; Mediane 0,85 / 3,16 / 2,16 %; die Tabellen von Raster, Sweep und Verteilungsform stimmen bis auf die letzte angegebene Stelle mit dem Plan überein).
- **Preis der Konsistenz anders als im Plan:** Der Plan nannte für das verschachtelte Optimum über dem Pfad-Optimum im Median 5,2 / 16,6 / 15,1 % (150 Instanzen); über alle 450 Instanzen sind es
  **5,3 / 18,1 / 15,9 %** (kleinster Wert 1,0 / 3,8 / 3,4 %). Der Pfad-CVaR des verschachtelten Plans über dem Pfad-Optimum liegt im Median bei 1,2 / 5,2 / 6,9 % (Plan: 1,24 / 4,87 / 6,70 %, 150 Instanzen), bei der Gleichstandsauflösung +1e-6; der verschachtelte Plan ist nicht eindeutig, sein Pfad-CVaR hängt an der Gleichstandsauflösung; Betrag und Richtung dieser Abhängigkeit sind hier nicht eingefroren.
  Die Aussage „nicht vergleichbar, kein einzelner Preis“ bleibt.
- **Kontrollen wie im Plan:** Erwartungswert, Worst-Fall und SN haben bei allen 450 Instanzen eine Lücke von höchstens 2e-15 (Worst-Fall bis 8,2e-16, Plan: 3,6e-16). Beim verschachtelten CVaR
  gibt es genau einen Ausreißer (Zufalls-Seed 1044, α = 0,5: −3,0e-8, Toleranz des LP-Lösers), sonst höchstens 7,4e-16; das ist die Zahl des Plans.
- **Gleichstände:** Der größte Unterschied der beiden Lücken ist 2,5e-16 (Plan: 5,3e-16); die Auflösungen geben weiter verschiedene Pläne mit derselben Lücke.
- **Winzbeispiel, Reglerbereich:** Der Plan nannte Fehlmengenkosten b = 1 bis 6 **und** 45 Zellen. Gebaut ist b = 1 bis 5 (9 Werte α × 5 Werte b = 45 Zellen); bei p = ½ zeigen 16 von 45 Zellen eine Lücke
  (so im Plan), mit b = 6 wären es 20 von 54.
- **Maximum des Medians über α:** Der Plan nannte α = 0,75 bis 0,9. Die Maxima liegen je nach T bei α = 0,9 (T = 2, 3,5 %), 0,75 (T = 3, 3,4 %), 0,95 (T = 4, 2,7 %) und 0,9 (T = 5, 2,4 %).
  Die Aussage „nicht monoton in α“ gilt.
- **Eine Größe des Plans bleibt ungeklärt:** Eine frühere Vormessung mit einem anderen Generator fand dieselbe **Anzahl** betroffener Instanzen, aber Mediane unter 0,5 %. Die Ursache ist weiter offen.

## Modell

**Vehikel.** Ein Artikel, T Stufen, Anfangsbestand y₀; vor jeder Stufe wird bestellt (0 ≤ x ≤ Q, stetig), dann kommt die Nachfrage; Rückstand wird nachgeliefert. Kosten je Stufe: Lager h, Fehlmenge b,
Bestellung c je Einheit. Lieferverzug L = 0 (Bestellung trifft vor der Nachfrage ein) oder L = 1 (eine Stufe später). Die Nachfrage ist ein Baum mit drei Ausprägungen je Knoten (Gauß-Hermite: ±√3
Standardabweichungen mit Gewichten 1/6, 2/3, 1/6; als Gegenprobe gleiche Gewichte 1/3 bei ±√1,5), bei 0 abgeschnitten, mit Markov-Persistenz ρ. **Der Baum ist die Verteilung**: keine Stichprobe,
keine Fortsetzungsregel.

| Größe | Bedeutung | Raster (450 Instanzen) | Winzbeispiel |
|---|---|---|---|
| T | Stufen | 3 oder 4 (Sweep: 2 bis 5) | 2 |
| L | Lieferverzug (Perioden) | 0 oder 1 | 0 |
| ρ | Persistenz der Nachfrage (Markov) | 0 (232 Instanzen) oder 0,3 bis 0,9 (218) | – |
| δ | Streuung (Variationskoeffizient) | 0,15 bis 0,45 | – |
| Q | Bestellgrenze | 1,3 bis 2,5 mittlere Nachfragen | 2 |
| h, b, c | Lager-, Fehlmengen-, Bestellkosten je Einheit | h 0,1 bis 0,6; b 1 bis 4; c etwa 1 | 1, 3, 0 |

**Definitionen, getrennt gehalten.**

1. **Pfad-CVaR** (α ist das Konfidenzniveau wie in der `cvar-demo`: der Tail ist die teuerste (1 − α)-Masse): CVaR_α der gesamten Pfadkosten, ein lineares Programm nach Rockafellar und Uryasev. Der **Plan** ist sein Optimum.
2. **Teilbaum-Neuplanung (TN):** setzt die erste Entscheidung des Plans um und löst nach jeder Beobachtung die Restaufgabe mit **demselben Kriterium auf der bedingten Verteilung der Restkosten**; die bisherigen
   Kosten sind versunken. Nur deren erste Entscheidung wird umgesetzt.
3. **Lücke** = (Pfad-CVaR der TN-Politik − Pfad-CVaR des Plans) / Pfad-CVaR des Plans, immer im **Kriterium der Wurzel** gemessen. „Weicht ab“ heißt **„weicht mit Wertverlust ab“**: Die Lücke liegt bei
   **beiden** Gleichstandsauflösungen (zweites Ziel „erwartete Kosten“ mit Gewicht +1e-6 und −1e-6) über 1e-6. Abweichen ohne Wertverlust zählt nicht; die Zählung ist eine Untergrenze. Widersprechen sich
   die Auflösungen, ist es „nicht entschieden“.
4. **Schwellen-Neuplanung (SN):** löst die Restaufgabe mit festgehaltener Schwelle η* des Plans und den bisherigen Pfadkosten, also ein Erwartungswertproblem in (Knoten, bisherige Kosten). Sie ist **per
   Konstruktion** konsistent (bei festem η* ist die Wurzelaufgabe ein Erwartungswertproblem); die Messung ist nur eine Zahlenprobe. Sie wendet **nicht** dasselbe Kriterium auf die Restaufgabe an, sondern führt einen
   Zusatzzustand mit.
5. **Verschachteltes CVaR:** Knotenwert = Kosten des Knotens + CVaR über die Kinder, rekursiv. Ein **anderes Kriterium** mit anderem Zahlenwert, nicht „derselbe CVaR, richtig gerechnet“.
6. **Neuplanung zweistufig (NZ)** ist der Name, den die Schwesterdemos zu mehreren Stufen für ein anderes Verfahren verwenden (nach jeder Beobachtung ein zweistufiges LP, spätere Bestellungen je Pfad frei); die `rolling-horizon-demo` bestellt aus dem bedingten Quantil ohne CVaR und nennt es nicht so. Es wird hier nicht gemessen.

Formeln und Literatur im 📐-Expander der App.

## Methodik

- **Plan:** ein LP über den ganzen Baum (`highspy` 1.16.1, ein Thread); der Plan wird danach mit der Kriteriumsfunktion neu bewertet, nie der LP-Zielwert gelesen.
- **TN:** an jedem Knoten der Stufen 1 bis T − 1 ein LP über den Teilbaum; **SN:** dasselbe mit festgehaltener Schwelle.
- **Kontrollen:** Erwartungswert und Worst-Fall (jeweils Plan und Neuplanung im eigenen Kriterium) und das verschachtelte CVaR.
- **Messraster:** 450 Zufallsinstanzen (Zufalls-Seeds 1001 bis 1450; T, L, ρ, δ und die Kosten aus dem Zufalls-Seed gezogen) mit α = 0,5 / 0,8 / 0,9; ein **α-T-Sweep** (je T = 2 bis 5 30 Instanzen, Zufalls-Seeds 2001 bis 2030,
  sieben Werte α); **Verteilungsform** (60 Instanzen, Zufalls-Seeds 4001 bis 4060, beide Dreipunktverteilungen). Eingefroren in `data/zks_frozen.json`; der Erzeuger `tools/zks_make_tables.py` rechnet alles neu
  (319 839 LPs) und prüft mit `--check`.
- **Entscheidungsregeln vor dem Lauf:** „betroffen“ wie oben; die Zahlen sind Bänder über die Instanzen, nie ein einzelner Zufalls-Seed.

## Befunde (gemessen, keine Behauptungen)

Alle Zahlen stehen in `tests/test_claims.py` (Frozen-Daten und Neurechnung) oder `tests/test_hand.py` (Handrechnung in Brüchen).

| Frage | Befund |
|---|---|
| **Winzbeispiel: befolgt die TN den Plan?** | Nein. α = 0,5, b = 3, p = ½: Plan (15/16; 1/16; 13/16), Pfadkosten 31/16, 15/16, 15/16, 15/16, Pfad-CVaR 23/16. Die TN wählt nach d₁ = 0 stattdessen 0 (15/16 gegen 16/16 im Zweig), fährt die Pfadkosten 30/16, 18/16, 15/16, 15/16 und kommt auf 24/16, das sind **+1/23 = 4,3 %**. Zum Plan gehören im Pfad (0,0) 31/16 statt 30/16 und im Pfad (0,1) 15/16 statt 18/16: Der zweite Platz im Tail des ganzen Baums zählt, im Zweig d₁ = 0 allein nur der schlechtere von zwei Fällen. Die SN bleibt beim Plan (η* = 15/16). Im verschachtelten Kriterium (zwei gleich wahrscheinliche Kinder, α = ½: das CVaR ist das Maximum; eine Eigenschaft dieses Winzbeispiels) ist das Optimum 24/16 bei (3/4; 0; 1); dessen Pfad-CVaR ist ebenfalls 24/16, die erwarteten Kosten sind 24/16 gegen 19/16 beim Pfad-Plan. |
| **Wie oft weicht die TN ab?** | **444 / 443 / 426 von 450** Instanzen bei α = 0,5 / 0,8 / 0,9 (T = 3 oder 4, Gauß-Hermite). Größe der betroffenen: Median **0,85 / 3,16 / 2,16 %** des Optimums im Wurzelkriterium, Q90 2,39 / 6,64 / 4,57 %, Maximum 6,07 / 13,49 / 12,34 %. |
| **Mit und ohne Persistenz?** | Mit ρ > 0 (218 Instanzen) 213 / 214 / 197 betroffen, ohne (ρ = 0, 232 Instanzen) 231 / 229 / 229; die Größe liegt in derselben Größenordnung (Median 0,85 / 3,35 / 2,27 gegen 0,84 / 2,72 / 2,01 %); die Gruppen sind nicht nach T, L und δ ausgeglichen. |
| **Wann gibt es nichts zu bereuen?** | Erwartungswert, Worst-Fall, verschachteltes CVaR und SN: bei allen 450 Instanzen eine Lücke von höchstens 2e-15; eine Ausnahme: einmal 3,0e-8 beim verschachtelten CVaR (Toleranz des LP-Lösers). Bei T = 2 und α = 0,99 (Tail 1 % kleiner als die kleinste Blattmasse 1/36 = 2,78 %, der CVaR ist das Maximum) **0 von 30**. Im Winzbeispiel bei p = ½ zeigen nur **16 von 45** Reglerzellen eine Lücke (29 nicht). |
| **Mehr Risikoscheu, mehr Inkonsistenz?** | Nicht in jedem Bereich. Die Lücke ist **nicht monoton** in α: Der Median der betroffenen wächst bis α = 0,75 bis 0,95 (je nach T, Maxima siehe oben) und fällt danach wieder, bei T = 2 und α = 0,99 auf 0; mit T wächst der Anteil der betroffenen (α = 0,99: T = 2 0, T = 3 17, T = 4 24, T = 5 26 von je 30), nicht klar die Größe. Bei T = 2 und α = 0,5 sind 16 von 30 betroffen (14 nicht). |
| **Hängt die Größe an der Verteilungsform?** | Bei α = 0,8 und 0,9 ja, bei α = 0,5 nein: Median der betroffenen bei Gauß-Hermite 0,88 / 2,78 / 2,15 %, bei gleichen Gewichten 0,90 / 1,53 / 0,63 % (Faktor Gauß-Hermite durch gleiche Gewichte 1,0 / 1,8 / 3,4); die Anzahl kaum (58 / 57 / 55 gegen 57 / 57 / 54 von je 60). Darum steht die Größe nur mit α und Verteilungsform da. |
| **Was kostet die Konsistenz?** | Es gibt keinen einzelnen Preis. Das verschachtelte Optimum liegt im Median **5,3 / 18,1 / 15,9 %** über dem Pfad-Optimum (kleinster Wert 1,0 / 3,8 / 3,4 %); dieselbe α-Zahl misst ein anderes Risiko. Der Pfad-CVaR des verschachtelten Plans liegt im Median 1,2 / 5,2 / 6,9 % über dem Pfad-Optimum (bei Gleichstandsauflösung +1e-6; der verschachtelte Plan ist nicht eindeutig, sein Pfad-CVaR hängt an der Gleichstandsauflösung; Betrag und Richtung dieser Abhängigkeit sind hier nicht eingefroren). Die SN kostet im Wurzelkriterium nichts, aber einen Zusatzzustand. |
| **Gleichstände?** | Die beiden Auflösungen geben in 317 / 428 / 438 von 450 Fällen **verschiedene Pläne**, aber dieselbe Lücke (Unterschied höchstens 2,5e-16); die TN übernimmt vom Plan nur die Wurzelentscheidung x₁ und löst alle Entscheidungen darunter neu. Die erwarteten Kosten der TN gegen die des Plans wechseln je nach Auflösung das Vorzeichen (Median bei α = 0,8 +1,2 gegen −0,03 %, bei α = 0,9 +2,4 gegen −1,1 %): keine Aussage über Mittelkosten. |
| **Winzbeispiel bei anderen p?** | p = 0,7: Lücke in 20 von 45 Zellen, bei b = 3 für α = 0,5 bis 0,8 (5,4 bis 9,3 %); p = 0,3: nur 10 von 45, bei b = 3 nur α = 0,1 (0,66 %). |

## Ehrliche Grenzen

- **Die TN ist eine von mehreren möglichen Definitionen** der Neuplanung. Andere Neuplaner (die zweistufige NZ) und die rekursive Zeitkonsistenz des **Maßes** sind ein anderer Weg und nicht gemessen.
- **Nur volle Bäume mit drei Ausprägungen** und T höchstens 5 (live höchstens 4), ein Ein-Artikel-Bestand, L nur 0 oder 1, stetige Mengen; kein stetiger AR(1)-Prozess, keine ganzzahligen Mengen.
- **„Weicht ab“ heißt „weicht mit Wertverlust ab“**; die Zählung ist eine Untergrenze.
- **Keine Aussage über erwartete Kosten** und keinen einzelnen „Preis der Konsistenz“.
- **Sweep-Zellen** haben nur 30 Instanzen: Benachbarte Punkte unterscheiden sich durch Stichprobenschwankung.
- **Größenunterschied zu einer früheren Vormessung** (anderer Generator, Mediane unter 0,5 %) ist nicht geklärt.
- **Plattformen:** gemessen mit `highspy` 1.16.1 unter Windows; die Lücken sind bis auf Rundung und Löser-Toleranz gegen die eingefrorene Datei stabil (`tools/zks_make_tables.py --check`; eine Nachrechnung der Lücken mit zweitem Löser oder auf anderer Plattform ist nicht gemessen), Größen, die an Gleichständen des verschachtelten Plans hängen (Pfad-CVaR des verschachtelten Plans, erwartete Kosten, Unterschied der Pläne), sind es nicht. Linux-CI, Python 3.14 der Streamlit-Cloud und Cloud-Rechenzeiten sind nicht gemessen.
- **Literatur:** kein Original im Volltext gelesen; Angaben vor einer Veröffentlichung am Original prüfen. Stufen: Abstract oder Suchtreffer; Titel und Seitenzahlen sind nur dort genannt, wo sie unten stehen.
  - Rockafellar & Uryasev, *Optimization of Conditional Value-at-Risk*, Journal of Risk 2(3), 2000, S. 21–41 (LP-Darstellung; aus der `cvar-demo` übernommen);
  - Boda & Filar 2006, Math. Methods Oper. Res. 63(1), S. 169–186 (ein Beispiel, dass der CVaR im mehrstufigen Fall nicht zeitkonsistent sein muss; Suchtreffer);
  - Shapiro 2009, Operations Research Letters (Zeitkonsistenz als Optimierungsfrage: manche risikoaversen Ansätze sind konsistent, andere nicht; Abstract);
  - Homem-de-Mello & Pagnoncelli 2016, EJOR 249(1) (eigene Definition der Zeitkonsistenz, verschachtelte Form mit algorithmischen Nachteilen; Abstract);
  - Bäuerle & Ott 2011, Math. Methods Oper. Res. 74(3) (Zustand um die Schwelle erweitert; Suchtreffer);
  - Rudloff, Street & Valladão 2014, EJOR 234(3), S. 743–750 (die rekursive Zielfunktion hat keine unmittelbare Deutung; Maß für die Lücke zeitinkonsistenter Politiken; Suchtreffer);
  - Pflug & Pichler 2016, Math. Oper. Res. 41(2), S. 682–699 (Zerlegungssatz; ohne Maßwechsel sind nur Erwartungswert und essentielles Supremum zeitkonsistent, Rahmenbedingungen nicht gelesen; Suchtreffer);
  - Shapiro & Ugurlu, *Decomposability and time consistency of risk averse multistage programs* (arXiv 1806.01497; zwei Wege zur Zeitkonsistenz; Abstract). Das Winzbeispiel ist eigen.
- **Nicht im Browser angeklickt:** Die Oberfläche ist mit dem AppTest geprüft, die Sichtprüfung steht aus.

## Tests

**288 Tests, rund 45 bis 80 Sekunden je nach Last** (Windows, ein Thread; ohne die vollständige Neurechnung der eingefrorenen Daten, die `tools/zks_make_tables.py --check` in einigen Minuten übernimmt).

- **Handrechnung in Brüchen** (`test_hand.py`): Pfadkosten, Pfad-CVaR 23/16, alle 35 937 Gitterpläne (das Optimum ist eindeutig), TN nach d₁ = 0 (24/16, +1/23), verschachtelt 24/16, Schwelle η* = 15/16, CVaR-Grenzfälle,
  Turmeigenschaft des entropischen Maßes; danach dieselben Werte aus dem LP-Kern.
- **Orakel** (`test_oracle_zeitkonsistenz.py`): T = 1 gegen skalare Minimierung der reinen Python-Bewertung (Pfad-CVaR, Erwartungswert, Worst-Fall, 45 Fälle); T = 2 gegen ein anders aufgebautes LP mit dichten
  Matrizen in `scipy.linprog` (36 Fälle, L = 0 und 1); verschachtelt gegen Aufzählung eines Gitters; kein Zufallsplan schlägt das LP; Gleichstände mit verschiedenen Plänen.
- **Einheiten und Eigenschaften** (`test_scenario.py`, `test_criteria.py`, `test_solve.py`, `test_replan.py`): Zufallsinstanz und Baum, CVaR gegen die Minimum-Definition über η, Pfadkosten im LP gleich der Nachbewertung,
  Lücke nie negativ (bis auf Rundung und Löser-Toleranz), Kontrollen und SN ohne Lücke, Lieferverzug 1, Randfälle (T = 1, T = 2, Reglergrenzen, Gewicht 0).
- **Claims** (`test_claims.py`) und **eingefrorene Daten** (`test_frozen.py`): jede Zahl dieser README, Stichprobe gegen Neurechnung, Vergleichsfunktion des Erzeugers.
- **Verdikte** (`test_verdicts.py`): jeder Zweig und jede genannte Zahl, dazu das Verdikt für jede der 45 Reglerzellen des Winzbeispiels und für jedes Preset.
- **Oberfläche** (`test_app.py`, `test_layout.py`, `test_presets.py`, `test_footer.py`, `test_runtime_imports.py`): AppTest-Rauchtest, jede Stufe der Auswahlregler, Eckfälle, Schnellstart oben, aktives Preset hervorgehoben,
  jede Regleränderung hebt die Markierung auf, ungültige Adresswerte, Footer, Importe gegen `requirements.txt`.
- **Zufall:** SplitMix64 gegen feste Referenzwerte und gegen die Vorlage im Website-Repo (Kopier-Test mit Hash).

## Dateistruktur

| Datei | Zweck |
|---|---|
| `app.py` | Streamlit-App: Kopf, „So funktioniert …“, Experimente E1 bis E5, Grenzen, 📐-Expander |
| `zks_rng.py` | SplitMix64 (Kopie der geprüften Vorlage, Kopier-Test) |
| `zks_lp.py` | LP-Baukasten über `highspy` (Spalten, Zeilen, Status prüfen, LPs zählen) |
| `zks_scenario.py` | Zufallsinstanz, Nachfragebaum, Teilbaum, Winzbeispiel |
| `zks_criteria.py` | CVaR, Bewertung einer Politik, Kriterien (Pfad, Erwartungswert, Worst-Fall, verschachtelt) |
| `zks_solve.py` | Das mehrstufige Problem als LP, in kleinen Einheiten; Kriterien als Ziele |
| `zks_replan.py` | Teilbaum- und Schwellen-Neuplanung, Lücke |
| `zks_evaluation.py` | Messfunktionen, Statistiken über die eingefrorenen Instanzen, Verdikte |
| `zks_constants.py` | Reglergrenzen, feste Annahmen, Messraster, Farben, Presets |
| `zks_presets.py` | Permalink (Begrenzen, Einrasten), Presets, Zufalls-Seed-Button |
| `zks_visualization.py` | Plotly-Abbildungen (Achsen gesperrt) |
| `zks_layout.py` | Fester Kopf (Stylesheet) |
| `data/zks_frozen.json` | Eingefrorene Messreihen (Raster, Sweep, Verteilungsformen) |
| `tools/zks_make_tables.py` | Erzeuger und Prüfer (`--check`) der eingefrorenen Daten |
| `tests/` | Handrechnung, Eigenschaften, Orakel, Claims, Verdikte, Presets, Layout, AppTest, Footer, Laufzeit-Importe |

## Bewusst nicht umgesetzt

- Neuplanung zweistufig (NZ) mit CVaR und eine dynamische Programmierung mit Zusatzzustand (η*, bisherige Kosten).
- Größere oder stetige Bäume, mehrere Artikel, ganzzahlige Mengen.
- Eine Aussage über erwartete Kosten oder einen einzelnen Preis der Konsistenz.

## Lokal ausführen

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

## Tests ausführen

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

Gebaut mit Streamlit, Plotly, NumPy und HiGHS (`highspy`).

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zur Reihe: [Unsicherheit: von EVPI bis rollierend](https://sebastianhanisch.net/konzepte-optimierung-unsicherheit.html).

# Raumspur 3D

**3D-Raumerfassung aus Fotos mit semantischer Segmentierung, Tiefenschätzung und Photogrammetrie**

Wie weit steht der Tisch vor dem Sofa? Auf einem einzelnen Foto lässt sich das nur schätzen. In fünf überlappenden Aufnahmen verschieben sich die Tischkanten dagegen stärker als die Rückwand. Raumspur nutzt diese Verschiebung, um Kamerapositionen und Oberflächen zu rekonstruieren. Ein U-Net ordnet jedem Bildpunkt eine von sechs Raumklassen zu.

![Drehbares Raumbeispiel mit Kamerapositionen, semantisch eingefärbter Punktwolke und einer der fünf Aufnahmen](docs/raumspur.jpg)

**Einstieg** · [Fotos aufnehmen](docs/Aufnahme.md) · [Wie die Geometrie entsteht](docs/Geometrie.md) · [Messprotokoll](docs/Messprotokoll.md) · [Modell und Training](docs/Training.md) · [Referenzen](docs/Referenzen.md) · [English](docs/English.md)

## Den Raum selbst untersuchen

**[Interaktive Demo herunterladen · ZIP, 1,6 MB](https://github.com/hosseinAT/raumspur-3d/raw/refs/heads/main/docs/raumspur-demo.zip)** · [Tests auf GitHub](https://github.com/hosseinAT/raumspur-3d/actions/workflows/checks.yml)

ZIP entpacken und `Raumspur-Demo.html` im Browser öffnen. Die Demo funktioniert offline und benötigt keine Installation. Sie enthält eine bereits berechnete Rekonstruktion. Mit dem [Schnellstart](#schnellstart) lässt sich derselbe Raum aus den fünf Bildern neu berechnen.

1. Im 3D-Modell die Maus ziehen, bis Tisch und Sofa getrennt zu sehen sind. Die orange Linie verbindet die fünf geschätzten Kamerapositionen.
2. **Fotofarben** einschalten. **Alle zeigen** blendet auch die anfangs ausgeblendete Decke ein. Ein Klick auf eine Klasse schaltet sie separat um.
3. **Tiefe** öffnen und Wand und Tisch anklicken. Die Anzeige nennt jeweils die Tiefe entlang der Kameraachse.
4. **Abstand schätzen** einschalten und zwei Punkte in derselben Ansicht wählen. Die Anzeige verwendet ihren räumlichen Abstand. Ein Linksklick auf eine Kante kann bereits einen Punkt im Hintergrund treffen.

Die Vorschau enthält höchstens 48.000 Punkte. `room.ply` umfasst alle rekonstruierten Voxel einschließlich Farbe, Klasse, Modellwert und Zahl der beteiligten Ansichten. Der Bericht ist eine lokale Datei und enthält die Eingangsbilder.

## Schnellstart

Für das Beispiel werden Python 3.12 und eine CPU benötigt. Die trainierten U-Net-Gewichte liegen bei. Beim ersten Einrichten werden Python-Pakete aus dem Netz geladen. Danach arbeitet der Standardablauf offline. Getestet wurde Linux x86-64.

**Windows** Mit installiertem Python 3.12 im entpackten Ordner `Start-Demo.cmd` ausführen. Für Linux oder macOS gibt es `sh scripts/demo.sh`. Alternativ lassen sich die Schritte unter Linux einzeln ausführen.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0
python -m pip install -e ".[dev]"
python -m raumspur demo --out runtime/demo
```

Danach `runtime/demo/result/index.html` öffnen. Der Demo-Befehl erstellt fünf neue Ansichten des synthetischen Zimmers 707. Erst nach der Rekonstruktion liest die Auswertung die Referenzdaten. Für einen zweiten Lauf einen neuen Ausgabepfad wählen.

### Eigene Fotos

Zwei bis zwölf überlappende Aufnahmen derselben kalibrierten Kamera in Reihenfolge ablegen. Die Entfernung zwischen dem ersten und letzten optischen Kamerazentrum messen. Die Zahl im Beispiel ist in Metern angegeben. Sie muss zum echten Aufbau passen.

```bash
python -m raumspur calibrate --images schachbrett --cols 9 --rows 6 --square-mm 25 --out runtime/lens.json
python -m raumspur scan --images wohnzimmer --camera runtime/lens.json --baseline-m 1.60 --out runtime/wohnzimmer
```

Bei genau **einem Foto** die Option `--baseline-m` weglassen. Dann entstehen Segmentierung und monokulare Tiefe ohne metrisch verankerte 3D-Punktwolke. Für reale Fotos gibt es eine [optionale Alternative für die Tiefenschätzung](docs/Aufnahme.md#optionale-tiefenschätzung-für-fotos). Die semantischen Klassen liefert in beiden Fällen das mitgelieferte U-Net.

## Wie gut funktioniert es?

Die Kennzahlen beziehen sich auf die mitgelieferten Gewichte. Kleinere Fehlerwerte sind besser. Die Segmentierung wurde nur auf synthetischen Bildern mit bekannten Masken gemessen.

| Prüfung | Umfang | mIoU | AbsRel | RMSE |
|---|---:|---:|---:|---:|
| Unbekannte synthetische Zimmer, Einzelbild | 96 Bilder | 96,92 % | 0,0758 | 0,346 m |
| Synthetische Zimmer, warmes Schwachlicht | 96 Bilder | 82,46 % | 0,1350 | 0,683 m |
| Reale RGB-D-Sequenz, U-Net allein | 5 Bilder | – | 1,0132 | 1,753 m |
| Dieselbe Sequenz, optionales Indoor-Modell allein | 5 Bilder | – | 0,3169 | 0,592 m |

**Der Einfluss der Geometrie.** Auf sechs weiteren synthetischen Aufnahmeserien sinkt der über alle Pixel berechnete RMSE von 0,325 auf 0,279 m. In Zimmer 710 steigt der Fehler. Die [Auswertung](docs/Messprotokoll.md) enthält den Gegenfall, die Messungen auf den realen Bildern und den Vergleich zweier Trainingsläufe.

**Gültigkeitsbereich.** Die fünf realen Bilder zeigen eine einzelne Szene. Das synthetisch trainierte Modell kann bei anderen Möbeln, Lichtquellen und Kameras deutliche Fehler machen. Aus korrekter Reprojektion allein folgt keine zuverlässige Tiefenkarte. Das Projekt ist eine technische Arbeitsprobe. Die Ergebnisse eignen sich nicht für ein verbindliches Bauaufmaß.

## Im Code

| Frage | Einstieg |
|---|---|
| Woher kommen Pixelklassen und Tiefenreferenz? | [Raycasting](raumspur/render.py), [eigene RGB-D-Paare](raumspur/importer.py) |
| Wie teilen sich beide Aufgaben ein Netz? | [U-Net und Strahlkoordinaten](raumspur/model.py), [Verlust und Modellwahl](raumspur/train.py) |
| Wie werden Kameras und Orientierung bestimmt? | [Kalibrierung](raumspur/imaging.py), [SIFT, Triangulation und Bündelausgleich](raumspur/sfm.py) |
| Welche Punkte werden übernommen? | [Mehrbildvergleich](raumspur/stereo.py), [Voxelfusion](raumspur/fusion.py) |
| Womit werden die Ergebnisse geprüft? | [Metriken](raumspur/metrics.py), [Auswertung](raumspur/validation.py), [Tests](tests) |

```bash
python -m pytest -q --cov=raumspur
ruff check .
ruff format --check .
python -m playwright install chromium --only-shell
python scripts/browser_check.py runtime/demo/result/index.html
```

Der [Container](Dockerfile) startet dieselbe CLI. Das Image lässt sich nach dem Build ohne Netzwerk betreiben.

```bash
docker build -t raumspur .
docker run --name raumspur-demo --network=none raumspur
docker cp raumspur-demo:/output/trial ./trial
docker rm raumspur-demo
```

Bei eigenen Aufnahmen den Ausgabeordner privat halten. Der HTML-Bericht enthält Fotos, auch wenn sie in der 3D-Ansicht gerade ausgeblendet sind.

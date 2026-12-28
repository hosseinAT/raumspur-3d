# Modell und Training

[RoomNet](../raumspur/model.py) ist ein kompaktes U-Net für zwei zusammenhängende Aufgaben. Am Übergang von einer Wand zu einem Tisch ändert sich oft sowohl die Klasse als auch die Tiefe. An einer geschlossenen Tür kann sich die Klasse ändern, obwohl die Tiefe nahezu konstant bleibt. Die beiden Ausgabeköpfe können diese Fälle unterschiedlich behandeln.

## Schnittstelle

Ein entzerrtes RGB-Bild und seine Intrinsik reichen für die Vorhersage. Der Eingabetensor enthält fünf Kanäle bei 128 × 96 Pixeln.

- Drei Farbkanäle, normiert mit `(RGB − 128) / 100`.
- Zwei Koordinaten für den Sehstrahl, `(u − cx) / fx` und `(v − cy) / fy`. Sie sind aus der Kamera und dem Bildraster berechnet. Das Netz erhält weder Tiefenwerte noch die Pose.

Der Encoder hat 12, 24, 48 und 80 Kanäle. Jeder Block enthält zwei 3 × 3-Faltungen mit Batch-Normalisierung und ReLU. Nach drei Pooling-Schritten verbindet der Decoder die bilinear vergrößerten Merkmale mit den jeweils gleich großen Encoder-Aktivierungen. Auf 16 gemeinsamen Ausgabekanälen arbeiten eine 1 × 1-Klassifikation und ein separater Regressionskopf für den Logarithmus der axialen Tiefe. Insgesamt werden 239.995 Parameter trainiert.

## Training auf der CPU

Die Befehle setzen eine [installierte Projektumgebung](../README.md#schnellstart) und das Projektverzeichnis als Arbeitsordner voraus. Für das Ausprobieren der Rekonstruktion genügen die mitgelieferten Gewichte.

```bash
python -m raumspur generate --data runtime/data
python -m raumspur train --data runtime/data --out runtime/fit
python -m raumspur evaluate --data runtime/data --weights runtime/fit/model.safetensors --out runtime/fit/scores.json
```

Der einfache Vergleichslauf schaltet die stärkeren photometrischen Veränderungen aus.

```bash
python -m raumspur train --basic --data runtime/data --out runtime/basic
python -m raumspur evaluate --data runtime/data --weights runtime/basic/model.safetensors --out runtime/basic/scores.json
```

[Trainingscode](../raumspur/train.py) und [Datenaufteilung](../raumspur/dataset.py) legen die Eingaben fest. Jeder Raum hat vier Ansichten. Alle Bilder desselben Raums bleiben in derselben Teilmenge.

| Teilmenge | Raum-IDs | Bilder | Verwendung |
|---|---|---:|---|
| train | 100–259 | 640 | Gradienten |
| val | 400–419 | 80 | Auswahl der Gewichte |
| test | 500–523 | 96 | Standardbeleuchtung |
| shift | 600–623 | 96 | Wärmeres, dunkleres und unschärferes Bild |

[Der Renderer](../raumspur/render.py) bestimmt für jeden Sehstrahl den ersten sichtbaren Schnitt mit einer Oberfläche. Dadurch entstehen Farbe, Objektklasse und Tiefe im selben Raster. Die verschiedenen Räume teilen sich die Regeln des Generators. Das erleichtert die Aufgabe, besonders bei der Klassifikation über Farbe und Form.

### Optimierung und Modellwahl

Die Zielfunktion addiert eine gewichtete Kreuzentropie, das 2,6-Fache des mittleren absoluten Log-Tiefenfehlers und das 0,42-Fache der horizontalen und vertikalen Fehlergradienten im Betrag. Nur Paare mit zwei gültigen Tiefen gehen in die Gradienten ein. Die Gewichte der Klassifikation lauten in aufsteigender Klassenreihenfolge 0,70 / 1,00 / 1,00 / 1,65 / 1,30 / 1,23.

- Startwert für den Zufallsgenerator 36, 18 Epochen, 16 Bilder je Batch.
- AdamW mit Gewichtszerfall 0,002 und kosinusförmiger Absenkung der Lernrate von 0,002 auf 0,00012. Begrenzung der Gradientennorm auf 3.
- In beiden Läufen werden Helligkeit und Farbkanäle verändert und ganze Batches gelegentlich horizontal gespiegelt. Dabei wechselt auch das Vorzeichen der horizontalen Strahlkoordinate.
- Im zweiten Lauf kommen stärkere Belichtungsänderungen, Farbstiche, Rauschen und Unschärfe hinzu. Der erste Lauf war bei verändertem Licht stark eingebrochen. Dieser Belastungstest diente also auch zur Entwicklung. Eine blinde externe Validierung steht aus.

Gespeichert wird das Modell mit dem höchsten Wert für `mIoU − AbsRel` auf `val`. Der mitgelieferte Stand stammt aus Epoche 18 des zweiten Laufs. [Verlauf mit zusätzlicher Augmentierung](../benchmarks/history.json) und [Vergleichslauf](../benchmarks/basic-history.json) dokumentieren alle Epochen. Neu trainierte Gewichte können je nach CPU und Rechenbibliothek abweichen. Für einen direkten Vergleich der Auswertung die [bereitgestellten Gewichte](../weights/roomnet.safetensors) verwenden.

## Eigene registrierte RGB-D-Daten

Der [Importer](../raumspur/importer.py) erwartet die drei Ordner `train`, `val` und `test`. Jeder enthält einen Unterordner pro Raum. In `train/zimmer-001` wären das beispielsweise folgende Dateien.

| Relativer Pfad | Inhalt |
|---|---|
| `camera.json` | [Intrinsik und Auflösung](../examples/camera.json), Verzeichnung null |
| `rgb/0001.jpg` | RGB-Aufnahme, bereits entzerrt, Seitenverhältnis 4:3 |
| `classes/0001.png` | Ein Kanal, uint8, gleicher Bildausschnitt |
| `depth_mm/0001.png` | Ein Kanal, uint16, axiale Tiefe in mm, 0 für fehlende Werte |

Die IDs lauten 0 Wand, 1 Boden, 2 Decke, 3 Tür, 4 Fenster, 5 Möbel. 255 wird ignoriert. Für jede weitere Aufnahme denselben Dateistamm in allen drei Bildordnern verwenden. Sensoren vorher räumlich und zeitlich registrieren. Die Größenprüfung allein kann eine verschobene Tiefenkarte nicht erkennen.

```bash
python -m raumspur import-rgbd --source private/samples --out runtime/local
python -m raumspur train --data runtime/local --out runtime/local-fit
python -m raumspur evaluate --data runtime/local --weights runtime/local-fit/model.safetensors --splits test --out runtime/local-fit/test.json
```

Doppelte Raum-IDs und identische verkleinerte RGB-Bilder über Teilmengen hinweg führen zu einem Fehler. Ähnliche Bildfolgen desselben Zimmers müssen schon bei der Zuordnung zusammenbleiben. Der Importer hält die Daten im Arbeitsspeicher. Für große Archive empfiehlt sich eine Umstellung auf blockweises Laden.

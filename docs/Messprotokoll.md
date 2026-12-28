# Messprotokoll

Die wichtigste Frage für die Rekonstruktion lautet, ob sich dieselben Pixel mit zusätzlichen Ansichten genauer verorten lassen. Die Tabellen trennen die Vorhersage aus einem Bild, die geometrische Verfeinerung und den Wechsel von simulierten auf reale Bilder. Alle angegebenen Tiefen sind entlang der optischen Achse definiert.

## 1 · Wie gut trennt das Netz die sechs Klassen?

Für die Standardprüfung wurden 24 zuvor nicht trainierte Räume aus demselben Generator mit je vier Ansichten ausgewertet. Das sind 1.179.648 Pixel bei 128 × 96 pro Bild. Die Werte stammen aus der [Konfusionsmatrix](../benchmarks/synthetic.json). Ihre Zeilen sind die Referenzklassen, ihre Spalten die Vorhersagen.

| Klasse | Wand | Boden | Decke | Tür | Fenster | Möbel |
|---|---:|---:|---:|---:|---:|---:|
| IoU | 98,42 % | 94,63 % | 99,66 % | 98,26 % | 96,17 % | 94,35 % |

Die häufige Verwechslung von Boden und Möbeln ist in beide Richtungen sichtbar. Von den tatsächlichen Bodenpixeln landen 5.363 bei den Möbeln. An diesen Übergängen lohnt sich eine Sichtprüfung in der Vorschau.

## 2 · Was passiert bei schwachem Licht?

Zwei Trainingsläufe nutzen die gleichen Räume und dieselbe Architektur. Beim zweiten kommen unter anderem deutlich stärkere Farbverschiebungen und Unschärfe hinzu. Für den Belastungstest werden 24 andere synthetische Zimmer mit einem festen warmen Farbstich, geringerer Helligkeit und Unschärfe gerendert.

| Trainingsvariante | Testbedingung | Bilder | mIoU ↑ | AbsRel ↓ | RMSE ↓ |
|---|---|---:|---:|---:|---:|
| Einfach | Standard | 96 | 97,34 % | 0,0732 | 0,322 m |
| Mitgeliefert | Standard | 96 | 96,92 % | 0,0758 | 0,346 m |
| Einfach | Warmes Schwachlicht | 96 | 11,88 % | 0,4055 | 1,951 m |
| Mitgeliefert | Warmes Schwachlicht | 96 | 82,46 % | 0,1350 | 0,683 m |

Die zusätzliche Augmentierung kostet in der Standardprüfung 0,42 Prozentpunkte mIoU. Wegen des deutlich kleineren Einbruchs unter verändertem Licht liegt die zweite Variante bei. Der Belastungstest hat diese Entscheidung beeinflusst. Das Ausmaß der Verbesserung ist deshalb kein unabhängiger Nachweis für neue Kameras. Es gab je einen Lauf pro Variante.

[Erster Lauf](../benchmarks/basic.json) · [Zweiter Lauf](../benchmarks/synthetic.json) · [Trainingsbedingungen](Training.md)

## 3 · Wie viel bringt die Photogrammetrie?

Sechs weitere simulierte Räume, je fünf Bilder mit 640 × 480 Pixeln, gemessene Endpunktdistanz im Simulator 1,60 m. Das Verfahren erhält Bilder, Intrinsik und diese Distanz. Die sonstigen Referenzdaten werden erst beim Auswerten geladen. Verglichen werden die rohe Einzelbildtiefe und die Karte nach Maßstabsanpassung und Mehrbildvergleich. Beide werden auf den gleichen 320 × 240 Pixeln pro Ansicht bewertet, auch dort, wo später kein 3D-Punkt übernommen wird.

| Raum | 3D-Merkmale | Reprojektion | AbsRel vorher | AbsRel nachher | RMSE vorher | RMSE nachher |
|---|---:|---:|---:|---:|---:|---:|
| 707 | 197 | 0,294 px | 0,0557 | 0,0417 | 0,298 m | 0,252 m |
| 708 | 141 | 0,348 px | 0,0896 | 0,0695 | 0,504 m | 0,388 m |
| 709 | 184 | 0,271 px | 0,0525 | 0,0376 | 0,281 m | 0,234 m |
| 710 | 132 | 0,295 px | 0,0414 | 0,0523 | 0,221 m | 0,262 m |
| 711 | 120 | 0,381 px | 0,0562 | 0,0497 | 0,318 m | 0,292 m |
| 712 | 168 | 0,268 px | 0,0518 | 0,0393 | 0,247 m | 0,211 m |
| **2.304.000 Pixel** | | | **0,0579** | **0,0484** | **0,325 m** | **0,279 m** |

Fünf der sechs Serien verbessern sich. In Zimmer 710 steigt der Tiefenfehler trotz kleiner Reprojektionsabweichung. Die Reprojektion misst, wie gut sich wenige markante Punkte zurück ins Bild legen lassen. Die dichte Tiefenkarte muss zusätzlich Flächen ohne solche Punkte schätzen. Aus der Tabelle allein lässt sich der Anteil von Maßstabskorrektur und photometrischer Suche an diesem Fehler nicht trennen.

[Serien mit Einzelwerten](../benchmarks/surveys.json) · [Kameraposen und Ausgabestatistik für 707](../benchmarks/room-707.json)

## 4 · Gegenprobe mit realen RGB-D-Aufnahmen

Die fünf Bilder aus [SampleRedwoodRGBDImages](Referenzen.md) zeigen **dieselbe Szene**. Für diese Prüfung gibt es Sensortiefe, aber keine Referenzmasken der sechs Klassen. Darum gibt es hier nur Tiefenfehler. Ein einzelner realer Raum reicht für eine Funktionsprüfung. Eine Aussage über beliebige Wohnungen lässt sich daraus nicht ableiten.

### Ohne gemessene Basislinie

Bei 640 × 480 Pixeln haben 1.340.711 Bildpunkte gültige Tiefen. 195.289 fehlen und sind ausgeschlossen. Die Ausgabe wird auf das Referenzraster gebracht. Es gibt keine nachträgliche Skalierung anhand der Sensortiefe.

| Tiefenmodell | AbsRel | RMSE |
|---|---:|---:|
| Mitgeliefertes U-Net | 1,0132 | 1,753 m |
| Optionales Depth Anything V2 Metric Indoor Small | 0,3169 | 0,592 m |

Die absolute Entfernung aus dem synthetisch trainierten U-Net ist hier im Einzelbild unzuverlässig. Das optionale Modell ist ein separat vortrainiertes Netz für die Tiefenschätzung. Es ersetzt nur den Tiefenzweig. [Protokoll mit Modellrevision und Prüfsummen](../benchmarks/real.json)

### Mit gemessener Basislinie

Für die Rekonstruktion wird aus der Referenztrajektorie allein der Abstand zwischen erstem und letztem Kamerazentrum übernommen, rund 9,79 cm. Die übrigen Posen schätzt das System aus RGB-Bildern. Die Referenztiefen werden erst danach verglichen. Von 523 Zuordnungen bleiben 402 räumliche Merkmale. Die Reprojektion liegt bei 0,336 Pixeln.

Die folgende Messung nutzt 320 × 240 Pixel pro Bild, davon insgesamt 335.174 gültige und 48.826 ausgelassene Pixel. Für den direkten Vergleich jeweils innerhalb derselben Zeile bleiben.

| Tiefenquelle | AbsRel vorher | AbsRel nachher | RMSE vorher | RMSE nachher |
|---|---:|---:|---:|---:|
| [U-Net](../benchmarks/photo-survey.json) | 1,0035 | 0,1998 | 1,737 m | 0,437 m |
| [Optionales Indoor-Modell](../benchmarks/photo-survey-indoor.json) | 0,3169 | 0,1633 | 0,592 m | 0,448 m |

Das Indoor-Modell liefert nach der Verfeinerung den besseren relativen Fehler. Das U-Net hat in dieser Serie den knapp kleineren quadratischen Fehler. Die Rangfolge hängt also vom Fehlermaß ab. Diese Werte betreffen die dichten Tiefenkarten. Sie sind keine Toleranzangabe für die Längenmessung im Browser.

## Rechenregeln

[Die Implementierung](../raumspur/metrics.py) sammelt alle gültigen Pixel einer Teilmenge vor der Mittelung. Für die Tiefe gelten nur positive, endliche Referenzen g. Eine ungültige Schätzung d an einem gültigen Pixel löst einen Fehler aus.

- **IoU** einer Klasse ist `TP / (TP + FP + FN)`. Für **mIoU** zählt jede Klasse mit nicht leerer Vereinigung gleich. Referenz-ID 255 bleibt außen vor.
- **AbsRel** ist der Mittelwert von `|d − g| / g`. Der Wert ist dimensionslos.
- **RMSE** ist die Quadratwurzel des Mittelwerts von `(d − g)²` in m². Das Ergebnis wird in Metern angegeben. Große einzelne Abweichungen wiegen besonders schwer.

## Messungen wiederholen

Im [eingerichteten Projektverzeichnis](../README.md#schnellstart) ausführen. Für eine Wiederholung einen noch freien Ausgabeordner angeben. Die [synthetischen Tests](../scripts/bench.py) benötigen nach der Installation keinen Download.

```bash
python -m raumspur generate --data runtime/data
python scripts/bench.py --data runtime/data --out runtime/proof
python -m raumspur demo --seed 710 --out runtime/case-710
```

Die zweite Prüfung benötigt die externen [Referenzdaten und Modellgewichte](Referenzen.md). Das [Downloadskript](../scripts/resources.py) prüft die Dateien. Die RGB-D-Bilder und das externe Modell sind vom Projektarchiv ausgenommen.

```bash
python -m pip install -e ".[indoor]"
python scripts/resources.py redwood
python scripts/resources.py indoor
python -m raumspur redwood --archive runtime/redwood.zip --indoor runtime/indoor --out runtime/real.json
python scripts/real_survey.py --archive runtime/redwood.zip --out runtime/photo.json
python scripts/real_survey.py --archive runtime/redwood.zip --indoor runtime/indoor --out runtime/photo-indoor.json
```

Für eine Prüfung ohne externes Netz entfallen die Paketoption `indoor`, der Download des Modells und die Variante mit `--indoor`. Der Befehl `redwood` kann auch allein mit dem U-Net laufen.

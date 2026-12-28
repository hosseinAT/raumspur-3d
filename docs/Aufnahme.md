# Eine Aufnahme planen

Die Beispielserie zeigt einen Teil eines Zimmers. Für eine gute Rekonstruktion muss derselbe Bereich in der ersten und letzten Aufnahme erkennbar sein. Ein kompletter Rundgang mit Blick in vier verschiedene Richtungen lässt sich mit diesem Verfahren nicht in einem Schritt registrieren.

## Kamera kalibrieren

- Objektiv, Fokus, Zoom, Auflösung und Bildausrichtung für Kalibrierung und spätere Serie beibehalten. Automatische Weitwinkelwechsel vermeiden.
- Ein flaches, mattes Schachbrett an mindestens sieben gut verteilten Positionen aufnehmen. Sinnvoll sind 12 bis 20 scharfe Ansichten mit unterschiedlicher Neigung bis an die Bildränder.
- `--cols 9 --rows 6` meint neun mal sechs **innere Eckpunkte**. Die Kantenlänge eines Feldes wird in Millimetern angegeben.
- Im Hochformat gespeicherte Bilder vorab pixelweise drehen, die Orientierung normalisieren und die gesamte Serie in derselben Ausrichtung kalibrieren.

```bash
python -m raumspur calibrate --images boards --cols 9 --rows 6 --square-mm 25 --out runtime/calibration.json
```

Ausgegeben werden Reprojektionsfehler pro Aufnahme, Gesamt-RMS und verworfene Dateien. Mehr als 2 Pixel Gesamt-RMS oder mehr als 3 Pixel für eine einzelne erkannte Tafel führen zum Abbruch. Das sind projektinterne Plausibilitätsgrenzen. Eine schlecht verteilte Bildserie kann trotz niedrigem Fehler eine unbrauchbare Brennweite ergeben.

[Beispiel für das Dateiformat](../examples/camera.json). Die Zahlen gelten nur für die synthetische Demokamera. `K` enthält die Brennweiten und den Hauptpunkt in Pixeln. `distortion` folgt der OpenCV-Reihenfolge. Die vorherige Kalibrierung ist bei einem bekannten, unveränderten Kameramodell entbehrlich.

## Mehrere Fotos

Dateien lexikografisch sortierbar benennen, etwa `01.jpg` bis `05.jpg`. Zwei bis zwölf Aufnahmen mit deutlicher seitlicher Bewegung und viel Überlappung nutzen. Ein Schwenk vom gleichen Stativpunkt erzeugt keine brauchbare Basislinie. Glatte Wände brauchen strukturierte, ortsfeste Objekte in mehreren Tiefenebenen. Menschen, laufende Bildschirme, Glas und Spiegel erschweren den Merkmalsabgleich.

**Referenzmaß.** Die Eingabe ist die gerade Strecke zwischen erstem und letztem optischen Zentrum. Die Summe aller Schritte oder die Breite einer Tür würde den gesamten Maßstab verfälschen. Bei einer geraden Schiene mit unveränderter Ausrichtung kann die Verschiebung am Schlitten gemessen werden. Die Schachbrettgröße bestimmt diesen Abstand nicht.

```bash
python -m raumspur scan --images fotos --camera runtime/calibration.json --baseline-m 0.65 --voxel-m 0.04 --out runtime/serie-a
```

Die Ausgabe verweigert bereits belegte Ziele. Ist eine Zwischenaufnahme nicht registrierbar, bricht der Lauf ab. Für einen erneuten Versuch die unscharfe Aufnahme ersetzen. Ein niedriger Reprojektionsfehler kann bei wenig Parallaxe mit einem großen Tiefenfehler einhergehen. Den Winkel und die Zahl der Stützpunkte pro Ansicht in `result.json` kontrollieren.

## Optionale Tiefenschätzung für Fotos

Aus dem Projektverzeichnis in der installierten Umgebung ausführen. Die Downloads sind optional. Sie holen die festgelegte Revision und prüfen die Dateiinhalte. Die Bedingungen des externen Modells vor einer Weiterverwendung prüfen.

```bash
python -m pip install -e ".[indoor]"
python scripts/resources.py indoor
python -m raumspur scan --images fotos --camera runtime/calibration.json --baseline-m 0.65 --indoor runtime/indoor --out runtime/serie-b
```

Mit `--indoor` ersetzt Depth Anything V2 Metric Indoor Small den Tiefenkopf des U-Net. Die Segmentierung bleibt unverändert. Das externe Modell ist nicht im Repository enthalten. Der Adapter liest lokale Safetensors. Die Inferenz benötigt keine Zugangsdaten.

## Ergebnisse lesen

| Datei | Inhalt |
|---|---|
| `index.html` | Lokale Vorschau mit Fotos, Klassen, Tiefe, Punktwolke und Messwerkzeug |
| `result.json` | Maßstab, Bildgröße, Intrinsik, Kameraposen und Qualitätsmerkmale |
| `NN_id.png` | Klassenindex von 0 bis 5 |
| `NN_labels.png` | Farbige Maske |
| `NN_depth_mm.png` | Axiale Tiefe als 16-Bit-PNG in mm |
| `prediction.npz` | Einzelbildtiefe, verfeinerte Tiefe in Metern, Masken und Zahl passender weiterer Ansichten |
| `tracks.npz` | 3D-Merkmale und Beobachtungen in Vorschaukoordinaten, fehlende Beobachtungen als NaN |
| `room.ply` | Binäre Punktwolke in Metern, RGB und zusätzliche Vertex-Attribute |

Die letzten beiden Dateien entstehen nur im Mehrbildmodus. `NN_rgb.png`, Masken und Tiefe liegen im gleichen Raster mit maximal 320 Pixeln an der langen Kante. Die Kameraorientierung ist auf das erste Bild bezogen. Ein Punktabstand in der Vorschau ist eine Schätzung, insbesondere an Tiefensprüngen.

## Lokale Daten

Nur freigegebene Fotos ohne Gesichter und vertrauliche Details einsetzen. Die Vorschau enthält neu kodierte Kopien der Bilder. Auch eine Punktwolke kann Rückschlüsse auf einen Innenraum zulassen. Rohbilder, Kalibrierungen, private Ergebnisordner und exportierte Berichte gehören außerhalb des veröffentlichten Projektordners.

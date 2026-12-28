# Wie aus fünf Bildern ein gemeinsames Koordinatensystem wird

Zwei Räume können im Foto gleich aussehen, obwohl der eine doppelt so groß ist. Verdoppelt man alle Objektabstände und den Kameraweg, bleiben die projizierten Bildpunkte gleich. Deshalb braucht die Rekonstruktion ein gemessenes Referenzmaß. Raumspur verwendet den Abstand der beiden äußeren Kamerapositionen.

## Bildkoordinaten und Tiefe

Die erste Kamera legt das Weltsystem fest. X zeigt nach rechts, Y nach unten und Z nach vorne. Alle Längen sind in Metern angegeben. Für eine Weltposition `X` lautet die Position in Kamera i

```text
X_i = R_i X + t_i
C_i = -R_iᵀ t_i
p ~ K X_i
```

`C_i` ist das Kamerazentrum. `K` enthält die kalibrierten Brennweiten und den Hauptpunkt. Das Zeichen `~` steht für die Projektion in homogenen Koordinaten. [Einlesen und Entzerren](../raumspur/imaging.py) erfolgen vor der Auswertung. Wird das Bild verkleinert, ändert sich auch die Intrinsik.

Der Tiefenkopf liefert die **axiale Tiefe** Z. Eine Frontwand parallel zur Sensorebene hat an den Rändern dieselbe axiale Tiefe wie in der Mitte. Die direkte Entfernung vom Kamerazentrum zu den Rändern ist größer. Für zwei Klicks verwendet das Messwerkzeug die euklidische Distanz der rückprojizierten Punkte aus derselben Ansicht.

```text
X_i(u,v) = Z(u,v) K⁻¹ [u,v,1]ᵀ
X = R_iᵀ (X_i − t_i)
d = ‖X(P) − X(Q)‖₂
```

## Von Korrespondenzen zu Kameraposen

[Die Registrierung](../raumspur/sfm.py) setzt voraus, dass erste und letzte Aufnahme denselben Ausschnitt noch ausreichend zeigen.

1. SIFT sucht bis zu 3.500 markante Stellen pro Bild. Von zwei möglichen Zuordnungen muss die bessere deutlich näher sein (Distanzverhältnis unter 0,79). Die Rückwärtssuche muss denselben Ausgangspunkt ergeben.
2. RANSAC schätzt die essentielle Matrix der beiden äußeren Ansichten. Die Inlier-Schwelle beträgt 1,15 Pixel. Die Lösung muss genug Merkmale vor beiden Kameras liefern. Die gemessene Basislinie bestimmt die Länge der Translation.
3. Triangulation schneidet die Sehstrahlen näherungsweise. Der Code verwirft schwache Schnittwinkel und prüft auf nahezu koplanare Punkte. Liegt der mediane Schnittwinkel nach der Filterung unter 1,6°, wird die Serie abgelehnt.
4. Über gemeinsame Beobachtungen entstehen 2D-3D-Paare für die Zwischenaufnahmen. PnP mit RANSAC und anschließender Verfeinerung schätzt ihre jeweilige Pose.
5. Die Bündelausgleichung optimiert Kameraposen und 3D-Punkte gemeinsam. Die erste Pose bleibt fest. Eine robuste Verlustfunktion (`soft_l1`) begrenzt den Einfluss großer Fehler. Die Normierung am Ende stellt die gemessene Basislinie wieder her.

`--no-ba` schaltet den letzten Optimierungsschritt zum Vergleich ab. Schlechte Serien können auch dann an der Qualitätskontrolle scheitern.

## Vom Einzelbild zur dichten Tiefe

Die erste Tiefenkarte entsteht ausschließlich aus einem Bild und den Kameraparametern. Für jede Ansicht korrigiert der [Mehrbildvergleich](../raumspur/stereo.py) ihren Maßstab mit dem Median der Quotienten aus triangulierter und geschätzter Tiefe an sichtbaren Merkmalen. Liegt der Faktor außerhalb des offenen Intervalls (0,1 bis 10), stoppt die Rekonstruktion.

Für jedes Pixel werden 64 Ebenen in gleichmäßigen Schritten der **inversen Tiefe** geprüft. Die Grenzen ergeben sich aus dem 1,5- und 98,5-Perzentil der korrigierten Karte, multipliziert mit 0,65 und 1,30. Eine Homografie bildet die hypothetische Ebene auf die unmittelbaren Nachbaraufnahmen ab. Die normierte Korrelation über Fenster von 7 × 7 Pixeln dient als Ähnlichkeitsmaß.

```text
Kosten(z) = 1 − Korrelation(z) + 0,42 · |log(Z_korrigiert / z)|
```

Der zweite Term erschwert Sprünge auf ähnlich aussehende, weiter entfernte Strukturen. Ein Vorschlag erhält 90 % Gewicht, wenn die Korrelation über 0,66 liegt und die rückprojizierte Tiefe in mindestens einem weiteren Bild um weniger als 7,5 % abweicht. In allen anderen Fällen bleibt die skalierte Einzelbildtiefe erhalten. Die Tiefenkarten enthalten damit auch Schätzungen für schwach strukturierte Bereiche.

## Welche Punkte landen in der PLY-Datei?

Die [Fusion](../raumspur/fusion.py) verlangt mindestens eine weitere stützende Ansicht. Sie verwirft den Bildrand, Tiefen außerhalb von 0,12 bis 30 m und Übergänge mit einem Gradientenbetrag der logarithmischen Tiefe ab 0,11. Erst dann werden die verbleibenden Messungen im Koordinatensystem der ersten Kamera zusammengeführt.

Ein Voxel hat standardmäßig 4 cm Kantenlänge. Die Messgewichte sind `(1 + Zahl stützender Ansichten) × größter Klassenwert`. Pro Voxel werden Position, Farbe und alle sechs Klassenwerte gewichtet gemittelt. Die größte Komponente bestimmt `class_id`. `score` ist ein Modellwert ohne Kalibrierung als Fehlerwahrscheinlichkeit. `views` zählt verschiedene Quellbilder im selben Voxel. Eine weitere Ansicht kann die Tiefe stützen und trotzdem in ein benachbartes Voxel fallen.

## Prüfung und Grenzen

In Zimmer 707 bleiben aus 261 Zuordnungen der äußeren Aufnahmen 197 räumliche Merkmale. Die Bündelausgleichung reduziert den Reprojektionsfehler von 0,387 auf 0,294 Pixel. Die Punktwolke hat 98.469 belegte Voxel. Bei 29.031 davon stammen die fusionierten Punkte aus mehreren Ansichten.

Ein kleiner Pixelfehler kann mit einem großen Abstandfehler einhergehen. Eine falsche Basislinie skaliert das gesamte Modell, und bei kleinem Schnittwinkel führen kleine Pixelabweichungen zu großen Tiefenänderungen. Ein konkretes Gegenbeispiel steht im [Messprotokoll](Messprotokoll.md). Das Ergebnis ist eine Punktwolke der beobachteten Flächen. Verdeckte Rückseiten, eine geschlossene Raumhülle und die Umrechnung auf ein lotrechtes Gebäudekoordinatensystem sind nicht Bestandteil der Rekonstruktion.

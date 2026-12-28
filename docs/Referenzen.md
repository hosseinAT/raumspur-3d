# Technische Referenzen

## Segmentierung und monokulare Tiefe

- [U-Net · Convolutional Networks for Biomedical Image Segmentation](https://arxiv.org/abs/1505.04597) beschreibt das Encoder-Decoder-Prinzip mit direkten Verbindungen zwischen Auflösungsstufen. [RoomNet](../raumspur/model.py) nutzt eine kleinere Kanalzahl, bilineare Vergrößerung, zwei Strahlkoordinaten und einen zweiten Ausgabekopf.
- [Depth Map Prediction from a Single Image using a Multi-Scale Deep Network](https://arxiv.org/abs/1406.2283) behandelt die Tiefenschätzung aus einem Bild und die Mehrdeutigkeit des Maßstabs. Die hier verwendete [Verlustfunktion](../raumspur/train.py) ist projektspezifisch.
- [Depth Anything V2 Metric Indoor Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf) und die [Transformers-Schnittstelle](https://huggingface.co/docs/transformers/en/model_doc/depth_anything) betreffen nur die optionale Variante für reale Fotos. Der [Adapter](../raumspur/indoor.py) prüft Revision `8078d68a9c75a972131914f6afd0c1723be0da7f` über festgelegte Dateiprüfsummen.

## Kalibrierung und Rekonstruktion

- [OpenCV · Camera Calibration](https://docs.opencv.org/4.x/dc/dbb/tutorial_py_calibration.html) zu inneren Kameraparametern, Verzeichnung und Schachbrettaufnahmen.
- [OpenCV · Feature Matching](https://docs.opencv.org/4.x/dc/dc3/tutorial_py_matcher.html) zur Zuordnung lokaler Deskriptoren und zur Auswahl eindeutiger Treffer.
- [OpenCV · Camera Calibration and 3D Reconstruction](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html) zu `findEssentialMat`, `recoverPose`, `triangulatePoints`, `solvePnPRansac` und `projectPoints`.
- [SciPy · least_squares](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.least_squares.html) zur gemeinsamen Optimierung mit dünn besetzter Ableitungsmatrix und robustem Fehlermaß.

## Daten und Auswertung

- [Open3D · SampleRedwoodRGBDImages](https://www.open3d.org/docs/release/python_api/open3d.data.SampleRedwoodRGBDImages.html) und [RGB-D-Datenformat](https://www.open3d.org/docs/release/tutorial/geometry/rgbd_image.html). Die Gegenprobe verwendet das [Beispielarchiv](https://github.com/isl-org/open3d_downloads/releases/download/20220301-data/SampleRedwoodRGBDImages.zip) mit fünf Farbbildern, Tiefenkarten, Kalibrierung und Referenztrajektorie. Die Bilder sind weder Trainingsdaten für RoomNet noch Bestandteil der Demo.
- [Mean Intersection over Union](https://lightning.ai/docs/torchmetrics/stable/segmentation/mean_iou.html) zum Überlappungsmaß. Hier wird die [Konfusionsmatrix](../raumspur/metrics.py) vor der Berechnung über die gesamte jeweilige Prüfung aufsummiert.
- [Monodepth2 · evaluate_depth](https://github.com/nianticlabs/monodepth2/blob/master/evaluate_depth.py) als Vergleich für die Definition von AbsRel und RMSE. Die hier verwendeten Pixelmasken, der Referenzmaßstab und die Aggregation sind im [Messprotokoll](Messprotokoll.md) festgelegt.

## Herkunft der Dateien

Die synthetischen Bilder, Masken und Tiefen entstehen durch [Raycasting](../raumspur/render.py). Der mitgelieferte U-Net-Stand ist das Ergebnis des [dokumentierten Trainings](Training.md). Sein SHA-256-Wert lautet `8789d288630fdc20e2e952a12dc573f1f3905586c9f689b8e8893b4a188b31f5`.

Die [Vorschau](raumspur.jpg) und die [Offline-Demo](raumspur-demo.zip) zeigen die berechnete Serie 707. Die Realbildprüfung und die alternative Tiefenschätzung benötigen separate Downloads. Für diese Dateien gelten die Bedingungen der jeweiligen Anbieter.

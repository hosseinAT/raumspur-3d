# Raumspur 3D · Indoor reconstruction from photographs

Room reconstruction from a short, calibrated sequence. A shared U-Net predicts six semantic classes and axial depth. Matched keypoints establish a common camera frame. A measured distance between the first and last camera centres fixes the scale. A local HTML viewer lets you turn the cloud, hide surfaces and estimate the distance between two clicks in the same image.

**[Download the offline viewer](https://github.com/hosseinAT/raumspur-3d/raw/refs/heads/main/docs/raumspur-demo.zip)** · Unzip and open `Raumspur-Demo.html`. The sample contains a procedurally rendered room. No account or model download is needed to explore the file.

## Run the sample

Use a fresh Python 3.12 environment. The following commands target Linux x86-64. Work from the repository root, which contains the trained weights.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0
python -m pip install -e ".[dev]"
python -m raumspur demo --out runtime/demo
python -m pytest -q
```

Open `runtime/demo/result/index.html`. The full binary `room.ply` includes coordinates in metres, RGB, class ID, model score and view count. The viewer contains a smaller point sample. Class IDs 0–5 indicate wall, floor, ceiling, door, window and furniture. The local report embeds copies of the input images. Keep private captures and outputs outside any public folder.

## Record your own scene

Keep focus, resolution, zoom and orientation fixed. Use several tilted checkerboard images covering the edges of the sensor. The example uses nine by six **inside corners** and 25 mm squares. Use a short sideways movement and keep the first and last images overlapping. Name 2–12 photos in capture order. Replace the example baseline with the actual distance in metres.

```bash
python -m raumspur calibrate --images boards --cols 9 --rows 6 --square-mm 25 --out runtime/camera.json
python -m raumspur scan --images photos --camera runtime/camera.json --baseline-m 0.60 --out runtime/room
```

A single photograph without `--baseline-m` produces a mask and a depth estimate. It cannot provide a geometrically anchored cloud. Mirrors, few texture features, pure rotation and repeated patterns can defeat registration.

## What was measured?

On 96 held-out synthetic frames, the included network reaches 96.92% mIoU, 0.0758 AbsRel and 0.346 m depth RMSE. The mIoU falls to 82.46% under simulated warm low light. For six separate synthetic sequences, the pooled RMSE goes from 0.325 to 0.279 m. In one of these rooms, additional views increase the error.

In a five-frame real RGB-D sample from **one scene**, the included model performs poorly on its own. At 320 × 240, supplying the endpoint distance and combining the views brings depth RMSE from 1.737 to 0.437 m. The reference depth was used only to score the predictions. No real-world semantic mIoU or survey-grade distance accuracy has been established.

[Capture guide](Aufnahme.md) · [Geometry](Geometrie.md) · [Training and data import](Training.md) · [Results and reproduction commands](Messprotokoll.md) · [Technical references](Referenzen.md) · [Deutsch](../README.md)

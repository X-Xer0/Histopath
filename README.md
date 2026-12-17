<h1 align="center">Histopath</h1>

<p align="center">A web tool that finds cell nuclei in histopathology slides and measures them.</p>

---

[Quick start](#quick-start) · [What it does](#what-it-does) · [Project layout](#project-layout)

---

Histopath analyses H&E stained histopathology images. It segments cell nuclei
and reports quantitative measurements such as how many nuclei were found, how
large they are, and how much of the tissue they cover. It is a quantitative
image-analysis tool: it does not classify tissue as benign or malignant, and
nothing it produces is a diagnosis.

## Quick start

With Docker, build and run the single service, then open it in a browser:

```bash
docker compose up --build
```

Open http://localhost:8000 in your browser and upload a slide image there.
The frontend is served by the same FastAPI process, so there is one service
and one address.

To run without Docker instead:

```bash
./setup.sh
source venv/bin/activate
uvicorn backend.app.main:app --host 0.0.0.0 --port 8000
```

`setup.sh` creates a virtual environment, installs
`backend/requirements.txt`, and runs the backend tests. On Windows use
`setup.bat` in place of `setup.sh`.

## What it does

- Segments nuclei with a U-Net model exported to ONNX
  (`backend/models/tumor_unet.onnx`), trained on the MoNuSeg 2018 dataset
- Separates touching nuclei so they can be counted individually
- Reports nucleus count, nuclear density, mean and median size, equivalent
  diameter, size variability, and a size-distribution histogram
- Exports per-nucleus measurements as CSV and a PDF morphometry report
- Falls back to a stain-deconvolution and Otsu method if the model weights
  are missing

Sample slide images and their masks are in [samples](samples). For the full
description of results and limits, see
[presentation_defense_dossier.md](presentation_defense_dossier.md) and
[execution_guide.md](execution_guide.md). Deployment notes are in
[SEVALLA_DEPLOYMENT.md](SEVALLA_DEPLOYMENT.md).

## Project layout

```
Histopath/
├── backend/       # FastAPI service, model code, and tests
├── colab/         # training notebook and helper scripts
├── frontend/      # browser interface served by the backend
├── samples/       # sample slide images and masks
├── docker-compose.yml
└── Dockerfile
```

This repository has no LICENSE file, so no licence terms are stated here.

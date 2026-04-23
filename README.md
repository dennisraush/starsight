# starsight

## Overview and Motivation
Blind plate solver for night sky images using learned quad embeddings and voting. 

Given a photo of the night sky with unknown FOV, orientation, and pointing direction, starsight identifies the sky region and annotates the image with star names and constellation lines.

Currently, my quad embedding approach is strictly worse than the state-of-the-art geometric hashing approach used by astrometry.net. 

This is a personal project motivated mostly by one of the beautiful images taken by the Artemis II mission in early April 2026. 
The image, which can be found [here](https://upload.wikimedia.org/wikipedia/commons/7/7c/Artemis_II_in_Eclipse.jpg), contains an interesting geometric collection of stars
to the right of the moon. I became interested in solving the problem of estimating celestial coordinates given an image of arbitrary FOV and orientation, and a learned embedding approach seemed
like an intuitive step away from the "classical" geometrical hashing approach. 

## Setup

### Prerequisites

- Python 3.11+ (via [pyenv](https://github.com/pyenv/pyenv))
- [git-lfs](https://git-lfs.com/) (for the star catalog)

### 1. Clone the repo

```bash
git clone <repo-url> starsight
cd starsight
```

### 2. Create the virtual environment

```bash
pyenv install 3.11.11  # if not already installed
pyenv virtualenv 3.11.11 starsight
pyenv local starsight   # auto-activate in this directory
pip install -r requirements.txt
```

### 3. Download the HYG star catalog

The catalog is hosted on Codeberg and uses git-lfs for the large CSV files:

```bash
git lfs install
git clone https://codeberg.org/astronexus/hyg.git hyg
```

This puts the catalog at `hyg/data/hyg/CURRENT/hyg_v42.csv.gz`, which is where `starsight` expects it.

## Training pipeline

All commands use `python -m starsight <subcommand>`. Each subcommand supports `-h` for detailed options.

### Train the embedding model

```bash
python -m starsight train --epochs 30 --pairs-per-epoch 50000 --eval
```

This trains a quad embedding MLP using NT-Xent metric learning on synthetic star field pairs. Output: `quad_embedder.pt`.

### Build the sky index

```bash
python -m starsight build-index --checkpoint quad_embedder.pt --output sky_index
```

Tiles the celestial sphere, enumerates catalog quads at multiple FOV scales, embeds them, and builds a FAISS index. Output: `sky_index.faiss` + `sky_index.npz`.

### Evaluate

```bash
python -m starsight evaluate --checkpoint quad_embedder.pt --index sky_index
```

Runs the evaluation suite (distance histograms, retrieval accuracy, failure analysis, etc.). Results go to `eval_out/`.

### Solve an image

```bash
python -m starsight solve photo.jpg --checkpoint quad_embedder.pt --index sky_index
```

Detects stars, matches against the index, and outputs an annotated image.

## Project structure

```
starsight/
├── starsight/          # Main package
│   ├── cli.py          # CLI entry point (train, build-index, evaluate, solve)
│   ├── model.py        # QuadEmbedder MLP + training loop
│   ├── quads.py        # Quad construction + canonicalization
│   ├── build_index.py  # Sky index builder (FAISS)
│   ├── evaluate.py     # Evaluation suite
│   ├── solve.py        # Plate solving pipeline
│   ├── detection.py    # Star detection in images
│   ├── camera.py       # Camera model (projection, distortion)
│   ├── parse.py        # HYG catalog loader
│   └── annotate.py     # Constellation overlay rendering
├── hyg/                # HYG star catalog (cloned separately, gitignored)
├── requirements.txt
└── CLAUDE.md
```

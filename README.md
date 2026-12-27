# Foldatlas: an origami crease pattern dataset pipeline

Turns a file of 8 million origami crease patterns into clean, reproducible data for machine learning, with an explorer for looking at every pattern.

![The explorer showing real crease patterns coloured by how many creases meet](docs/screenshot.png)

## The problem it solves

The same fold can appear rotated, mirrored or resized. If copies land in both the training and test data, a model looks better than it is. Foldatlas finds those copies and keeps patterns with the same structure on one side of the split. It confirms each match with a graph isomorphism check, not just a hash.

## Run it

You need Python 3.10 or later. On Windows, double-click `run.bat`. On a Mac, double-click `run.command`. Or use a terminal:

```bash
pip install -r requirements.txt
```

```bash
python -m foldatlas.explorer --open
```

The explorer opens with 10,000 real patterns, so you don't need the full 7.8 GB dataset. To build your own sample, download the dataset and run:

```bash
python scripts/build_subset.py --h5 data/dataset.hdf5 --layout grouped --vertices-key vertex_coords --edges-key edge_lists --n 10000 --seed 42 --out runs/sample
```

## How it works

1. **Read** records in batches, so the whole file never sits in memory.
2. **Validate** each pattern and record why any were excluded.
3. **Match** copies and equal structures.
4. **Measure** 33 geometric and graph features.
5. **Split** into training, validation and test sets without leaks.

| Path | Contents |
|---|---|
| `foldatlas/` | The pipeline and the explorer |
| `scripts/` | Sampling, a resumable full run and a benchmark |
| `demo/` | Results on real data |
| [`docs/TECHNICAL_REPORT.md`](docs/TECHNICAL_REPORT.md) | Method, checks and findings |

To run the 115 tests:

```bash
pytest
```

## Limits

I have processed a random sample of 100,000 patterns and the first 100,000 records, not all 8 million. A full run would take about 28 hours. The dataset has no mountain or valley labels, so the explorer never shows fold direction. There are no trained models here yet.

## Data

*Origami Crease Pattern Dataset* by N. Hochuli and T. Stankovic, ETH Zurich (2025), [doi:10.3929/ethz-b-000743348](https://doi.org/10.3929/ethz-b-000743348), licensed under CC BY 4.0. The files in `demo/` are samples derived from it.

Built with AI assistance.

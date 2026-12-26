# Demonstration outputs

This folder holds these runs:

- **`real_sample100k/`** (100,000 random real patterns, small summary files only) and **`full_first100k/`** (resumable full-pass test on the first 100,000 records) come from the real dataset; see section 9 of the technical report.
- **`real_pilot10k/`** comes from the **real dataset**: 10,000 patterns sampled with seed 42 from the 8,000,000 in `dataset.hdf5`. It describes that sample only. The results are summarised in section 8 of `../docs/TECHNICAL_REPORT.md`.

The real-data run was made with:

    ..\.venv\Scripts\python scripts\build_subset.py --h5 data\dataset.hdf5 --layout grouped --vertices-key vertex_coords --edges-key edge_lists --n 10000 --seed 42 --out demo\real_pilot10k


|---|---|




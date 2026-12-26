# Technical report: stage-1 revision (v0.2.0)

**Scope.** This revision audits, corrects and extends the stage-1 data pipeline of the AI-Integrated Origami Assistant.

**Data used.** Sections 1–7 were written using **synthetic jittered grid graphs**, which are not origami, because the real dataset was not available at first. The real file (Hochuli & Stankovic, ETH Zurich, CC BY 4.0) arrived later. Section 8 reports a **10,000-pattern real-data pilot** and section 9 a **100,000-pattern sample** plus a resumable full-pass test. Only sections 8 and 9 describe real data, and only for those records.

Every feature is defined in [FEATURES.md](FEATURES.md).

## 1. What was already implemented (kept)

The stage-1 design was sound, and it is kept:

- seeded sampling;
- a lazy generator reader;
- error and warning validation;
- translation- and scale-invariant geometric hashing;
- WL topology hashing;
- group-based splitting;
- 11 descriptors;
- headless rendering;
- an audit JSON.

The public function names and signatures still work: `sample_indices`, `iter_patterns`, `validate_pattern`, `is_excluded`, `render_check`, `exact_hash`, `structural_hash`, `assign_split`, `describe`, `vector`, `build_subset`, `load_subset`, `save_grid` and `make_arrays`. The original six tests in `tests/test_pipeline.py` pass **unchanged**.

## 2. Corrections (stage-1 defects, each reproduced on the original code)

| Defect | Fix | Why it mattered |
|---|---|---|
| The reader touched whole 2048-row slabs, which is about 92% of an 8M-row file for a 10k sample (A1) | Reads come in batches of up to `chunk` sampled records. A batch is read as one contiguous span if that span is at most 4× the batch size, and by h5py point selection otherwise. Memory stays bounded by 4×`chunk` rows | It is the main scaling problem for a random sample of a large file |
| A WL hash match was treated as isomorphism, and refinement stopped after a fixed 3 rounds (A2, A3) | WL now refines until the partition is stable and is used only to bucket candidates. **VF2 isomorphism (networkx) confirms** every group membership | C6 and 2×C3, and K3,3 and the prism, were merged. The guarantee is now stated precisely |
| Interior padding rows were dropped, which shifts vertex indices (A4) | Only *trailing* padding is trimmed. Interior NaN or `-1` rows stay, and validation then flags them | Corrupted records could pass validation as a different, wrong pattern |
| Count fields were trusted (A5) | Counts outside `[0, stored length]` or not integral raise `bad_count`; ragged offsets are checked against bounds | A negative count was silently accepted and a NaN count crashed the run |
| Float edge indices were truncated (A6) | Float edges are accepted only when every value is integral; otherwise `nonint_edge_values` | 0.5 became 0 silently |
| Tolerances were absolute (A7) | Tolerances are relative to the pattern's own size | A valid pattern in small units was rejected |
| Validation could crash on malformed records (A8) | `validate_pattern` never raises; an unexpected failure becomes `validation_exception` | One bad record aborted the whole run |

## 3. Improvements and new development

### Data pipeline (`loader.py`, `schema.py`, `pipeline.py`)

- **Schema check.** `check_schema` reads metadata only, before any data. It checks dimensions and record counts, and an error names the missing key and lists the keys present.
- **Ragged layout.** The CSR layout (flat arrays plus offsets) is supported alongside the padded one.
- **Corrupt data.** An unreadable HDF5 slab is retried record by record. Only the failing records become `read_error`.
- **Geometry is streamed to disk.** Kept geometry is appended to `patterns.h5` in batches (ragged, with `source_index`) instead of being collected in memory and concatenated. Reports are streamed to CSV.
- **Run metadata.** `config.json` holds every parameter and the schema. `audit.json` adds:
  - software versions and the source file's size and mtime;
  - I/O counts (rows requested and read, batches, read errors);
  - per-stage timings and peak RSS (Windows and POSIX);
  - the licence;
  - `output_digest`, a SHA-256 over the data outputs.
- **Reproducibility.** `build_subset.py --config <run>/config.json` re-runs a saved configuration. Tests confirm that the same config on the same source gives the same digest, whatever the chunk size and whether the layout is padded or ragged.

### Validation (`validate.py`)

There is now a `CODES` table giving each code a severity and a description: 14 errors and 6 warnings.

- **New errors:** `zero_extent`, `bad_count`, `nonint_edge_values`, `read_error` and `validation_exception`.
- **New warnings:** these never exclude a record, because unusual is not the same as invalid:
  - `edge_crossing`: creases cross somewhere other than a shared vertex;
  - `vertex_on_edge`: a T-junction;
  - `collinear_vertices`;
  - `disconnected`.

  Both geometric checks are vectorised over all edge pairs, which is O(E²); E is a few dozen here.
- `validation.csv` gives the status, errors and warnings for **every** sampled record, keyed by its original index.

### Duplicate detection and grouping (`graph.py`)

Detection runs in five stages. Each one is reported separately in `duplicates.csv`:

1. **`raw_hash`** detects exact geometric duplicates: the same coordinates and edges, ignoring order.
2. **`exact_hash`** detects duplicates under translation and uniform scale. It rounds to 6 decimals after normalising. The digest is 128 bits, so a hash collision among 8M records has probability of about 1e-25.
3. **WL `structural_hash`** puts structural candidates into buckets.
4. **VF2 verification** compares each new pattern with one representative per isomorphism class in its bucket. If they share the WL hash but are not isomorphic, the pattern starts a new class and is logged as `wl_hash_shared_not_isomorphic`.
5. **Classification.**
   - `exact_geometric` and `translation_scale_geometric` duplicates are dropped by default and logged.
   - `structural_equivalent` patterns have the same verified topology but different geometry. They are kept, and they always share a group.

**Complexity.** For each pattern:

- the hashes cost O(V log V + E log E);
- WL costs O(rounds · E log E);
- the dictionary lookups cost O(1);
- there are *k* VF2 calls, where *k* is the number of distinct classes sharing the WL hash. On synthetic data *k* is 1, with 1,590 VF2 calls for 1,921 kept patterns.

VF2 has an exponential worst case. With graphs of at most 23 vertices it took about 1.15 ms per pattern, including WL (synthetic measurement). Memory is one key per kept pattern plus one small graph per isomorphism class.

### Splitting (`splits.py`)

`assign_splits` is deterministic and preserves groups. It takes groups largest first, breaking ties with a seeded hash, and gives each group to the split furthest below its target. This keeps the sample proportions close to the targets: 0.8001 / 0.0999 / 0.0999 on the demo run. The stage-1 hash-only method gave no such control when there are only a few large groups.

`split_report` returns:

- sample and group counts per split;
- the achieved fractions;
- warnings for an empty split, a deviation above 5 percentage points, or one group larger than the smallest split target;
- a list of leaked groups.

The pipeline also checks separately that no `raw_hash` or `exact_hash` appears in more than one split. The integration tests go further: they run a **brute-force VF2 check across every train/val/test pair**, without using the pipeline's own group ids.

**What the leakage claim covers.** With `--group-by structure`, the default:

- no two patterns with **isomorphic crease graphs** are in different splits;
- this covers exact copies, translated or scaled copies, and rotated, reflected or re-drawn copies.

It does **not** cover near-duplicates with a different topology, such as the same pattern plus one crease. So leakage prevention is complete *with respect to graph isomorphism*, not with respect to similarity.

### Features (`features.py`)

The 11 stage-1 descriptors are unchanged in definition and value. Twenty-two features were added, for 33 in total:

- **Graph features:** minimum degree, degree variance, the fractions of degree-1, degree-3 and degree-≥5 vertices, connected components, density, cycle rank (E − V + C, which equals the number of facets for a planar crease graph), triangle count, mean shortest-path length and diameter.
- **Geometric features:** bounding-box width and height, centroid offset, maximum radius, radial standard deviation, convex-hull fill, the coefficient of variation of edge length, and the minimum and standard deviation of sector angles.
- **Kawasaki residual:** a count of interior degree-4 vertices, plus their mean Kawasaki residual |α1−α2+α3−α4|. The dataset is described as rigid-foldable, not flat-foldable, so this residual is a measured property and is not used as a label.

Every feature has a documented definition and relevance. They are invariant to translation, uniform scale and vertex order, as the tests check. They are finite for every valid pattern, with a documented fill of 0.0 plus count features that mark when a feature was undefined. They are saved as `features.npz` (float64) with `features_schema.json`. Hop distances use boolean matrix BFS in numpy, so no shortest-path library is needed.

### Visualisation (`render.py`)

- The renderer draws with a `LineCollection` instead of one `plot()` call per edge.
- **Modes:** `plain` (the original look), `degree`, `component` and `edge_length`.
- **Outputs:** single-pattern PNGs annotated with id, V and E; grids with optional consistent (normalised) scaling; and side-by-side comparisons, used for duplicate pairs.
- An invalid pattern is drawn as a labelled placeholder instead of raising an error.
- No colour mode ever suggests mountain or valley folds.

## 4. Testing

There are **92 pytest tests, all passing** (the log is in `demo/test_results.txt`). They are deterministic and use only synthetic data.

| Test file | Tests |
|---|---|
| `test_loader.py` | 13 |
| `test_validate.py` | 25 |
| `test_graph.py` | 14 |
| `test_splits.py` | 8 |
| `test_features.py` | 9 |
| `test_render.py` | 7 |
| `test_integration.py` (temporary HDF5 files) | 10 |
| `test_pipeline.py` (original stage-1 tests) | 6 |

All 20 test areas requested in the brief are covered. A few points worth noting:

- The integration tests check against ground truth that the synthetic generator records:
  - every injected corruption is excluded, and nothing else is;
  - every reported duplicate is re-checked against the source;
  - stored geometry matches the source byte for byte.
- The memory-related tests check that reading is lazy (only the first batch is touched) and that rows read stay within 4×`chunk` per batch. Peak RSS is reported, but no test asserts a threshold, because it depends on the machine.

## 5. Performance (SYNTHETIC data, this machine, `benchmarks/results_synthetic.json`)

The benchmark used a 100,000-record padded file (136 MB) and took a sample of 2,000 records. The software was Python 3.10, numpy 2.2.6, h5py 3.16 and networkx 3.4.

| Measurement | Result |
|---|---|
| Sampling 10k indices from 8M | 1.1 ms |
| Stage-1 reader | Read about 100,000 rows in 0.48–0.58 s |
| Current reader | Read 2,000 rows in 1.00–1.16 s |
| Validation | 1.40 ms per pattern |
| Hashing | 0.23 ms per pattern |
| WL + VF2 grouping | 1.15 ms per pattern |
| Features | 2.26 ms per pattern |
| Geometry write | 0.01 ms per pattern |
| Full matplotlib render check | 57 ms per checked pattern |
| Storage of kept geometry (`patterns.h5`) | 370 bytes per pattern, against 1,362 bytes per record in the padded float64 source |
| Peak RSS of the benchmark process | 209 MB, including creating the synthetic file |

**The current reader is slower on this small file.** Its wall time is worse even though it reads 50× fewer rows. The 136 MB file sits in the operating system's cache, so a full-slab read is cheap, while h5py point selection costs about 0.5 ms per record. The fewer-rows design pays off when the file is much larger than RAM, or is read cold: the stage-1 method would read about 7.4M rows to sample 10k from 8M. **That case was not measured here.**

The real gain also depends on the real file's HDF5 chunk shape and compression. Point selection still decompresses a whole storage chunk for each record it reads. `DENSE_SPAN_FACTOR` in `loader.py` controls when the reader switches to contiguous spans.

These figures **must not** be scaled up into a claim about processing time or memory for the 8M dataset.

**What to compute when:**

| When | What |
|---|---|
| Once per source file | Schema check |
| Once per pattern, during the stream | Validation, hashes, grouping and features |
| Cached on disk for reuse | The run directory itself. Features and groups can be loaded later without recomputing |
| Sampled | The matplotlib render check, because of its cost |
| After the stream | Splitting, which needs every group |

At full scale, the in-memory state is O(kept). It consists of two hash dictionaries, one group id and one 33-float feature row per kept pattern, and one graph per isomorphism class. A complete 8M pass should move the feature rows and hash keys to append-only disk storage, in the same way as `patterns.h5`, and should measure peak RSS on the real file. That step is not implemented, because the 10k pilot does not need it.

## 6. Readiness for AI development (outputs only; no models implemented)

- **Classical ML** (classification, clustering, similarity search): use `features.npz`, standardised on the training split only. Use `group` to build group-aware cross-validation folds.
- **Graph neural networks:** use `patterns.h5`, where the edges are a ready `edge_index` and the normalised coordinates serve as node features. Isomorphism-class ids give leakage-safe splits. Future work could add per-vertex features such as degree and sector angles.
- **Computer vision:** use the renderer (`render_to_array`) to produce raster images. Normalised scaling keeps images comparable.
- **Recommendation and similarity:** these need a similarity measure first, such as a feature-space or graph-kernel distance. None is implemented.

## 7. What remains incomplete

1. **Full real dataset.** 100,000 random patterns and the first 100,000 records have been processed (section 9). The resumable full pass is implemented and tested but has not been run on all 8 million.
2. **Rotations and reflections are not geometric duplicates.** Rotated or reflected copies are grouped together by topology but not flagged as geometric duplicates. Doing that would need a canonical orientation step.
3. **No near-duplicate search.** There is no tolerance-based search for near-duplicate geometry.
4. **Full 8M pass.** This needs disk-backed hash and feature tables and a measured profile on the real file.
5. **Warning thresholds.** These should be tuned once the real rates of the warning codes are known.

## 8. Real-data pilot (10,000 of 8,000,000)

**Source.** `dataset.hdf5`, 7,838,882,136 bytes, Version 1.0. Its CRC was verified when it was unpacked from `CreasePatternDataset.zip`.

**Run.** `--layout grouped --vertices-key vertex_coords --edges-key edge_lists --n 10000 --seed 42`, with otherwise default settings. The outputs are in `demo/real_pilot10k/`. These figures describe this random sample only, **not** the full 8 million.

### Schema, as verified on the file

- There are 400 subgroups × 20,000 patterns = 8,000,000, with local names `0..19999`.
- Vertex coordinates are float32 and edge indices are int8, starting at 0.
- The datasets are uncompressed and unchunked.
- Vertex 0 is at (0, 0) and vertex 1 at (1, 0) in the patterns inspected, so the first crease appears to set the unit length.
- There are no fold-angle or mountain/valley data.
- The stage-1 padded loader could not read this file.

### Results

| Measure | Value |
|---|---|
| Sampled / kept | 10,000 / 10,000 |
| Excluded as invalid | 0 |
| Validation warnings | 0 (no crossings, T-junctions, isolated vertices or disconnected patterns) |
| Exact or translation/scale geometric duplicates | 0 |
| Verified isomorphism classes | 4,055 (largest class: 71 patterns) |
| Patterns sharing their topology with an earlier one | 5,945 |
| WL collisions found and separated by VF2 | **1** (#2181199 and #7902955: same WL hash, same degree sequence, not isomorphic; see `wl_collision.png`) |
| Split (train / val / test) | 8,000 / 1,000 / 1,000 samples; 2,165 / 945 / 945 groups; no split warnings; leakage-free |
| Vertices per pattern | 21–23 (mean 22.2) |
| Edges per pattern | 36–42 (mean 37.3) |
| Degree-4 vertex share | 0.18–0.55 (mean 0.34) |
| Degree-3 vertex share | 0.43–0.70 (mean 0.65) |
| Cycle rank (facets) | 16–20 |
| Triangles | 4–13 |
| Graph diameter | 5–8 |
| Interior degree-4 vertices | 4–12 per pattern |
| Mean Kawasaki residual | 0.26–2.46 rad (mean 1.16) |
| Smallest sector angle | as low as 9×10⁻⁶ rad |
| Runtime | 148 s (about 15 ms per pattern, cold file, this machine) |
| Peak RSS | 265 MB |

### What this means

- **The data is clean.** Validation found nothing to exclude in the sample. The warning checks are therefore not removing real patterns.
- **Geometric duplicates look rare.** None appeared in this sample, but that does not show there are none in the full 8 million.
- **Structural grouping matters here.** About 59% of sampled patterns share a topology with another sampled pattern. Without group-aware splitting, a model would be tested on topologies it had already seen in training.
- **Balance is good.** With 4,055 classes and the largest at 71 patterns, the greedy splitter hits 80/10/10 exactly.
- **The WL concern is real.** The collision found on real data shows a WL-only grouping (stage 1) would have merged two different topologies.
- **The Kawasaki residual is far from zero.** This is consistent with the dataset being rigid-foldable rather than flat-foldable. The "interior vertex" test is a heuristic (largest sector < π), so some vertices it counts may be on the boundary.
- **Some sector angles are nearly zero.** Values around 9×10⁻⁶ rad mean two creases at a vertex are almost on top of each other. These are not excluded, but they may deserve their own warning code in a later stage.

### Cost

The run took 148 s in total. By stage:

| Stage | Time |
|---|---|
| Grouping (WL + VF2) | 41 s |
| Features | 38 s |
| Reading | 24 s |
| Validation | 20 s |
| Previews | 11 s |
| Render checks (200 patterns) | 8 s |

Real patterns are larger than the synthetic ones (about 22 vertices against 10), so per-pattern costs are higher than the synthetic benchmark shows. These figures come from a 10k sample and are not a measured cost for a full 8M pass.

### Reproducibility

Re-running from `config.json` on the same file reproduced `output_digest` `81dce0fd2d8c84d33b4751016c03f7dcc8a4db303c8d833dd30aeb0d2f8d11e0`.

> Section 8's pilot was run before the v0.3 additions below (rotation/mirror and near duplicates, `tiny_sector_angle`, outer-face Kawasaki), so its Kawasaki figures use the older interior-vertex heuristic.

## 9. Real data at 100,000 patterns, and the resumable full pass

### v0.3 additions

- **Rotation and mirror duplicates.** `rigid_hash` normalises translation and scale, rotates a farthest vertex onto +x, tries both handednesses and keeps the smallest digest. Rotated or mirrored copies are now dropped as `rotation_reflection_geometric`.
- **Near duplicates.** The same key at 3 decimals (about 0.1% of the pattern size) gives `near_geometric`. Such patterns are kept and flagged; they are isomorphic, so they share a group. `--group-by geometry` now groups by this key.
- **`tiny_sector_angle` warning.** Two creases at a vertex less than 0.001 rad apart.
- **Kawasaki on the real boundary.** Interior vertices are those not on the outer face of the planar crease graph (face tracing), replacing the "largest sector < π" heuristic.
- **`scripts/full_run.py`.** Hash keys and isomorphism-class representatives live in sqlite; results are written per 20,000-record shard. A shard's file and its state commit together, so Ctrl+C or a crash redoes at most one shard. Tests check that an interrupted-and-resumed run gives exactly the same result as an uninterrupted one, and the same groups and splits as `build_subset` over every record.

### 100,000 random patterns (seed 42), `demo/real_sample100k/`

| Measure | Value |
|---|---|
| Kept / invalid / duplicate | 100,000 / 0 / 0 (no exact, scaled, rotated, mirrored or near copies) |
| Warnings | `tiny_sector_angle` on 229 patterns (0.23%); no others |
| Verified isomorphism classes | 15,883 (largest: 690 patterns) |
| WL collisions separated by VF2 | 4 |
| Split | 80,000 / 10,000 / 10,000; 6,354 / 4,764 / 4,765 groups; leakage-free on group, raw, exact, rigid and near keys; no warnings |
| Interior degree-4 vertices (outer-face rule) | 4–9 per pattern |
| Mean Kawasaki residual | 0.15–2.64 rad (median 1.12); no pattern is flat-foldable by this measure |
| Smallest sector angle | 8×10⁻⁶ rad (1st percentile 4×10⁻³) |
| Runtime / peak RSS | 1,462 s (14.6 ms per pattern) / 722 MB |

**Tiny sectors, checked by eye.** Eight flagged patterns were inspected (`tiny_sector_examples.png`). In each, two long creases (length 0.5–2.8, against a unit first crease) leave a vertex almost on top of each other, at angles from 2×10⁻⁵ to 7.5×10⁻⁴ rad. They cannot be told apart at drawing scale. Whether these are intended near-degenerate designs or numerical artefacts of the generator is not known; the warning leaves that decision to the user.

### Resumable full pass on the first 100,000 records, `demo/full_first100k/`

The run was stopped after 2 of 5 shards and resumed with the same command.

| Measure | Value |
|---|---|
| Kept / invalid / duplicate | 100,000 / 0 / 0 |
| `tiny_sector_angle` | 225 |
| Isomorphism classes | 15,860 (largest 756); 2 WL collisions resolved |
| Split | 80,000 / 10,000 / 10,000, leakage-free |
| Processing time | 1,248 s for 100,000 records (12.5 ms per record; shards took 220–312 s) |
| State on disk | 33 MB (sqlite + shard files) |
| Peak RSS of the final split step | 306 MB |

**Estimate for all 8 million (not measured).** At 12.5 ms per record on this PC the full pass would take about 28 hours. The disk state grows roughly linearly, so about 2.6 GB, plus an unknown amount for isomorphism-class representatives if the number of classes keeps growing. Duplicate lookups go to sqlite, so the per-record cost should stay close to the measured one, but that has not been checked beyond 100,000 records.

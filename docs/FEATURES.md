# Feature reference

Generated from `foldatlas/features.py` (FEATURE_SPEC). All geometric features use normalised coordinates: the centroid is at 0 and the largest |coordinate| is 1. That makes them invariant to translation, uniform scale and vertex order. Every feature is a finite float64. A feature that is undefined for a pattern takes the value 0.0, and a count feature (such as `n_deg4_interior`) shows when that happened. Before training, standardise using statistics from the training split only. Consider log1p for the count features.

| # | Feature | Definition | Relevance to origami analysis |
|---|---|---|---|
| 1 | `n_vertices` | V | pattern size |
| 2 | `n_edges` | E (creases) | pattern size |
| 3 | `mean_degree` | 2E/V | crease density per vertex |
| 4 | `max_degree` | max_v deg(v) | most complex vertex |
| 5 | `frac_deg4` | fraction of vertices with degree 4 | degree-4 vertices are the classic rigid-foldable vertex type |
| 6 | `edge_len_mean` | mean crease length (normalised coords) | crease scale |
| 7 | `edge_len_std` | std of crease length | crease length spread |
| 8 | `edge_len_min` | min crease length | smallest feature; tiny creases are hard to fold |
| 9 | `edge_len_max` | max crease length | largest crease |
| 10 | `bbox_aspect` | min(width,height)/max(width,height), 0 if degenerate | sheet shape |
| 11 | `mean_radius` | mean \|v\| from centroid | spatial spread |
| 12 | `min_degree` | min_v deg(v) | boundary/leaf vertices have low degree |
| 13 | `degree_var` | variance of deg(v) | vertex-type irregularity |
| 14 | `frac_deg1` | fraction of degree-1 vertices | crease ends on the boundary or dangling |
| 15 | `frac_deg3` | fraction of degree-3 vertices | degree-3 vertices cannot fold flat; may matter for rigidity |
| 16 | `frac_deg_ge5` | fraction of vertices with degree >= 5 | high-degree vertices |
| 17 | `n_components` | connected components of the crease graph | connectivity |
| 18 | `density` | 2E / (V(V-1)), 0 if V<2 | graph density |
| 19 | `cycle_rank` | E - V + C (independent cycles); faces of a planar crease graph | number of enclosed facets |
| 20 | `n_triangles` | number of 3-cycles = trace(A^3)/6 | triangulated regions |
| 21 | `avg_shortest_path` | mean hop distance over connected vertex pairs, 0 if none | graph compactness |
| 22 | `diameter` | max finite hop distance | longest crease chain |
| 23 | `bbox_width` | x extent (normalised coords) | sheet shape |
| 24 | `bbox_height` | y extent (normalised coords) | sheet shape |
| 25 | `centroid_offset` | \|vertex centroid - bbox centre\| | spatial asymmetry |
| 26 | `max_radius` | max \|v\| from centroid | spatial spread |
| 27 | `radius_std` | std of \|v\| | radial uniformity |
| 28 | `hull_fill` | convex-hull area / bbox area, 0 if degenerate | compactness of the vertex cloud |
| 29 | `edge_len_cv` | edge_len_std / edge_len_mean | scale-free geometric irregularity |
| 30 | `sector_angle_min` | min angle between consecutive creases around a vertex (rad) | sharp sectors are hard to fold |
| 31 | `sector_angle_std` | std of all sector angles (rad) | angular irregularity |
| 32 | `n_deg4_interior` | degree-4 vertices whose largest sector < pi (likely interior) | count backing the next feature |
| 33 | `kawasaki_residual_mean` | mean \|a1-a2+a3-a4\| over interior degree-4 vertices, 0 if none | 0 means Kawasaki flat-foldability condition holds; dataset is rigid-foldable, not necessarily flat-foldable |

---
title: Spatial splitting
weight: 2
---

# Spatial splitting

Examples of the `srai.spatial_split` module, which splits points into train, validation and test sets (or K folds) without sharing regions between them. By default, clusters of close points cut by a region border are first moved to one region ([keep_clusters](keep_clusters.ipynb)).

- [Spatial splitting with stratification](spatial_splitting.ipynb) - whole tutorial on Vancouver buildings data.
- [Spatial split with H3 cells](h3_regions.ipynb) - `spatial_split` and `train_test_spatial_split` with an H3 resolution, and how the resolution changes the result.
- [Spatial split with custom regions](custom_regions.ipynb) - administrative districts, Voronoi cells and S2 cells as regions, and errors for points outside of the regions and overlapping regions.
- [Spatial K-fold cross-validation](kfold.ipynb) - `spatial_kfold` and its folds used as `cv` in scikit-learn.
- [Number and sizes of splits](split_ratios.ipynb) - two to five splits in different proportions and the achieved ratios.
- [Targets, input formats and the split report](targets_and_inputs.ipynb) - numerical and categorical targets, accepted formats of the points and the target, and the split summary.
- [Keeping clusters of points together](keep_clusters.ipynb) - `keep_clusters`, `cluster_distance` and `cluster_neighbours` on Wrocław buildings: clusters cut by the borders of H3 cells are kept in one split.
- [Random and spatial validation](street_lamps.ipynb) - predicting the number of street lights in Camden (London) from the counts of OpenStreetMap objects with the `highway` tag, with Camden Council street lighting data as the target, scored on random and spatial train / test splits and K-fold cross-validation.

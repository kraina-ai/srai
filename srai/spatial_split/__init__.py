"""
Module for spatially splitting input data.

Points are grouped together by the region they are in, and whole regions are assigned to the splits.
Regions can't overlap, so the splits don't cover the same areas. Clusters of close points cut by the
borders of the regions are moved to a single region, so they aren't divided between the splits.
Additionally, the distribution of the points or of the target is kept similar in all splits.
"""

from .kfold import spatial_kfold
from .ratio_split import spatial_split
from .train_test_split import train_test_spatial_split

__all__ = [
    "train_test_spatial_split",
    "spatial_split",
    "spatial_kfold",
]

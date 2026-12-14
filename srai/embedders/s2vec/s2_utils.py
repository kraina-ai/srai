"""Utility functions for S2 cells."""

from collections.abc import Sequence

import geopandas as gpd
import numpy as np
import numpy.typing as npt
import pandas as pd
from s2.s2 import s2_to_geo_boundary
from s2sphere import CellId
from shapely.geometry import Polygon

from srai.constants import REGIONS_INDEX, WGS84_CRS


def get_children_from_token(token: str, target_level: int) -> gpd.GeoDataFrame:
    """
    Given an S2 cell token (string), return a list of its child cells at the specified target level.

    Parameters:
        token (str): The S2 cell token (hex string, e.g., '89c2588').
        target_level (int): The desired resolution level for the child cells.

    Returns:
        gpd.GeoDataFrame: A GeoDataFrame of S2 cells representing the children at the target level.
    """
    # Convert the token to a CellId
    cell_id = CellId.from_token(token)

    # Ensure the parent cell's level is no higher than the target level
    if cell_id.level() > target_level:
        raise ValueError("The parent's resolution is higher than the target level.")

    current_cells = [cell_id]

    for _ in range(target_level - cell_id.level()):
        children = []
        for c in current_cells:
            children += list(c.children())
        current_cells = children

    # Directly create a dictionary of region_id to Polygon using a dictionary comprehension
    cells = {
        CellId(c.id()).to_token(): Polygon(
            s2_to_geo_boundary(CellId(c.id()).to_token(), geo_json_conformant=True)
        )
        for c in current_cells
    }

    cells_gdf = gpd.GeoDataFrame(
        None,
        index=cells.keys(),
        geometry=list(cells.values()),
        crs=WGS84_CRS,
    )
    cells_gdf.index.name = REGIONS_INDEX

    sorted_gdf = sort_patches(cells_gdf)

    return sorted_gdf


def sort_patches(patches_gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """
    Sort patches into a row-major grid using their integer S2 (i, j) face coordinates.

    Rows follow decreasing i and columns increasing j, so all images on one S2 face share the
    same orientation. Sorting by lat/lon bounding boxes is wrong wherever the S2 grid is rotated
    against lat/lon and depends on floating point rounding.

    Parameters:
        patches_gdf (gpd.GeoDataFrame): GeoDataFrame of S2 cells indexed by S2 tokens.

    Returns:
        gpd.GeoDataFrame: Sorted GeoDataFrame.
    """
    _, i_arr, j_arr = np.array([_face_ij(token) for token in patches_gdf.index]).T
    return patches_gdf.iloc[np.lexsort((j_arr, -i_arr))]


def _face_ij(token: str) -> tuple[int, int, int]:
    """Face and integer (i, j) coordinates of an S2 cell on its face, at the cell's own level."""
    cell = CellId.from_token(token)
    face, i, j, _ = cell.to_face_ij_orientation()
    # (i, j) of a non-leaf cell is a leaf next to its centre: shift to the cell's own level
    shift = CellId.MAX_LEVEL - cell.level()
    return face, i >> shift, j >> shift


def get_window_rows(patch_ids: Sequence[str], img_size: int, stride: int) -> npt.NDArray[np.int64]:
    """
    Positions in `patch_ids` of the patches in every img_size x img_size window of the patch grid.

    Windows start every `stride` patches on each S2 face; with stride equal to img_size they are the
    S2 cells the images are made of. Patches in a window are ordered as in an image (see
    `sort_patches`); -1 marks a place with no patch in `patch_ids`. Windows without any patch are
    left out.

    Args:
        patch_ids (Sequence[str]): S2 tokens of patches, all on one level.
        img_size (int): Window side in patches.
        stride (int): Step between windows in patches, a divisor of img_size.

    Returns:
        npt.NDArray[np.int64]: Array of shape (windows, img_size * img_size).
    """
    position = {_face_ij(token): k for k, token in enumerate(patch_ids)}
    windows = []
    for face in sorted({f for f, _, _ in position}):
        ij = np.array([(i, j) for f, i, j in position if f == face])
        start = (ij.min(axis=0) - img_size + 1) // stride * stride
        for i_lo in range(start[0], ij[:, 0].max() + 1, stride):
            for j_lo in range(start[1], ij[:, 1].max() + 1, stride):
                rows = [
                    position.get((face, i_lo + img_size - 1 - r, j_lo + c), -1)
                    for r in range(img_size)
                    for c in range(img_size)
                ]
                if max(rows) >= 0:
                    windows.append(rows)
    return np.array(windows, dtype=np.int64).reshape(-1, img_size * img_size)


def get_patches_from_img_gdf(
    img_gdf: gpd.GeoDataFrame, target_level: int
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """
    Get patches from an image GeoDataFrame at a specified target level.

    Parameters:
        img_gdf (gpd.GeoDataFrame): GeoDataFrame containing image regions.
        target_level (int): The desired resolution level for the patches.

    Returns:
        tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]: GeoDataFrames containing
        patches at the target level and the joint gdf between images and patches.
    """
    patch_s2_regions = []
    img_patch_joint = []

    for img_id, _ in img_gdf.iterrows():
        # Get the children at the target level
        children = get_children_from_token(img_id, target_level=target_level)

        parent_children_joint = gpd.GeoDataFrame(
            {"img_id": img_id, "patch_id": children.index}
        ).set_index(["img_id", "patch_id"])

        patch_s2_regions.append(children)
        img_patch_joint.append(parent_children_joint)

    patch_s2_regions = gpd.GeoDataFrame(pd.concat(patch_s2_regions, axis=0))
    img_patch_joint = gpd.GeoDataFrame(pd.concat(img_patch_joint, axis=0))

    return patch_s2_regions, img_patch_joint

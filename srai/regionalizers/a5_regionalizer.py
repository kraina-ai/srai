"""
A5 Regionalizer.

This module exposes A5 Discrete Global Grid System [1] as a regionalizer.
It uses the Python API [2] with the compiled Rust backend.

References:
    1. https://a5geo.org/
    2. https://pypi.org/project/pya5/
"""

import a5
import geopandas as gpd
from shapely.geometry import Polygon

from srai.constants import GEOMETRY_COLUMN, REGIONS_INDEX, WGS84_CRS
from srai.regionalizers import Regionalizer


class A5Regionalizer(Regionalizer):
    """
    A5 Regionalizer.

    A5 Regionalizer allows the given geometries to be divided into A5 cells - equal-area
    pentagons.
    """

    def __init__(self, resolution: int, buffer: bool = True) -> None:
        """
        Init A5Regionalizer.

        Args:
            resolution (int): Resolution of the cells (A5 supports 0-30). See [1] for
                a full comparison.
            buffer (bool, optional): Whether to fully cover the geometries with A5 cells
                (visible on the borders). Otherwise only cells with centroids inside
                the geometries are used. Defaults to True.

        Raises:
            ValueError: If resolution is not between 0 and 30.
            ImportError: If pya5 runs on the pure-Python backend instead of the Rust one.

        References:
            1. https://a5geo.org/docs/api-reference/cell-info
        """
        if a5.BACKEND != "rust":
            raise ImportError(
                f"A5Regionalizer requires the Rust backend of pya5, got {a5.BACKEND!r}."
                " Install a pya5 platform wheel and unset A5_BACKEND=python."
            )
        if not (0 <= resolution <= a5.MAX_RESOLUTION):
            raise ValueError(f"Resolution {resolution} is not between 0 and {a5.MAX_RESOLUTION}.")

        self.resolution = resolution
        self.buffer = buffer

    def transform(self, gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
        """
        Regionalize a given GeoDataFrame.

        Transforms given geometries into A5 cells of given resolution
        and optionally applies buffering.

        Args:
            gdf (gpd.GeoDataFrame): (Multi)Polygons to be regionalized.

        Returns:
            gpd.GeoDataFrame: A5 cells.

        Raises:
            ValueError: If provided GeoDataFrame has no crs defined.
        """
        gdf_wgs84 = gdf.to_crs(crs=WGS84_CRS)
        gdf_exploded = self._explode_multipolygons(gdf_wgs84)

        options = {"containment": "overlapping" if self.buffer else "center"}
        cells: set[int] = set()
        for polygon in gdf_exploded[GEOMETRY_COLUMN]:
            rings = [polygon.exterior.coords, *(hole.coords for hole in polygon.interiors)]
            cells.update(a5.uncompact(a5.polygon_to_cells(rings, self.resolution, options)))

        # ponytail: cells crossing the antimeridian get unwrapped boundaries, split them if needed
        sorted_cells = sorted(cells)
        gdf_a5 = gpd.GeoDataFrame(
            data={REGIONS_INDEX: [a5.u64_to_hex(cell) for cell in sorted_cells]},
            geometry=[Polygon(a5.cell_to_boundary(cell)) for cell in sorted_cells],
            crs=WGS84_CRS,
        ).set_index(REGIONS_INDEX)

        return gdf_a5.to_crs(gdf.crs)

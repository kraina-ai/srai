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
from shapely.geometry import Point, Polygon
from shapely.geometry.base import BaseGeometry

from srai.constants import REGIONS_INDEX, WGS84_CRS
from srai.geometry import union_and_explode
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
            gdf (gpd.GeoDataFrame): Geometries to be regionalized. Polygons are merged first,
                points and lines are covered with the cells they touch.

        Returns:
            gpd.GeoDataFrame: A5 cells.

        Raises:
            ValueError: If provided GeoDataFrame has no crs defined.
        """
        gdf_wgs84 = gdf.to_crs(crs=WGS84_CRS)

        cells: set[int] = set()
        for geometry in union_and_explode(gdf_wgs84.geometry):
            cells.update(self._geometry_to_cells(geometry))

        sorted_cells = sorted(cells)
        gdf_a5 = gpd.GeoDataFrame(
            data={REGIONS_INDEX: [a5.u64_to_hex(cell) for cell in sorted_cells]},
            geometry=[Polygon(a5.cell_to_boundary(cell)) for cell in sorted_cells],
            crs=WGS84_CRS,
        ).set_index(REGIONS_INDEX)

        return gdf_a5.to_crs(gdf.crs)

    def _geometry_to_cells(self, geometry: BaseGeometry) -> list[int]:
        cells: list[int]
        if isinstance(geometry, Polygon):
            rings = [geometry.exterior.coords, *(hole.coords for hole in geometry.interiors)]
            options = {"containment": "overlapping" if self.buffer else "center"}
            cells = a5.uncompact(a5.polygon_to_cells(rings, self.resolution, options))
        elif isinstance(geometry, Point):
            cells = [a5.lonlat_to_cell((geometry.x, geometry.y), self.resolution)]
        else:
            cells = a5.line_string_to_cells(list(geometry.coords), self.resolution)
        return cells

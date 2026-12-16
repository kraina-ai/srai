"""
Voronoi Regionalizer.

This module contains voronoi regionalizer implementation.
"""

import warnings
from typing import TYPE_CHECKING, Optional, Union

import geopandas as gpd
from shapely.geometry import Point, box

from srai._optional import import_optional_dependencies
from srai.constants import GEOMETRY_COLUMN, REGIONS_INDEX, WGS84_CRS
from srai.regionalizers import Regionalizer

if TYPE_CHECKING:  # pragma: no cover
    from collections.abc import Hashable


class VoronoiRegionalizer(Regionalizer):
    """
    VoronoiRegionalizer.

    Voronoi [1] regionalizer allows the given geometries to be divided
    into Thiessen polygons using geometries that are the seeds. To
    minimize distortions tessellation will be performed on a sphere
    using SphericalVoronoi [2] function from scipy library.

    References:
        1. https://en.wikipedia.org/wiki/Voronoi_diagram
        2. https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.SphericalVoronoi.html
    """

    def __init__(
        self,
        seeds: Union[gpd.GeoDataFrame, list[Point]],
        max_meters_between_points: int = 10_000,
        num_of_multiprocessing_workers: Optional[int] = None,
        multiprocessing_activation_threshold: Optional[int] = None,
    ) -> None:
        """
        Init VoronoiRegionalizer.

        All (multi)polygons from seeds GeoDataFrame will be transformed to their centroids,
        because scipy function requires only points as an input.

        Args:
            seeds (Union[gpd.GeoDataFrame, List[Point]]): List of points or a GeoDataFrame
                with seeds for creating a tessellation. Every non-point geometry will be mapped
                to a centroid. Minimum 4 seeds are required. Seeds cannot lie on a single circle.
                Empty and missing seeds will be removed. Regions are indexed with the index of
                a GeoDataFrame, which has to be unique, or with positions in a list.
            max_meters_between_points (int): Maximal distance in meters between two consecutive
                points on an edge of a resulting polygon. Higher number results in lower
                resolution of a polygon. Edges between close seeds get more points where
                needed, so that every seed lies inside its own region. Defaults to 10_000
                (10 kilometers).
            num_of_multiprocessing_workers (int, optional): Deprecated and ignored,
                the tessellation runs in a single process. Will be removed in a future release.
            multiprocessing_activation_threshold (int, optional): Deprecated and ignored,
                the tessellation runs in a single process. Will be removed in a future release.

        Raises:
            ValueError: If any seed is duplicated (closer than ~6 cm to another one).
            ValueError: If less than 4 seeds are provided.
            ValueError: If provided seeds geodataframe has no crs defined.
            ValueError: If provided seeds geodataframe has a repeated index value.
            ValueError: If any seed is outside WGS84 coordinates domain.
            ValueError: If max_meters_between_points isn't positive.
        """
        import_optional_dependencies(dependency_group="voronoi", modules=["scipy"])

        if (
            num_of_multiprocessing_workers is not None
            or multiprocessing_activation_threshold is not None
        ):
            warnings.warn(
                "`num_of_multiprocessing_workers` and `multiprocessing_activation_threshold`"
                " parameters are deprecated and ignored, the tessellation runs in a single"
                " process. They will be removed in a future release.",
                FutureWarning,
                stacklevel=2,
            )

        from ._spherical_voronoi import _parse_geodataframe_seeds, _validate_seeds

        self.region_ids: list[Hashable]
        self.seeds: list[Point]
        if not isinstance(seeds, gpd.GeoDataFrame):
            seeds = gpd.GeoDataFrame(geometry=list(seeds), crs=WGS84_CRS)
        self.seeds, self.region_ids = _parse_geodataframe_seeds(seeds)

        _validate_seeds(self.seeds, self.region_ids)
        if max_meters_between_points <= 0:
            raise ValueError("max_meters_between_points must be positive.")
        self.max_meters_between_points = max_meters_between_points
        self.num_of_multiprocessing_workers = num_of_multiprocessing_workers
        self.multiprocessing_activation_threshold = multiprocessing_activation_threshold

    def transform(self, gdf: Optional[gpd.GeoDataFrame] = None) -> gpd.GeoDataFrame:
        """
        Regionalize a given GeoDataFrame.

        Returns a list of disjointed regions consisting of Thiessen cells generated
        using a Voronoi diagram on the sphere.

        Args:
            gdf (Optional[gpd.GeoDataFrame], optional): GeoDataFrame to be regionalized.
                Will use this list of geometries to crop resulting regions. If None, a boundary box
                with bounds (-180, -90, 180, 90) is used to return regions covering whole Earth.
                Defaults to None.

        Returns:
            gpd.GeoDataFrame: GeoDataFrame with the regionalized data cropped using input
                GeoDataFrame.

        Raises:
            ValueError: If provided geodataframe has no crs defined.
            ValueError: If seeds are laying on a single circle or are clustered too tightly.
        """
        from ._spherical_voronoi import generate_voronoi_regions

        if gdf is None:
            gdf = gpd.GeoDataFrame(
                {GEOMETRY_COLUMN: [box(minx=-180, maxx=180, miny=-90, maxy=90)]}, crs=WGS84_CRS
            )

        gdf_wgs84 = gdf.to_crs(crs=WGS84_CRS)
        generated_regions = generate_voronoi_regions(
            seeds=self.seeds,
            max_meters_between_points=self.max_meters_between_points,
            region_ids=self.region_ids,
        )
        regions_gdf = gpd.GeoDataFrame(
            data={GEOMETRY_COLUMN: generated_regions}, index=self.region_ids, crs=WGS84_CRS
        )
        regions_gdf.index.rename(REGIONS_INDEX, inplace=True)
        clipped_regions_gdf = regions_gdf.clip(mask=gdf_wgs84, keep_geom_type=False)
        return clipped_regions_gdf

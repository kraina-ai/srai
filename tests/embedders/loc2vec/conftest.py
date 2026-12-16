"""Fixtures of Loc2Vec tests: features and vector tiles of Monaco and a few made-up features."""

import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import LineString, Point, box

from srai.constants import FEATURES_INDEX, WGS84_CRS
from srai.embedders.loc2vec.rendering import build_vector_tiles
from srai.loaders import OSMPbfLoader
from srai.loaders.osm_loaders.filters import LOC2VEC_CHANNELS

requires_renderer = pytest.mark.skipif(
    sys.version_info < (3, 11), reason="ml2drender requires Python 3.11"
)

MONACO_PBF = Path(__file__).parents[2] / "loaders/osm_loaders/test_files/monaco.osm.pbf"
# A vector tile of VersaTiles' OpenStreetMap (Shortbread schema): zoom 14, x 8530, y 5974, the sea
# and the south of Monte Carlo. © OpenStreetMap contributors.
MONACO_SHORTBREAD = Path(__file__).parent / "test_files/monaco_shortbread.mbtiles"
SEA = (7.440, 43.728)
TOWN = (7.4285, 43.738)
MONACO = box(7.40, 43.72, 7.45, 43.76)
CENTER = (17.0, 51.1)


def meters(east: float, north: float) -> tuple[float, float]:
    """Return the longitude and latitude of a point given in meters from `CENTER`."""
    longitude, latitude = CENTER
    return (
        longitude + east / (111320 * np.cos(np.radians(latitude))),
        latitude + north / 110574,
    )


def square(east: float, north: float, side: float) -> box:
    """Return a square given by its center in meters from `CENTER` and its side."""
    half = side / 2
    return box(*meters(east - half, north - half), *meters(east + half, north + half))


@pytest.fixture(scope="session")  # type: ignore
def features_gdf() -> gpd.GeoDataFrame:
    """
    Get five features around `CENTER`, with columns of five of the twelve channels.

    A building 40 m wide at the center, a major road 60 m north of it, a stream 80 m west, a bus
    stop 60 m south-west and a school 30 m wide 60 m south-east.
    """
    return gpd.GeoDataFrame(
        {
            "buildings": ["building=yes", None, None, None, None],
            "roads_major": [None, "highway=primary", None, None, None],
            "water": [None, None, "waterway=stream", None, None],
            "transport": [None, None, None, "highway=bus_stop", None],
            "poi_civic": [None, None, None, None, "amenity=school"],
        },
        geometry=[
            square(0, 0, 40),
            LineString([meters(-400, 60), meters(400, 60)]),
            LineString([meters(-80, -400), meters(-80, 400)]),
            Point(meters(-60, -60)),
            square(60, -60, 30),
        ],
        index=gpd.pd.Index([f"way/{i}" for i in range(5)], name=FEATURES_INDEX),
        crs=WGS84_CRS,
    )


@pytest.fixture(scope="session")  # type: ignore
def features_path(features_gdf: gpd.GeoDataFrame, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Get a GeoParquet file of the made-up features."""
    path: Path = tmp_path_factory.mktemp("features") / "features.parquet"
    features_gdf.to_parquet(path)
    return path


@pytest.fixture(scope="session")  # type: ignore
def mbtiles_path(features_path: Path) -> Path:
    """Get vector tiles of the made-up features."""
    return build_vector_tiles(features_path, features_path.with_suffix(".mbtiles"))


@pytest.fixture(scope="session")  # type: ignore
def monaco_features_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Get a GeoParquet file of features of Monaco in the default channels."""
    loader = OSMPbfLoader(
        pbf_file=MONACO_PBF,
        download_directory=tmp_path_factory.mktemp("quackosm"),
        verbosity_mode="silent",
    )
    return loader.load_to_geoparquet(MONACO, LOC2VEC_CHANNELS)


@pytest.fixture(scope="session")  # type: ignore
def monaco_mbtiles_path(monaco_features_path: Path) -> Path:
    """Get vector tiles of Monaco."""
    return build_vector_tiles(monaco_features_path, monaco_features_path.with_suffix(".mbtiles"))

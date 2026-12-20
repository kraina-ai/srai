"""Fixtures of Loc2Vec tests: vector tiles of Monaco and of a few made-up features."""

import sys
from pathlib import Path

import numpy as np
import pytest
from shapely.geometry import box

requires_renderer = pytest.mark.skipif(
    sys.version_info < (3, 11), reason="ml2drender requires Python 3.11"
)

# A vector tile of VersaTiles' OpenStreetMap (Shortbread schema): zoom 14, x 8530, y 5974, the sea
# and the south of Monte Carlo. © OpenStreetMap contributors.
MONACO_SHORTBREAD = Path(__file__).parent / "test_files/monaco_shortbread.mbtiles"
# Vector tiles of zooms 13 and 14 of the Shortbread schema with five made-up features around
# `CENTER`: a building 40 m wide at the center (`buildings`), a primary road 60 m north of it
# (`streets`), a stream 80 m west (`water_lines`), a bus stop 60 m south-west (`public_transport`)
# and a school 60 m south-east (`pois`, `amenity`), written with ST_AsMVT of DuckDB.
MADE_UP_SHORTBREAD = Path(__file__).parent / "test_files/made_up_shortbread.mbtiles"
SEA = (7.440, 43.728)
TOWN = (7.4285, 43.738)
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

"""Tests for great-circle distances."""

import numpy as np
from pyproj import Geod

from srai.geometry import get_haversine_distances


def test_haversine_distances() -> None:
    """Test if distances are close to the ones on the ellipsoid, also over the antimeridian."""
    first = np.array([[17.03, 51.11], [17.03, 51.11], [179.9999, 0], [0, 89.9999], [17.03, 51.11]])
    second = np.array([[17.031, 51.11], [139.69, 35.69], [-179.9999, 0], [180, 89.9999], first[4]])
    _, _, expected = Geod(ellps="WGS84").inv(*first.T, *second.T)

    distances = get_haversine_distances(first, second)

    np.testing.assert_allclose(distances, expected, rtol=0.006)
    assert distances[4] == 0

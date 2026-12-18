"""
Vector tiles loaders.

Loaders of features of vector tiles, in the format of the OpenStreetMap loaders, with definitions of
the schemas of vector tiles.
"""

from srai.loaders.vector_tiles_loader.definitions import PROTOMAPS, PROTOMAPS_ROADS, SHORTBREAD
from srai.loaders.vector_tiles_loader.loader import (
    MBTilesLoader,
    PMTilesLoader,
    VectorTilesLoader,
    VersaTilesLoader,
    latest_protomaps_build,
)

__all__ = [
    "VectorTilesLoader",
    "VersaTilesLoader",
    "PMTilesLoader",
    "MBTilesLoader",
    "latest_protomaps_build",
    "SHORTBREAD",
    "PROTOMAPS",
    "PROTOMAPS_ROADS",
]

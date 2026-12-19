"""
Vector loaders.

This module contains reading vector tiles of areas from tile archives, local or remote, kept in a
cache on disk, loading their features like OpenStreetMap loaders do, and drawing them with
MapLibre styles. Every user of vector tiles in srai shares them: `OSMTileLoader`, the loaders of
features and Loc2Vec read the same downloaded tiles.
"""

from srai.loaders.vector_loaders.filters import (
    PROTOMAPS_TILES,
    PROTOMAPS_TILES_MEASURES,
    SHORTBREAD_TILES,
    SHORTBREAD_TILES_MEASURES,
)
from srai.loaders.vector_loaders.loaders import (
    ProtomapsLoader,
    ShortbreadLoader,
    VectorTilesLoader,
    latest_protomaps_build,
)
from srai.loaders.vector_loaders.rendering import render_styles
from srai.loaders.vector_loaders.vector_tiles import VectorTiles

__all__ = [
    "VectorTiles",
    "render_styles",
    "VectorTilesLoader",
    "ShortbreadLoader",
    "ProtomapsLoader",
    "latest_protomaps_build",
    "SHORTBREAD_TILES",
    "SHORTBREAD_TILES_MEASURES",
    "PROTOMAPS_TILES",
    "PROTOMAPS_TILES_MEASURES",
]

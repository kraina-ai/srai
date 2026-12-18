"""
Vector loaders.

This module contains reading vector tiles of areas from tile archives, local or remote, kept in a
cache on disk, and drawing them with MapLibre styles. Every user of vector tiles in srai shares
them: `OSMTileLoader` and Loc2Vec read the same downloaded tiles.
"""

from srai.loaders.vector_loaders.rendering import StyleRenderer
from srai.loaders.vector_loaders.vector_tiles import VERSATILES_OSM, VectorTiles

__all__ = ["VectorTiles", "StyleRenderer", "VERSATILES_OSM"]

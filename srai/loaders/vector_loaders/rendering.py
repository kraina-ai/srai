"""
Rendering of vector tiles.

This module implements drawing views of MapLibre styles [1] with ml2drender [2], with vector
sources read from local archives of `VectorTiles`: the one renderer of raster tiles of
`OSMTileLoader` and tiles of Loc2Vec.

References:
    1. https://maplibre.org/maplibre-style-spec/
    2. https://github.com/Kanahiro/ml2drender
"""

from collections.abc import AsyncIterator, Awaitable, Iterable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Optional, Union

from srai._optional import import_optional_dependencies
from srai.loaders.vector_loaders.vector_tiles import VectorTiles

if TYPE_CHECKING:  # pragma: no cover
    from ml2drender import View

Fetch = Callable[[str], Awaitable[Optional[bytes]]]

# Pseudo URL of the tiles of an archive: {_ARCHIVE_URL}{source}/{z}/{x}/{y}.
_ARCHIVE_URL = "srai-vector-tiles://"


class StyleRenderer:
    """
    Renderer of views of MapLibre styles from local archives of vector tiles.

    Vector sources of the styles named in `archives` are read from them, and nothing else is
    downloaded unless `fetch` is given: download the tiles of the views first, with
    `VectorTiles.download`, whose archive (the cache of a remote one) is given here. Missing tiles
    are drawn empty.

    Requires Python 3.11 or newer.
    """

    def __init__(
        self,
        styles: Union[dict[str, Any], Iterable[dict[str, Any]]],
        archives: Mapping[str, Union[str, Path]],
        zoom: Optional[int] = None,
        fetch: Optional[Fetch] = None,
    ) -> None:
        """
        Initialize StyleRenderer.

        Args:
            styles (Union[dict[str, Any], Iterable[dict[str, Any]]]): a MapLibre style, or several
                drawn for each view.
            archives (Mapping[str, Union[str, Path]]): local archives of vector tiles by name of the
                source of the styles they replace (added to styles that lack it).
            zoom (int, optional): the only zoom of tiles read from the archives, overzoomed in
                views of higher zooms. Defaults to None: all zooms of an archive.
            fetch (Callable[[str], Awaitable[Optional[bytes]]], optional): returns files of other
                URLs of the styles (sprites, glyphs, tiles of other sources), None if missing.
                Defaults to None: other URLs raise an error.
        """
        import_optional_dependencies(dependency_group="osm", modules=["ml2drender"])
        self.styles = [styles] if isinstance(styles, dict) else list(styles)
        self.archives = {name: VectorTiles(path) for name, path in archives.items()}
        remote = [name for name, archive in self.archives.items() if archive.remote]
        if remote:
            raise ValueError(f"Archives {remote} must be local: download their tiles first")
        self.zoom = zoom
        self.fetch = fetch

    async def render(self, views: Iterable["View"]) -> AsyncIterator[list[bytes]]:
        """
        Render views, each with every style, one view at a time.

        A renderer of ml2drender belongs to the thread that first renders with it, so renderers
        are made in each call.

        Args:
            views (Iterable[ml2drender.View]): views to render.

        Yields:
            list[bytes]: RGBA pixels of a view, a bytes object per style.
        """
        from ml2drender import Renderer

        reads = {name: archive._read(None) for name, archive in self.archives.items()}
        sources = {}
        for name, archive in self.archives.items():
            tilejson = await archive._tilejson(reads[name])
            sources[name] = {
                "type": "vector",
                "tiles": [f"{_ARCHIVE_URL}{name}/{{z}}/{{x}}/{{y}}"],
                "minzoom": tilejson["minzoom"] if self.zoom is None else self.zoom,
                "maxzoom": tilejson["maxzoom"] if self.zoom is None else self.zoom,
                "attribution": tilejson.get("attribution", ""),
            }

        async def load(url: str) -> Optional[bytes]:
            if url.startswith(_ARCHIVE_URL):
                name, zoom, x, y = url[len(_ARCHIVE_URL) :].rsplit("/", 3)
                xy = (int(x), int(y))
                tiles = await self.archives[name]._get_tiles(int(zoom), {xy}, reads[name])
                return tiles.get(xy)
            if self.fetch is None:
                raise RuntimeError(f"Unexpected request of a renderer: {url}")
            return await self.fetch(url)

        renderers = [
            Renderer(style | {"sources": style.get("sources", {}) | sources}, load)
            for style in self.styles
        ]
        for view in views:
            yield [await renderer.render_view(view) for renderer in renderers]

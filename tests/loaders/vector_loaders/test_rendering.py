"""Tests of render_styles."""

import asyncio
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from srai.loaders.vector_loaders import render_styles

pytest.importorskip("ml2drender")

ARCHIVE = Path(__file__).parent.parent / "test_files" / "vector_tiles"
SHORTBREAD = ARCHIVE / "shortbread_wroclaw_14_8964_5470.mbtiles"
BUILDINGS: dict[str, Any] = {
    "version": 8,
    "sources": {"shortbread": {"type": "vector", "tiles": ["https://example.test/{z}/{x}/{y}"]}},
    "layers": [
        {"id": "background", "type": "background", "paint": {"background-color": "#000000"}},
        {
            "id": "buildings",
            "type": "fill",
            "source": "shortbread",
            "source-layer": "buildings",
            "paint": {"fill-color": "#ffffff", "fill-antialias": False},
        },
    ],
}


def _render(*args: Any, **kwargs: Any) -> list[list[bytes]]:
    async def collect() -> list[list[bytes]]:
        return [images async for images in render_styles(*args, **kwargs)]

    return asyncio.run(collect())


def test_render() -> None:
    """Test if views are drawn from the archive, with each style, and nothing is downloaded."""
    from ml2drender import View

    empty = {**BUILDINGS, "layers": BUILDINGS["layers"][:1]}
    views = [View.tile(15, 2 * 8964 + 1, 2 * 5470 + 1, 256), View.tile(15, 0, 0, 256)]
    (buildings, background), (outside, _) = _render(
        [BUILDINGS, empty], {"shortbread": SHORTBREAD}, views
    )

    def drawn(rgba: bytes) -> float:
        return float((np.frombuffer(rgba, np.uint8)[::4] > 127).mean())

    assert 0.01 < drawn(buildings) < 0.9
    assert drawn(background) == drawn(outside) == 0


def test_offline() -> None:
    """Test if other files of a style are an error without fetch, and remote archives too."""
    from ml2drender import View

    style = {**BUILDINGS, "sprite": "https://example.test/sprite"}
    style["layers"] = [
        *BUILDINGS["layers"],
        {
            "id": "s",
            "type": "symbol",
            "source": "shortbread",
            "source-layer": "pois",
            "layout": {"icon-image": "x"},
        },
    ]
    with pytest.raises(RuntimeError, match="Unexpected request"):
        _render(style, {"shortbread": SHORTBREAD}, [View.tile(15, 2 * 8964, 2 * 5470, 256)])
    with pytest.raises(ValueError, match="local"):
        _render(BUILDINGS, {"shortbread": "https://download.test/osm.versatiles"}, [])

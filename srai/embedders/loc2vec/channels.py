"""
Loc2Vec channels of Shortbread vector tiles.

The 12 channels of `LOC2VEC_CHANNELS`, drawn from vector tiles of the Shortbread schema [1], as
VersaTiles serves OpenStreetMap [2]. Loc2Vec drew its channels from one source, a database of
OpenStreetMap, with one style [3]; these come from one source too, the vector tiles.

A channel is a list of MapLibre style layers [4] without `id`, `source` and colours: the
renderer draws them white on black.

Line widths are those of VersaTiles Colorful [5], a style of these tiles, at zoom 15.11: a map of
1.5625 m per pixel at the 45th parallel, Loc2Vec's 200 m in 128 pixels. For each kind, the width
is that of the layer drawing it above ground: of its casing if the casing is a solid line, else
of the line. They are constants, so a road is equally wide on the ground at any latitude.
Dashed lines (footways, minor railways) are drawn solid.

Shortbread has no tags outside its schema: parkings of `poi_commerce` (areas of the `sites` layer)
and the stations of aerial ways are left out.

References:
    1. https://shortbread-tiles.org/schema/
    2. https://docs.versatiles.org/basics/frontend.html
    3. https://sentiance.com/loc2vec-learning-location-embeddings-w-triplet-loss-networks
    4. https://maplibre.org/maplibre-style-spec/layers/
    5. https://github.com/versatiles-org/versatiles-style
"""

from typing import Any

DOT_RADIUS = 2.5
"""
Radius of dots of points in pixels: an implementation decision, Loc2Vec does not give it.

The antialiased edge of a dot lies inside its circle: a dot covers the area of a circle with
a radius half a pixel smaller (12.6 pixels at 2.5).
"""

STREET_WIDTHS = {
    "motorway": 10.01,
    "trunk": 9.34,
    "primary": 9.34,
    "secondary": 6.67,
    "tertiary": 4.67,
    "unclassified": 4.67,
    "residential": 4.67,
    "living_street": 4.67,
    "pedestrian": 3.11,
    "track": 3.11,
    "service": 2.11,
    "busway": 2.11,
    "bus_guideway": 2.11,
    "footway": 1.11,
    "steps": 1.11,
    "path": 1.11,
    "cycleway": 1.11,
    "bridleway": 1.11,
    "rail": 1.29,
    "light_rail": 1.29,
    "subway": 3.0,
    "tram": 0.7,
    "narrow_gauge": 0.7,
    "funicular": 0.7,
    "monorail": 0.7,
}
"""Widths of lines of the `streets` layer by `kind` in pixels, of VersaTiles Colorful."""

LINK_WIDTHS = {
    "motorway": 5.67,
    "trunk": 6.0,
    "primary": 5.67,
    "secondary": 5.67,
    "tertiary": 4.67,
}
"""Widths of links (`link` is true) of the `streets` layer by `kind` in pixels, as above."""

WATER_LINE_WIDTHS = {"river": 2.34, "canal": 1.27, "stream": 1.27, "ditch": 0.71, "drain": 0.71}
"""Widths of lines of the `water_lines` layer by `kind` in pixels, as above."""


def _is(attribute: str, values: list[str]) -> list[Any]:
    return ["in", ["get", attribute], ["literal", values]]


def _width(widths: dict[str, float], kinds: list[str]) -> list[Any]:
    pairs = [value for kind in kinds for value in (kind, widths[kind])]
    return ["match", ["get", "kind"], *pairs, 0]


def _lines(layer: str, kinds: list[str], widths: dict[str, float]) -> dict[str, Any]:
    width = _width(widths, kinds)
    links = [kind for kind in kinds if kind in LINK_WIDTHS]
    if links and layer == "streets":
        width = ["case", ["==", ["get", "link"], True], _width(LINK_WIDTHS, links), width]
    return {
        "type": "line",
        "source-layer": layer,
        "filter": _is("kind", kinds),
        "layout": {"line-cap": "round", "line-join": "round"},
        "paint": {"line-width": width},
    }


def _areas(layer: str, kinds: list[str]) -> dict[str, Any]:
    return {"type": "fill", "source-layer": layer, "filter": _is("kind", kinds)}


def _dots(layer: str, *conditions: list[Any]) -> dict[str, Any]:
    point = ["==", ["geometry-type"], "Point"]
    return {
        "type": "circle",
        "source-layer": layer,
        "filter": ["all", point, ["any", *conditions]] if conditions else point,
        "paint": {"circle-radius": DOT_RADIUS},
    }


SHORTBREAD_CHANNELS: dict[str, list[dict[str, Any]]] = {
    "roads_major": [
        _lines("streets", ["motorway", "trunk", "primary", "secondary", "tertiary"], STREET_WIDTHS)
    ],
    "roads_minor": [
        _areas("street_polygons", ["pedestrian"]),
        _lines(
            "streets",
            [
                "unclassified",
                "residential",
                "living_street",
                "pedestrian",
                "service",
                "track",
                "busway",
                "bus_guideway",
            ],
            STREET_WIDTHS,
        ),
    ],
    "paths": [
        _lines("streets", ["footway", "steps", "path", "cycleway", "bridleway"], STREET_WIDTHS)
    ],
    "rail": [
        _lines(
            "streets",
            ["rail", "light_rail", "subway", "tram", "narrow_gauge", "funicular", "monorail"],
            STREET_WIDTHS,
        )
    ],
    "buildings": [{"type": "fill", "source-layer": "buildings"}],
    "water": [
        {"type": "fill", "source-layer": "ocean"},
        {"type": "fill", "source-layer": "water_polygons"},
        _areas("land", ["bog", "marsh", "string_bog", "swamp"]),
        _lines("water_lines", list(WATER_LINE_WIDTHS), WATER_LINE_WIDTHS),
    ],
    "green": [
        _areas(
            "land",
            [
                "forest",
                "grass",
                "grassland",
                "meadow",
                "park",
                "village_green",
                "recreation_ground",
                "allotments",
                "cemetery",
                "orchard",
                "vineyard",
                "scrub",
                "heath",
                "farmland",
            ],
        )
    ],
    "residential": [_areas("land", ["residential"])],
    "commercial_industrial": [
        _areas("land", ["commercial", "retail", "industrial", "quarry", "farmyard"])
    ],
    "transport": [_dots("public_transport")],
    "poi_commerce": [
        _dots(
            "pois",
            _is(
                "amenity",
                [
                    "restaurant",
                    "fast_food",
                    "cafe",
                    "pub",
                    "bar",
                    "food_court",
                    "biergarten",
                    "car_rental",
                    "car_wash",
                    "car_sharing",
                    "bicycle_rental",
                    "bank",
                    "atm",
                    "fuel",
                ],
            ),
            ["to-boolean", ["get", "shop"]],
            _is(
                "tourism",
                [
                    "hotel",
                    "motel",
                    "bed_and_breakfast",
                    "guest_house",
                    "hostel",
                    "chalet",
                    "camp_site",
                    "alpine_hut",
                    "caravan_site",
                ],
            ),
            _is("highway", ["services"]),
        )
    ],
    "poi_civic": [
        _dots(
            "pois",
            _is(
                "amenity",
                [
                    "police",
                    "fire_station",
                    "post_office",
                    "library",
                    "townhall",
                    "courthouse",
                    "prison",
                    "embassy",
                    "community_centre",
                    "nursing_home",
                    "arts_centre",
                    "grave_yard",
                    "marketplace",
                    "public_building",
                    "university",
                    "school",
                    "kindergarten",
                    "college",
                    "pharmacy",
                    "hospital",
                    "clinic",
                    "doctors",
                    "dentist",
                    "veterinary",
                    "theatre",
                    "nightclub",
                    "cinema",
                    "swimming_pool",
                    "place_of_worship",
                ],
            ),
            _is("office", ["diplomatic"]),
            _is("sport", ["swimming", "tennis"]),
            _is(
                "leisure",
                [
                    "playground",
                    "dog_park",
                    "sports_centre",
                    "swimming_pool",
                    "water_park",
                    "golf_course",
                    "stadium",
                    "ice_rink",
                ],
            ),
            _is(
                "tourism",
                [
                    "information",
                    "attraction",
                    "museum",
                    "artwork",
                    "picnic_site",
                    "viewpoint",
                    "zoo",
                    "theme_park",
                ],
            ),
            _is(
                "historic",
                [
                    "monument",
                    "memorial",
                    "castle",
                    "ruins",
                    "archaeological_site",
                    "wayside_cross",
                    "wayside_shrine",
                    "battlefield",
                    "fort",
                ],
            ),
        )
    ],
}
"""Style layers of the 12 channels of `LOC2VEC_CHANNELS` over Shortbread vector tiles."""

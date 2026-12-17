"""
Sourdough layers filter.

This module contains the grouped OSM tags filter that is defined by the Sourdough vector tile
schema [1]. Based on the schema version `0.4.0` and its reference implementation [2].

Each group is named after a Sourdough tile layer. Sourdough layers follow top-level OSM keys,
so most groups take all values of a key. The `amenities`, `buildings`, `highways`, `railways`
and `shops` groups also take the keys with lifecycle prefixes (e.g. `disused:shop`), like the
reference implementation.

Note: conditions that can't be expressed with tags alone aren't represented: the `natural`
layer excludes `natural=water` and `natural=coastline`, the `places` layer requires a `name`
tag and the `routes` layer contains only route relations.
Note: ocean polygons of the `water` layer are built from coastlines and aren't represented.

References:
    1. https://sourdough.osm.fyi/schema/
    2. https://github.com/jake-low/sourdough
"""

from srai.loaders.osm_loaders.filters import GroupedOsmTagsFilter, OsmTagsFilter

_LIFECYCLE_PREFIXES = (
    "proposed",
    "planned",
    "construction",
    "disused",
    "abandoned",
    "ruins",
    "demolished",
    "removed",
    "razed",
    "destroyed",
    "was",
)


def _with_lifecycle_prefixes(*keys: str) -> OsmTagsFilter:
    return {
        prefixed_key: True
        for key in keys
        for prefixed_key in (key, *(f"{prefix}:{key}" for prefix in _LIFECYCLE_PREFIXES))
    }


SOURDOUGH_LAYERS: GroupedOsmTagsFilter = {
    "advertising": {"advertising": True},
    "aerialways": {"aerialway": True},
    "aeroways": {"aeroway": True},
    "amenities": _with_lifecycle_prefixes("amenity"),
    "barriers": {"barrier": True},
    "boundaries": {"boundary": True},
    "buildings": _with_lifecycle_prefixes("building", "building:part", "entrance"),
    "clubs": {"club": True},
    "craft": {"craft": True},
    "education": {"education": True},
    "emergency": {"emergency": True},
    "geological": {"geological": True},
    "healthcare": {"healthcare": True},
    "highways": _with_lifecycle_prefixes("highway", "junction"),
    "historic": {"historic": True},
    "landcover": {"landcover": True},
    "landuse": {"landuse": True},
    "leisure": {"leisure": True, "playground": True, "golf": True},
    "man_made": {"man_made": True},
    "military": {"military": True},
    "natural": {"natural": True},
    "offices": {"office": True},
    "pistes": {"piste:type": True},
    "places": {
        "place": [
            "country",
            "state",
            "province",
            "city",
            "borough",
            "suburb",
            "quarter",
            "neighbourhood",
            "town",
            "village",
            "hamlet",
            "isolated_dwelling",
            "farm",
            "allotments",
            "archipelago",
            "island",
            "islet",
        ]
    },
    "power": {"power": True},
    "public_transport": {"public_transport": True},
    "railways": _with_lifecycle_prefixes("railway"),
    "routes": {"route": True},
    "shops": _with_lifecycle_prefixes("shop"),
    "tourism": {"tourism": True, "attraction": True},
    "water": {"natural": ["water"]},
    "waterways": {"waterway": True},
}

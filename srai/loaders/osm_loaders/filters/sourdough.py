"""
Sourdough layers filter.

This module contains the grouped OSM tags filter that is defined by the Sourdough vector tile
schema [1]. Based on the schema version `0.4.0` and its reference implementation [2].

Each group is named after a Sourdough tile layer. Sourdough layers follow top-level OSM keys and
take all their values. Here each key takes only its popular values from TagInfo (see
`_popular_values.py`), to filter out rare and erroneous values and to keep a fixed set of
features between runs.

Note: like in Sourdough, the `natural` group excludes `natural=water` (it's in the `water`
group) and `natural=coastline`.
Note: ocean polygons of the `water` layer are built from coastlines and aren't represented.
Note: the `buildings` group takes the same `building` values as `GEOFABRIK_LAYERS`.
Note: the reference implementation also puts objects with lifecycle-prefixed keys
(e.g. `disused:shop`, `construction:highway`) in the `amenities`, `buildings`, `highways`,
`railways` and `shops` layers. These keys are omitted, because they mark objects that don't
exist yet or no longer work.
Note: the `boundaries` layer (administrative borders and protected areas tagged `boundary=*`),
the `places` layer (label points of settlements and other places) and the `routes` layer
(lines of route relations) are omitted, because they aren't meaningful features for region
embeddings.

References:
    1. https://sourdough.osm.fyi/schema/
    2. https://github.com/jake-low/sourdough
"""

from srai.loaders.osm_loaders.filters import GroupedOsmTagsFilter
from srai.loaders.osm_loaders.filters._popular_values import (
    POPULAR_BUILDING_VALUES,
    POPULAR_VALUES,
)

SOURDOUGH_LAYERS: GroupedOsmTagsFilter = {
    "advertising": {"advertising": POPULAR_VALUES["advertising"].copy()},
    "aerialways": {"aerialway": POPULAR_VALUES["aerialway"].copy()},
    "aeroways": {"aeroway": POPULAR_VALUES["aeroway"].copy()},
    "amenities": {"amenity": POPULAR_VALUES["amenity"].copy()},
    "barriers": {"barrier": POPULAR_VALUES["barrier"].copy()},
    "buildings": {
        "building": POPULAR_BUILDING_VALUES.copy(),
        "building:part": POPULAR_VALUES["building:part"].copy(),
        "entrance": POPULAR_VALUES["entrance"].copy(),
    },
    "clubs": {"club": POPULAR_VALUES["club"].copy()},
    "craft": {"craft": POPULAR_VALUES["craft"].copy()},
    "education": {"education": POPULAR_VALUES["education"].copy()},
    "emergency": {"emergency": POPULAR_VALUES["emergency"].copy()},
    "geological": {"geological": POPULAR_VALUES["geological"].copy()},
    "healthcare": {"healthcare": POPULAR_VALUES["healthcare"].copy()},
    "highways": {
        "highway": POPULAR_VALUES["highway"].copy(),
        "junction": POPULAR_VALUES["junction"].copy(),
    },
    "historic": {"historic": POPULAR_VALUES["historic"].copy()},
    "landcover": {"landcover": POPULAR_VALUES["landcover"].copy()},
    "landuse": {"landuse": POPULAR_VALUES["landuse"].copy()},
    "leisure": {
        "leisure": POPULAR_VALUES["leisure"].copy(),
        "playground": POPULAR_VALUES["playground"].copy(),
        "golf": POPULAR_VALUES["golf"].copy(),
    },
    "man_made": {"man_made": POPULAR_VALUES["man_made"].copy()},
    "military": {"military": POPULAR_VALUES["military"].copy()},
    "natural": {
        "natural": [
            value for value in POPULAR_VALUES["natural"] if value not in ("water", "coastline")
        ]
    },
    "offices": {"office": POPULAR_VALUES["office"].copy()},
    "pistes": {"piste:type": POPULAR_VALUES["piste:type"].copy()},
    "power": {"power": POPULAR_VALUES["power"].copy()},
    "public_transport": {"public_transport": POPULAR_VALUES["public_transport"].copy()},
    "railways": {"railway": POPULAR_VALUES["railway"].copy()},
    "shops": {"shop": POPULAR_VALUES["shop"].copy()},
    "tourism": {
        "tourism": POPULAR_VALUES["tourism"].copy(),
        "attraction": POPULAR_VALUES["attraction"].copy(),
    },
    "water": {"natural": ["water"]},
    "waterways": {"waterway": POPULAR_VALUES["waterway"].copy()},
}

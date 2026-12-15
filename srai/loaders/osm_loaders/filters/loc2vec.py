"""
Loc2Vec channels.

This module contains the grouped OSM tags filter of the 12 channels of map tiles used by default
by the Loc2Vec embedder [1].

The filter is a reconstruction: the authors of Loc2Vec never published what their 12 channels
hold, only examples (road networks, land cover, amenities). Tag values come from Geofabrik layers
[2] and are frozen here, so that a change there cannot silently change what a saved model was
trained on.

Left out on purpose: street furniture (benches, waste baskets, hydrants, toilets, post boxes,
telephones, vending machines, bicycle parking), traffic signals, street lamps and crossings,
natural points (trees, peaks), aerial lifts and protected areas (nature reserves, national parks:
they are not land cover and flood whole regions).

References:
    1. https://sentiance.com/loc2vec-learning-location-embeddings-w-triplet-loss-networks
    2. https://www.geofabrik.de/data/geofabrik-osm-gis-standard-0.7.pdf
"""

from srai.loaders.osm_loaders.filters import GroupedOsmTagsFilter

LOC2VEC_CHANNELS: GroupedOsmTagsFilter = {
    "roads_major": {
        "highway": [
            "motorway",
            "trunk",
            "primary",
            "secondary",
            "tertiary",
            "motorway_link",
            "trunk_link",
            "primary_link",
            "secondary_link",
            "tertiary_link",
        ]
    },
    "roads_minor": {
        "highway": [
            "unclassified",
            "residential",
            "living_street",
            "pedestrian",
            "busway",
            "service",
            "track",
            "road",
        ]
    },
    "paths": {"highway": ["bridleway", "path", "cycleway", "footway", "steps"]},
    "rail": {
        "railway": [
            "rail",
            "light_rail",
            "subway",
            "tram",
            "monorail",
            "narrow_gauge",
            "miniature",
            "funicular",
            "rack",
        ]
    },
    "buildings": {"building": True},
    "water": {
        "natural": ["water", "glacier", "wetland"],
        "landuse": ["reservoir"],
        "waterway": ["riverbank", "dock", "river", "stream", "canal", "drain"],
    },
    "green": {
        "landuse": [
            "forest",
            "cemetery",
            "allotments",
            "meadow",
            "recreation_ground",
            "orchard",
            "vineyard",
            "scrub",
            "grass",
            "farmland",
        ],
        "leisure": ["park", "common", "recreation_ground"],
        "natural": ["wood", "heath"],
    },
    "residential": {"landuse": ["residential"]},
    "commercial_industrial": {
        "landuse": ["commercial", "retail", "industrial", "military", "quarry", "farmyard"]
    },
    "transport": {
        "railway": ["station", "halt", "tram_stop"],
        "public_transport": ["stop_position"],
        "highway": ["bus_stop"],
        "amenity": ["bus_station", "taxi", "ferry_terminal", "airport"],
        "aerialway": ["station"],
        "aeroway": ["aerodrome", "helipad"],
        "military": ["airfield"],
        "leisure": ["marina", "slipway"],
    },
    "poi_commerce": {
        "amenity": [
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
            "parking",
        ],
        "shop": True,
        "tourism": [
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
        "highway": ["services"],
    },
    "poi_civic": {
        "amenity": [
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
        "office": ["diplomatic"],
        "leisure": [
            "playground",
            "dog_park",
            "sports_centre",
            "swimming_pool",
            "water_park",
            "golf_course",
            "stadium",
            "ice_rink",
        ],
        "sport": ["swimming", "tennis"],
        "tourism": [
            "information",
            "attraction",
            "museum",
            "artwork",
            "picnic_site",
            "viewpoint",
            "zoo",
            "theme_park",
        ],
        "historic": [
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
    },
}
"""Tags of the 12 default channels of Loc2Vec tiles, by channel name."""

LOC2VEC_CHANNEL_GEOMETRY: dict[str, str] = {
    "roads_major": "line",
    "roads_minor": "line",
    "paths": "line",
    "rail": "line",
    "buildings": "area",
    "water": "area+line",
    "green": "area",
    "residential": "area",
    "commercial_industrial": "area",
    "transport": "point",
    "poi_commerce": "point",
    "poi_civic": "point",
}
"""
How each channel of `LOC2VEC_CHANNELS` is drawn.

`line`: lines, and polygons (e.g. pedestrian squares) filled. `area`: polygons filled.
`area+line`: both. `point`: one dot per feature, at the point or at the centroid of a line or
a polygon. Features of other geometry types are not drawn.
"""

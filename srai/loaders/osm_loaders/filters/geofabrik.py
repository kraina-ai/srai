"""
Geofabrik layers filter.

This module contains the grouped OSM tags filter that is defined by Geofabrik [1].
Based on the document version `0.7.12`.

Note: not all definitions from the document are implemented: the `places`, `boundaries`,
`adminareas`, `power`, `powerlines`, `aeroways`, `coastline`, `nonop`, `routes` and
`cycle_route_segments` layers and the ferries of the `roads` layer are omitted.
Note: `amenity=clinic` is added to the `health` group, although the document doesn't list it.
It's a de facto tag for medical centres bigger than a doctor's office that don't admit
inpatients, used more often than `amenity=doctors`.
Note: buildings definition has been altered to include only the most popular values from
TagInfo, to filter out rare and erroneous values. The `barrier=*` and `traffic_calming=*`
classes of the `traffic` layer take popular values too, selected like in `SOURDOUGH_LAYERS`.
Note: the filter selects features by tags only. Conditions combining multiple tags are
simplified (e.g. `public_transport=stop_position` without the `train`, `tram` or `bus`
condition) and geometry types aren't separated, so `barrier` in the `traffic` group also
takes the fences, walls and hedges of the `barriers` layer.

References:
    1. https://www.geofabrik.de/data/geofabrik-osm-gis-standard-0.7.pdf
"""

from typing import TYPE_CHECKING

from srai.loaders.osm_loaders.filters import GroupedOsmTagsFilter
from srai.loaders.osm_loaders.filters._buildings import POPULAR_BUILDING_VALUES

if TYPE_CHECKING:  # pragma: no cover
    from srai.embedders.measure_embedder import GroupedOsmTagsMeasures, Measure

GEOFABRIK_LAYERS: GroupedOsmTagsFilter = {
    "public": {
        "amenity": [
            "police",
            "fire_station",
            "post_box",
            "post_office",
            "telephone",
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
            "recycling",
            "public_building",
        ],
        "office": ["diplomatic"],
        "landuse": ["cemetery"],
    },
    "education": {
        "amenity": [
            "university",
            "school",
            "kindergarten",
            "college",
        ]
    },
    "health": {
        "amenity": [
            "pharmacy",
            "hospital",
            "clinic",
            "doctors",
            "dentist",
            "veterinary",
        ]
    },
    "leisure": {
        "amenity": [
            "theatre",
            "nightclub",
            "cinema",
            "swimming_pool",
        ],
        "leisure": [
            "park",
            "playground",
            "dog_park",
            "sports_centre",
            "pitch",
            "swimming_pool",
            "water_park",
            "golf_course",
            "stadium",
            "ice_rink",
        ],
        "sport": [
            "swimming",
            "tennis",
        ],
    },
    "catering": {
        "amenity": [
            "restaurant",
            "fast_food",
            "cafe",
            "pub",
            "bar",
            "food_court",
            "biergarten",
        ]
    },
    "accommodation": {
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
        "amenity": ["shelter"],
    },
    "shopping": {
        "shop": [
            "supermarket",
            "bakery",
            "kiosk",
            "mall",
            "department_store",
            "general",
            "convenience",
            "clothes",
            "florist",
            "chemist",
            "books",
            "butcher",
            "shoes",
            "alcohol",
            "beverages",
            "optician",
            "jewelry",
            "gift",
            "sports",
            "stationery",
            "outdoor",
            "mobile_phone",
            "toys",
            "newsagent",
            "greengrocer",
            "beauty",
            "video",
            "car",
            "bicycle",
            "doityourself",
            "hardware",
            "furniture",
            "computer",
            "garden_centre",
            "hairdresser",
            "car_repair",
            "travel_agency",
            "laundry",
            "dry_cleaning",
        ],
        "amenity": ["car_rental", "car_wash", "car_sharing", "bicycle_rental", "vending_machine"],
        "vending": [
            "cigarettes",
            "parking_tickets",
        ],
    },
    "money": {"amenity": ["bank", "atm"]},
    "tourism": {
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
    "miscpoi": {
        "amenity": [
            "toilets",
            "bench",
            "drinking_water",
            "fountain",
            "hunting_stand",
            "waste_basket",
            "emergency_phone",
            "fire_hydrant",
        ],
        "man_made": [
            "surveillance",
            "tower",
            "water_tower",
            "windmill",
            "lighthouse",
            "wastewater_plant",
            "water_well",
            "watermill",
            "water_works",
        ],
        "emergency": ["phone", "fire_hydrant"],
        "highway": ["emergency_access_point"],
    },
    "pofw": {"amenity": ["place_of_worship"]},
    "natural": {
        "natural": [
            "spring",
            "glacier",
            "peak",
            "cliff",
            "volcano",
            "tree",
            "mine",
            "cave_entrance",
            "beach",
        ]
    },
    "traffic": {
        "highway": [
            "traffic_signals",
            "mini_roundabout",
            "stop",
            "crossing",
            "ford",
            "motorway_junction",
            "turning_circle",
            "speed_camera",
            "street_lamp",
            "stile",
        ],
        "railway": ["level_crossing"],
        "barrier": [
            "avalanche_protection",
            "bar",
            "barrier_board",
            "berm",
            "block",
            "bollard",
            "border_control",
            "bump_gate",
            "cable_barrier",
            "cattle_grid",
            "chain",
            "city_wall",
            "collision_protection",
            "coupure",
            "cycle_barrier",
            "debris",
            "ditch",
            "embankment",
            "entrance",
            "fence",
            "floating_boom",
            "full-height_turnstile",
            "gate",
            "guard_rail",
            "hampshire_gate",
            "handrail",
            "hedge",
            "height_restrictor",
            "jersey_barrier",
            "kerb",
            "kissing_gate",
            "lift_gate",
            "log",
            "motorcycle_barrier",
            "planter",
            "retaining_wall",
            "rope",
            "sally_port",
            "sliding_beam",
            "sliding_gate",
            "step",
            "stile",
            "swing_gate",
            "tank_trap",
            "toll_booth",
            "turnstile",
            "wall",
            "wicket_gate",
            "wire_fence",
            "yes",
        ],
        "traffic_calming": [
            "bump",
            "chicane",
            "choked_table",
            "choker",
            "cushion",
            "dip",
            "hump",
            "island",
            "mini_bumps",
            "painted_island",
            "rumble_strip",
            "table",
            "yes",
        ],
    },
    "fuel_parking": {"amenity": ["fuel", "parking", "bicycle_parking"], "highway": ["services"]},
    "water_traffic": {
        "leisure": [
            "slipway",
            "marina",
        ],
        "man_made": ["pier"],
        "waterway": [
            "dam",
            "waterfall",
            "lock_gate",
            "weir",
        ],
    },
    "transport": {
        "railway": ["station", "halt", "tram_stop"],
        "public_transport": ["stop_position"],
        "highway": ["bus_stop"],
        "amenity": ["bus_station", "taxi", "ferry_terminal"],
        "aerialway": ["station"],
    },
    "air_traffic": {
        "amenity": ["airport"],
        "aeroway": [
            "aerodrome",
            "airfield",
            "helipad",
            "apron",
        ],
        "military": ["airfield"],
    },
    "major_roads": {
        "highway": [
            "motorway",
            "trunk",
            "primary",
            "secondary",
            "tertiary",
        ]
    },
    "minor_roads": {
        "highway": [
            "unclassified",
            "residential",
            "living_street",
            "pedestrian",
            "busway",
        ]
    },
    "highway_links": {
        "highway": [
            "motorway_link",
            "trunk_link",
            "primary_link",
            "secondary_link",
            "tertiary_link",
        ]
    },
    "very_small_roads": {
        "highway": [
            "service",
            "track",
        ]
    },
    "paths_unsuitable_for_cars": {
        "highway": ["bridleway", "path", "cycleway", "footway", "steps"],
    },
    "unknown_roads": {"highway": ["road"]},
    "railways": {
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
        ],
        "aerialway": [
            "drag_lift",
            "chair_lift",
            "high_speed_chair_lift",
            "cable_car",
            "gondola",
            "goods",
            "platter",
            "t-bar",
            "j-bar",
            "magic_carpet",
            "zip_line",
            "rope_tow",
            "mixed_lift",
        ],
    },
    "waterways": {
        "waterway": [
            "river",
            "stream",
            "canal",
            "drain",
        ]
    },
    "buildings": {"building": POPULAR_BUILDING_VALUES.copy()},
    "landuse": {
        "landuse": [
            "forest",
            "residential",
            "industrial",
            "cemetery",
            "allotments",
            "meadow",
            "commercial",
            "recreation_ground",
            "retail",
            "military",
            "quarry",
            "orchard",
            "vineyard",
            "scrub",
            "grass",
            "basin",
            "village_green",
            "plant_nursery",
            "brownfield",
            "greenfield",
            "construction",
            "railway",
            "farmland",
            "farmyard",
        ],
        "leisure": ["park", "common", "nature_reserve", "recreation_ground"],
        "natural": ["wood", "heath"],
        "boundary": ["national_park"],
    },
    "water": {
        "natural": ["water", "glacier", "wetland"],
        "landuse": ["reservoir"],
        "waterway": ["riverbank", "dock"],
    },
}

_POINTS_AND_AREAS: "list[Measure]" = ["count", "area"]
GEOFABRIK_LAYERS_MEASURES: "GroupedOsmTagsMeasures" = {
    # point layers with an associated area layer: pois, pofw, natural, traffic, transport
    **{
        group: _POINTS_AND_AREAS
        for group in (
            "public",
            "education",
            "health",
            "leisure",
            "catering",
            "accommodation",
            "shopping",
            "money",
            "tourism",
            "miscpoi",
            "pofw",
            "fuel_parking",
            "transport",
            "air_traffic",
        )
    },
    # cliffs are lines in OSM, while the document keeps only their nodes
    "natural": {"*": _POINTS_AND_AREAS, "natural": {"cliff": ["count", "length"]}},
    # piers, dams, weirs and lock gates are often lines, which the document doesn't keep yet
    "water_traffic": {
        "*": _POINTS_AND_AREAS,
        "man_made": {"pier": ["count", "length", "area"]},
        "waterway": {
            "dam": ["count", "length", "area"],
            "weir": ["count", "length"],
            "lock_gate": ["count", "length"],
        },
    },
    # fences, hedges, tree rows and walls are lines of the barriers layer
    "traffic": {
        "*": _POINTS_AND_AREAS,
        "barrier": {
            value: "length"
            for value in ("fence", "wood_fence", "wire_fence", "hedge", "tree_row", "wall")
        },
    },
    # line layers: roads, railways, waterways
    **{
        group: "length"
        for group in (
            "major_roads",
            "minor_roads",
            "highway_links",
            "very_small_roads",
            "paths_unsuitable_for_cars",
            "unkown_roads",
            "railways",
            "waterways",
        )
    },
    # polygon layers
    "buildings": "area",
    "landuse": "area",
    "water": "area",
}
"""
Measures of `GEOFABRIK_LAYERS` groups for the `MeasureEmbedder`, after the geometry of their layers.

Points of a layer with an associated area layer are counted (with their areas, like in the document)
and their polygons measured by area, lines by length and polygons by area. Line features that the
document leaves out of point layers (cliffs, piers, dams, weirs, lock gates and barriers) are also
measured by length.
"""

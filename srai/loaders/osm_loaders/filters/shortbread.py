"""
Shortbread layers filter.

This module contains the grouped OSM tags filter that is defined by the Shortbread vector tile
schema [1]. Based on the schema version `1.1`.

Each group is named after a Shortbread tile layer and lists the OSM tags of the features that
the schema puts in that layer.

Note: the filter selects features by tags only. Geometry types, zoom levels and conditions
combining multiple tags (e.g. `natural=water` + `water=river`) aren't represented.
Note: the `buildings` group takes only the most popular `building` values from TagInfo
instead of all values (like `GEOFABRIK_LAYERS`), to filter out rare and erroneous values.
Note: layers split by the geometry type are merged into one group: `water_polygons` and
`water_lines` into `water`, `streets` and `street_polygons` into `streets`, `dam_lines` and
`dam_polygons` into `dams`, and `pier_lines` and `pier_polygons` into `piers`.
Note: the `ocean` layer (built from coastlines) is omitted.
Note: the `boundaries`, `addresses` and `ferries` layers and all label layers
(`boundary_labels`, `place_labels`, `water_polygons_labels`, `water_lines_labels`,
`street_labels`, `streets_polygons_labels` and `street_labels_points`) are omitted, because
borders, address points, ferry routes and label points aren't meaningful features for region
embeddings.

References:
    1. https://shortbread-tiles.org/schema/1.1/
"""

from typing import TYPE_CHECKING

from srai.loaders.osm_loaders.filters import GroupedOsmTagsFilter
from srai.loaders.osm_loaders.filters._buildings import POPULAR_BUILDING_VALUES

if TYPE_CHECKING:  # pragma: no cover
    from srai.embedders.measure_embedder import GroupedOsmTagsMeasures

SHORTBREAD_LAYERS: GroupedOsmTagsFilter = {
    "water": {
        "natural": ["glacier", "water"],
        "waterway": ["riverbank", "dock", "canal", "river", "stream", "drain", "ditch"],
        "landuse": ["reservoir", "basin"],
    },
    "dams": {
        "waterway": ["dam"],
    },
    "piers": {
        "man_made": ["pier", "breakwater", "groyne"],
    },
    "land": {
        "landuse": [
            "forest",
            "grass",
            "meadow",
            "orchard",
            "vineyard",
            "allotments",
            "cemetery",
            "village_green",
            "recreation_ground",
            "greenhouse_horticulture",
            "plant_nursery",
            "residential",
            "industrial",
            "commercial",
            "garages",
            "retail",
            "railway",
            "landfill",
            "quarry",
            "brownfield",
            "greenfield",
            "farmyard",
            "farmland",
        ],
        "natural": [
            "wood",
            "sand",
            "beach",
            "heath",
            "scrub",
            "grassland",
            "bare_rock",
            "scree",
            "shingle",
        ],
        "amenity": ["grave_yard"],
        "wetland": ["swamp", "bog", "string_bog", "wet_meadow", "marsh"],
        "leisure": ["golf_course", "park", "garden", "playground", "miniature_golf"],
    },
    "sites": {
        "military": ["danger_area"],
        "leisure": ["sports_centre"],
        "amenity": [
            "university",
            "college",
            "school",
            "hospital",
            "prison",
            "parking",
            "bicycle_parking",
        ],
        "landuse": ["construction"],
    },
    "buildings": {
        "building": POPULAR_BUILDING_VALUES.copy(),
    },
    "streets": {
        "highway": [
            "motorway",
            "motorway_link",
            "trunk",
            "trunk_link",
            "primary",
            "primary_link",
            "secondary",
            "secondary_link",
            "tertiary",
            "tertiary_link",
            "unclassified",
            "residential",
            "busway",
            "bus_guideway",
            "living_street",
            "service",
            "pedestrian",
            "track",
            "footway",
            "steps",
            "path",
            "cycleway",
        ],
        "aeroway": ["runway", "taxiway"],
        "railway": [
            "rail",
            "narrow_gauge",
            "tram",
            "light_rail",
            "funicular",
            "subway",
            "monorail",
        ],
        "area:aeroway": ["runway", "taxiway"],
    },
    "bridges": {
        "man_made": ["bridge"],
    },
    "aerialways": {
        "aerialway": [
            "cable_car",
            "gondola",
            "goods",
            "chair_lift",
            "drag_lift",
            "t-bar",
            "j-bar",
            "platter",
            "rope_tow",
        ],
    },
    "public_transport": {
        "aeroway": ["aerodrome", "helipad"],
        "railway": ["station", "halt", "tram_stop"],
        "amenity": ["bus_station", "ferry_terminal"],
        "highway": ["bus_stop"],
        "aerialway": ["station"],
    },
    "pois": {
        "amenity": [
            "arts_centre",
            "atm",
            "bank",
            "bar",
            "bench",
            "bicycle_rental",
            "biergarten",
            "cafe",
            "car_rental",
            "car_sharing",
            "car_wash",
            "cinema",
            "clinic",
            "college",
            "community_centre",
            "courthouse",
            "dentist",
            "doctors",
            "drinking_water",
            "embassy",
            "fast_food",
            "fire_station",
            "food_court",
            "fountain",
            "fuel",
            "grave_yard",
            "hospital",
            "hunting_stand",
            "library",
            "marketplace",
            "nightclub",
            "nursing_home",
            "pharmacy",
            "place_of_worship",
            "police",
            "post_box",
            "post_office",
            "prison",
            "pub",
            "public_building",
            "recycling",
            "restaurant",
            "school",
            "shelter",
            "telephone",
            "theatre",
            "toilets",
            "townhall",
            "university",
            "vending_machine",
            "veterinary",
            "waste_basket",
        ],
        "emergency": ["defibrillator", "fire_hydrant", "phone"],
        "highway": ["emergency_access_point"],
        "historic": [
            "archaeological_site",
            "battlefield",
            "castle",
            "fort",
            "memorial",
            "monument",
            "ruins",
            "wayside_cross",
            "wayside_shrine",
        ],
        "leisure": [
            "dog_park",
            "golf_course",
            "ice_rink",
            "park",
            "pitch",
            "playground",
            "sports_centre",
            "stadium",
            "swimming_pool",
            "water_park",
        ],
        "man_made": [
            "lighthouse",
            "surveillance",
            "tower",
            "wastewater_plant",
            "water_well",
            "water_works",
            "watermill",
            "windmill",
        ],
        "office": ["diplomatic"],
        "shop": [
            "alcohol",
            "bakery",
            "beauty",
            "beverages",
            "bicycle",
            "books",
            "butcher",
            "car",
            "chemist",
            "clothes",
            "computer",
            "convenience",
            "department_store",
            "doityourself",
            "dry_cleaning",
            "florist",
            "furniture",
            "garden_centre",
            "general",
            "gift",
            "greengrocer",
            "hairdresser",
            "hardware",
            "jewelry",
            "kiosk",
            "laundry",
            "mall",
            "mobile_phone",
            "newsagent",
            "optician",
            "outdoor",
            "shoes",
            "sports",
            "stationery",
            "supermarket",
            "toys",
            "travel_agency",
            "video",
        ],
        "tourism": [
            "artwork",
            "alpine_hut",
            "bed_and_breakfast",
            "camp_site",
            "caravan_site",
            "chalet",
            "guest_house",
            "hostel",
            "hotel",
            "information",
            "motel",
            "picnic_site",
            "theme_park",
            "viewpoint",
            "zoo",
        ],
    },
}

SHORTBREAD_LAYERS_MEASURES: "GroupedOsmTagsMeasures" = {
    # water_polygons, with waterways of water_lines
    "water": {
        "*": "area",
        "waterway": {value: "length" for value in ("canal", "river", "stream", "drain", "ditch")},
    },
    "dams": ["length", "area"],  # dam_lines and dam_polygons
    "piers": ["length", "area"],  # pier_lines and pier_polygons
    "land": "area",
    "sites": "area",
    "buildings": "area",
    # streets, with areas of street_polygons
    "streets": {
        "*": "length",
        "highway": {"pedestrian": ["length", "area"], "service": ["length", "area"]},
        # an area tagged with both aeroway and area:aeroway keeps the aeroway tag
        "aeroway": {"runway": ["length", "area"], "taxiway": ["length", "area"]},
        "area:aeroway": {"runway": "area", "taxiway": "area"},
    },
    "bridges": "area",
    "aerialways": "length",
    "public_transport": "count",
    "pois": "count",
}
"""
Measures of `SHORTBREAD_LAYERS` groups for the `MeasureEmbedder`, after the geometry of their
layers.

Point layers are counted (with features that the schema converts from polygons to points), line
layers measured by length and polygon layers by area. Groups merging layers of several geometry
types get the measures of each of them.
"""

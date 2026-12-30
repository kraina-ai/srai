"""
Overture Maps layers filter.

This module contains the grouped hierarchy filter for the `OvertureMapsLoader`, with groups named
after the layers of `GEOFABRIK_LAYERS` [1]. Names come from the Overture Maps schema [2] and the
taxonomy of places [3].

Features of the `base`, `buildings` and `transportation` themes come mostly from OpenStreetMap, and
`places` from other sources, so the same object can exist in both. Each kind of features is taken
from one source of points:
    - businesses and institutions from `places`, together with their grounds (e.g. of schools and
      hospitals) from `base/land_use`, like the `sites` layer of Shortbread [4],
    - street furniture, stops and parkings from `base/infrastructure`.

Names are the highest levels of the hierarchy that fit in a single group (e.g. `gaming_venue`
instead of `casino`, or `barrier` instead of `fence`), so they cover also features without a more
detailed category. Names of `places` start from the second level of the taxonomy, since the first
one is too general (e.g. `food_and_drink`). Lower levels are used only to separate groups (e.g.
classes of roads, or pharmacies in `health` and other specialty stores in `shopping`), and to skip
parts of objects or places that are taken from `base` (e.g. cemeteries).

Note: groups have more places than Geofabrik layers (e.g. more kinds of health care and sport), and
there is an additional `services` group with companies, similar to the `offices` and `craft` layers
of Sourdough [5].
Note: cemeteries and nature reserves are only in the `landuse` group, together with areas of parks.
Note: waterfalls are in the `natural` group and marinas in `leisure`, not in `water_traffic`.
Note: power and other utilities, bridges and `land_cover` are omitted.
Note: `highway_links` are missing, since links are below their road class in the hierarchy (e.g.
`road/primary/link`), so they are a part of the `major_roads` group.
Note: most buildings don't have a type, so `building` takes all of them, and `building_types` the
ones with a known type. A group can't be named `buildings`, since it's a name of a theme.
Note: Overture Maps doesn't have some Geofabrik classes, e.g. surveillance cameras, windmills or
hunting stands.

References:
    1. https://www.geofabrik.de/data/geofabrik-osm-gis-standard-0.7.pdf
    2. https://docs.overturemaps.org/schema/
    3. https://docs.overturemaps.org/guides/places/taxonomy-explorer/
    4. https://shortbread-tiles.org/schema/1.1/
    5. https://sourdough.osm.fyi/schema/
"""

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover
    from overturemaestro.advanced_functions.wide_form import HierarchyDepthMapping
    from overturemaestro.hierarchy_filter import GroupedHierarchyFilter

    from srai.embedders.measure_embedder import FeatureMeasures

OVERTURE_MAPS_LAYERS: "GroupedHierarchyFilter" = {
    "public": {
        "places": {
            "place": [
                "public_safety_service",
                "government_office",
                "public_facility",
                "public_utility",
                "civic_organization",
                "social_or_community_service",
                "cultural_center",
                "library",
                "shipping_or_delivery_service",
                "senior_living_facility",
                "market",
            ]
        },
        "base": {"infrastructure": {"pedestrian": "post_box"}},
    },
    "education": {
        "places": {
            "place": [
                "place_of_learning",
                "educational_service",
                "educational_facility",
                "education_office",
                "research_institute",
                "child_care_and_day_care",
            ]
        },
        "base": {"land_use": "education"},
    },
    "health": {
        "places": {
            "place": [
                "hospital",
                "emergency_or_urgent_care_facility",
                "outpatient_care_facility",
                "specialized_medical_facility",
                "medical_service",
                "pharmacy_and_drug_store",
                "veterinary_care",
            ]
        },
        "base": {"land_use": "medical"},
    },
    "leisure": {
        "places": {
            "place": [
                "performing_arts_venue",
                "movie_theater",
                "nightlife_venue",
                "gaming_venue",
                "event_venue",
                "festival_venue",
                "social_club",
                "stadium_arena",
                "sport_or_fitness_facility",
                "sport_or_recreation_club",
                "recreational_equipment_rental",
                "park",
            ]
        },
        "base": {
            "land_use": {"recreation": True, "golf": "golf_course", "winter_sports": True},
            "water": {"human_made": "swimming_pool"},
        },
    },
    "catering": {
        "places": {
            "place": [
                "restaurant",
                "casual_eatery",
                "alcoholic_beverage_venue",
                "non_alcoholic_beverage_venue",
            ]
        }
    },
    "accommodation": {
        "places": {
            "place": [
                "hotel",
                "hostel",
                "bed_and_breakfast",
                "inn",
                "lodge",
                "resort",
                "holiday_park",
                "private_lodging",
                "service_apartment",
                "self_catering_accommodation",
                "cabin",
                "cottage",
                "country_house",
                "houseboat",
                "mountain_hut",
                "campground",
                "rv_park",
            ]
        },
        "base": {"land_use": "campground"},
    },
    "shopping": {
        "places": {
            "place": [
                "superstore",
                "convenience_store",
                "department_store",
                "discount_store",
                "warehouse_club_store",
                "shopping_mall",
                "kiosk",
                "food_and_beverage_store",
                "fashion_and_apparel_store",
                "second_hand_store",
                "animal_and_pet_store",
                "arts_crafts_and_hobby_store",
                "books_music_and_video_store",
                "cards_and_stationery_store",
                "electronics_store",
                "flowers_and_gifts_store",
                "hardware_home_and_garden_store",
                "office_supply_store",
                "personal_care_and_beauty_store",
                "sporting_goods_store",
                "toys_and_games_store",
                "vehicle_parts_store",
                "personal_or_beauty_service",
                "wellness_service",
                "laundry_service",
                "rental_service",
                "vehicle_dealer",
                "vehicle_service",
            ]
        },
        "base": {"infrastructure": {"transit": "bicycle_rental", "pedestrian": "vending_machine"}},
    },
    "money": {
        "places": {"place": "financial_service"},
        "base": {"infrastructure": {"pedestrian": "atm"}},
    },
    "tourism": {
        "places": {
            "place": [
                "museum",
                "arts_and_crafts_space",
                "historic_site",
                "monument",
                "memorial_park",
                "amusement_attraction",
                "animal_attraction",
                "rural_attraction",
                "science_attraction",
                "travel_service",
            ]
        },
        "base": {
            "infrastructure": {
                "pedestrian": ["information", "artwork", "viewpoint", "picnic_table"]
            },
            "land_use": "entertainment",
        },
    },
    "services": {
        "places": {
            "place": [
                "agricultural_service",
                "b2b_service",
                "building_or_construction_service",
                "corporate_or_business_office",
                "design_service",
                "environmental_or_ecological_service",
                "event_or_party_service",
                "home_service",
                "industrial_facility_or_service",
                "legal_service",
                "media_service",
                "printing_service",
                "professional_service",
                "real_estate_service",
                "security_service",
                "storage_facility",
                "technical_service",
                "telecommunications_service",
            ]
        }
    },
    "miscpoi": {
        "base": {
            "infrastructure": {
                "pedestrian": ["toilets", "bench"],
                "water": ["drinking_water", "fountain"],
                "waste_management": True,
                "emergency": True,
                "tower": True,
                "communication": ["communication_tower", "mobile_phone_tower"],
                "utility": "water_tower",
            }
        }
    },
    "pofw": {
        "places": {
            "place": [
                "place_of_worship",
                "religious_landmark",
                "religious_organization",
                "religious_retreat_or_center",
            ]
        },
        "base": {"land_use": "religious"},
    },
    "natural": {
        "base": {
            "land": ["physical", "rock", "sand", "desert", "crater", "reef", "tree"],
            "water": ["physical", "spring"],
        }
    },
    "traffic": {
        "base": {
            "infrastructure": {
                "transportation": [
                    "traffic_signals",
                    "stop",
                    "give_way",
                    "crossing",
                    "motorway_junction",
                    "street_lamp",
                ],
                "pedestrian": "pedestrian_crossing",
                "barrier": True,
            }
        }
    },
    "fuel_parking": {
        "places": {"place": ["gas_station", "rest_stop"]},
        "base": {
            "infrastructure": {
                "transit": ["parking", "bicycle_parking", "motorcycle_parking"],
                "transportation": "charging_station",
            }
        },
    },
    "water_traffic": {
        "base": {
            "infrastructure": {"pier": True, "quay": True, "water": ["dam", "weir", "breakwater"]},
        }
    },
    "transport": {
        "places": {"place": "taxi_or_ride_share_service"},
        "base": {
            "infrastructure": {
                "transit": [
                    "railway_station",
                    "railway_halt",
                    "subway_station",
                    "bus_station",
                    "bus_stop",
                    "stop_position",
                    "ferry_terminal",
                ]
            }
        },
    },
    "air_traffic": {"base": {"infrastructure": "airport"}},
    "major_roads": {
        "transportation": {
            "segment": {"road": ["motorway", "trunk", "primary", "secondary", "tertiary"]}
        }
    },
    "minor_roads": {
        "transportation": {
            "segment": {"road": ["unclassified", "residential", "living_street", "pedestrian"]}
        }
    },
    "very_small_roads": {"transportation": {"segment": {"road": ["service", "track"]}}},
    "paths_unsuitable_for_cars": {
        "transportation": {
            "segment": {"road": ["bridleway", "path", "cycleway", "footway", "steps"]}
        }
    },
    "unknown_roads": {"transportation": {"segment": {"road": "unknown"}}},
    "railways": {
        "transportation": {
            "segment": {
                "rail": [
                    "standard_gauge",
                    "light_rail",
                    "subway",
                    "tram",
                    "monorail",
                    "narrow_gauge",
                    "funicular",
                    "unknown",
                ]
            }
        },
        "base": {"infrastructure": "aerialway"},
    },
    "waterways": {"base": {"water": ["river", "stream", "canal"]}},
    "building": {"buildings": {"building": True}},
    "building_types": {
        "buildings": {
            "building": [
                "agricultural",
                "civic",
                "commercial",
                "education",
                "entertainment",
                "industrial",
                "medical",
                "military",
                "outbuilding",
                "religious",
                "residential",
                "service",
                "transportation",
            ]
        }
    },
    "landuse": {
        "base": {
            "land_use": [
                "residential",
                "developed",
                "construction",
                "agriculture",
                "aquaculture",
                "horticulture",
                "park",
                "managed",
                "cemetery",
                "protected",
                "military",
                "resource_extraction",
                "landfill",
                "transportation",
                "pedestrian",
            ],
            "land": ["forest", "grass", "shrub"],
        }
    },
    "water": {
        "base": {
            "water": ["lake", "pond", "reservoir", "water", "wastewater"],
            "land": ["wetland", "glacier"],
        }
    },
}

_DETAILED_DEPTH = {
    ("base", "infrastructure"): 2,
    ("base", "land"): 2,
    ("base", "land_use"): 2,
    ("base", "water"): 2,
    ("buildings", "building"): 2,
    ("places", "place"): 3,
    ("transportation", "segment"): 3,
}

OVERTURE_MAPS_LAYERS_DETAILED_DEPTH: "HierarchyDepthMapping" = {
    group: _DETAILED_DEPTH
    for group in OVERTURE_MAPS_LAYERS
    if group not in ("building", "fuel_parking")
}
"""
More detailed names in the groups of `OVERTURE_MAPS_LAYERS`, for the `hierarchy_depth` parameter.

Features and their groups stay the same, e.g. `restaurant` is split into kinds of cuisine, `barrier`
into fences and gates, `residential` buildings into apartments and garages, and `footway` into
sidewalks and crosswalks. Features without a more detailed category keep the name from the filter.

All levels are used, except for `places`: the fourth and further ones have mostly rare categories,
which change the most between releases. The `building` group stays a single name, because its more
detailed names are in `building_types`, and all names in `fuel_parking` are already detailed.
"""

OVERTURE_MAPS_MEASURES: "FeatureMeasures" = {
    "places": "count",
    "transportation": "length",
    "buildings": "area",
    "base": {
        "land_cover": "area",
        "land_use": {
            "*": "area",
            "recreation": {"*": "area", "track": ["length", "area"]},
            "winter_sports": "length",
        },
        "land": {
            "*": "area",
            "physical": {"*": "count", "cliff": "length", "ridge": "length", "valley": "length"},
            "rock": {"*": "area", "stone": "count"},
            "shrub": {"*": "area", "shrub": "count"},
            "tree": {"*": "count", "tree_row": "length"},
        },
        "water": {
            "*": "area",
            "canal": ["length", "area"],
            "river": ["length", "area"],
            "stream": "length",
            "human_made": {"*": "area", "fish_pass": "length"},
            "physical": "count",
            "spring": "count",
        },
        "infrastructure": {
            "*": "count",
            "aerialway": {"*": "length", "aerialway_station": "count", "pylon": "count"},
            "airport": {
                "*": "area",
                "airport_gate": "count",
                "helipad": "count",
                "heliport": "count",
                "runway": ["length", "area"],
                "stopway": "length",
                "taxilane": "length",
                "taxiway": "length",
            },
            "barrier": {
                "*": "count",
                "barrier": ["count", "length"],
                "cable_barrier": "length",
                "chain": ["count", "length"],
                "city_wall": "length",
                "cutline": "length",
                "ditch": "length",
                "fence": "length",
                "guard_rail": "length",
                "handrail": "length",
                "hedge": "length",
                "jersey_barrier": ["count", "length"],
                "kerb": ["count", "length"],
                "retaining_wall": "length",
                "wall": "length",
            },
            "bridge": {"*": ["length", "area"], "bridge_support": "count"},
            "communication": {"*": "count", "communication_line": "length"},
            "pier": ["length", "area"],
            "power": {
                "*": "count",
                "cable": "length",
                "minor_line": "length",
                "plant": "area",
                "power_line": "length",
            },
            "quay": ["length", "area"],
            "transit": {"*": "count", "parking": "area", "parking_space": "area"},
            "utility": {"*": "count", "pipeline": "length"},
            "water": {
                "*": "count",
                "breakwater": ["length", "area"],
                "dam": ["length", "area"],
                "weir": "length",
            },
        },
    },
}
"""
Measures of all Overture Maps features for the `MeasureEmbedder`, by names from the hierarchy.

Use them for features without named groups: loaded whole or with any `hierarchy_filter`.

Types with a single geometry type in the Overture Maps schema are measured by it: places are
counted, road and rail segments measured by length, buildings and land cover by area. Other types
of the `base` theme can have points, lines and polygons, so they are measured by the geometry which
their classes have in the data. Objects mapped as points or as their outlines (e.g. toilets) are
only counted, so the result doesn't depend on the way of mapping, and parkings are measured by area.
"""


def _all_measures(measures: Any) -> set[str]:
    """Get measures of all names in a branch."""
    if isinstance(measures, dict):
        return {measure for value in measures.values() for measure in _all_measures(value)}
    return {measures} if isinstance(measures, str) else set(measures)


def _select_measures(hierarchy_filter: Any, measures: Any, detailed: bool = False) -> Any:
    """Get measures of names from the filter (or also below them), shaped like the filter."""
    if not isinstance(measures, dict):
        return measures
    if hierarchy_filter is True:
        return measures if detailed else sorted(_all_measures(measures))
    if isinstance(hierarchy_filter, str):
        hierarchy_filter = [hierarchy_filter]
    if isinstance(hierarchy_filter, list):
        hierarchy_filter = dict.fromkeys(hierarchy_filter, True)
    return {
        name: _select_measures(value, measures.get(name, measures.get("*")), detailed)
        for name, value in hierarchy_filter.items()
    }


OVERTURE_MAPS_LAYERS_MEASURES: "FeatureMeasures" = {
    group: _select_measures(hierarchy_filter, OVERTURE_MAPS_MEASURES)
    for group, hierarchy_filter in OVERTURE_MAPS_LAYERS.items()
}
"""
Measures of `OVERTURE_MAPS_LAYERS` groups for the `MeasureEmbedder`, from `OVERTURE_MAPS_MEASURES`.

E.g. in the `education` group places are counted and their grounds measured by area. Whole
branches have the measures of all names below them, e.g. `barrier` has the count of all barriers and
the length of the ones mapped as lines, like fences.
"""

OVERTURE_MAPS_LAYERS_DETAILED_MEASURES: "FeatureMeasures" = {
    group: _select_measures(hierarchy_filter, OVERTURE_MAPS_MEASURES, detailed=True)
    for group, hierarchy_filter in OVERTURE_MAPS_LAYERS.items()
}
"""
Measures of `OVERTURE_MAPS_LAYERS` groups with names from `OVERTURE_MAPS_LAYERS_DETAILED_DEPTH`.

Each name below a whole branch has its own measures, e.g. in `barrier` gates are counted and fences
measured by length.
"""

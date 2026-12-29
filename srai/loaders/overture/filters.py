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

Note: groups have more places than Geofabrik layers (e.g. more kinds of health care and sport), and
there is an additional `services` group with companies, similar to the `offices` and `craft` layers
of Sourdough [5].
Note: parks, cemeteries and nature reserves are only in the `landuse` group.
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

from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover
    from overturemaestro.hierarchy_filter import GroupedHierarchyFilter

OVERTURE_MAPS_LAYERS: "GroupedHierarchyFilter" = {
    "public": {
        "places": {
            "place": [
                "police_station",
                "fire_station",
                "post_office",
                "library",
                "town_hall",
                "courthouse",
                "jail_or_prison",
                "embassy",
                "government_department",
                "community_center",
                "cultural_center",
                "senior_living_facility",
                "market",
                "public_phone",
                "public_plaza",
            ]
        },
        "base": {
            "infrastructure": {
                "pedestrian": "post_box",
                "waste_management": "recycling",
            }
        },
    },
    "education": {
        "places": {
            "place": [
                "school",
                "college_university",
                "specialty_school",
                "child_care_and_day_care",
                "tutoring_service",
            ]
        },
        "base": {
            "land_use": {"education": ["school", "kindergarten", "college", "university"]},
        },
    },
    "health": {
        "places": {
            "place": [
                "pharmacy_and_drug_store",
                "hospital",
                "emergency_or_urgent_care_facility",
                "primary_care_or_general_clinic",
                "specialized_health_care",
                "dental_clinic",
                "vision_or_eye_care_clinic",
                "behavioral_or_mental_health_clinic",
                "physical_medicine_and_rehabilitation",
                "diagnostics_imaging_or_lab_service",
                "veterinary_care",
            ]
        },
        "base": {"land_use": {"medical": ["hospital", "clinic", "doctors"]}},
    },
    "leisure": {
        "places": {
            "place": [
                "theatre_venue",
                "music_venue",
                "movie_theater",
                "dance_club",
                "casino",
                "arcade",
                "escape_room",
                "bowling_alley",
                "playground",
                "dog_park",
                "water_park",
                "sports_complex",
                "gym",
                "fitness_studio",
                "sport_field",
                "sport_court",
                "swimming_pool",
                "golf_course",
                "skating_rink",
                "stadium_arena",
            ]
        },
        "base": {
            "land_use": {
                "park": "dog_park",
                "recreation": ["pitch", "playground", "stadium", "track"],
                "entertainment": "water_park",
                "golf": "golf_course",
            },
            "water": {"human_made": "swimming_pool"},
        },
    },
    "catering": {
        "places": {
            "place": [
                "restaurant",
                "fast_food_restaurant",
                "cafe",
                "coffee_shop",
                "bar",
                "beer_garden",
                "food_court",
                "food_truck_stand",
                "bistro",
                "diner",
                "sandwich_shop",
                "dessert_shop",
            ]
        },
    },
    "accommodation": {
        "places": {
            "place": [
                "hotel",
                "bed_and_breakfast",
                "hostel",
                "private_lodging",
                "service_apartment",
                "inn",
                "resort",
                "cabin",
                "mountain_hut",
                "campground",
                "rv_park",
            ]
        },
        "base": {"land_use": {"campground": "camp_site"}},
    },
    "shopping": {
        "places": {
            "place": [
                "superstore",
                "grocery_store",
                "convenience_store",
                "discount_store",
                "department_store",
                "shopping_mall",
                "kiosk",
                "bakery",
                "butcher_shop",
                "produce_store",
                "beer_wine_spirits_store",
                "liquor_store",
                "tobacco_shop",
                "clothing_store",
                "shoe_store",
                "jewelry_store",
                "eyewear_store",
                "florist",
                "gift_shop",
                "bookstore",
                "newspaper_and_magazines_store",
                "cards_and_stationery_store",
                "toys_and_games_store",
                "sporting_goods_store",
                "mobile_phone_store",
                "computer_store",
                "furniture_store",
                "home_improvement_store",
                "hardware_store",
                "nursery_and_gardening_store",
                "animal_and_pet_store",
                "second_hand_store",
                "personal_care_and_beauty_store",
                "beauty_salon",
                "nail_salon",
                "hair_salon",
                "barber",
                "laundry_service",
                "travel_agent",
                "auto_dealer",
                "automotive_repair",
                "car_wash",
                "vehicle_rental_service",
                "car_sharing",
            ]
        },
        "base": {
            "infrastructure": {
                "transit": "bicycle_rental",
                "pedestrian": "vending_machine",
            }
        },
    },
    "money": {
        "places": {"place": ["bank_or_credit_union", "currency_exchange"]},
        "base": {"infrastructure": {"pedestrian": "atm"}},
    },
    "tourism": {
        "places": {
            "place": [
                "museum",
                "art_gallery",
                "monument",
                "castle",
                "fort",
                "palace",
                "ruin",
                "lighthouse",
                "zoo",
                "aquarium",
                "amusement_park",
                "visitor_center",
            ]
        },
        "base": {
            "infrastructure": {
                "pedestrian": ["information", "artwork", "viewpoint", "picnic_table"],
            },
            "land_use": {"entertainment": ["zoo", "theme_park"]},
        },
    },
    "services": {
        "places": {
            "place": [
                "accountant",
                "insurance_agency",
                "legal_service",
                "real_estate_service",
                "professional_service",
                "corporate_or_business_office",
                "b2b_service",
                "building_or_construction_service",
                "home_service",
                "technical_service",
                "design_service",
                "media_service",
                "printing_service",
                "storage_facility",
            ]
        },
    },
    "miscpoi": {
        "base": {
            "infrastructure": {
                "pedestrian": ["toilets", "bench"],
                "water": ["drinking_water", "fountain"],
                "waste_management": ["waste_basket", "waste_disposal"],
                "emergency": "fire_hydrant",
                "tower": True,
                "communication": ["communication_tower", "mobile_phone_tower"],
                "utility": "water_tower",
            }
        },
    },
    "pofw": {
        "places": {"place": "place_of_worship"},
        "base": {"land_use": "religious"},
    },
    "natural": {
        "base": {
            "land": {
                "physical": ["peak", "volcano", "cliff", "cave_entrance"],
                "tree": ["tree", "tree_row"],
                "sand": "beach",
            },
            "water": "spring",
        },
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
                "barrier": [
                    "block",
                    "bollard",
                    "border_control",
                    "bump_gate",
                    "cable_barrier",
                    "cattle_grid",
                    "chain",
                    "city_wall",
                    "cycle_barrier",
                    "ditch",
                    "entrance",
                    "fence",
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
                    "planter",
                    "retaining_wall",
                    "sally_port",
                    "stile",
                    "swing_gate",
                    "toll_booth",
                    "wall",
                ],
            }
        },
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
            "infrastructure": {
                "pier": True,
                "quay": True,
                "water": ["dam", "weir", "breakwater"],
            },
            "land_use": {"recreation": "marina"},
            "water": {"physical": "waterfall"},
        },
    },
    "transport": {
        "places": {"place": "taxi_service"},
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
                ],
                "aerialway": "aerialway_station",
            }
        },
    },
    "air_traffic": {
        "base": {
            "infrastructure": {
                "airport": [
                    "international_airport",
                    "regional_airport",
                    "municipal_airport",
                    "private_airport",
                    "military_airport",
                    "seaplane_airport",
                    "airport",
                    "airstrip",
                    "heliport",
                    "helipad",
                    "apron",
                ]
            }
        },
    },
    "major_roads": {
        "transportation": {
            "segment": {"road": ["motorway", "trunk", "primary", "secondary", "tertiary"]}
        },
    },
    "minor_roads": {
        "transportation": {
            "segment": {"road": ["unclassified", "residential", "living_street", "pedestrian"]}
        },
    },
    "very_small_roads": {
        "transportation": {"segment": {"road": ["service", "track"]}},
    },
    "paths_unsuitable_for_cars": {
        "transportation": {
            "segment": {"road": ["bridleway", "path", "cycleway", "footway", "steps"]}
        },
    },
    "unknown_roads": {
        "transportation": {"segment": {"road": "unknown"}},
    },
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
        "base": {
            "infrastructure": {
                "aerialway": [
                    "drag_lift",
                    "chair_lift",
                    "cable_car",
                    "gondola",
                    "mixed_lift",
                    "goods",
                    "platter",
                    "t-bar",
                    "j-bar",
                    "magic_carpet",
                    "zip_line",
                    "rope_tow",
                ]
            }
        },
    },
    "waterways": {
        "base": {
            "water": {
                "river": True,
                "stream": True,
                "canal": ["canal", "drain", "ditch"],
            }
        },
    },
    "building": {
        "buildings": {"building": True},
    },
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
        },
    },
    "landuse": {
        "base": {
            "land_use": {
                "residential": "residential",
                "developed": ["industrial", "commercial", "retail", "institutional", "brownfield"],
                "construction": ["construction", "greenfield"],
                "agriculture": ["farmland", "farmyard", "meadow"],
                "horticulture": [
                    "allotments",
                    "garden",
                    "orchard",
                    "vineyard",
                    "plant_nursery",
                ],
                "park": ["park", "village_green"],
                "recreation": "recreation_ground",
                "managed": "grass",
                "cemetery": True,
                "protected": ["nature_reserve", "national_park"],
                "military": True,
                "resource_extraction": "quarry",
                "landfill": True,
                "transportation": "railway",
            },
            "land": {
                "forest": True,
                "grass": ["grass", "grassland", "meadow"],
                "shrub": ["scrub", "heath"],
            },
        },
    },
    "water": {
        "base": {
            "water": ["lake", "pond", "reservoir", "water"],
            "land": ["wetland", "glacier"],
        },
    },
}

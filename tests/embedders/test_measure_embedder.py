"""MeasureEmbedder and ContextualMeasureEmbedder tests."""

import warnings
from itertools import pairwise
from typing import TYPE_CHECKING, Any, Optional, Union, cast

import geopandas as gpd
import numpy as np
import pandas as pd
import pyproj
import pytest
import shapely
from pandas.testing import assert_frame_equal, assert_series_equal
from shapely.geometry import GeometryCollection, LineString, MultiPoint, Point, Polygon, box

from srai.constants import FEATURES_INDEX, REGIONS_INDEX, WGS84_CRS
from srai.embedders import (
    ContextualMeasureEmbedder,
    CountEmbedder,
    MeasureEmbedder,
)
from srai.embedders.count_embedder import feature_name
from srai.joiners import IntersectionJoiner
from srai.loaders import OvertureMapsLoader
from srai.loaders.osm_loaders.filters import (
    GEOFABRIK_LAYERS,
    GEOFABRIK_LAYERS_MEASURES,
    SHORTBREAD_LAYERS,
    SHORTBREAD_LAYERS_MEASURES,
    SOURDOUGH_LAYERS,
    SOURDOUGH_LAYERS_MEASURES,
)
from srai.loaders.overture.filters import (
    OVERTURE_MAPS_LAYERS,
    OVERTURE_MAPS_LAYERS_DETAILED_DEPTH,
    OVERTURE_MAPS_LAYERS_DETAILED_MEASURES,
    OVERTURE_MAPS_LAYERS_MEASURES,
    OVERTURE_MAPS_MEASURES,
)
from srai.neighbourhoods import H3Neighbourhood

if TYPE_CHECKING:  # pragma: no cover
    from srai.embedders.measure_embedder import FeatureMeasures
    from srai.loaders.osm_loaders.filters import GroupedOsmTagsFilter, OsmTagsFilter

GEOD = pyproj.Geod(ellps="WGS84")
REGION_A = box(17.00, 51.10, 17.01, 51.11)
REGION_B = box(17.01, 51.10, 17.02, 51.11)
ROAD = LineString([(17.002, 51.105), (17.008, 51.1052), (17.018, 51.107)])
FOREST = box(17.005, 51.101, 17.015, 51.109)
PARKING = box(17.012, 51.102, 17.014, 51.104)


@pytest.fixture  # type: ignore
def regions_gdf() -> gpd.GeoDataFrame:
    """Get two adjacent square regions."""
    return gpd.GeoDataFrame(
        geometry=[REGION_A, REGION_B],
        index=pd.Index(["a", "b"], name=REGIONS_INDEX),
        crs=WGS84_CRS,
    )


@pytest.fixture  # type: ignore
def features_gdf() -> gpd.GeoDataFrame:
    """Get points, lines and polygons, with amenity=parking both as a point and a polygon."""
    return gpd.GeoDataFrame(
        {
            "amenity": ["bench", "bench", "parking", "parking", None, None],
            "highway": [None, None, None, None, "primary", None],
            "landuse": [None, None, None, None, None, "forest"],
        },
        geometry=[
            Point(17.005, 51.105),
            MultiPoint([(17.003, 51.103), (17.004, 51.104), (17.016, 51.108)]),
            Point(17.015, 51.105),
            PARKING,
            ROAD,
            FOREST,
        ],
        index=pd.Index(
            ["bench", "benches", "parking_point", "parking_area", "road", "forest"],
            name=FEATURES_INDEX,
        ),
        crs=WGS84_CRS,
    )


@pytest.fixture  # type: ignore
def mixed_features_gdf() -> gpd.GeoDataFrame:
    """Get a polygon, a point, a line and a multipoint under one feature column."""
    u_shape = Polygon(
        [
            (17.008, 51.102),
            (17.012, 51.102),
            (17.012, 51.108),
            (17.008, 51.108),
            (17.008, 51.107),
            (17.011, 51.107),
            (17.011, 51.103),
            (17.008, 51.103),
        ]
    )  # two separate parts in region a
    return gpd.GeoDataFrame(
        {"x": ["u", "point", "road", "points"]},
        geometry=[
            u_shape,
            Point(17.005, 51.105),
            ROAD,
            MultiPoint([(17.003, 51.103), (17.004, 51.104)]),
        ],
        index=pd.Index(["u", "point", "road", "points"], name=FEATURES_INDEX),
        crs=WGS84_CRS,
    )


def _embed(
    embedder: CountEmbedder, regions_gdf: gpd.GeoDataFrame, features_gdf: gpd.GeoDataFrame
) -> pd.DataFrame:
    joint_gdf = IntersectionJoiner().transform(regions_gdf, features_gdf)
    return embedder.transform(regions_gdf, features_gdf, joint_gdf)


def _geodesic_area(geometry: Any) -> float:
    return float(abs(GEOD.geometry_area_perimeter(geometry)[0]))


def _expected_measures() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "amenity=bench|count": [3, 1],
            "amenity=parking|count": [0, 1],
            "amenity=parking|area": [0.0, _geodesic_area(PARKING)],
            "highway=primary|length": [
                GEOD.geometry_length(ROAD.intersection(region)) for region in (REGION_A, REGION_B)
            ],
            "landuse=forest|area": [
                _geodesic_area(FOREST.intersection(region)) for region in (REGION_A, REGION_B)
            ],
        },
        index=pd.Index(["a", "b"], name=REGIONS_INDEX),
    )


def test_measures_per_geometry_type(
    regions_gdf: gpd.GeoDataFrame, features_gdf: gpd.GeoDataFrame
) -> None:
    """Test counts, geodesic lengths and areas, and a column with points and polygons."""
    result = _embed(MeasureEmbedder(), regions_gdf, features_gdf)

    assert_frame_equal(
        result.sort_index(axis=1), _expected_measures().sort_index(axis=1), rtol=1e-6
    )
    assert all(result[col].dtype == np.int64 for col in result.columns if col.endswith("|count"))


def test_measures_without_subcategories(
    regions_gdf: gpd.GeoDataFrame, features_gdf: gpd.GeoDataFrame
) -> None:
    """Test measures summed per feature column."""
    result = _embed(MeasureEmbedder(count_subcategories=False), regions_gdf, features_gdf)
    expected = _expected_measures()

    assert list(result.columns) == [
        "amenity|count",
        "amenity|area",
        "highway|length",
        "landuse|area",
    ]
    np.testing.assert_allclose(
        result["amenity|count"],
        expected["amenity=bench|count"] + expected["amenity=parking|count"],
    )
    np.testing.assert_allclose(result["landuse|area"], expected["landuse=forest|area"], rtol=1e-6)


def test_split_features_give_same_measures(
    regions_gdf: gpd.GeoDataFrame, features_gdf: gpd.GeoDataFrame
) -> None:
    """Test that features cut on tile boundaries give the same sums as whole features."""
    lons, lats = [16.99, 17.0045, 17.0085, 17.0125, 17.03], [51.09, 51.1035, 51.1065, 51.12]
    tiles = [box(x0, y0, x1, y1) for x0, x1 in pairwise(lons) for y0, y1 in pairwise(lats)]
    rows = []
    for _, feature in features_gdf.iterrows():
        for tile in tiles:
            piece = feature.geometry.intersection(tile)
            same_type = shapely.get_dimensions(piece) == shapely.get_dimensions(feature.geometry)
            if same_type and not piece.is_empty:
                rows.append({**feature.drop("geometry"), "geometry": piece})
    pieces = gpd.GeoDataFrame(rows, crs=WGS84_CRS)
    pieces.index = pd.Index([f"piece_{i}" for i in range(len(pieces))], name=FEATURES_INDEX)
    assert len(pieces) > len(features_gdf)

    whole = _embed(MeasureEmbedder(), regions_gdf, features_gdf)
    split = _embed(MeasureEmbedder(), regions_gdf, pieces)

    assert_frame_equal(split, whole, rtol=1e-7)
    assert not _embed(CountEmbedder(), regions_gdf, pieces).equals(
        _embed(CountEmbedder(), regions_gdf, features_gdf)
    )


def test_normalize(regions_gdf: gpd.GeoDataFrame, features_gdf: gpd.GeoDataFrame) -> None:
    """Test counts per square kilometre, lengths per boundary length and areas per region area."""
    flat_region = gpd.GeoDataFrame(
        geometry=[Polygon([(18.0, 51.0), (18.01, 51.0), (18.02, 51.0)])],
        index=pd.Index(["flat"], name=REGIONS_INDEX),
        crs=WGS84_CRS,
    )
    regions = pd.concat([regions_gdf, flat_region])
    result = _embed(MeasureEmbedder(normalize=True), regions, features_gdf)
    expected = _expected_measures()
    region_areas, region_perimeters = zip(
        *(GEOD.geometry_area_perimeter(region) for region in (REGION_A, REGION_B))
    )

    np.testing.assert_allclose(
        result.loc[["a", "b"], "amenity=bench|count"],
        expected["amenity=bench|count"] / (np.abs(region_areas) / 1e6),
        rtol=1e-6,
    )
    np.testing.assert_allclose(
        result.loc[["a", "b"], "highway=primary|length"],
        expected["highway=primary|length"] / np.array(region_perimeters),
        rtol=1e-6,
    )
    np.testing.assert_allclose(
        result.loc[["a", "b"], "landuse=forest|area"],
        expected["landuse=forest|area"] / np.abs(region_areas),
        rtol=1e-6,
    )
    assert (result.loc["flat"] == 0).all()  # a region without area gives 0, not NaN


@pytest.mark.parametrize(  # type: ignore
    "expected_output_features",
    [["amenity=parking", "leisure=park"], {"amenity": ["parking"], "leisure": "park"}],
)
def test_expected_output_features(
    regions_gdf: gpd.GeoDataFrame, features_gdf: gpd.GeoDataFrame, expected_output_features: Any
) -> None:
    """Test that every expected feature gets all measures and nothing else is returned."""
    result = _embed(MeasureEmbedder(expected_output_features), regions_gdf, features_gdf)

    assert list(result.columns) == [
        "amenity=parking|count",
        "amenity=parking|length",
        "amenity=parking|area",
        "leisure=park|count",
        "leisure=park|length",
        "leisure=park|area",
    ]
    assert (result.drop(columns=["amenity=parking|count", "amenity=parking|area"]) == 0).all().all()
    assert result["amenity=parking|count"].tolist() == [0, 1]


def test_empty_features(regions_gdf: gpd.GeoDataFrame) -> None:
    """Test empty features with and without expected output features."""
    empty = gpd.GeoDataFrame(index=pd.Index([], name=FEATURES_INDEX), geometry=[], crs=WGS84_CRS)
    joint = gpd.GeoDataFrame(
        index=pd.MultiIndex.from_arrays([[], []], names=[REGIONS_INDEX, FEATURES_INDEX]),
        geometry=[],
    )

    with pytest.raises(ValueError):
        MeasureEmbedder().transform(regions_gdf, empty, joint)
    result = MeasureEmbedder(["amenity=pub"]).transform(regions_gdf, empty, joint)
    assert list(result.columns) == ["amenity=pub|count", "amenity=pub|length", "amenity=pub|area"]
    assert (result == 0).all().all()
    assert result.dtypes.tolist() == [np.int64, np.float64, np.float64]
    normalized = MeasureEmbedder(["amenity=pub"], normalize=True).transform(
        regions_gdf, empty, joint
    )
    assert normalized.dtypes.tolist() == [np.float64, np.float64, np.float64]


def test_projected_input(regions_gdf: gpd.GeoDataFrame, features_gdf: gpd.GeoDataFrame) -> None:
    """Test that measures do not depend on the input CRS."""
    result = _embed(MeasureEmbedder(), regions_gdf.to_crs(3857), features_gdf.to_crs(3857))

    assert_frame_equal(result, _embed(MeasureEmbedder(), regions_gdf, features_gdf), rtol=1e-6)


@pytest.mark.parametrize("crs", [WGS84_CRS, "EPSG:3857"])  # type: ignore
def test_joint_with_intersections(
    regions_gdf: gpd.GeoDataFrame,
    features_gdf: gpd.GeoDataFrame,
    crs: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test that intersections from the joiner are measured instead of intersecting again."""
    expected = _embed(MeasureEmbedder(), regions_gdf, features_gdf)
    regions, features = regions_gdf.to_crs(crs), features_gdf.to_crs(crs)
    joint = IntersectionJoiner().transform(regions, features, return_geom=True)

    def _fail(*args: Any) -> None:
        raise AssertionError("features were intersected again")

    monkeypatch.setattr(shapely, "intersection", _fail)
    result = MeasureEmbedder().transform(regions, features, joint)

    assert_frame_equal(result, expected, rtol=1e-6)


def test_split_long_edges_give_same_measures() -> None:
    """Test that features with edges spanning many degrees give the same sums when cut."""
    regions = gpd.GeoDataFrame(
        geometry=[box(0, 50, 10, 70), box(10, 50, 20, 70)],
        index=pd.Index(["west", "east"], name=REGIONS_INDEX),
        crs=WGS84_CRS,
    )
    whole = gpd.GeoDataFrame(
        {"x": ["line", "triangle"]},
        geometry=[LineString([(0, 60), (20, 60)]), Polygon([(0, 50), (20, 60), (0, 60)])],
        index=pd.Index(["line", "triangle"], name=FEATURES_INDEX),
        crs=WGS84_CRS,
    )
    pieces = gpd.GeoDataFrame(
        {"x": [value for value in whole["x"] for _ in range(20)]},
        geometry=[
            geometry.intersection(box(x, 40, x + 1, 80))
            for geometry in whole.geometry
            for x in range(20)
        ],
        crs=WGS84_CRS,
    )
    pieces.index = pd.Index([f"piece_{i}" for i in range(len(pieces))], name=FEATURES_INDEX)

    assert_frame_equal(
        _embed(MeasureEmbedder(), regions, pieces),
        _embed(MeasureEmbedder(), regions, whole),
        rtol=1e-6,
    )


@pytest.mark.parametrize("return_geom", [False, True])  # type: ignore
@pytest.mark.parametrize("feature_id", ["far", 7])  # type: ignore
def test_no_intersections(
    regions_gdf: gpd.GeoDataFrame, return_geom: bool, feature_id: Union[str, int]
) -> None:
    """Test that features outside of all regions give zeros."""
    features = gpd.GeoDataFrame(
        {"amenity": ["pub"]},
        geometry=[Point(0, 0)],
        index=pd.Index([feature_id], name=FEATURES_INDEX),
        crs=WGS84_CRS,
    )
    joint = IntersectionJoiner().transform(regions_gdf, features, return_geom=return_geom)
    assert joint.empty

    result = MeasureEmbedder().transform(regions_gdf, features, joint)

    expected = pd.DataFrame({"amenity=pub|count": [0, 0]}, index=regions_gdf.index)
    assert_frame_equal(result, expected)


@pytest.mark.parametrize("return_geom", [False, True])  # type: ignore
def test_geometry_collection(regions_gdf: gpd.GeoDataFrame, return_geom: bool) -> None:
    """Test that all parts of a collection are measured, also a line and a point in a polygon."""
    park = box(
        17.001, 51.101, 17.019, 51.109
    )  # in both regions, with the road and the point inside
    features = gpd.GeoDataFrame(
        {"x": ["mixed"]},
        geometry=[GeometryCollection([park, ROAD, Point(17.002, 51.105)])],
        index=pd.Index(["mixed"], name=FEATURES_INDEX),
        crs=WGS84_CRS,
    )
    joint = IntersectionJoiner().transform(regions_gdf, features, return_geom=return_geom)

    result = MeasureEmbedder().transform(regions_gdf, features, joint)

    clipped = [(ROAD.intersection(r), park.intersection(r)) for r in (REGION_A, REGION_B)]
    expected = pd.DataFrame(
        {
            "x=mixed|count": [1, 0],
            "x=mixed|length": [GEOD.geometry_length(road) for road, _ in clipped],
            "x=mixed|area": [_geodesic_area(area) for _, area in clipped],
        },
        index=pd.Index(["a", "b"], name=REGIONS_INDEX),
    )
    assert (expected["x=mixed|length"] > 0).all()
    assert_frame_equal(result, expected, rtol=1e-6)


@pytest.mark.parametrize("return_geom", [False, True])  # type: ignore
def test_line_touching_region(regions_gdf: gpd.GeoDataFrame, return_geom: bool) -> None:
    """Test that a line is measured if its intersection is a collection of a line and a point."""
    line = LineString([(17.008, 51.108), (17.012, 51.108), (17.01, 51.106), (17.012, 51.104)])
    inside = line.intersection(REGION_A)
    assert inside.geom_type == "GeometryCollection"
    features = gpd.GeoDataFrame(
        {"x": ["road"]},
        geometry=[line],
        index=pd.Index(["road"], name=FEATURES_INDEX),
        crs=WGS84_CRS,
    )
    joint = IntersectionJoiner().transform(regions_gdf, features, return_geom=return_geom)

    result = MeasureEmbedder().transform(regions_gdf, features, joint)

    assert list(result.columns) == ["x=road|length"]
    assert result.loc["a", "x=road|length"] == pytest.approx(GEOD.geometry_length(inside.geoms[0]))


def test_feature_column_named_like_internal_columns(
    regions_gdf: gpd.GeoDataFrame, features_gdf: gpd.GeoDataFrame
) -> None:
    """Test that feature columns are measured whatever their names."""
    renamed = features_gdf.rename(columns={"amenity": "_value", "landuse": "_measure"})

    embedder = MeasureEmbedder(count_subcategories=False)
    result = _embed(embedder, regions_gdf, renamed)

    expected = _embed(embedder, regions_gdf, features_gdf)
    expected.columns = expected.columns.str.replace("amenity", "_value").str.replace(
        "landuse", "_measure"
    )
    assert_frame_equal(result, expected)


def test_polygon_touching_region(regions_gdf: gpd.GeoDataFrame) -> None:
    """Test that a polygon edge lying on a region boundary adds no length and no area."""
    # inside region b only [17.01, 17.015] x [51.101, 51.103], the rest lies on its boundary
    polygon = Polygon(
        [
            (17.005, 51.101),
            (17.015, 51.101),
            (17.015, 51.103),
            (17.01, 51.103),
            (17.01, 51.109),
            (17.005, 51.109),
        ]
    )
    features = gpd.GeoDataFrame(
        {"x": ["l_shape"]},
        geometry=[polygon],
        index=pd.Index(["l_shape"], name=FEATURES_INDEX),
        crs=WGS84_CRS,
    )

    result = _embed(MeasureEmbedder(count_subcategories=False), regions_gdf, features)

    assert list(result.columns) == ["x|area"]
    assert result.loc["b", "x|area"] == pytest.approx(
        _geodesic_area(box(17.01, 51.101, 17.015, 51.103)), rel=1e-6
    )


def test_invalid_polygon(regions_gdf: gpd.GeoDataFrame) -> None:
    """Test that a self-intersecting polygon is repaired instead of failing the intersection."""
    bowtie = Polygon([(17.002, 51.102), (17.008, 51.108), (17.008, 51.102), (17.002, 51.108)])
    features = gpd.GeoDataFrame(
        {"landuse": ["grass"]},
        geometry=[bowtie],
        index=pd.Index(["bowtie"], name=FEATURES_INDEX),
        crs=WGS84_CRS,
    )

    result = _embed(MeasureEmbedder(), regions_gdf, features)

    assert result.loc["a", "landuse=grass|area"] == pytest.approx(
        _geodesic_area(shapely.make_valid(bowtie)), rel=1e-6
    )
    assert not features.geometry.iloc[0].is_valid  # input is not modified


@pytest.mark.parametrize("return_geom", [False, True])  # type: ignore
@pytest.mark.parametrize(
    "polygon",
    [
        Polygon([(0.3, 0.3), (0.5, 0.1), (0.4, 0.2), (0.5, 0.5)]),  # valid
        Polygon([(0.1, 0.4), (0, 0.3), (0.4, 0.1), (0, 0.5), (0.3, 0.2)]),  # repaired
        box(0, 0, 0.5, 0.5) - box(0.1, 0.1, 0.2, 0.2) - box(0.3, 0.3, 0.4, 0.4),  # with holes
    ],
)  # type: ignore
def test_polygon_area(polygon: Polygon, return_geom: bool) -> None:
    """Test areas of polygons with holes and with long edges touching each other."""
    regions = gpd.GeoDataFrame(
        geometry=[box(-1, -1, 1, 1)], index=pd.Index(["r"], name=REGIONS_INDEX), crs=WGS84_CRS
    )
    features = gpd.GeoDataFrame(
        {"x": ["y"]}, geometry=[polygon], index=pd.Index(["f"], name=FEATURES_INDEX), crs=WGS84_CRS
    )
    joint = IntersectionJoiner().transform(regions, features, return_geom=return_geom)

    result = MeasureEmbedder().transform(regions, features, joint)

    # holes have to be oriented the other way than shells to be subtracted
    parts = shapely.get_parts(shapely.normalize(shapely.make_valid(polygon)))
    assert result.loc["r", "x=y|area"] == pytest.approx(sum(map(_geodesic_area, parts)), rel=1e-4)


@pytest.mark.parametrize("return_geom", [False, True])  # type: ignore
def test_polygon_without_area(regions_gdf: gpd.GeoDataFrame, return_geom: bool) -> None:
    """Test that a polygon repaired to a line gives zero area, not a length."""
    features = gpd.GeoDataFrame(
        {"x": ["flat"]},
        geometry=[Polygon([(17.002, 51.102), (17.008, 51.108), (17.002, 51.102)])],
        index=pd.Index(["flat"], name=FEATURES_INDEX),
        crs=WGS84_CRS,
    )
    joint = IntersectionJoiner().transform(regions_gdf, features, return_geom=return_geom)

    result = MeasureEmbedder().transform(regions_gdf, features, joint)

    assert result.to_dict("list") == {"x=flat|area": [0, 0]}


@pytest.mark.parametrize(  # type: ignore
    "measures,expected_columns",
    [
        ("area", ["x|area"]),
        (["length", "area"], ["x|length", "x|area"]),
        (["area", "count"], ["x|count", "x|area"]),
    ],
)
def test_measures_select_geometry_types(
    regions_gdf: gpd.GeoDataFrame,
    mixed_features_gdf: gpd.GeoDataFrame,
    measures: Any,
    expected_columns: list[str],
) -> None:
    """Test that only the chosen measures of a feature column are returned."""
    embedder = MeasureEmbedder(count_subcategories=False, expected_output_measures={"x": measures})
    result = _embed(embedder, regions_gdf, mixed_features_gdf)
    default = _embed(MeasureEmbedder(count_subcategories=False), regions_gdf, mixed_features_gdf)

    assert list(default.columns) == ["x|count", "x|length", "x|area"]
    assert list(result.columns) == expected_columns
    for col in set(expected_columns) - {"x|count"}:
        assert_series_equal(result[col], default[col])


def test_count_measure_counts_features_once(
    regions_gdf: gpd.GeoDataFrame, mixed_features_gdf: gpd.GeoDataFrame
) -> None:
    """Test that "count" counts every feature once per region, whatever its geometry and parts."""
    embedder = MeasureEmbedder(count_subcategories=False, expected_output_measures={"x": "count"})
    result = _embed(embedder, regions_gdf, mixed_features_gdf)

    # a: the polygon (two parts), the point, the line and the multipoint (two points); b: the
    # polygon and the line
    assert result["x|count"].tolist() == [4, 2]


def test_subcategory_measures_override_column(
    regions_gdf: gpd.GeoDataFrame, features_gdf: gpd.GeoDataFrame
) -> None:
    """Test that measures of a subcategory take precedence over measures of its column."""
    embedder = MeasureEmbedder(
        expected_output_measures={"amenity": "count", "amenity=parking": "area"}
    )
    result = _embed(embedder, regions_gdf, features_gdf)

    assert [col for col in result.columns if col.startswith("amenity")] == [
        "amenity=bench|count",
        "amenity=parking|area",
    ]
    assert result["amenity=bench|count"].tolist() == [2, 1]  # the multipoint counts once
    assert "highway=primary|length" in result.columns  # features without a key keep defaults


def test_measures_with_expected_output_features(
    regions_gdf: gpd.GeoDataFrame, features_gdf: gpd.GeoDataFrame
) -> None:
    """Test that expected features get only their chosen measures."""
    expected_features: OsmTagsFilter = {"amenity": ["parking"], "leisure": ["park"]}
    embedder = MeasureEmbedder(
        expected_features,
        expected_output_measures={"amenity": "count", "leisure": ["area"]},
    )
    result = _embed(embedder, regions_gdf, features_gdf)

    assert list(result.columns) == ["amenity=parking|count", "leisure=park|area"]
    assert result["amenity=parking|count"].tolist() == [0, 2]


def test_measures_of_expected_feature_names(
    regions_gdf: gpd.GeoDataFrame, features_gdf: gpd.GeoDataFrame
) -> None:
    """Test that expected features given as names get the measures of their levels."""
    embedder = MeasureEmbedder(
        ["amenity=parking", "leisure=park", "leisure=garden", "highway=service"],
        expected_output_measures={"amenity": "count", "leisure=park": "area", "highway": "length"},
    )
    result = _embed(embedder, regions_gdf, features_gdf)

    # highway=service is not in features_gdf but its key has measures, leisure=garden has none
    assert list(result.columns) == [
        "amenity=parking|count",
        "leisure=park|area",
        "leisure=garden|count",
        "leisure=garden|length",
        "leisure=garden|area",
        "highway=service|length",
    ]


@pytest.mark.parametrize("count_subcategories", [True, False])  # type: ignore
def test_nested_measures(
    regions_gdf: gpd.GeoDataFrame, features_gdf: gpd.GeoDataFrame, count_subcategories: bool
) -> None:
    """Test measures nested like a grouped filter, for subcategories and for the group column."""
    grouped = _grouped_features(features_gdf)
    measures: FeatureMeasures = {
        "x": {
            "*": "area",
            "amenity": {"*": "count", "parking": "area"},
            "highway": {"primary": "length"},
        }
    }

    result = _embed(
        MeasureEmbedder(count_subcategories=count_subcategories, expected_output_measures=measures),
        regions_gdf,
        grouped,
    )

    measured = _expected_measures()
    if count_subcategories:
        expected = pd.DataFrame(
            {
                "x|amenity=bench|count": [2, 1],
                "x|amenity=parking|area": measured["amenity=parking|area"],
                "x|highway=primary|length": measured["highway=primary|length"],
                "x|landuse=forest|area": measured["landuse=forest|area"],
            }
        )
    else:
        expected = pd.DataFrame(
            {
                # the sums of the subcategory columns above
                "x|count": [2, 1],
                "x|length": measured["highway=primary|length"],
                "x|area": measured["amenity=parking|area"] + measured["landuse=forest|area"],
            }
        )
    assert_frame_equal(result, expected.set_axis(measured.index), rtol=1e-6)


def _grouped_features(features_gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    tags = features_gdf.drop(columns="geometry").stack()
    return gpd.GeoDataFrame(
        {"x": [f"{key}={value}" for (_, key), value in tags.items()]},
        geometry=features_gdf.geometry,
        index=features_gdf.index,
    )


def test_partial_nested_measures_keep_defaults(
    regions_gdf: gpd.GeoDataFrame, features_gdf: gpd.GeoDataFrame
) -> None:
    """Test that tags missing from nested measures without "*" keep the default measures."""
    grouped = _grouped_features(features_gdf)
    measures: FeatureMeasures = {"x": {"highway": {"primary": "length"}}}

    result = _embed(
        MeasureEmbedder(count_subcategories=False, expected_output_measures=measures),
        regions_gdf,
        grouped,
    )

    default = _embed(MeasureEmbedder(count_subcategories=False), regions_gdf, grouped)
    assert_frame_equal(result, default)


@pytest.mark.parametrize(  # type: ignore
    "measures",
    [
        {"x": {"amenity": {"parking": "count"}}},
        {"x": {"*": "count", "amenity": {"parking": "area"}}},
        {"x": "count", "x|amenity=parking": "area"},
        {"x|amenity=parking": ["count", "area"], "x|highway=primary": "count"},
    ],
)
def test_group_columns_sum_subcategories(
    regions_gdf: gpd.GeoDataFrame,
    features_gdf: gpd.GeoDataFrame,
    measures: "FeatureMeasures",
) -> None:
    """Test that a column measures the sum of its subcategories, given flat or nested."""
    grouped = _grouped_features(features_gdf)

    group = _embed(
        MeasureEmbedder(count_subcategories=False, expected_output_measures=measures),
        regions_gdf,
        grouped,
    )
    subcategories = _embed(MeasureEmbedder(expected_output_measures=measures), regions_gdf, grouped)

    for col in group.columns:
        measure = col.rsplit("|", 1)[1]
        summed = subcategories.filter(regex=f"^x\\|.*\\|{measure}$").sum(axis=1)
        assert_series_equal(group[col], summed, check_names=False, check_dtype=False, rtol=1e-6)
    sub_measures = {col.rsplit("|", 1)[1] for col in subcategories.columns}
    assert sub_measures <= {col.rsplit("|", 1)[1] for col in group.columns}


@pytest.mark.parametrize("expected_output_features", [None, ["building"]])  # type: ignore
def test_measures_of_columns_starting_like_other_columns(
    regions_gdf: gpd.GeoDataFrame, expected_output_features: Optional[list[str]]
) -> None:
    """Test that measures of a column do not go to a column its name starts with."""
    features = gpd.GeoDataFrame(
        {"building": ["yes", None], "building_part": [None, "yes"]},
        geometry=[Point(17.002, 51.105), PARKING],
        index=pd.Index(["building", "part"], name=FEATURES_INDEX),
        crs=WGS84_CRS,
    )
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        embedder = MeasureEmbedder(
            expected_output_features,
            count_subcategories=False,
            expected_output_measures={"building": "count", "building_part": "area"},
        )
    # building_part is not expected
    assert len(record) == (1 if expected_output_features else 0)

    result = _embed(embedder, regions_gdf, features)

    expected = (
        ["building|count"] if expected_output_features else ["building|count", "building_part|area"]
    )
    assert list(result.columns) == expected


def test_measures_of_column_levels(regions_gdf: gpd.GeoDataFrame) -> None:
    """Test that boolean columns named with levels, like OvertureMaestro ones, inherit measures."""
    features = gpd.GeoDataFrame(
        {
            "places|place|food_and_drink|restaurant": [True, False],
            "places|place|food_and_drink|cafe": [False, True],
            "base|land_use|park": [True, False],
        },
        geometry=[PARKING, Point(17.002, 51.105)],
        index=pd.Index(["restaurant", "cafe"], name=FEATURES_INDEX),
        crs=WGS84_CRS,
    )
    measures: FeatureMeasures = {"places|place": "count", "base": "area"}

    result = _embed(
        MeasureEmbedder(count_subcategories=False, expected_output_measures=measures),
        regions_gdf,
        features,
    )

    assert list(result.columns) == [
        "places|place|food_and_drink|restaurant|count",
        "places|place|food_and_drink|cafe|count",
        "base|land_use|park|area",
    ]
    # boolean columns have no subcategories
    with pytest.warns(UserWarning, match="All feature columns are boolean"):
        fallback = _embed(MeasureEmbedder(expected_output_measures=measures), regions_gdf, features)
    assert_frame_equal(fallback, result)


@pytest.mark.parametrize("expected_features", [None, {"x": ["a|b", "a|c", "d"]}])  # type: ignore
def test_measures_of_values_with_levels(
    regions_gdf: gpd.GeoDataFrame, expected_features: Optional["OsmTagsFilter"]
) -> None:
    """Test that values with levels, like joined Overture Maps categories, inherit measures."""
    features = gpd.GeoDataFrame(
        {"x": ["a|b", "a|c", "d"]},
        geometry=[PARKING] * 3,
        index=pd.Index(["b", "c", "d"], name=FEATURES_INDEX),
        crs=WGS84_CRS,
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error")  # all measures match the expected features
        embedder = MeasureEmbedder(
            expected_features,
            expected_output_measures={"x": "count", "x=a": "length", "x=a|b": ["count", "area"]},
        )

    assert sorted(_embed(embedder, regions_gdf, features).columns) == [
        "x=a|b|area",
        "x=a|b|count",
        "x=a|c|length",
        "x=d|count",
    ]


def test_top_level_default_measures(
    regions_gdf: gpd.GeoDataFrame, features_gdf: gpd.GeoDataFrame
) -> None:
    """Test that a top-level "*" sets the measures of features without measures of their own."""
    grouped = _grouped_features(features_gdf)
    measures: FeatureMeasures = {"*": "count", "x": {"highway": {"primary": "length"}}}

    result = _embed(
        MeasureEmbedder(count_subcategories=False, expected_output_measures=measures),
        regions_gdf,
        grouped,
    )
    subcategories = _embed(MeasureEmbedder(expected_output_measures=measures), regions_gdf, grouped)

    assert list(result.columns) == ["x|count", "x|length"]
    # features counted once per region, except the road which has only a length
    assert result["x|count"].tolist() == [3, 4]
    assert_series_equal(
        result["x|count"], subcategories.filter(like="|count").sum(axis=1), check_names=False
    )
    assert_series_equal(
        result["x|length"], subcategories["x|highway=primary|length"], check_names=False
    )


@pytest.mark.parametrize(  # type: ignore
    "osm_filter,measures",
    [
        (GEOFABRIK_LAYERS, GEOFABRIK_LAYERS_MEASURES),
        (SHORTBREAD_LAYERS, SHORTBREAD_LAYERS_MEASURES),
        (SOURDOUGH_LAYERS, SOURDOUGH_LAYERS_MEASURES),
    ],
)
def test_filter_measures_match_filters(
    osm_filter: "GroupedOsmTagsFilter", measures: "FeatureMeasures"
) -> None:
    """Test that measures of schema filters name exactly their groups, and only existing tags."""
    assert measures.keys() == osm_filter.keys()
    for group, group_measures in measures.items():
        if not isinstance(group_measures, dict):
            continue
        for key, key_measures in group_measures.items():
            if key == "*":
                continue
            assert key in osm_filter[group], (group, key)
            values = osm_filter[group][key]
            if isinstance(key_measures, dict) and not isinstance(values, bool):
                assert set(key_measures) - {"*"} <= set(values), (group, key)
    # parsing validates the measure names, and all names match the filter
    embedder = MeasureEmbedder(osm_filter, expected_output_measures=measures)
    assert not embedder._unmatched_measure_keys(osm_filter)


def test_geofabrik_layers_measures() -> None:
    """Test measures of Geofabrik subcategories falling back to their group."""
    embedder = MeasureEmbedder(GEOFABRIK_LAYERS, expected_output_measures=GEOFABRIK_LAYERS_MEASURES)
    assert embedder._measures_of("traffic|highway=stop", ()) == ("count", "area")
    assert embedder._measures_of("traffic|barrier=fence", ()) == ("length",)


def test_shortbread_layers_measures() -> None:
    """Test that runways and taxiways of streets keep lengths and areas."""
    embedder = MeasureEmbedder(
        SHORTBREAD_LAYERS, expected_output_measures=SHORTBREAD_LAYERS_MEASURES
    )
    assert embedder._measures_of("streets|aeroway=runway", ()) == ("length", "area")
    assert embedder._measures_of("streets|highway=primary", ()) == ("length",)


@pytest.mark.parametrize(  # type: ignore
    "depth,layers_measures",
    [
        ("auto", OVERTURE_MAPS_LAYERS_MEASURES),
        (OVERTURE_MAPS_LAYERS_DETAILED_DEPTH, OVERTURE_MAPS_LAYERS_DETAILED_MEASURES),
    ],
)
def test_overture_maps_measures(depth: Any, layers_measures: Any) -> None:
    """Test that measures of Overture Maps use only existing names, the same in all dicts."""
    layers = OvertureMapsLoader(
        hierarchy_filter=OVERTURE_MAPS_LAYERS, hierarchy_depth=depth
    ).get_expected_output_features()
    assert isinstance(layers, dict)
    layers_embedder = MeasureEmbedder(layers, expected_output_measures=layers_measures)
    assert layers_measures.keys() == layers.keys()
    assert not layers_embedder._unmatched_measure_keys(layers)

    names = OvertureMapsLoader(hierarchy_depth=None).get_expected_output_features()
    embedder = MeasureEmbedder(
        names, count_subcategories=False, expected_output_measures=OVERTURE_MAPS_MEASURES
    )
    assert not embedder._unmatched_measure_keys(names)

    for group, group_names in layers.items():
        for name in cast("list[str]", group_names):
            measures = layers_embedder._measures_of(feature_name(group, name), ())
            assert measures, (group, name)
            assert measures == embedder._measures_of(name, ()), (group, name)


@pytest.mark.parametrize(  # type: ignore
    "feature,measures",
    [
        ("education=places|place|education|place_of_learning", ("count",)),
        ("education=base|land_use|education", ("area",)),
        ("traffic=base|infrastructure|barrier", ("count", "length")),
        ("traffic=base|infrastructure|transportation|stop", ("count",)),
        ("waterways=base|water|river", ("length", "area")),
        ("major_roads=transportation|segment|road|primary", ("length",)),
        ("building=buildings|building", ("area",)),
    ],
)
def test_overture_maps_layers_measures(feature: str, measures: tuple[str, ...]) -> None:
    """Test measures of Overture Maps names with the same and different types in a group."""
    embedder = MeasureEmbedder(expected_output_measures=OVERTURE_MAPS_LAYERS_MEASURES)
    assert embedder._measures_of(feature, ()) == measures


_FILTER_WITH_TRAFFIC: "GroupedOsmTagsFilter" = {
    "traffic": {"barrier": ["fence", "wall"]},
    "amenity": {"amenity": ["parking"]},
}
_UNMATCHED_IN_FILTER = [
    "traffic|fence",
    "amenity=parking",
    "amenity|amenity=parking_lot",
    "landuse",
]


@pytest.mark.parametrize(  # type: ignore
    "expected_output_features,count_subcategories,unmatched",
    [
        (None, True, []),
        (_FILTER_WITH_TRAFFIC, True, _UNMATCHED_IN_FILTER),
        (_FILTER_WITH_TRAFFIC, False, _UNMATCHED_IN_FILTER),
        (
            ["traffic|barrier=fence", "amenity|amenity=parking"],
            True,
            ["traffic > barrier > wall", *_UNMATCHED_IN_FILTER],
        ),
        # expected columns take all names below them
        (["traffic", "amenity"], False, ["landuse"]),
    ],
)
def test_measure_names_matching_no_expected_features_warn(
    expected_output_features: Optional[Union[list[str], "GroupedOsmTagsFilter"]],
    count_subcategories: bool,
    unmatched: list[str],
) -> None:
    """Test that names matching none of the expected output features warn, and only them."""
    measures: FeatureMeasures = {
        "traffic": {"barrier": {"fence": "length", "wall": "length"}},
        "traffic|fence": "count",  # the OSM key is missing
        "amenity=parking": "count",  # a key of the group, not a value
        "amenity|amenity=parking_lot": "count",
        "landuse": "area",
    }
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        MeasureEmbedder(
            expected_output_features,
            count_subcategories=count_subcategories,
            expected_output_measures=measures,
        )

    messages = [str(warning.message) for warning in record if warning.category is UserWarning]
    if unmatched:
        assert len(messages) == 1
        assert str(unmatched) in messages[0]
    else:
        assert not messages


def test_unknown_measure() -> None:
    """Test that a measure name other than count, length and area is rejected."""
    measures: Any = {"x": ["area", "volume"]}
    with pytest.raises(ValueError, match="volume"):
        MeasureEmbedder(expected_output_measures=measures)


@pytest.mark.parametrize("concatenate_vectors", [False, True])  # type: ignore
def test_contextual_measure_embedder(
    gdf_regions: gpd.GeoDataFrame, gdf_features: gpd.GeoDataFrame, concatenate_vectors: bool
) -> None:
    """Test that measures are averaged over neighbours like in the ContextualCountEmbedder."""
    joint = IntersectionJoiner().transform(gdf_regions, gdf_features)
    measures: Any = {"amenity": "count"}
    base = MeasureEmbedder(count_subcategories=False, expected_output_measures=measures).transform(
        gdf_regions, gdf_features, joint
    )
    assert list(base.columns) == ["leisure|area", "amenity|count"]
    # the three hexagons are all neighbours of each other
    neighbours_average = (base.sum() - base) / 2

    result = ContextualMeasureEmbedder(
        H3Neighbourhood(),
        neighbourhood_distance=1,
        concatenate_vectors=concatenate_vectors,
        expected_output_measures=measures,
    ).transform(gdf_regions, gdf_features, joint)

    if concatenate_vectors:
        expected = pd.concat([base.add_suffix("|0"), neighbours_average.add_suffix("|1")], axis=1)
    else:
        expected = base + neighbours_average / 4
    assert_frame_equal(result, expected, check_dtype=False)

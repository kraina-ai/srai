"""Test case generation for S2VecEmbedder."""

from pathlib import Path
from typing import Any

import geopandas as gpd
from s2.s2 import s2_to_geo_boundary
from shapely.geometry import Polygon

from srai.constants import REGIONS_INDEX, WGS84_CRS
from srai.loaders.osm_loaders import OSMPbfLoader


def generate_test_case(test_case: dict[str, Any]) -> None:
    """Download the inputs of a test case and write them with the expected result."""
    from tests.embedders.s2vec.test_embedder import fit_test_case

    tokens = test_case["root_regions_tokens"]
    geoms = [Polygon(s2_to_geo_boundary(token, geo_json_conformant=True)) for token in tokens]
    regions_gdf = gpd.GeoDataFrame(index=tokens, geometry=geoms, crs=WGS84_CRS)
    regions_gdf.index.name = REGIONS_INDEX
    features_gdf = OSMPbfLoader().load(regions_gdf, test_case["tags"])

    output_path = Path(__file__).parent / "test_files"
    name = test_case["test_case_name"]
    regions_gdf.to_parquet(output_path / f"{name}_regions.parquet")
    features_gdf.to_parquet(output_path / f"{name}_features.parquet", compression="gzip")

    # trained the same way test_embedder trains, from the files just written
    _, result_df, _, _ = fit_test_case(test_case)
    result_df.to_parquet(output_path / f"{name}_result.parquet")


if __name__ == "__main__":
    from constants import PREDEFINED_TEST_CASES

    for test_case in PREDEFINED_TEST_CASES:
        generate_test_case(test_case)

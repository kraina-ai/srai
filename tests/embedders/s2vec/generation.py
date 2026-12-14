"""Test case generation for S2VecEmbedder."""

import os
from pathlib import Path
from typing import Any, Optional

import geopandas as gpd
import torch
from pytorch_lightning import seed_everything
from s2.s2 import s2_to_geo_boundary
from shapely.geometry import Polygon

from srai.constants import REGIONS_INDEX, WGS84_CRS
from srai.loaders.osm_loaders import OSMPbfLoader
from srai.loaders.osm_loaders.filters import OsmTagsFilter


def generate_test_case(
    test_case_name: str,
    root_regions_tokens: list[str],
    seed: int,
    img_res: int,
    patch_res: int,
    num_heads: int,
    encoder_layers: int,
    decoder_layers: int,
    embedding_dim: int,
    decoder_dim: int,
    mask_ratio: float,
    tags: Optional[OsmTagsFilter] = None,
) -> None:
    """Generate test case for S2VecEmbedder."""
    seed_everything(seed, workers=True)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.use_deterministic_algorithms(True)

    if tags is None:
        tags = {"leisure": "park", "amenity": "restaurant"}

    geoms = [
        Polygon(s2_to_geo_boundary(token, geo_json_conformant=True))
        for token in root_regions_tokens
    ]
    regions_gdf = gpd.GeoDataFrame(index=root_regions_tokens, geometry=geoms, crs=WGS84_CRS)
    regions_gdf.index.name = REGIONS_INDEX

    loader = OSMPbfLoader()
    features_gdf = loader.load(regions_gdf, tags)

    # only inputs are stored: tests check invariants, trained outputs are not portable
    files_prefix = test_case_name

    output_path = Path(__file__).parent / "test_files"
    regions_gdf.to_parquet(
        output_path / f"{files_prefix}_regions.parquet",
    )
    features_gdf.to_parquet(output_path / f"{files_prefix}_features.parquet", compression="gzip")


def generate_expected_result(test_case: dict[str, Any]) -> None:
    """Write the expected result of a test case as test_embedder gets it."""
    from tests.embedders.s2vec.test_embedder import fit_test_case

    _, result_df, _, _ = fit_test_case(test_case)
    output_path = Path(__file__).parent / "test_files"
    result_df.to_parquet(output_path / f"{test_case['test_case_name']}_result.parquet")


if __name__ == "__main__":
    from constants import PREDEFINED_TEST_CASES

    for test_case in PREDEFINED_TEST_CASES:
        generate_test_case(**test_case)
        generate_expected_result(test_case)

"""
A5 neighbourhood.

This module contains the A5Neighbourhood class, that allows to get the neighbours of an A5 region.
"""

from typing import Optional

import a5
import geopandas as gpd

from srai.neighbourhoods import Neighbourhood


class A5Neighbourhood(Neighbourhood[str]):
    """
    A5 Neighbourhood.

    This class allows to get the neighbours of an A5 region. By default only cells sharing an edge
    are neighbours (5 per pentagon), like in the H3 `grid_disk` function.
    """

    def __init__(
        self,
        regions_gdf: Optional[gpd.GeoDataFrame] = None,
        include_center: bool = False,
        vertex_neighbours: bool = False,
    ) -> None:
        """
        Initializes the A5Neighbourhood.

        If a regions GeoDataFrame is provided, only the neighbours
        that are in the regions GeoDataFrame will be returned by the methods of this instance.
        NOTICE: If a region is a part of the k-th ring of a region
            and is included in the GeoDataFrame, it will be returned
            by get_neighbours_at_distance method with distance k
            even when there is no path of length k between the two regions.

        Args:
            regions_gdf (Optional[gpd.GeoDataFrame], optional): The regions that are being analyzed.
                The A5Neighbourhood will only look for neighbours among these regions.
                Defaults to None.
            include_center (bool): Whether to include the region itself in the neighbours.
                This is the default value used for all the methods of the class,
                unless overridden in the function call.
            vertex_neighbours (bool, optional): Whether cells sharing only a vertex are also
                neighbours (6 to 8 per pentagon in total). Defaults to False.

        Raises:
            ImportError: If pya5 runs on the pure-Python backend instead of the Rust one.
        """
        if a5.BACKEND != "rust":
            raise ImportError(
                f"A5Neighbourhood requires the Rust backend of pya5, got {a5.BACKEND!r}."
                " Install a pya5 platform wheel and unset A5_BACKEND=python."
            )
        super().__init__(include_center)
        self.vertex_neighbours = vertex_neighbours
        self._available_indices: Optional[set[str]] = None
        if regions_gdf is not None:
            self._available_indices = set(regions_gdf.index)

    def get_neighbours(self, index: str, include_center: Optional[bool] = None) -> set[str]:
        """
        Get the direct neighbours of an A5 region using its index.

        Args:
            index (str): A5 index of the region.
            include_center (Optional[bool]): Whether to include the region itself in the neighbours.
                If None, the value set in __init__ is used. Defaults to None.

        Returns:
            Set[str]: Indexes of the neighbours.
        """
        return self.get_neighbours_up_to_distance(index, 1, include_center)

    def get_neighbours_up_to_distance(
        self,
        index: str,
        distance: int,
        include_center: Optional[bool] = None,
        unchecked: bool = False,
    ) -> set[str]:
        """
        Get the neighbours of an A5 region up to a certain distance.

        Args:
            index (str): A5 index of the region.
            distance (int): Distance to the neighbours.
            include_center (Optional[bool]): Whether to include the region itself in the neighbours.
                If None, the value set in __init__ is used. Defaults to None.
            unchecked (bool): Whether to check if the neighbours are in the available indices.

        Returns:
            Set[str]: Indexes of the neighbours up to the given distance.
        """
        if distance < 0:
            return set()

        neighbours = self._grid_disk(index, distance)
        neighbours = self._handle_center(
            index, distance, neighbours, at_distance=False, include_center_override=include_center
        )
        if unchecked:
            return neighbours
        return self._select_available(neighbours)

    def get_neighbours_at_distance(
        self, index: str, distance: int, include_center: Optional[bool] = None
    ) -> set[str]:
        """
        Get the neighbours of an A5 region at a certain distance.

        Args:
            index (str): A5 index of the region.
            distance (int): Distance to the neighbours.
            include_center (Optional[bool]): Whether to include the region itself in the neighbours.
                If None, the value set in __init__ is used. Defaults to None.

        Returns:
            Set[str]: Indexes of the neighbours at the given distance.
        """
        if distance < 0:
            return set()

        neighbours = self._grid_disk(index, distance)
        if distance > 0:
            neighbours -= self._grid_disk(index, distance - 1)
        neighbours = self._handle_center(
            index, distance, neighbours, at_distance=True, include_center_override=include_center
        )
        return self._select_available(neighbours)

    def _grid_disk(self, index: str, distance: int) -> set[str]:
        grid_disk = a5.grid_disk_vertex if self.vertex_neighbours else a5.grid_disk
        cells: list[int] = a5.uncompact(grid_disk(a5.hex_to_u64(index), distance))
        return {a5.u64_to_hex(cell) for cell in cells}

    def _select_available(self, indices: set[str]) -> set[str]:
        if self._available_indices is None:
            return indices
        return indices.intersection(self._available_indices)

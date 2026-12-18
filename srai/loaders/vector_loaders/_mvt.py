"""
Mapbox vector tiles decoder.

Decodes vector tiles [1] with numpy and shapely only, without GDAL or a protobuf library: Python
reads the fields of tiles, layers and features, and the packed attributes and geometries of a
whole layer are decoded at once.

References:
    1. https://github.com/mapbox/vector-tile-spec/tree/master/2.1
"""

from collections.abc import Collection, Iterator
from typing import Any, Optional, Union

import numpy as np
import pandas as pd
import shapely
from shapely import GeometryType

POINT, LINESTRING, POLYGON = 1, 2, 3
_COMMAND_MOVE_TO, _COMMAND_CLOSE_PATH = 1, 7


def decode(
    tile: bytes,
    zoom: int,
    x: int,
    y: int,
    layers: Optional[Collection[str]] = None,
    attributes: Optional[Collection[str]] = None,
) -> pd.DataFrame:
    """
    Decode an uncompressed vector tile into its features, clipped to the tile.

    Args:
        tile (bytes): the tile.
        zoom (int): zoom level of the tile.
        x (int): x coordinate of the tile.
        y (int): y coordinate of the tile.
        layers (Collection[str], optional): layers to decode. Defaults to all.
        attributes (Collection[str], optional): attributes to keep. Defaults to all.

    Returns:
        pd.DataFrame: a row of each feature: its layer (`mvt_layer`), id (`mvt_id`), attributes
            and geometry (`geometry`, in EPSG:4326). Coordinates on the edges of tiles are equal
            in both tiles.
    """
    tables = [
        table
        for start, end in _submessages(tile, 0, len(tile), field=3)
        if (table := _decode_layer(tile, start, end, zoom, x, y, layers, attributes)) is not None
    ]
    if not tables:
        return pd.DataFrame(columns=["mvt_layer", "mvt_id", "geometry"])
    return pd.concat(tables, ignore_index=True)


def _decode_layer(
    tile: bytes,
    start: int,
    end: int,
    zoom: int,
    x: int,
    y: int,
    layers: Optional[Collection[str]],
    attributes: Optional[Collection[str]],
) -> Optional[pd.DataFrame]:
    name, extent = "", 4096
    keys: list[str] = []
    value_ranges: list[tuple[int, int]] = []
    features: list[tuple[int, int]] = []
    for field, value in _fields(tile, start, end):
        if field == 1:
            name = tile[value[0] : value[1]].decode()
            if layers is not None and name not in layers:
                return None
        elif field == 2:
            features.append(value)
        elif field == 3:
            keys.append(tile[value[0] : value[1]].decode())
        elif field == 4:
            value_ranges.append(value)
        elif field == 5:
            extent = value
    if not features:
        return None

    ids, types, tag_ranges, geometry_ranges = [], [], [], []
    for feature_start, feature_end in features:
        fid, kind = 0, 0
        tags = geometry = (feature_start, feature_start)
        for field, value in _fields(tile, feature_start, feature_end):
            if field == 1:
                fid = value
            elif field == 2:
                tags = value
            elif field == 3:
                kind = value
            elif field == 4:
                geometry = value
        ids.append(fid)
        types.append(kind)
        tag_ranges.append(tags)
        geometry_ranges.append(geometry)
    table = pd.DataFrame(
        {"mvt_layer": name, "mvt_id": np.array(ids, dtype=np.uint64).astype(np.int64)}
    )

    tags, tag_counts = _packed(tile, tag_ranges)
    if len(tags):
        feature = np.repeat(np.arange(len(features)), tag_counts // 2)
        key, value = tags[0::2], tags[1::2]
        wanted = [i for i, k in enumerate(keys) if attributes is None or k in attributes]
        mask = np.isin(key, wanted)
        if mask.any():
            values = np.array([_value(tile, *r) for r in value_ranges] + [None], dtype=object)
            long = pd.DataFrame(
                {
                    "feature": feature[mask],
                    "key": np.array(keys, dtype=object)[key[mask]],
                    "value": values[value[mask]],
                }
            )
            wide = long.drop_duplicates(["feature", "key"]).pivot(
                index="feature", columns="key", values="value"
            )
            table = table.join(wide)

    types_array = np.array(types)
    geometries = np.full(len(features), None, dtype=object)
    commands, counts = _packed(tile, geometry_ranges)
    offsets = np.r_[0, np.cumsum(counts)]
    for kind in (POINT, LINESTRING, POLYGON):
        selected = np.flatnonzero(types_array == kind)
        if len(selected):
            ints = commands[_ranges(offsets, selected)]
            geometries[selected] = _geometries(ints, counts[selected], kind)

    # clipped to the tile, without its buffer; points on its edges are kept
    is_point = types_array == POINT
    geometries[~is_point] = shapely.clip_by_rect(geometries[~is_point], 0, 0, extent, extent)
    geometries[is_point] = shapely.intersection(
        geometries[is_point], shapely.box(0, 0, extent, extent)
    )
    scale = extent * 2**zoom

    def to_lonlat(coordinates: np.ndarray) -> np.ndarray:
        # by pixels of the world, the same for a coordinate on the edge of two tiles
        world_x = (x * extent + coordinates[:, 0]) / scale
        world_y = (y * extent + coordinates[:, 1]) / scale
        latitude = np.degrees(np.arctan(np.sinh(np.pi * (1 - 2 * world_y))))
        return np.c_[world_x * 360 - 180, latitude]

    table["geometry"] = shapely.transform(geometries, to_lonlat)
    keep = ~(shapely.is_missing(geometries) | shapely.is_empty(geometries))
    return table[keep]


def _varint(buffer: bytes, position: int) -> tuple[int, int]:
    result = shift = 0
    while True:
        byte = buffer[position]
        position += 1
        result |= (byte & 0x7F) << shift
        if byte < 0x80:
            return result, position
        shift += 7


def _fields(buffer: bytes, start: int, end: int) -> Iterator[tuple[int, Any]]:
    """Yield fields of a message: ints of varints, (start, end) of others, bytes of fixed ones."""
    position = start
    while position < end:
        key, position = _varint(buffer, position)
        wire_type = key & 7
        value: Union[int, tuple[int, int], bytes]
        if wire_type == 0:
            value, position = _varint(buffer, position)
        elif wire_type == 2:
            length, position = _varint(buffer, position)
            value, position = (position, position + length), position + length
        elif wire_type == 1:
            value, position = buffer[position : position + 8], position + 8
        elif wire_type == 5:
            value, position = buffer[position : position + 4], position + 4
        else:
            raise ValueError(f"Unsupported protobuf wire type {wire_type}")
        yield key >> 3, value


def _submessages(buffer: bytes, start: int, end: int, field: int) -> Iterator[tuple[int, int]]:
    for number, value in _fields(buffer, start, end):
        if number == field:
            yield value


def _value(buffer: bytes, start: int, end: int) -> Any:
    for field, value in _fields(buffer, start, end):
        if field == 1:
            return buffer[value[0] : value[1]].decode()
        if field == 2:
            return float(np.frombuffer(value, "<f4")[0])
        if field == 3:
            return float(np.frombuffer(value, "<f8")[0])
        if field == 4:  # int64, two's complement
            return value - (1 << 64) if value >= 1 << 63 else value
        if field == 5:
            return value
        if field == 6:
            return (value >> 1) ^ -(value & 1)
        if field == 7:
            return bool(value)
    return None


def _packed(buffer: bytes, ranges: list[tuple[int, int]]) -> tuple[np.ndarray, np.ndarray]:
    """Decode packed varints of byte ranges at once: the values and their number in each range."""
    lengths = np.fromiter((end - start for start, end in ranges), np.int64, len(ranges))
    if not lengths.any():
        return np.zeros(0, np.int64), np.zeros(len(ranges), np.int64)
    starts = np.fromiter((start for start, _ in ranges), np.int64, len(ranges))
    data = np.frombuffer(buffer, np.uint8)[_ranges(starts, np.arange(len(ranges)), lengths)]
    last = data < 0x80
    ends = np.flatnonzero(last)
    firsts = np.r_[0, ends[:-1] + 1]
    shift = 7 * (np.arange(len(data)) - np.repeat(firsts, ends - firsts + 1))
    values = np.add.reduceat((data & 0x7F).astype(np.int64) << shift, firsts)
    counts = np.bincount(np.repeat(np.arange(len(ranges)), lengths)[last], minlength=len(ranges))
    return values, counts


def _ranges(
    offsets: np.ndarray, selected: np.ndarray, lengths: Optional[np.ndarray] = None
) -> np.ndarray:
    """Return indexes of ranges `offsets[i]:offsets[i + 1]` (or of `lengths[i]`) of selected i."""
    starts = offsets[selected]
    if lengths is None:
        lengths = offsets[selected + 1] - starts
    return np.repeat(starts - np.r_[0, np.cumsum(lengths)[:-1]], lengths) + np.arange(lengths.sum())


def _zigzag(values: np.ndarray) -> np.ndarray:
    return (values >> 1) ^ -(values & 1)


def _geometries(ints: np.ndarray, counts: np.ndarray, kind: int) -> np.ndarray:
    """Return geometries of features of one type from their concatenated command integers."""
    commands = ints.tolist()
    run_start, run_length, run_feature, run_move = [], [], [], []
    position = 0
    for feature, count in enumerate(counts.tolist()):  # only the command headers are walked
        end = position + count
        while position < end:
            command, repeat = commands[position] & 7, commands[position] >> 3
            position += 1
            if command == _COMMAND_CLOSE_PATH:
                continue
            run_start.append(position)
            run_length.append(repeat)
            run_feature.append(feature)
            run_move.append(command == _COMMAND_MOVE_TO)
            position += 2 * repeat
    starts, lengths = np.array(run_start, np.int64), np.array(run_length, np.int64)
    if not lengths.sum():
        return np.full(len(counts), None, dtype=object)
    features, moves = np.array(run_feature, np.int64), np.array(run_move, bool)
    within = np.arange(lengths.sum()) - np.repeat(np.cumsum(lengths) - lengths, lengths)
    index = np.repeat(starts, lengths) + 2 * within
    pair_feature = np.repeat(features, lengths)
    # the cursor moves on across parts of a feature and starts at 0 for each feature
    x, y = np.cumsum(_zigzag(ints[index])), np.cumsum(_zigzag(ints[index + 1]))
    firsts = np.r_[0, np.flatnonzero(np.diff(pair_feature)) + 1]
    repeats = np.diff(np.r_[firsts, len(x)])
    x -= np.repeat(np.r_[0, x[firsts[1:] - 1]], repeats)
    y -= np.repeat(np.r_[0, y[firsts[1:] - 1]], repeats)
    coordinates = np.c_[x, y].astype(float)
    n_features = len(counts)
    feature_offsets = np.r_[0, np.cumsum(np.bincount(pair_feature, minlength=n_features))]
    if kind == POINT:
        return shapely.from_ragged_array(GeometryType.MULTIPOINT, coordinates, (feature_offsets,))

    part_offsets = np.r_[np.flatnonzero(np.repeat(moves, lengths) & (within == 0)), len(x)]
    part_feature = pair_feature[part_offsets[:-1]]
    if kind == LINESTRING:
        parts = np.r_[0, np.cumsum(np.bincount(part_feature, minlength=n_features))]
        return shapely.from_ragged_array(
            GeometryType.MULTILINESTRING, coordinates, (part_offsets, parts)
        )

    # rings are closed; exterior rings have a positive area by the surveyor's formula (y down)
    ring_lengths = np.diff(part_offsets)
    closed = np.insert(coordinates, part_offsets[1:], coordinates[part_offsets[:-1]], axis=0)
    ring_offsets = np.r_[0, np.cumsum(ring_lengths + 1)]
    cx, cy = closed[:, 0], closed[:, 1]
    cross = cx[:-1] * cy[1:] - cx[1:] * cy[:-1]
    cross[ring_offsets[1:-1] - 1] = 0  # no segment between two rings
    area = np.add.reduceat(np.r_[cross, 0], ring_offsets[:-1]) / 2
    starts_feature = np.r_[True, part_feature[1:] != part_feature[:-1]]
    polygon_offsets = np.r_[np.flatnonzero((area > 0) | starts_feature), len(ring_lengths)]
    polygons = np.bincount(part_feature[polygon_offsets[:-1]], minlength=n_features)
    return shapely.from_ragged_array(
        GeometryType.MULTIPOLYGON,
        closed,
        (ring_offsets, polygon_offsets, np.r_[0, np.cumsum(polygons)]),
    )

"""Tests for the default channels of Loc2Vec."""

from typing import Union

from srai.loaders.osm_loaders.filters import LOC2VEC_CHANNEL_GEOMETRY, LOC2VEC_CHANNELS


def _values(values: Union[list[str], str, bool]) -> list[str]:
    if isinstance(values, bool):
        return ["*"]
    return [values] if isinstance(values, str) else values


def test_twelve_channels_with_geometry() -> None:
    """Test if there are 12 channels, as in Loc2Vec, each with a known way of drawing."""
    assert len(LOC2VEC_CHANNELS) == 12
    assert list(LOC2VEC_CHANNEL_GEOMETRY) == list(LOC2VEC_CHANNELS)
    assert set(LOC2VEC_CHANNEL_GEOMETRY.values()) <= {"line", "area", "area+line", "point"}


def test_no_tag_in_two_channels() -> None:
    """Test if no tag value sits in two channels, also through a whole key (`key: True`)."""
    seen: dict[tuple[str, str], str] = {}
    for channel, tags in LOC2VEC_CHANNELS.items():
        for key, values in tags.items():
            for value in _values(values):
                other = seen.setdefault((key, value), channel)
                assert other == channel, f"{key}={value} in {other} and {channel}"
    for key, value in seen:
        assert value == "*" or (key, "*") not in seen, f"{key}=* and {key}={value}"

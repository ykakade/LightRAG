"""GeoJSON through the public legacy dispatcher."""

import json

import pytest

from lightrag.parser.legacy.extractors import LegacyExtractionError, extract_text

pytestmark = pytest.mark.offline


def _extract(data):
    return extract_text(json.dumps(data).encode(), ".GeoJSON")


def test_feature_collection_preserves_order_and_property_types():
    data = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "id": 0,
                "properties": {"name": "Café", "open": False, "tags": ["park", "art"]},
                "geometry": {"type": "Point", "coordinates": [-83.7, 42.3, 260]},
            },
            {"type": "Feature", "properties": {"capacity": 0}, "geometry": None},
        ],
    }
    assert _extract(data) == (
        "Feature 1 (id: 0)\n"
        "Point: longitude -83.7, latitude 42.3, altitude 260\n"
        'name: Café\nopen: false\ntags: ["park", "art"]\n\n'
        "Feature 2\ncapacity: 0"
    )


def test_long_line_uses_computed_extent_instead_of_raw_vertices():
    data = {
        "type": "LineString",
        "bbox": [0, 0, 1, 1],
        "coordinates": [[i / 100, -i / 200] for i in range(10001)],
    }
    assert _extract(data) == (
        "LineString: 10001 positions, longitude 0.0 to 100.0, latitude -50.0 to 0.0"
    )


_RING = [[1, 2], [3, 5], [-2, 0], [1, 2]]


@pytest.mark.parametrize(
    "kind,coords",
    [
        ("MultiPoint", _RING),
        ("MultiLineString", [_RING]),
        ("Polygon", [_RING]),
        ("MultiPolygon", [[_RING]]),
    ],
)
def test_multi_geometry_bounds(kind, coords):
    assert _extract({"type": kind, "coordinates": coords}) == (
        f"{kind}: 4 positions, longitude -2 to 3, latitude 0 to 5"
    )


def test_nested_collection_with_null_properties():
    geometry = {
        "type": "GeometryCollection",
        "geometries": [
            {"type": "Point", "coordinates": [1, 2]},
            {
                "type": "GeometryCollection",
                "geometries": [
                    {"type": "LineString", "coordinates": [[3, 4], [-1, 5]]}
                ],
            },
        ],
    }
    assert _extract({"type": "Feature", "geometry": geometry, "properties": None}) == (
        "Feature 1\nGeometryCollection: 3 positions, longitude -1 to 3, latitude 2 to 5"
    )


@pytest.mark.parametrize(
    "raw",
    [
        b"not json",
        b"\xff",
        b"[]",
        b'{"type":"Other"}',
        b'{"type":"Point","coordinates":[true,2]}',
        b'{"type":"Point","coordinates":[1,1e500]}',
        b'{"type":"Point","coordinates":[1,NaN]}',
        b'{"type":"LineString","coordinates":[1,2]}',
        b'{"type":"Polygon","coordinates":[[[1,2],[2,3],[3,4],[4,5]]]}',
        b'{"type":"GeometryCollection","geometries":[null]}',
        b'{"type":"FeatureCollection","features":[{"type":"Point","coordinates":[1,2]}]}',
        b'{"type":"Feature","geometry":null,"properties":[]}',
        b'{"type":"Feature","geometry":null,"properties":null}',
        b'{"type":"FeatureCollection","features":[]}',
    ],
)
def test_invalid_or_empty_document_fails(raw):
    with pytest.raises(LegacyExtractionError, match="GeoJSON"):
        extract_text(raw, "geojson")


def test_plain_json_keeps_original_text():
    raw = '{"type":"Point","coordinates":[1,2]}'
    assert extract_text(raw.encode(), "json") == raw


def test_unpaired_surrogate_in_property_fails_before_storage():
    with pytest.raises(LegacyExtractionError, match="GeoJSON"):
        _extract(
            {"type": "Feature", "properties": {"name": "\ud800"}, "geometry": None}
        )

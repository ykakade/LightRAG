"""Render GeoJSON as one searchable paragraph per feature."""

from __future__ import annotations

import json
import math
from collections.abc import Iterator

# Each level contains an array of the next kind, down to individual positions.
_CHILD_KIND = {
    "MultiPoint": "Point",
    "LineString": "Point",
    "MultiLineString": "LineString",
    "Polygon": "ring",
    "ring": "Point",
    "MultiPolygon": "Polygon",
}


def _number(value: object) -> bool:
    return type(value) is int or (isinstance(value, float) and math.isfinite(value))


def _coordinates(kind: str, coords: object) -> Iterator[list]:
    if not isinstance(coords, list) or not coords:
        raise ValueError("expected a non-empty coordinate array")
    if kind == "Point":
        if len(coords) < 2 or not all(map(_number, coords)):
            raise ValueError("expected a finite longitude and latitude")
        yield coords
        return
    if kind == "LineString" and len(coords) < 2:
        raise ValueError("LineString requires at least two positions")
    if kind == "ring" and (len(coords) < 4 or coords[0] != coords[-1]):
        raise ValueError("expected a closed polygon ring of at least four positions")
    for child in coords:
        yield from _coordinates(_CHILD_KIND[kind], child)


def _geometry_kind(geometry: object) -> str:
    if not isinstance(geometry, dict):
        raise ValueError("expected a geometry object")
    kind = geometry.get("type")
    if (
        not isinstance(kind, str)
        or kind == "ring"
        or (kind not in _CHILD_KIND and kind not in ("Point", "GeometryCollection"))
    ):
        raise ValueError("unknown geometry type")
    return kind


def _positions(geometry: dict, kind: str) -> Iterator[list]:
    if kind == "GeometryCollection":
        children = geometry.get("geometries")
        if not isinstance(children, list) or not children:
            raise ValueError("expected a non-empty geometries array")
        for child in children:
            yield from _positions(child, _geometry_kind(child))
    else:
        yield from _coordinates(kind, geometry.get("coordinates"))


def _geometry_text(geometry: dict) -> str:
    kind = _geometry_kind(geometry)
    positions = _positions(geometry, kind)
    first = next(positions)
    if kind == "Point":
        text = f"Point: longitude {first[0]}, latitude {first[1]}"
        if len(first) >= 3:
            text += f", altitude {first[2]}"
        return text

    # Compute numeric ranges from the vertices, without trusting an optional
    # bounding box or copying the coordinate arrays into the document.
    xmin = xmax = first[0]
    ymin = ymax = first[1]
    count = 1
    for position in positions:
        x, y = position[:2]
        xmin, xmax = min(xmin, x), max(xmax, x)
        ymin, ymax = min(ymin, y), max(ymax, y)
        count += 1
    return (
        f"{kind}: {count} positions, longitude {xmin} to {xmax}, "
        f"latitude {ymin} to {ymax}"
    )


def _display(value: object) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def _feature_text(feature: object, index: int) -> str:
    if not isinstance(feature, dict) or feature.get("type") != "Feature":
        raise ValueError("expected a Feature object")
    if "geometry" not in feature or "properties" not in feature:
        raise ValueError("missing geometry or properties")
    heading = f"Feature {index}"
    if "id" in feature:
        identifier = feature["id"]
        if not isinstance(identifier, str) and not _number(identifier):
            raise ValueError("expected a string or numeric id")
        heading += f" (id: {identifier})"
    lines = [heading]
    if feature["geometry"] is not None:
        lines.append(_geometry_text(feature["geometry"]))
    properties = feature["properties"]
    if properties is not None:
        if not isinstance(properties, dict):
            raise ValueError("expected an object or null for properties")
        lines.extend(f"{key}: {_display(value)}" for key, value in properties.items())
    if len(lines) == 1 and "id" not in feature:
        raise ValueError("no geometry, properties or id")
    return "\n".join(lines)


def extract_geojson(file_bytes: bytes) -> str:
    """Extract a geometry, Feature or FeatureCollection in source order."""
    data = json.loads(file_bytes.decode("utf-8-sig"))
    if not isinstance(data, dict):
        raise ValueError("expected a GeoJSON object")
    if data.get("type") == "FeatureCollection":
        features = data.get("features")
        if not isinstance(features, list) or not features:
            raise ValueError("expected a non-empty features array")
    elif data.get("type") == "Feature":
        features = [data]
    else:
        return _geometry_text(data)

    paragraphs = []
    for index, feature in enumerate(features, 1):
        try:
            paragraphs.append(_feature_text(feature, index))
        except ValueError as exc:
            raise ValueError(f"feature {index}: {exc}") from exc
    text = "\n\n".join(paragraphs)
    # JSON escapes can encode lone surrogates that cannot be stored as UTF-8.
    text.encode("utf-8")
    return text

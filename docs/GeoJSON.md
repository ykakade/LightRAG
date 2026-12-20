# Ingesting GeoJSON

Upload a UTF-8 `.geojson` file or place it in the input directory and scan.
The default parser configuration routes it to the legacy engine. With custom
routing, enable `geojson:legacy` or use a filename such as
`parks.[legacy].geojson`. A `.json` file still goes through plain-text decoding.

For example, save this as `parks.geojson`.

```json
{
  "type": "Feature",
  "id": "P17",
  "properties": {"name": "Riverside Park", "accessible": true},
  "geometry": {"type": "Point", "coordinates": [-83.74, 42.29]}
}
```

The parser sends this text to the normal document chunker.

```text
Feature 1 (id: P17)
Point: longitude -83.74, latitude 42.29
name: Riverside Park
accessible: true
```

A FeatureCollection produces one paragraph per feature in file order, within
one document. Nested property values retain their JSON structure. A feature
with null geometry can still contribute properties or an ID. Standalone
geometries also work.

Points preserve longitude, latitude and optional altitude. Lines, polygons,
multi-geometries and geometry collections contribute their type, position
count and numeric longitude and latitude ranges. Counts include closing
vertices and holes. Ranges come from the coordinates, ignore supplied
`bbox` values and do not adjust for antimeridian crossings. The summary
cannot reconstruct the shape or answer spatial containment queries.

Empty collections, features with no usable fields, and malformed coordinate
structures fail the parse before any partial text is saved. Feature errors
identify the one-based feature number. The parser checks structure rather
than performing topology validation or coordinate reprojection.

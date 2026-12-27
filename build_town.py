#!/usr/bin/env python3
"""Build one Roundabout road file per town.

Usage, from this folder:
    python3 build_town.py --out towns 3553005 3548044 3520005

Each argument is a Statistics Canada census subdivision code (CSDUID).
Town outlines come from Statistics Canada's map service; roads come from the
public Overture Maps release on Amazon S3. No account or key is needed.

build_canada.py builds every town at once with the same code.

Set HTTPS_PROXY and SSL_CERT_FILE only if your network needs them.
"""
import argparse
import collections
import datetime
import hashlib
import json
import math
import os
import urllib.parse
import urllib.request

import numpy as np
import pyarrow.compute as pc
import pyarrow.dataset as ds
import shapely
from pyarrow import fs
from shapely.ops import substring

try:
    # Use the system's own list of trusted certificates, as a web browser does.
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    pass

BOUNDARY_YEAR = "2025"
BOUNDARY_URL = (
    "https://geo.statcan.gc.ca/geo_wa/rest/services/"
    f"{BOUNDARY_YEAR}/lcsd000a25s_e/MapServer/0/query"
)
BUCKET = "overturemaps-us-west-2/release"
CLASSES = ["living_street", "motorway", "primary", "residential",
           "secondary", "tertiary", "trunk", "unclassified"]
EDGE_METRES = 20.0      # roads this far outside the outline still belong
MIN_PIECE = 20.0        # shortest piece kept when a block leaves the town
ATTRIBUTION = (
    "Roads: (c) OpenStreetMap contributors, Overture Maps Foundation, "
    "available under the Open Database License. Boundaries: adapted from "
    "Statistics Canada, Census Subdivision Boundary File, "
    f"{BOUNDARY_YEAR}. This does not constitute an endorsement by Statistics "
    "Canada of this product."
)


def s3_filesystem():
    options = {"anonymous": True, "region": "us-west-2"}
    if os.environ.get("HTTPS_PROXY"):
        options["proxy_options"] = os.environ["HTTPS_PROXY"]
    if os.environ.get("SSL_CERT_FILE"):
        options["tls_ca_file_path"] = os.environ["SSL_CERT_FILE"]
    return fs.S3FileSystem(**options)


def latest_release(s3):
    entries = s3.get_file_info(fs.FileSelector(BUCKET))
    return max(entry.base_name for entry in entries)


def fetch_outline(csduid):
    query = urllib.parse.urlencode({
        "where": f"CSDUID='{csduid}'",
        "outFields": "CSDUID,CSDNAME,CSDTYPE,PRNAME",
        "outSR": 4326,
        "geometryPrecision": 6,
        "f": "geojson",
    })
    request = urllib.request.Request(
        f"{BOUNDARY_URL}?{query}",
        headers={"User-Agent": "roundabout-builder/1.0"},
    )
    with urllib.request.urlopen(request, timeout=180) as response:
        features = json.load(response)["features"]
    if not features:
        raise SystemExit(f"No census subdivision with code {csduid}")
    outline = shapely.union_all(
        [shapely.make_valid(shapely.geometry.shape(f["geometry"]))
         for f in features]
    )
    return features[0]["properties"], outline


COLUMNS = ["id", "geometry", "class", "names", "routes",
           "connectors", "access_restrictions"]


def fetch_segments(dataset, bounds):
    west, south, east, north = bounds
    wanted = (
        (pc.field("bbox", "xmin") < east)
        & (pc.field("bbox", "xmax") > west)
        & (pc.field("bbox", "ymin") < north)
        & (pc.field("bbox", "ymax") > south)
        & (pc.field("subtype") == "road")
        & pc.field("class").isin(CLASSES)
    )
    rows = dataset.to_table(columns=COLUMNS, filter=wanted).to_pylist()
    return [prepare(row) for row in rows if not is_closed(row)]


def is_closed(row):
    """True when the whole segment is closed to the public at all times."""
    return any(
        rule["access_type"] == "denied"
        and not rule.get("when")
        and not rule.get("between")
        for rule in (row["access_restrictions"] or [])
    )


def street_name(row):
    name = (row["names"] or {}).get("primary")
    if name:
        return name
    for route in row["routes"] or []:
        if route.get("ref"):
            return f"Highway {route['ref']}"
    return None


def one_way_parts(row):
    """The parts of a segment that may only be driven one way.

    Each is (start, end, direction), with start and end as fractions of the
    segment, and direction 1 for along its line and -1 for against it. A rule
    that holds only at some times, or for some vehicles, is left out.
    """
    parts = []
    for rule in (row["access_restrictions"] or []):
        when = rule.get("when") or {}
        conditions = {name: value for name, value in when.items() if value}
        heading = conditions.pop("heading", None)
        modes = conditions.pop("mode", None)
        if modes and not {"vehicle", "motor_vehicle", "car"} & set(modes):
            continue
        if rule["access_type"] != "denied" or heading is None or conditions:
            continue
        start, end = rule.get("between") or (0.0, 1.0)
        parts.append((start, end, 1 if heading == "backward" else -1))
    return parts


def direction_at(parts, position):
    """1 or -1 where only one direction is allowed, otherwise 0."""
    found = {direction for start, end, direction in parts
             if start <= position <= end}
    return found.pop() if len(found) == 1 else 0


def prepare(row):
    """Keep what block building needs from one Overture segment."""
    return {
        "id": row["id"],
        "geometry": row["geometry"],
        "class": row["class"],
        "name": street_name(row),
        "connectors": [(c["connector_id"], c["at"])
                       for c in row["connectors"] or []],
        "oneway": one_way_parts(row),
    }


class Projection:
    """Flat metres around a town, good enough at town scale."""

    def __init__(self, longitude, latitude):
        self.origin = (longitude, latitude)
        self.scale = (111320 * math.cos(math.radians(latitude)), 110950)

    def forward(self, geometry):
        return shapely.transform(
            geometry, lambda xy: (xy - self.origin) * self.scale)

    def inverse(self, geometry):
        return shapely.transform(
            geometry, lambda xy: xy / self.scale + self.origin)


def split_into_blocks(rows, projection, area):
    """Cut segments where they meet other roads, then trim to the town.

    Returns (name, class, points, direction) for each piece.
    """
    if not rows:
        return []
    geometries = projection.forward(
        shapely.from_wkb([row["geometry"] for row in rows]))
    inside = shapely.intersects(area, geometries)
    lines = [(row, line)
             for row, line, keep in zip(rows, geometries, inside) if keep]
    uses = collections.Counter(
        connector for row, _ in lines for connector, _ in row["connectors"])
    pieces = []
    for row, line in lines:
        cuts = sorted({0.0, 1.0} | {
            at for connector, at in row["connectors"] if uses[connector] > 1})
        for start, end in zip(cuts, cuts[1:]):
            direction = direction_at(row["oneway"], (start + end) / 2)
            part = substring(line, start, end, normalized=True)
            clipped = not area.contains(part)
            whole = part
            if clipped:
                part = area.intersection(part)
                minimum = MIN_PIECE
            else:
                minimum = 1.0
            for piece in getattr(part, "geoms", [part]):
                if piece.geom_type == "LineString" and piece.length >= minimum:
                    points = list(piece.coords)
                    # Clipping does not promise to keep the points' order.
                    if (clipped and direction
                            and whole.project(shapely.Point(points[0]))
                            > whole.project(shapely.Point(points[-1]))):
                        points.reverse()
                    pieces.append(
                        (row["name"], row["class"], points, direction))
    return pieces


def join_through_pieces(pieces):
    """Join two pieces of one street that meet where no other road does.

    A block then runs from intersection to intersection.
    """
    def key(point):
        return (round(point[0], 1), round(point[1], 1))

    ends = collections.defaultdict(set)
    for index, (_, _, points, _) in enumerate(pieces):
        ends[key(points[0])].add(index)
        ends[key(points[-1])].add(index)

    pieces = list(pieces)
    for node in list(ends):
        if len(ends[node]) != 2:
            continue
        first, second = sorted(ends[node])
        name_a, class_a, a, way_a = pieces[first]
        name_b, class_b, b, way_b = pieces[second]
        if name_a != name_b:
            continue
        # Turning a piece around turns its one-way direction around too.
        if key(a[0]) == node:
            a, way_a = a[::-1], -way_a
        if key(b[-1]) == node:
            b, way_b = b[::-1], -way_b
        if key(a[-1]) != node or key(b[0]) != node or way_a != way_b:
            continue
        far_a, far_b = key(a[0]), key(b[-1])
        if far_a == far_b:
            continue    # would close a loop on itself
        longer = class_a if len(a) >= len(b) else class_b
        pieces[first] = (name_a, longer, a + b[1:], way_a)
        pieces[second] = None
        ends[node].clear()
        ends[far_b].discard(second)
        ends[far_b].add(first)
    return [piece for piece in pieces if piece is not None]


def encode(coordinates):
    """[(lon, lat)] to [lat, lon, dlat, dlon, ...] in 1e-5 degrees."""
    points = [(round(lat * 1e5), round(lon * 1e5)) for lon, lat in coordinates]
    flat = list(points[0])
    for (lat1, lon1), (lat2, lon2) in zip(points, points[1:]):
        if (lat1, lon1) != (lat2, lon2):
            flat += [lat2 - lat1, lon2 - lon1]
    return flat


def outline_rings(outline, tolerance=0.0003):
    simple = outline.simplify(tolerance)
    rings = []
    for polygon in getattr(simple, "geoms", [simple]):
        if polygon.geom_type != "Polygon":
            continue
        for ring in [polygon.exterior, *polygon.interiors]:
            rings.append(encode(ring.coords))
    return rings


def metres(coordinates):
    """The length of [(lon, lat)], measured where each step is.

    A large district reaches too far north and south for one flat map.
    """
    lon, lat = np.asarray(coordinates, dtype=float).T
    middle = np.radians((lat[:-1] + lat[1:]) / 2)
    east = np.diff(lon) * (111412.84 * np.cos(middle)
                           - 93.5 * np.cos(3 * middle))
    north = np.diff(lat) * (111132.954 - 559.822 * np.cos(2 * middle)
                            + 1.175 * np.cos(4 * middle))
    return float(np.hypot(east, north).sum())


def road_file(town, outline, rows, release):
    """One town's road file, from its outline and prepared segments."""
    centre = outline.centroid
    projection = Projection(centre.x, centre.y)
    area = projection.forward(outline).buffer(EDGE_METRES)
    shapely.prepare(area)
    pieces = join_through_pieces(split_into_blocks(rows, projection, area))

    streets, blocks, seen = {}, [], set()
    total = weight = east = north = 0.0
    for name, road_class, coordinates, direction in pieces:
        line = shapely.linestrings(coordinates).simplify(2.0)
        positions = projection.inverse(line).coords
        points = encode(positions)
        if len(points) < 4:
            continue
        block_id = hashlib.sha1(
            json.dumps(points).encode()).hexdigest()[:12]
        if block_id in seen:
            continue
        seen.add(block_id)
        length = metres(positions)
        total += length
        lon, lat = positions[len(positions) // 2]
        weight, east, north = (
            weight + length, east + lon * length, north + lat * length)
        block = {
            "id": block_id,
            "street": None if name is None
            else streets.setdefault(name, len(streets)),
            "class": CLASSES.index(road_class),
            "length": round(length, 1),
            "points": points,
        }
        if direction:
            block["oneway"] = direction
        blocks.append(block)

    west, south, east_edge, north_edge = outline.bounds
    # The app measures from the centre, so put it where the roads are. A road
    # along the edge can sit just outside the outline, so stay within it.
    middle = ((north / weight, east / weight) if weight
              else (centre.y, centre.x))
    middle = (min(max(middle[0], south), north_edge),
              min(max(middle[1], west), east_edge))
    return {
        "format": 1,
        "town": {
            "id": town["CSDUID"],
            "name": town["CSDNAME"],
            "type": town["CSDTYPE"],
            "province": town["PRNAME"],
        },
        "release": release,
        "boundaryYear": BOUNDARY_YEAR,
        "built": datetime.date.today().isoformat(),
        "attribution": ATTRIBUTION,
        "center": [round(middle[0], 5), round(middle[1], 5)],
        "bounds": [round(v, 5)
                   for v in (south, west, north_edge, east_edge)],
        "totalLength": round(total),
        "classes": CLASSES,
        "streets": list(streets),
        "outline": outline_rings(outline),
        "blocks": blocks,
    }


def build(csduid, dataset, release, out_dir):
    town, outline = fetch_outline(csduid)
    centre = outline.centroid
    projection = Projection(centre.x, centre.y)
    area = projection.forward(outline).buffer(EDGE_METRES)
    rows = fetch_segments(dataset, projection.inverse(area).bounds)
    result = road_file(town, outline, rows, release)
    path = os.path.join(out_dir, f"{csduid}.json")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(result, handle, separators=(",", ":"), ensure_ascii=False)
    return {
        "id": town["CSDUID"],
        "name": town["CSDNAME"],
        "province": town["PRNAME"],
        "file": f"{csduid}.json",
        "release": release,
        "bounds": result["bounds"],
        "blocks": len(result["blocks"]),
        "streets": len(result["streets"]),
        "totalLength": result["totalLength"],
        "bytes": os.path.getsize(path),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("csduid", nargs="+")
    parser.add_argument("--out", default="towns")
    parser.add_argument("--release", help="Overture release, default newest")
    arguments = parser.parse_args()

    s3 = s3_filesystem()
    release = arguments.release or latest_release(s3)
    dataset = ds.dataset(
        f"{BUCKET}/{release}/theme=transportation/type=segment",
        filesystem=s3, format="parquet")
    os.makedirs(arguments.out, exist_ok=True)

    index_path = os.path.join(arguments.out, "index.json")
    index = {}
    if os.path.exists(index_path):
        with open(index_path, encoding="utf-8") as handle:
            index = {t["id"]: t for t in json.load(handle)["towns"]}
    for csduid in arguments.csduid:
        entry = build(csduid, dataset, release, arguments.out)
        index[entry["id"]] = entry
        print(entry, flush=True)
    with open(index_path, "w", encoding="utf-8") as handle:
        json.dump({"towns": list(index.values())}, handle,
                  indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()

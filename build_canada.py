#!/usr/bin/env python3
"""Build road files for every place in Canada, ready to publish.

Usage, from this folder:
    python3 build_canada.py --work ~/roads/work --out ~/roads/out

It runs three steps, and each can be run again on its own with --step:

    outlines  every census subdivision, from Statistics Canada
    roads     the roads of Canada from Overture Maps, kept in small squares
    build     one road file per place, and the list of places

A step that stopped half way carries on where it was. The result in --out is
what publish.py uploads; read_listing in publish.py reads it back.
"""
import argparse
import collections
import datetime
import functools
import gzip
import hashlib
import json
import math
import os
import shutil
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import shapely

import build_town

WEST, SOUTH, EAST, NORTH = -142.0, 41.0, -50.0, 90.0
CELL = 0.1          # degrees, the grid that says where Canada is
TILE = 2.0          # degrees, the squares the roads are kept in
PAGE = 200          # outlines asked for at once
LIST_SIMPLIFY = 0.0005      # degrees, about 50 m, for the list of places
SIMPLIFY_ABOVE = 50_000     # corners, past which an outline is slow to use
SOURCE_COLUMNS = build_town.COLUMNS + ["subtype", "bbox"]

# What a road file may hold, as the app checks it. See RoadFile.swift.
MOST_METRES = 50_000_000


def log(message):
    print(message, flush=True)


# Outlines

def fetch_json(parameters, attempts=4):
    url = f"{build_town.BOUNDARY_URL}?{urllib.parse.urlencode(parameters)}"
    request = urllib.request.Request(
        url, headers={"User-Agent": "roundabout-builder/1.0"})
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(request, timeout=300) as response:
                result = json.load(response)
            if "error" not in result:
                return result
            problem = result["error"]
        except OSError as error:
            problem = error
        if attempt + 1 < attempts:
            time.sleep(10 * (attempt + 1))
    raise SystemExit(f"Statistics Canada did not answer: {problem}")


def fetch_outlines(work):
    path = os.path.join(work, "outlines.jsonl")
    if os.path.exists(path):
        return
    features, offset = [], 0
    while True:
        page = fetch_json({
            "where": "1=1",
            "outFields": "CSDUID,CSDNAME,CSDTYPE,PRNAME,CDNAME",
            "outSR": 4326,
            "geometryPrecision": 6,
            "orderByFields": "CSDUID",
            "resultOffset": offset,
            "resultRecordCount": PAGE,
            "f": "geojson",
        })["features"]
        if not page:
            break
        features += page
        offset += len(page)
        log(f"outlines: {offset}")
    with open(path + ".part", "w", encoding="utf-8") as handle:
        for feature in features:
            handle.write(json.dumps(feature, ensure_ascii=False) + "\n")
    os.replace(path + ".part", path)


def read_places(work):
    """{code: (properties, outline)} for every census subdivision."""
    properties, parts = {}, collections.defaultdict(list)
    with open(os.path.join(work, "outlines.jsonl"), encoding="utf-8") as handle:
        for line in handle:
            feature = json.loads(line)
            code = feature["properties"]["CSDUID"]
            properties[code] = feature["properties"]
            shape = shapely.geometry.shape(feature["geometry"])
            parts[code].append(shapely.make_valid(shape))
    return {code: (properties[code], shapely.union_all(parts[code]))
            for code in sorted(parts)}


# Where Canada is

def columns_and_rows():
    return (int(round((EAST - WEST) / CELL)),
            int(round((NORTH - SOUTH) / CELL)))


def canada_mask(outlines):
    """A grid that is true in every cell near some place."""
    width, height = columns_and_rows()
    mask = np.zeros((height, width), dtype=bool)
    for outline in outlines:
        for part in getattr(outline, "geoms", [outline]):
            if part.geom_type != "Polygon":
                continue
            west, south, east, north = part.bounds
            x0, x1 = (min(width - 1, max(0, int((x - WEST) / CELL)))
                      for x in (west, east))
            y0, y1 = (min(height - 1, max(0, int((y - SOUTH) / CELL)))
                      for y in (south, north))
            if x0 == x1 and y0 == y1:
                mask[y0, x0] = True
                continue
            xs, ys = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1))
            todo = ~mask[ys, xs]
            if not todo.any():
                continue
            xs, ys = xs[todo], ys[todo]
            boxes = shapely.box(WEST + xs * CELL, SOUTH + ys * CELL,
                                WEST + (xs + 1) * CELL,
                                SOUTH + (ys + 1) * CELL)
            shapely.prepare(part)
            hit = shapely.intersects(part, boxes)
            mask[ys[hit], xs[hit]] = True
    # One more cell all around, for roads just outside an outline.
    grown = mask.copy()
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            grown |= np.roll(np.roll(mask, dy, axis=0), dx, axis=1)
    return grown


class Area:
    """Answers quickly whether a box touches the mask."""

    def __init__(self, mask):
        self.sums = np.zeros(
            (mask.shape[0] + 1, mask.shape[1] + 1), dtype=np.int64)
        self.sums[1:, 1:] = mask.cumsum(0).cumsum(1)

    def touches(self, west, south, east, north):
        """Takes numbers or arrays of numbers."""
        height, width = self.sums.shape[0] - 1, self.sums.shape[1] - 1
        west, south, east, north = map(np.asarray, (west, south, east, north))
        outside = ((east < WEST) | (west > EAST)
                   | (north < SOUTH) | (south > NORTH))
        x0 = np.clip(((west - WEST) // CELL).astype(int), 0, width - 1)
        x1 = np.clip(((east - WEST) // CELL).astype(int), 0, width - 1)
        y0 = np.clip(((south - SOUTH) // CELL).astype(int), 0, height - 1)
        y1 = np.clip(((north - SOUTH) // CELL).astype(int), 0, height - 1)
        s = self.sums
        count = (s[y1 + 1, x1 + 1] - s[y0, x1 + 1]
                 - s[y1 + 1, x0] + s[y0, x0])
        return (count > 0) & ~outside


# Roads

def tiles_of(west, south, east, north):
    return [(x, y)
            for x in range(math.floor(west / TILE),
                           math.floor(east / TILE) + 1)
            for y in range(math.floor(south / TILE),
                           math.floor(north / TILE) + 1)]


def row_groups(release, area, mask_path):
    """The parts of the Overture files that may hold roads of Canada."""
    s3 = build_town.s3_filesystem()
    base = (f"{build_town.BUCKET}/{release}"
            "/theme=transportation/type=segment")
    selector = build_town.fs.FileSelector(base)
    paths = sorted(f.path for f in s3.get_file_info(selector))

    def groups(path):
        with s3.open_input_file(path) as handle:
            metadata = pq.ParquetFile(handle).metadata
        found = []
        for index in range(metadata.num_row_groups):
            group = metadata.row_group(index)
            box = {}
            for number in range(group.num_columns):
                column = group.column(number)
                name = column.path_in_schema
                if name.startswith("bbox."):
                    box[name[5:]] = column.statistics
            if area.touches(box["xmin"].min, box["ymin"].min,
                            box["xmax"].max, box["ymax"].max):
                found.append((path, index))
        return found

    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(16) as pool:
        return [group for found in pool.map(groups, paths) for group in found]


@functools.lru_cache(maxsize=None)
def worker_area(mask_path):
    return Area(np.load(mask_path))


@functools.lru_cache(maxsize=4)
def worker_file(path):
    return pq.ParquetFile(build_town.s3_filesystem().open_input_file(path))


TILE_SCHEMA = pa.schema([
    ("id", pa.string()),
    ("geometry", pa.binary()),
    ("class", pa.string()),
    ("name", pa.string()),
    ("connectors", pa.list_(pa.struct(
        [("id", pa.string()), ("at", pa.float64())]))),
    ("oneway", pa.list_(pa.struct(
        [("start", pa.float64()), ("end", pa.float64()),
         ("direction", pa.int8())]))),
    ("xmin", pa.float32()), ("ymin", pa.float32()),
    ("xmax", pa.float32()), ("ymax", pa.float32()),
])


def extract_group(job):
    """Copy the roads of Canada out of one row group, sorted into squares."""
    number, path, index, roads_folder, mask_path, also = job
    done = os.path.join(roads_folder, "done", f"{number}")
    if os.path.exists(done):
        with open(done) as handle:
            return int(handle.read())
    for attempt in range(4):
        try:
            table = worker_file(path).read_row_group(
                index, columns=SOURCE_COLUMNS)
            break
        except OSError:
            worker_file.cache_clear()
            if attempt == 3:
                raise
            time.sleep(10 * (attempt + 1))
    table = table.filter(pc.equal(table["subtype"], "road"))
    box = table["bbox"].combine_chunks()
    west, south, east, north = (
        box.field(name).to_numpy(zero_copy_only=False)
        for name in ("xmin", "ymin", "xmax", "ymax"))
    if also:
        # Every road in one box, whatever its class, to look into a road that
        # is missing from a road file.
        near = ((east > also[0]) & (west < also[2])
                & (north > also[1]) & (south < also[3]))
        if near.any():
            folder = os.path.join(roads_folder, "near")
            os.makedirs(folder, exist_ok=True)
            pq.write_table(table.filter(pa.array(near)),
                           os.path.join(folder, f"{number}.parquet"))
    keep = worker_area(mask_path).touches(west, south, east, north)
    keep &= pc.is_in(table["class"],
                     value_set=pa.array(build_town.CLASSES)
                     ).to_numpy(zero_copy_only=False)
    rows = table.filter(pa.array(keep)).to_pylist()

    squares = collections.defaultdict(list)
    count = 0
    for row in rows:
        if build_town.is_closed(row):
            continue
        prepared = build_town.prepare(row)
        box = row["bbox"]
        prepared["connectors"] = [
            {"id": i, "at": at} for i, at in prepared["connectors"]]
        prepared["oneway"] = [
            {"start": a, "end": b, "direction": d}
            for a, b, d in prepared["oneway"]]
        prepared.update(box)
        count += 1
        for square in tiles_of(box["xmin"], box["ymin"],
                               box["xmax"], box["ymax"]):
            squares[square].append(prepared)
    for (x, y), found in squares.items():
        folder = os.path.join(roads_folder, f"{x}_{y}")
        os.makedirs(folder, exist_ok=True)
        pq.write_table(pa.Table.from_pylist(found, schema=TILE_SCHEMA),
                       os.path.join(folder, f"{number}.parquet"),
                       compression="zstd")
    with open(done, "w") as handle:
        handle.write(str(count))
    return count


def fetch_roads(work, release, workers, also):
    s3 = build_town.s3_filesystem()
    release = release or build_town.latest_release(s3)
    roads_folder = os.path.join(work, "roads")
    stamp = os.path.join(roads_folder, "release")
    if os.path.exists(stamp):
        with open(stamp) as handle:
            if handle.read() != release:
                log(f"roads: replacing an older release with {release}")
                shutil.rmtree(roads_folder)
    os.makedirs(os.path.join(roads_folder, "done"), exist_ok=True)
    with open(stamp, "w") as handle:
        handle.write(release)

    groups_path = os.path.join(roads_folder, "groups.json")
    mask_path = os.path.join(roads_folder, "mask.npy")
    if not os.path.exists(groups_path):
        mask = canada_mask(o for _, o in read_places(work).values())
        np.save(mask_path, mask)
        groups = row_groups(release, Area(mask), mask_path)
        with open(groups_path, "w") as handle:
            json.dump(groups, handle)
    with open(groups_path) as handle:
        groups = json.load(handle)
    log(f"roads: {len(groups)} row groups to read from {release}")

    jobs = [(number, path, index, roads_folder, mask_path, also)
            for number, (path, index) in enumerate(groups)]
    total = 0
    with ProcessPoolExecutor(workers) as pool:
        futures = [pool.submit(extract_group, job) for job in jobs]
        for finished, future in enumerate(as_completed(futures), start=1):
            total += future.result()
            if finished % 50 == 0 or finished == len(jobs):
                log(f"roads: {finished}/{len(jobs)} groups, {total} segments")


# Road files

@functools.lru_cache(maxsize=16)
def load_square(folder):
    """The roads of one square, or None if there are none."""
    if not os.path.isdir(folder):
        return None
    files = sorted(os.path.join(folder, name) for name in os.listdir(folder))
    return pa.concat_tables(pq.read_table(path) for path in files)


def rows_within(roads_folder, west, south, east, north):
    """The prepared segments whose boxes touch a box."""
    seen, rows = set(), []
    for x, y in tiles_of(west, south, east, north):
        table = load_square(os.path.join(roads_folder, f"{x}_{y}"))
        if table is None:
            continue
        wanted = pc.and_(
            pc.and_(pc.less(table["xmin"], east),
                    pc.greater(table["xmax"], west)),
            pc.and_(pc.less(table["ymin"], north),
                    pc.greater(table["ymax"], south)))
        for row in table.filter(wanted).to_pylist():
            if row["id"] in seen:
                continue
            seen.add(row["id"])
            row["connectors"] = [
                (c["id"], c["at"]) for c in row["connectors"]]
            row["oneway"] = [
                (p["start"], p["end"], p["direction"]) for p in row["oneway"]]
            rows.append(row)
    # The same order whatever way the files were read, so a rebuild of the
    # same release gives the same road file.
    rows.sort(key=lambda row: row["id"])
    return rows


def compact(value):
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False)


def version_of(road_file):
    """Changes when anything the app uses changes, and not just the date."""
    content = [road_file[key] for key in
               ("town", "center", "bounds", "classes", "streets",
                "outline", "blocks")]
    return hashlib.sha256(compact(content).encode()).hexdigest()[:16]


def check_road_file(road_file):
    """The rules of RoadFile.swift, so no file the app refuses is made."""
    code = road_file["town"]["id"]
    south, west, north, east = road_file["bounds"]
    latitude, longitude = road_file["center"]
    assert code.isascii() and code.isalnum(), f"{code}: bad code"
    assert -90 <= south <= latitude <= north <= 90, f"{code}: bad bounds"
    assert -180 <= west <= longitude <= east <= 180, f"{code}: bad bounds"
    ids = [block["id"] for block in road_file["blocks"]]
    assert len(set(ids)) == len(ids), f"{code}: two blocks share an id"
    length = 0
    for block in road_file["blocks"]:
        length += block["length"]
        lat = lon = 0
        for i in range(0, len(block["points"]), 2):
            lat += block["points"][i]
            lon += block["points"][i + 1]
            assert (south - 0.1 <= lat / 1e5 <= north + 0.1
                    and west - 0.1 <= lon / 1e5 <= east + 0.1), (
                f"{code}: a road far outside the town")
    assert length < MOST_METRES, f"{code}: too much road"


def write_compressed(path, text):
    data = gzip.compress(text.encode(), 9, mtime=0)
    with open(path + ".part", "wb") as handle:
        handle.write(data)
    os.replace(path + ".part", path)
    return len(data)


def list_outline(outline):
    """A light outline for the list of places, without specks of islands."""
    simple = outline.simplify(LIST_SIMPLIFY)
    parts = [p for p in getattr(simple, "geoms", [simple])
             if p.geom_type == "Polygon" and not p.is_empty]
    if not parts:
        parts = [p for p in getattr(outline, "geoms", [outline])
                 if p.geom_type == "Polygon"]
    largest = max(p.area for p in parts)
    rings = []
    for part in parts:
        if part.area < min(2e-5, largest):
            continue
        for ring in [part.exterior, *part.interiors]:
            rings.append(build_town.encode(ring.coords))
    return rings


def build_place(job):
    """Build one road file and return its entry in the list of places."""
    properties, wkb, work, out, release = job
    outline = shapely.from_wkb(wkb)
    if shapely.get_num_coordinates(outline) > SIMPLIFY_ABOVE:
        outline = shapely.make_valid(outline.simplify(0.00005))
    code = properties["CSDUID"]
    # A little wider than the outline, for roads that run along its edge.
    west, south, east, north = outline.bounds
    spare = build_town.EDGE_METRES / 40_000
    rows = rows_within(os.path.join(work, "roads"), west - spare,
                       south - spare, east + spare, north + spare)
    road_file = build_town.road_file(properties, outline, rows, release)
    version = version_of(road_file)
    road_file["version"] = version
    entry = {
        "id": code,
        "name": properties["CSDNAME"],
        "type": properties["CSDTYPE"],
        "province": properties["PRNAME"],
        "region": properties["CDNAME"],
        "bounds": road_file["bounds"],
        "length": road_file["totalLength"],
        "blocks": len(road_file["blocks"]),
        "version": version,
        "file": None,
        "bytes": 0,
        "outline": list_outline(outline),
    }
    if road_file["blocks"]:
        check_road_file(road_file)
        entry["file"] = f"towns/{code}-{version}.json.gz"
        path = os.path.join(out, entry["file"])
        entry["bytes"] = write_compressed(path, compact(road_file))
    return entry


def neighbours(places):
    """{code: codes of the places that touch it}."""
    codes = list(places)
    outlines = [places[code][1].simplify(0.001) for code in codes]
    tree = shapely.STRtree(outlines)
    pairs = tree.query(outlines, predicate="dwithin", distance=0.002)
    found = collections.defaultdict(list)
    for first, second in zip(*pairs):
        if first != second:
            found[codes[first]].append(codes[second])
    return {code: sorted(found[code]) for code in codes}


def build_all(work, out, workers, only):
    with open(os.path.join(work, "roads", "release")) as handle:
        release = handle.read()
    places = read_places(work)
    if only:
        places = {code: places[code] for code in only}
    shutil.rmtree(out, ignore_errors=True)
    for folder in ("towns", "places"):
        os.makedirs(os.path.join(out, folder))

    # Neighbours one after another share squares of roads already loaded.
    def position(code):
        centre = places[code][1].representative_point()
        return (math.floor(centre.x / TILE), math.floor(centre.y / TILE), code)

    jobs = [(places[code][0], shapely.to_wkb(places[code][1]),
             work, out, release) for code in sorted(places, key=position)]
    entries, failed = [], []
    with ProcessPoolExecutor(workers) as pool:
        futures = {pool.submit(build_place, job): job[0]["CSDUID"]
                   for job in jobs}
        for finished, future in enumerate(as_completed(futures), start=1):
            try:
                entries.append(future.result())
            except Exception as error:
                failed.append(f"{futures[future]}: {error!r}")
                log(f"build: FAILED {failed[-1]}")
            if finished % 500 == 0 or finished == len(jobs):
                log(f"build: {finished}/{len(jobs)} places")
    if failed:
        raise SystemExit(f"{len(failed)} places could not be built")

    touching = neighbours(places)
    entries.sort(key=lambda entry: entry["id"])
    for entry in entries:
        entry["neighbours"] = touching[entry["id"]]
    write_list(out, {
        "format": 1,
        "release": release,
        "boundaryYear": build_town.BOUNDARY_YEAR,
        "attribution": build_town.ATTRIBUTION,
        "places": entries,
    })
    log(f"build: {sum(1 for e in entries if e['file'])} road files, "
        f"{sum(e['blocks'] for e in entries)} blocks, "
        f"{sum(e['length'] for e in entries) / 1000:,.0f} km, "
        f"{sum(e['bytes'] for e in entries) / 1e6:.1f} MB compressed")


def write_list(out, listing):
    """Write the list of places, and index.json, which points at it."""
    text = compact(listing)
    name = hashlib.sha256(text.encode()).hexdigest()[:16]
    path = f"places/{name}.json.gz"
    write_compressed(os.path.join(out, path), text)
    index = {
        "format": 2,
        "release": listing["release"],
        "built": datetime.date.today().isoformat(),
        "places": path,
    }
    with open(os.path.join(out, "index.json"), "w") as handle:
        handle.write(compact(index))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--work", required=True,
                        help="folder for downloaded data")
    parser.add_argument("--out", required=True,
                        help="folder to publish; it is emptied first")
    parser.add_argument("--step", choices=["outlines", "roads", "build"],
                        action="append", help="default: all of them")
    parser.add_argument("--release", help="Overture release, default newest")
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--only", nargs="+", metavar="CSDUID",
                        help="build only these places, to try something out")
    parser.add_argument("--keep-all-near", type=float, nargs=4,
                        metavar=("WEST", "SOUTH", "EAST", "NORTH"),
                        help="also keep every road in this box, to look into")
    arguments = parser.parse_args()
    steps = arguments.step or ["outlines", "roads", "build"]
    os.makedirs(arguments.work, exist_ok=True)

    for step in steps:
        began = time.time()
        if step == "outlines":
            fetch_outlines(arguments.work)
        elif step == "roads":
            fetch_roads(arguments.work, arguments.release,
                        arguments.workers, arguments.keep_all_near)
        else:
            build_all(arguments.work, arguments.out,
                      arguments.workers, arguments.only)
        log(f"{step}: took {time.time() - began:.0f} s")


if __name__ == "__main__":
    sys.exit(main())

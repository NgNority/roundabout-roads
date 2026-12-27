#!/usr/bin/env python3
"""Check a build of road files against the published one, then publish it.

Usage, from this folder:
    python3 publish.py ~/roads/out ~/roads/public
    python3 publish.py ~/roads/out s3://roundabout-roads \
        --endpoint-url https://ACCOUNT_ID.r2.cloudflarestorage.com

    python3 publish.py ~/roads/out ~/roads/site \
        --published-at https://example.github.io/roads

The last form is for hosts that replace the whole site at once, such as GitHub
Pages. It fills an empty folder with the published files that the new build no
longer has, so that phones with last month's list still find them.

The destination is a folder, or a bucket on anything that speaks the S3 API,
such as Cloudflare R2 or AWS S3. Keys come from the usual AWS_ACCESS_KEY_ID and
AWS_SECRET_ACCESS_KEY variables.

A build that looks wrong is not published. A place whose roads changed far more
than a month of map edits would explain is held at its published version, and
the program ends with status 3 to draw attention to it.
"""
import argparse
import gzip
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import shapely

import build_canada

HELD = 3            # exit status when some places were held back
CACHE_FOREVER = "public, max-age=31536000, immutable"
CACHE_BRIEFLY = "public, max-age=300"
# The only names build_canada.py gives files. A listing that names anything
# else, built or published, is not followed.
PLACES_NAME = re.compile(r"places/[0-9a-f]{16}\.json\.gz")
ROAD_NAME = re.compile(r"towns/[A-Za-z0-9]+-[0-9a-f]{16}\.json\.gz")


class Folder:
    def __init__(self, path):
        self.path = path

    def locate(self, key):
        """The file for a key, which may not lead out of the folder."""
        root = os.path.realpath(self.path)
        path = os.path.realpath(os.path.join(root, key))
        if not path.startswith(root + os.sep):
            raise SystemExit(f"{key!r} is outside {self.path}")
        return path

    def get(self, key):
        try:
            with open(self.locate(key), "rb") as handle:
                return handle.read()
        except FileNotFoundError:
            return None

    def has(self, key):
        return os.path.exists(self.locate(key))

    def put(self, key, data):
        path = self.locate(key)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path + ".part", "wb") as handle:
            handle.write(data)
        os.replace(path + ".part", path)


class Bucket:
    def __init__(self, name, prefix, endpoint_url, client=None):
        if client is None:
            import boto3
            from botocore.config import Config
            client = boto3.client(
                "s3", endpoint_url=endpoint_url,
                # R2 has one region, which it calls "auto".
                region_name="auto" if endpoint_url else None,
                config=Config(
                    max_pool_connections=32,
                    retries={"max_attempts": 5, "mode": "standard"},
                    # Not every S3-compatible host takes the extra checksums.
                    request_checksum_calculation="when_required",
                    response_checksum_validation="when_required"))
        self.client, self.name, self.prefix = client, name, prefix

    def get(self, key):
        try:
            found = self.client.get_object(
                Bucket=self.name, Key=self.prefix + key)
        except self.client.exceptions.NoSuchKey:
            return None
        return found["Body"].read()

    def has(self, key):
        found = self.client.list_objects_v2(
            Bucket=self.name, Prefix=self.prefix + key, MaxKeys=1)
        return found.get("KeyCount", 0) > 0

    def put(self, key, data):
        extra = {"ContentType": "application/json"}
        if key.endswith(".gz"):
            # So that phones unpack it on the way in.
            extra["ContentEncoding"] = "gzip"
        extra["CacheControl"] = (
            CACHE_BRIEFLY if key == "index.json" else CACHE_FOREVER)
        self.client.put_object(
            Bucket=self.name, Key=self.prefix + key, Body=data, **extra)


class Site:
    """A published site, which can only be read."""

    def __init__(self, address):
        if not address.startswith("https://"):
            raise SystemExit("The published site must have an https address")
        self.address = address.rstrip("/")

    def get(self, key):
        for attempt in range(5):
            try:
                with urllib.request.urlopen(
                        f"{self.address}/{key}", timeout=60) as response:
                    return response.read()
            except urllib.error.HTTPError as error:
                if error.code == 404:
                    return None
                if attempt == 4:
                    raise
            except OSError:
                if attempt == 4:
                    raise
            time.sleep(5 * 2 ** attempt)


def fetch_published(site, out, target):
    """Copy what is published, and not in the new build, into a folder."""
    listing = read_listing(site)
    if listing is None:
        # Without it, nothing could be compared.
        raise SystemExit(f"Nothing is published at {site.address}")

    def copy(key):
        data = site.get(key)
        if data is None:
            raise SystemExit(f"{key} is listed but not published")
        target.put(key, data)

    index = site.get("index.json")
    copy(json.loads(index)["places"])
    built = Folder(out)
    wanted = [place["file"] for place in listing["places"]
              if place["file"] and not built.has(place["file"])]
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(copy, wanted))
    target.put("index.json", index)
    return len(wanted)


def destination(text, endpoint_url):
    if not text.startswith("s3://"):
        return Folder(text)
    parts = urllib.parse.urlparse(text)
    prefix = parts.path.strip("/")
    return Bucket(parts.netloc, prefix + "/" if prefix else "", endpoint_url)


def read_listing(target):
    """The published list of places, or None if nothing is published yet."""
    index = target.get("index.json")
    if index is None:
        return None
    name = json.loads(index)["places"]
    if not PLACES_NAME.fullmatch(name):
        raise SystemExit(f"index.json names {name!r}, not a list of places")
    data = target.get(name)
    if data is None:
        raise SystemExit("index.json points at a list that is not there")
    listing = json.loads(gzip.decompress(data))
    for place in listing["places"]:
        if place["file"] and not ROAD_NAME.fullmatch(place["file"]):
            raise SystemExit(
                f"the list names {place['file']!r}, not a road file")
    return listing


def area_of(entry):
    """A place's outline, by the even-odd rule, like the app reads it."""
    shape = shapely.Polygon()
    for ring in entry["outline"]:
        lat = lon = 0
        corners = []
        for i in range(0, len(ring), 2):
            lat += ring[i]
            lon += ring[i + 1]
            corners.append((lon / 1e5, lat / 1e5))
        if len(corners) >= 4:
            shape = shape.symmetric_difference(
                shapely.make_valid(shapely.Polygon(corners)))
    return shape


def record_replacements(new, old):
    """Tell each place which retired codes it has taken over.

    When towns are amalgamated or a code changes, the app moves progress from
    the old code to the new one.
    """
    codes = {place["id"] for place in new}
    before = {place["id"]: place for place in old}
    taken = {place["id"]: set(place.get("replaces", [])) for place in new}
    retired = [place for place in old if place["id"] not in codes]
    if retired:
        outlines = [area_of(place) for place in new]
        tree = shapely.STRtree(outlines)
        for gone in retired:
            area = area_of(gone)
            for i in tree.query(area, predicate="intersects"):
                if outlines[i].intersection(area).area > 0.05 * area.area:
                    taken[new[i]["id"]].add(gone["id"])
    for place in new:
        # What an earlier build recorded stays, for phones that skipped one.
        earlier = before.get(place["id"], {}).get("replaces", [])
        replaces = (taken[place["id"]] | set(earlier)) - codes
        if replaces:
            place["replaces"] = sorted(replaces)


def doubt(new, old):
    """Why a change in one place looks wrong, or None."""
    was, now = old["length"], new["length"]
    if was > 1000 and now == 0:
        return "lost all its roads"
    if was - now > 5000 and now < was * 0.8:
        return f"shrank from {was / 1000:.0f} km to {now / 1000:.0f} km"
    if now - was > 20_000 and now > was * 1.5:
        return f"grew from {was / 1000:.0f} km to {now / 1000:.0f} km"
    return None


def compare(new, old, accept=()):
    """Hold back doubtful places, and say why a build should not go out.

    Changes `new` in place. Returns (held, problems).
    """
    record_replacements(new, old)
    before = {place["id"]: place for place in old}
    problems, held = [], {}

    was = sum(place["length"] for place in old)
    now = sum(place["length"] for place in new)
    if was and abs(now - was) > 0.03 * was:
        problems.append(
            f"all roads together went from {was / 1000:,.0f} km to "
            f"{now / 1000:,.0f} km")
    if len(new) < 0.99 * len(old):
        problems.append(f"places went from {len(old)} to {len(new)}")

    for i, place in enumerate(new):
        earlier = before.get(place["id"])
        if earlier is None or place["id"] in accept:
            continue
        # A place that has just taken over another is expected to grow by
        # as much. It may still not shrink.
        taken = (set(place.get("replaces", []))
                 - set(earlier.get("replaces", [])))
        gained = sum(before[code]["length"] for code in taken
                     if code in before)
        reason = (doubt(place, earlier) if place["length"] < earlier["length"]
                  else doubt(place, dict(
                      earlier, length=earlier["length"] + gained)))
        if reason:
            held[place["id"]] = f"{place['name']}: {reason}"
            new[i] = earlier
    # After holding places back, because that undoes what they took over.
    replaced = {code for place in new for code in place.get("replaces", [])}
    codes = {place["id"] for place in new}
    for place in old:
        code = place["id"]
        if code not in codes and code not in replaced and code not in accept:
            held[code] = f"{place['name']}: is gone, and nothing replaced it"
            new.append(place)
    new.sort(key=lambda place: place["id"])
    if len(held) > max(20, 0.02 * len(old)):
        problems.append(f"{len(held)} places changed more than is believable")
    return held, problems


def publish(out, target, accept=(), force=False, log=print):
    """Publish the build in `out`. Returns an exit status."""
    listing = read_listing(Folder(out))
    if listing is None:
        raise SystemExit(f"There is no build in {out}")
    if not any(place["file"] for place in listing["places"]):
        raise SystemExit("The build has no road files")
    published = read_listing(target)
    held, problems = {}, []
    if published:
        held, problems = compare(
            listing["places"], published["places"], accept)
    for code, reason in sorted(held.items()):
        log(f"held back {code}: {reason}")
    if problems and not force:
        for problem in problems:
            log(f"NOT PUBLISHED: {problem}")
        return 1

    files = sorted(p["file"] for p in listing["places"] if p["file"])
    uploaded = 0
    for number, key in enumerate(files, start=1):
        # A name holds a hash of the contents, so a file there is up to date.
        if not target.has(key):
            data = Folder(out).get(key)
            if data is None:
                raise SystemExit(f"{key} is neither built nor published")
            target.put(key, data)
            uploaded += 1
        if number % 500 == 0:
            log(f"checked {number}/{len(files)} road files")

    staged = Folder(os.path.join(out, "publishing"))
    build_canada.write_list(staged.path, listing)
    index = staged.get("index.json")
    places = json.loads(index)["places"]
    target.put(places, staged.get(places))
    # Last, so that phones never see a list whose files are not there yet.
    target.put("index.json", index)
    log(f"published {listing['release']}: {len(files)} road files, "
        f"{uploaded} of them new, {len(held)} places held back")
    return HELD if held else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("out", help="a build made by build_canada.py")
    parser.add_argument("destination", help="a folder or s3://bucket/prefix")
    parser.add_argument("--endpoint-url",
                        help="the host's S3 address, needed for R2")
    parser.add_argument("--published-at", metavar="ADDRESS",
                        help="start from what is published here")
    parser.add_argument("--accept", nargs="+", default=[], metavar="CSDUID",
                        help="publish these even though they changed a lot")
    parser.add_argument("--force", action="store_true",
                        help="publish even when the whole build looks wrong")
    arguments = parser.parse_args()
    os.makedirs(os.path.join(arguments.out, "publishing", "places"),
                exist_ok=True)
    target = destination(arguments.destination, arguments.endpoint_url)
    if arguments.published_at:
        if not isinstance(target, Folder) or target.has("index.json"):
            parser.error("--published-at needs an empty folder to fill")
        kept = fetch_published(
            Site(arguments.published_at), arguments.out, target)
        print(f"kept {kept} published road files that the build replaced")
    return publish(arguments.out, target, set(arguments.accept),
                   arguments.force)


if __name__ == "__main__":
    sys.exit(main())

"""Local transect comparison. Charles C. Phiri, XQ Labs.
Python 3.12, numpy, pyproj and rasterio. No network requests.

python transect.py walk.gpx imagery > walk.json
Or supply KML LineStrings in order. Do not pass a polygon or a placemark.
imagery/selection.json is the Earth Search STAC FeatureCollection for ONE regional
Sentinel-2 Collection 1 L2A grid and time window. Keep the red, nir and scl assets
in that directory as YYYY-MM-DD-{red,nir,scl}.tif. Georeferenced native-grid
subsets are fine if they cover the walk plus the four 10 m shifts. Never rescale
the stored integers first. Supply one item per date, including no-data dates
(SCL alone suffices when the entire line has no accepted classes).
"""
import json
import sys
from pathlib import Path
from datetime import date as calendar_day
from xml.etree import ElementTree as ET

import numpy as np
from pyproj import Geod, Transformer
import rasterio

geod = Geod(ellps="WGS84")


def parse_lines(path):
    root = ET.parse(path).getroot()
    if root.tag.split("}")[-1] == "gpx":
        return [[(float(p.attrib["lon"]), float(p.attrib["lat"]))
                 for p in line.findall("{*}trkpt")]
                for line in root.findall(".//{*}trkseg")]
    if root.tag.split("}")[-1] == "kml":
        if root.findall(".//{*}Polygon") or root.findall(".//{*}Track"):
            raise ValueError("Use ordered LineStrings only.")
        return [[tuple(map(float, text.split(",")[:2]))
                 for text in line.findtext("{*}coordinates", "").split()]
                for line in root.findall(".//{*}LineString")]
    raise ValueError("Expected GPX track segments or KML LineStrings.")


def stations(lines):
    if not lines or any(len(line) < 2 for line in lines):
        raise ValueError("Each line needs at least two fixes.")
    sites, segments, flagged, fixes = [], [], [], []
    start, target = 0.0, 5
    for line in lines:
        if any(not (-180 <= lon <= 180 and -90 <= lat <= 90) for lon, lat in line):
            raise ValueError("Invalid coordinate.")
        fixes.append(start)
        for p, q in zip(line, line[1:]):
            azimuth, _, distance = geod.inv(*p, *q)
            end = start + distance
            if distance > 30:
                flagged.append([round(start, 3), round(end, 3)])
            while target < end:
                sites.append((*geod.fwd(*p, azimuth, target - start)[:2], distance > 30))
                target += 10
            start = end
            fixes.append(start)
        segments.append([len(line), round(start, 3)])
    if not sites:
        raise ValueError("No 5 m station on the path.")
    return np.array(sites), {
        "fixesPer100m": np.bincount(np.floor(np.array(fixes)/100).astype(int)).tolist(),
        "segments": segments, "longLinks": flagged,
        "separation": round(geod.inv(*lines[0][0], *lines[-1][-1])[2], 3)
    }


def read_scene(item, folder, sites):
    date = item["properties"]["datetime"][:10]
    calendar_day.fromisoformat(date)
    epsg = item["properties"]["proj:epsg"]
    if not (32601 <= epsg <= 32660 or 32701 <= epsg <= 32760):
        raise ValueError("Expected a UTM grid in metres.")
    tx = Transformer.from_crs(4326, epsg, always_xy=True)
    x, y = tx.transform(sites[:, 0], sites[:, 1])
    x = x + np.array([0, 0, 10, 0, -10])[:, None]
    y = y + np.array([0, 10, 0, -10, 0])[:, None]

    def sample(band, size):
        file = folder / f"{date}-{band}.tif"
        with rasterio.open(file) as image:
            if image.crs.to_epsg() != epsg or image.res != (size, size):
                raise ValueError("Reprojection or resampling detected.")
            rows, cols = rasterio.transform.rowcol(image.transform, x.ravel(), y.ravel())
            if min(rows) < 0 or min(cols) < 0 or max(rows) >= image.height or max(cols) >= image.width:
                raise ValueError("Extend the image subset.")
            window = rasterio.windows.Window(min(cols), min(rows),
                         max(cols)-min(cols)+1, max(rows)-min(rows)+1)
            pixels = image.read(1, window=window)
            values = pixels[rows-min(rows), cols-min(cols)].reshape(x.shape)
            ids = (rows.astype("int64")*image.width+cols).reshape(x.shape)
        return values, ids

    scl, _ = sample("scl", 20)
    valid = np.isin(scl, [4, 5, 6])
    counts = {str(c): int(sum(scl[0] == c)) for c in np.unique(scl[0])}
    if not valid[0].any():
        return date, counts, None, None
    bands = []
    for name in ("red", "nir"):
        values, ids = sample(name, 10)
        spec = item["assets"][name]["raster:bands"][0]
        reflectance = values * spec["scale"] + spec["offset"]
        valid &= (values != spec["nodata"]) & (reflectance >= 0)
        bands.append(reflectance)
    red, nir = bands
    valid &= (red + nir) > 0
    # Normalised difference vegetation index from near-infrared and red reflectance.
    ndvi = np.where(valid, (nir-red)/(nir+red+1e-10), np.nan)
    return date, counts, ndvi, ids[0]


def average(values):
    return round(float(values.mean()), 8) if len(values) else None


def summarise(values, mask, ids):
    accepted = np.isfinite(values) & mask
    # Each block starts at a multiple of 100 m. The final block can be short.
    blocks = []
    for start in range(0, len(values), 10):
        subset = slice(start, start+10)
        samples = values[subset][accepted[subset]]
        blocks.append([len(samples), average(samples)])
    cells, first = np.unique(ids[accepted], return_index=True)
    return {"n": int(accepted.sum()), "mean": average(values[accepted]), "blocks": blocks,
            "cells": len(cells), "cellMean": average(values[accepted][first])}


def analyse(path, folder):
    sample, report = stations(parse_lines(path))
    features = json.loads((folder / "selection.json").read_text())["features"]
    if len({f["properties"]["grid:code"] for f in features}) != 1:
        raise ValueError("Use one tile.")
    scenes = {}
    report["classes"] = {}
    for f in sorted(features, key=lambda x: x["properties"]["datetime"]):
        day, counts, data, cells = read_scene(f, folder, sample)
        if day in report["classes"]:
            raise ValueError("Select one scene per day.")
        report["classes"][day] = counts
        if data is not None and np.isfinite(data[0]).any():
            scenes[day] = data, cells
    if len(scenes) < 2:
        raise ValueError("Fewer than two scenes have usable observations.")
    common = np.logical_and.reduce([np.isfinite(data[0]) for data, _ in scenes.values()])
    short = sample[:, 2] == 0
    report["onLongLinks"] = int(sum(~short))
    stations_m = np.flatnonzero(common)*10+5
    report["commonRuns"] = [[int(run[0]), int(run[-1])] for run in
                            np.split(stations_m, np.where(np.diff(stations_m)>10)[0]+1) if len(run)]
    report["dates"] = {}
    for day, (data, cells) in scenes.items():
        v = data[0]
        aligned = np.isfinite(data).all(axis=0)
        shifts = {}
        for direction, moved in zip("NESW", data[1:]):
            change = (moved-v)[aligned]
            shifts[direction] = [average(change), average(abs(change))]
        report["dates"][day] = {
            "available": summarise(v, True, cells), "matched": summarise(v, common, cells),
            "screenedMatched": summarise(v, common & short, cells),
            "shiftCount": int(aligned.sum()), "shifts": shifts
        }
    return report


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("Usage: python transect.py walk.gpx imagery")
    print(json.dumps(analyse(Path(sys.argv[1]), Path(sys.argv[2])), allow_nan=False, separators=(",", ":")))

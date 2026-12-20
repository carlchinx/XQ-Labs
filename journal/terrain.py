"""Surface geometry along a recorded walk. Charles C. Phiri, XQ Labs.

Keep transect.py in this directory. Run locally with the same GPX or KML,
a native Copernicus GLO-30 GeoTIFF and the output of transect.py:
python terrain.py walk.gpx surface.tif walk.json > terrain.json
The raster must include two extra cells around the track. No network calls.
"""
import json
import sys
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window

from transect import geod, parse_lines, stations


def facet_area(heights, dx, dy):
    """Eight centre-to-neighbour triangles clipped at the cell edges (Jenness 2004)."""
    ring = [(-1, 0), (-1, 1), (0, 1), (1, 1),
            (1, 0), (1, -1), (0, -1), (-1, -1)]
    vectors = np.array([(col*dx, -row*dy, heights[1+row, 1+col]-heights[1, 1])
                        for row, col in ring]) / 2
    crosses = np.cross(vectors, np.roll(vectors, -1, axis=0))
    return float(np.linalg.norm(crosses, axis=1).sum() / 2)


def cells_along(sites, path):
    with rasterio.open(path) as src:
        t = src.transform
        if src.crs.to_epsg() != 4326 or t.b or t.d or t.a <= 0 or t.e >= 0:
            raise ValueError("Use a north-up WGS84 geographic grid.")
        rows, cols = rasterio.transform.rowcol(t, sites[:, 0], sites[:, 1])
        if min(rows) < 2 or max(rows)+2 >= src.height or min(cols) < 2 or max(cols)+2 >= src.width:
            raise ValueError("Extend the DEM to include all cell neighbourhoods.")
        top, left = int(min(rows))-2, int(min(cols))-2
        window = Window(left, top, int(max(cols))+3-left, int(max(rows))+3-top)
        z = src.read(1, window=window, masked=True).astype('float64').filled(np.nan)

    # Each native cell contributes only once to an area total, even at a bend.
    cells, index = np.unique(np.column_stack((rows, cols)), axis=0, return_inverse=True)
    measures = []
    for row, col in cells:
        i, j = row-top, col-left
        patch = z[i-2:i+3, j-2:j+3]
        if not np.isfinite(patch).all():
            raise ValueError("Missing elevation within a sampled neighbourhood.")
        lon, lat = t * (col+.5, row+.5)
        dx = geod.inv(lon-t.a/2, lat, lon+t.a/2, lat)[2]
        dy = geod.inv(lon, lat-t.e/2, lon, lat+t.e/2)[2]
        smoothed = np.lib.stride_tricks.sliding_window_view(patch, (3, 3)).mean(axis=(2, 3))
        # Keep the local effect of relief as a ratio at each position.
        measures.append([patch[2, 2], facet_area(patch[1:4, 1:4], dx, dy)/(dx*dy),
                         smoothed[1, 1], facet_area(smoothed, dx, dy)/(dx*dy)])
    return np.array(measures), index.ravel()


def summarise(cells, index):
    selected = cells[np.unique(index)]
    z = selected[:, 0]
    return dict(positions=len(index), cells=len(selected), low=round(float(z.min())),
                high=round(float(z.max())))


def profile(track, dem, comparison):
    sites, track_info = stations(parse_lines(track))
    if track_info["segments"] != comparison["segments"]:
        raise ValueError("Use the image comparison for this track.")
    cells, index = cells_along(sites, dem)
    distance = np.arange(len(index))*10 + 5
    matched = np.zeros(len(distance), dtype=bool)
    for start, end in comparison["commonRuns"]:
        matched |= (distance >= start) & (distance <= end)
    if not matched.any() or any(matched.sum() != d["matched"]["n"] for d in comparison["dates"].values()):
        raise ValueError("Check the common positions in the image comparison.")
    result = {"credit": "produced using Copernicus WorldDEM-30 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved."}
    for key, keep in [("all", np.ones(len(index), dtype=bool)), ("matched", matched),
                      ("short", sites[:, 2] == 0)]:
        if keep.any():
            result[key] = summarise(cells, index[keep])
    result["blocks"] = []
    for start in range(0, len(index), 10):
        # Plot block means rather than exposing coordinates or single fix records.
        subset = slice(start, start+10)
        sample = cells[index[subset]]
        # [mean elevation, mean percent excess surface] before and after smoothing.
        result["blocks"].append([
            [round(float(sample[:, height].mean()), 1),
             round(float((sample[:, ratio].mean()-1)*100), 2)]
            for height, ratio in [(0, 1), (2, 3)]])
    return result


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit("Usage: python terrain.py walk.gpx surface.tif walk.json")
    print(json.dumps(profile(Path(sys.argv[1]), Path(sys.argv[2]),
                             json.loads(Path(sys.argv[3]).read_text(encoding="utf-8-sig"))),
                     allow_nan=False, separators=(",", ":")))

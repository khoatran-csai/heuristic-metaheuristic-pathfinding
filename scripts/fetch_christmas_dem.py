#!/usr/bin/env python3
"""Rebuild data/dem_3d/christmas_island.npy from the public SPSO repository.

The .npy file is already in this repository; run this only to verify its origin.
"""
import hashlib
import io
import sys
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

URL = ('https://raw.githubusercontent.com/duongpm/SPSO/'
       '30bcef24b4cf62d06f50afb0d67368588dd148b4/ChrismasTerrain.tif')
SHA256 = '481f16efbea8270a6d609ad5dc147063e8acbd88482ea0bc36d99b1e99bda197'
TARGET = Path(__file__).resolve().parents[1]/'data/dem_3d/christmas_island.npy'


def convert(raw):
    digest = hashlib.sha256(raw).hexdigest()
    if digest != SHA256:
        raise ValueError(f'Unexpected DEM content: {digest}')
    # Same preprocessing as CreateModel.m: negative elevations become zero.
    return np.maximum(np.asarray(Image.open(io.BytesIO(raw)), dtype=np.float32), 0)


if __name__ == '__main__':
    data = Path(sys.argv[1]).read_bytes() if len(sys.argv) > 1 else urllib.request.urlopen(URL, timeout=60).read()
    dem = convert(data)
    if TARGET.exists():
        np.testing.assert_array_equal(np.load(TARGET, allow_pickle=False), dem)
        print(f'{TARGET} matches the published DEM {dem.shape}.')
    else:
        np.save(TARGET, dem)
        print(f'Wrote {TARGET} {dem.shape}.')

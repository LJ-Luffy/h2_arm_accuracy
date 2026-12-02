"""STL geometry in native vertex units. Centroid uses triangle area weights."""
from pathlib import Path
import struct

import numpy as np


def _triangles(data):
    if len(data) >= 84:
        n, = struct.unpack_from('<I', data, 80)
        if len(data) == 84 + 50 * n:
            # The byte count also disambiguates binary headers beginning with 'solid'.
            return np.array([rec[3:12] for rec in struct.iter_unpack('<12fH', data[84:])],
                            dtype=float).reshape(n, 3, 3)
    vertices = []
    pending = None
    for line in data.decode('ascii').splitlines():
        fields = line.strip().lower().split()
        if not fields:
            continue
        if fields[0] == 'facet':
            if pending is not None:
                raise ValueError('Unexpected nested ASCII STL facet')
            pending = []
        elif fields[0] == 'vertex':
            if pending is None or len(fields) != 4:
                raise ValueError('Malformed ASCII STL vertex')
            pending.append([float(x) for x in fields[1:]])
        elif fields[0] == 'endfacet':
            if pending is None or len(pending) != 3:
                raise ValueError('Expected three vertices in an STL facet')
            vertices.append(pending)
            pending = None
    if pending is not None:
        raise ValueError('Truncated ASCII STL facet')
    return np.asarray(vertices)


def stl_stats(path, scale=1.0):
    """Return axis-aligned ranges, extents and area centroid after applying scale."""
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('scale must be a positive unit conversion factor')
    triangles = _triangles(Path(path).read_bytes()) * scale
    if not triangles.size or not np.isfinite(triangles).all():
        raise ValueError('Empty or non-finite STL mesh')
    a, b, c = triangles.transpose(1, 0, 2)
    areas = np.linalg.norm(np.cross(b-a, c-a), axis=1)
    if not np.any(areas > 0):
        raise ValueError('STL contains no triangles of positive area')
    lo, hi = triangles.min(axis=(0, 1)), triangles.max(axis=(0, 1))
    centroid = np.average(triangles.mean(axis=1), axis=0, weights=areas)
    return dict(triangles=len(triangles), min=lo.tolist(), max=hi.tolist(),
                size=(hi-lo).tolist(), surface_centroid=centroid.tolist())

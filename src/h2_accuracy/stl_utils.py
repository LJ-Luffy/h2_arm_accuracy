"""STL geometry in native vertex units. Centroid uses triangle area weights."""
from pathlib import Path
import struct

import numpy as np


def _triangles(data):
    expected_size = None
    if len(data) >= 84:
        n, = struct.unpack_from('<I', data, 80)
        expected_size = 84 + 50 * n
        if len(data) == expected_size:
            # The byte count also disambiguates binary headers beginning with 'solid'.
            facet = np.dtype([('normal', '<f4', 3), ('vertices', '<f4', (3, 3)), ('attr', '<u2')])
            return np.frombuffer(data, dtype=facet, offset=84, count=n)['vertices'].astype(float)
    try:
        source = data.decode('ascii')
    except UnicodeDecodeError as exc:
        raise ValueError('Damaged binary STL: triangle count does not match file size') from exc
    if '\x00' in source or not source.lstrip().lower().startswith('solid'):
        raise ValueError(f'Damaged or unrecognized STL (binary size {len(data)}, '
                         f'expected {expected_size})')
    vertices, pending = [], []
    state = 'solid'
    for line in source.splitlines():
        fields = line.strip().lower().split()
        if not fields:
            continue
        if state == 'solid' and fields[0] == 'solid':
            state = 'facet'
        elif state == 'facet' and fields[0] == 'endsolid':
            state = 'solid'
        elif state == 'facet' and fields[:2] == ['facet', 'normal'] and len(fields) == 5:
            if not np.isfinite([float(value) for value in fields[2:]]).all():
                raise ValueError('Non-finite ASCII STL normal')
            pending = []
            state = 'loop'
        elif state == 'loop' and fields == ['outer', 'loop']:
            state = 'vertex'
        elif state == 'vertex' and fields[0] == 'vertex' and len(fields) == 4:
            pending.append([float(x) for x in fields[1:]])
            if len(pending) == 3:
                state = 'endloop'
        elif state == 'endloop' and fields == ['endloop']:
            state = 'endfacet'
        elif state == 'endfacet' and fields == ['endfacet']:
            vertices.append(pending)
            state = 'facet'
        else:
            raise ValueError(f'Malformed ASCII STL: expected {state}, got {line.strip()!r}')
    if state != 'solid':
        raise ValueError(f'Truncated ASCII STL: expected {state} / endsolid')
    return np.asarray(vertices, dtype=float)


def stl_triangles(path, scale=1.0):
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('scale must be a positive unit conversion factor')
    with np.errstate(over='ignore', invalid='ignore'):
        triangles = _triangles(Path(path).read_bytes()) * scale
    if not triangles.size or not np.isfinite(triangles).all():
        raise ValueError('Empty or non-finite STL mesh')
    return triangles


def stl_stats(path, scale=1.0):
    """Return axis-aligned ranges, extents and area centroid after applying scale."""
    triangles = stl_triangles(path, scale)
    a, b, c = triangles.transpose(1, 0, 2)
    with np.errstate(over='ignore', invalid='ignore'):
        areas = np.linalg.norm(np.cross(b-a, c-a), axis=1)
    if not np.isfinite(areas).all():
        raise ValueError('STL coordinates overflow area calculation; check mesh units')
    if not np.any(areas > 0):
        raise ValueError('STL contains no triangles of positive area')
    lo, hi = triangles.min(axis=(0, 1)), triangles.max(axis=(0, 1))
    centroid = np.average(triangles.mean(axis=1), axis=0, weights=areas)
    return dict(triangles=len(triangles), min=lo.tolist(), max=hi.tolist(),
                size=(hi-lo).tolist(), surface_centroid=centroid.tolist())

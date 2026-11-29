"""Turnkey Google Earth Engine reader → pyramids ``Dataset`` / ``DatasetCollection``.

Three turnkey entry points pull Earth Engine data into pyramids, mirroring how
``DatasetCollection.from_stac`` / ``from_featureserver`` wrap their sources:

* :func:`from_earthengine` — a single EE ``Image`` asset → ``Dataset``; or, given
  ``start`` / ``end`` + ``reducer``, an ``ImageCollection`` reduced client-side to
  a single composite ``Dataset``.
* :func:`collection_from_earthengine` — an ``ImageCollection`` over a date range →
  ``DatasetCollection``, one aligned ``Dataset`` per scene.

Everything is built on the bundled GDAL ``EEDAI`` (raster) and ``EEDA`` (catalog)
drivers — no ``earthengine-api`` dependency — with auth carried by
:class:`~pyramids_eo.earthengine.credentials.EarthEngineCredentials` (Application
Default Credentials). Server-side EE reducers are intentionally out of scope:
compositing happens on the client over the fetched scene stack. No Earth Engine
objects leak into the public return types. See serapeum-org/pyramids-eo#13.
"""

from __future__ import annotations

# isort: off
import pyramids as _pyramids_bootstrap  # noqa: F401  (activates the bundled osgeo)
# isort: on

import gc
import math
import os
import re
import shutil
import tempfile
from collections.abc import Iterator
from datetime import datetime, timedelta
from pathlib import Path
from typing import NamedTuple

import numpy as np
from osgeo import gdal, osr
from pyramids.base.crs import (
    CRSError,
    create_sr_from_proj,
    crs_spec,
    epsg_from_user_input,
)
from pyramids.base.remote import redact_credentials
from pyramids.dataset import Dataset, DatasetCollection, GeoReference
from pyramids.dataset.merge import merge_rasters

from pyramids_eo.earthengine.credentials import CredentialsLike, EarthEngineCredentials
from pyramids_eo.errors import ReaderError

BBox = tuple[float, float, float, float]

#: GDAL connection prefixes for the Earth Engine Data API drivers.
_EEDAI_PREFIX = "EEDAI:"
_EEDA_PREFIX = "EEDA:"

#: Default output CRS when the caller does not specify one.
_DEFAULT_CRS = "EPSG:4326"

#: Samples per edge when densifying a projected bbox back to EPSG:4326
#: (:func:`_bbox_to_4326`); matches both GDAL's ``OCTTransformBounds`` recommendation
#: and pyproj's ``transform_bounds`` default, so a bowed edge is captured rather than
#: under-covered by a four-corner transform (#97).
_BBOX_DENSIFY_POINTS = 21

#: Statistical client-side reducers for the ``ImageCollection`` → composite path.
#: Each maps to a nodata-aware (masked) and a plain NumPy reduction over the scene
#: axis.
_STAT_REDUCERS: dict[str, tuple] = {
    "median": (np.ma.median, np.median),
    "mean": (np.ma.mean, np.mean),
    "min": (np.ma.min, np.min),
    "max": (np.ma.max, np.max),
    "sum": (np.ma.sum, np.sum),
}

#: All supported reducer names (statistical + the special ``mode`` / ``mosaic``).
REDUCERS: frozenset[str] = frozenset(_STAT_REDUCERS) | {"mode", "mosaic"}

#: Reducers that only ever emit values already present in the stack, so the result
#: can safely be cast back to the input dtype. ``mean`` / ``median`` (fractional)
#: and ``sum`` (can exceed the range) deliberately keep their widened dtype.
_VALUE_PRESERVING_REDUCERS: frozenset[str] = frozenset({"min", "max", "mode", "mosaic"})

#: Resampling algorithms accepted by the reader, mapped to their GDAL constants.
_RESAMPLERS: dict[str, int] = {
    "nearest": gdal.GRA_NearestNeighbour,
    "bilinear": gdal.GRA_Bilinear,
    "cubic": gdal.GRA_Cubic,
    "average": gdal.GRA_Average,
    "mode": gdal.GRA_Mode,
}


def _resample_alg(resample: str) -> int:
    """Resolve a resampling name to its GDAL constant.

    Args:
        resample: One of :data:`_RESAMPLERS` (``"nearest"`` / ``"bilinear"`` /
            ``"cubic"`` / ``"average"`` / ``"mode"``).

    Returns:
        The GDAL ``GRA_*`` resampling constant.

    Raises:
        ValueError: ``resample`` is not a known algorithm.
    """
    if resample not in _RESAMPLERS:
        raise ValueError(
            f"Unknown resample {resample!r}; choose from {sorted(_RESAMPLERS)}."
        )
    return _RESAMPLERS[resample]


class _Scene(NamedTuple):
    """A single discovered ``ImageCollection`` scene.

    Attributes:
        connection: The scene's ``EEDAI:`` connection string (from the EEDA
            catalog's ``gdal_dataset`` field), ready to open with the raster driver.
        time: The scene's acquisition ``startTime`` as reported by the catalog.
        band_count: Number of bands the scene exposes (EEDA ``band_count``).
        width: Widest band's pixel width (EEDA ``band_max_width``).
        height: Tallest band's pixel height (EEDA ``band_max_height``).
        pixel_size: Finest band's ground pixel size (EEDA ``band_min_pixel_size``).
        crs: The scene's native band CRS (EEDA ``band_crs``).
        size_bytes: The scene's reported storage size (EEDA ``sizeBytes``).

    The metadata fields default to zero / empty so a caller that only needs the
    ``connection`` and ``time`` (the read path) can build a ``_Scene`` without the
    catalog cost figures; :func:`_discover_scenes` always populates them.
    """

    connection: str
    time: str
    band_count: int = 0
    width: int = 0
    height: int = 0
    pixel_size: float = 0.0
    crs: str = ""
    size_bytes: int = 0


class Window(NamedTuple):
    """The output window of an Earth Engine read: which ground, in which CRS, on which grid.

    Groups the five values that describe *where and at what resolution* to read — the
    AOI, its CRS, the output pixel size or shape, and the resampler — into one object
    that :func:`from_earthengine` and :func:`collection_from_earthengine` take as their
    ``window`` argument.

    Attributes:
        bbox: AOI ``(min_x, min_y, max_x, max_y)`` in ``crs``, or ``None`` for a
            whole-asset (lazy) read with no window.
        crs: The CRS ``bbox`` is expressed in and the output is delivered in; defaults
            to ``"EPSG:4326"``.
        scale: Output pixel size in ``crs`` units, or ``None``. Mutually exclusive with
            ``shape``.
        shape: Output ``(rows, cols)``, or ``None``. Mutually exclusive with ``scale``.
        resample: Resampling algorithm for the warp; defaults to ``"nearest"``.

    Examples:
        - A windowed read at an explicit pixel size:
            ```python
            >>> from pyramids_eo import Window
            >>> w = Window(bbox=(86.9, 27.9, 87.0, 28.0), scale=0.01)
            >>> w.bbox
            (86.9, 27.9, 87.0, 28.0)
            >>> w.crs, w.resample
            ('EPSG:4326', 'nearest')

            ```
        - A projected read at an exact output shape:
            ```python
            >>> from pyramids_eo import Window
            >>> w = Window(bbox=(3.0e5, 5.1e6, 3.1e5, 5.2e6), crs="EPSG:32645", shape=(256, 256))
            >>> w.shape
            (256, 256)
            >>> w.scale is None
            True

            ```
    """

    bbox: BBox | None = None
    crs: str = _DEFAULT_CRS
    scale: float | None = None
    shape: tuple[int, int] | None = None
    resample: str = "nearest"

    def _for_tile(self, sub_bbox: BBox, tile_shape: tuple[int, int]) -> Window:
        """Derive a tile's window: the tile's sub-bounds at its exact pixel shape.

        The tile is sized by ``shape`` (its exact ``(rows, cols)``), so ``scale`` is
        dropped — the two are mutually exclusive and the tile grid is shape-driven.

        Args:
            sub_bbox: The tile's bounds in ``crs``.
            tile_shape: The tile's ``(rows, cols)``.

        Returns:
            A ``Window`` for the tile, sharing this window's CRS and resampler.
        """
        return self._replace(bbox=sub_bbox, shape=tile_shape, scale=None)


def _open_eedai(
    asset_or_connection: str,
    *,
    bands: list[str] | None,
    credentials: EarthEngineCredentials,
    block_size: int | None = None,
) -> Dataset:
    """Open an Earth Engine ``Image`` (or scene) through the GDAL EEDAI driver.

    This is a network seam: tests monkeypatch it with a local fixture raster so CI
    needs no live Earth Engine account. The bare ``gdal.OpenEx`` is required — it is
    the only call that takes the EEDAI open options — but its result is wrapped as a
    pyramids ``Dataset`` right here, so no caller handles a raw ``gdal.Dataset``.

    Args:
        asset_or_connection: An EE image asset id (e.g. ``"USGS/SRTMGL1_003"``) or a
            full ``EEDAI:`` connection string (e.g. a scene's ``gdal_dataset``).
        bands: Optional band names to request (EEDAI ``BANDS`` open option).
        credentials: Resolved credentials whose config authorises the read.
        block_size: EEDAI block size (pixels per side) for the transfer; ``None`` uses
            the conservative default. A larger block reads a window in fewer round
            trips; the block-aligned read derives its stride from the opened block, so
            the two stay in sync automatically.

    Returns:
        The opened whole-asset pyramids ``Dataset`` (window/reproject happens later),
        carrying the credential ``gdal_env`` for any deferred read. When the driver
        left the projection empty but the CRS is one the recovery table resolves, the
        recovered WKT is stashed on the returned dataset for :func:`_source_crs` (#108).

    Raises:
        ReaderError: The driver could not open the asset. (An asset opened with an
            unparseable CRS does **not** raise here: the CRS is recovered where known,
            else a windowed read fails later in :func:`_native_pixel_window`.)
    """
    if block_size is not None and block_size <= 0:
        raise ValueError("'block_size' must be a positive number of pixels.")
    connection = (
        asset_or_connection
        if asset_or_connection.startswith(_EEDAI_PREFIX)
        else _EEDAI_PREFIX + asset_or_connection
    )
    # Pin the block size the block-aligned read in `_materialize` relies on, so a
    # future driver default cannot silently reintroduce cross-block reads.
    #
    # Pin a lossless transport encoding. The driver's ``AUTO`` default selects a
    # codec from the band count/dtype and, for a multi-band Byte transfer *above a
    # size threshold*, picks a lossy image codec (PNG/JPEG) that silently returns
    # pixels that are not the asset's. The 256-px block read here stays below that
    # threshold, so reads are lossless today — but pinning ``GEO_TIFF`` makes the
    # guarantee explicit and independent of the block size, which the block-sizing
    # work will raise (a larger transfer would re-cross the threshold under ``AUTO``).
    # ``GEO_TIFF`` is byte-identical to ``NPY`` on Byte and Int16 assets and smaller
    # on the wire than raw ``NPY``.
    open_options: list[str] = [
        f"BLOCK_SIZE={block_size or _EEDAI_BLOCK}",
        f"PIXEL_ENCODING={_EEDAI_PIXEL_ENCODING}",
    ]
    if bands:
        open_options.append("BANDS=" + ",".join(bands))
    # Collect the driver's warnings during the open. The EEDAI driver only *warns*
    # (it does not fail) when it cannot parse an asset's CRS and then opens it with an
    # empty projection; that ``Unrecognized crs: <id>`` warning is the only place the
    # real CRS identifier appears (EEDA's ``band_crs`` and the raster metadata are both
    # empty for such assets). ``GetLastErrorMsg`` is unreliable here — later driver
    # messages overwrite it — so capture every message via an error handler (#108).
    warnings: list[str] = []

    def _collect(_class, _number, message):
        # Redact before storing, as pyramids' own handlers do: a captured message is
        # surfaced in the ReaderError / _eo_crs_detail, and a credentialed source could
        # otherwise leak a token there.
        warnings.append(
            redact_credentials(message) if isinstance(message, str) else message
        )

    gdal.PushErrorHandler(_collect)
    try:
        with credentials.activate():
            src = gdal.OpenEx(
                connection,
                gdal.OF_RASTER | gdal.OF_VERBOSE_ERROR,
                open_options=open_options,
            )
    except RuntimeError as exc:  # GDAL exceptions are enabled; a failed open raises
        # GDAL calls the pushed handler with the failure message *and then* raises it,
        # so it may already be in ``warnings``; only add it if the handler did not.
        redacted = redact_credentials(str(exc))
        if redacted not in warnings:
            warnings.append(redacted)
        src = None
    finally:
        gdal.PopErrorHandler()
    if src is None:
        detail = "; ".join(warnings) or gdal.GetLastErrorMsg() or "no detail"
        raise ReaderError(
            f"Earth Engine asset {asset_or_connection!r} could not be opened via "
            f"EEDAI: {detail}"
        )
    dataset = Dataset(src, gdal_env=credentials.gdal_env())
    _stash_recovered_crs(dataset, warnings)
    return dataset


#: EEDAI serves the raster in 256-pixel blocks. Reading strictly within one block
#: per ``RasterIO`` call is the only reliably-correct EEDAI read: a window that
#: spans blocks raises "Access window out of range", and the driver's overviews
#: are corrupt, so a multi-block read or an overview-backed downsample returns
#: garbage. We therefore materialise the native window one block at a time.
_EEDAI_BLOCK = 256

#: Lossless EEDAI transport encoding pinned on every open. The driver's ``AUTO``
#: default silently picks a lossy image codec for multi-band Byte reads; ``GEO_TIFF``
#: is lossless for every dtype (verified byte-identical to ``NPY``).
_EEDAI_PIXEL_ENCODING = "GEO_TIFF"

#: Earth Engine serves some assets' CRS as a ``spatialreference.org`` / ``SR-ORG``
#: identifier that GDAL's EEDAI driver (and ``osr``) cannot resolve, so it opens them
#: with an *empty* projection — neither the raster metadata nor EEDA's ``band_crs``
#: carries it, only a one-off driver warning does (#108). Map the known identifiers to
#: an ``osr``-resolvable definition the reader injects so the read is georeferenced
#: instead of failing. MODIS' sinusoidal grid is the common case; it is **sphere**-based
#: (``R=6371007.181``), not the WGS84-ellipsoid ``ESRI:54008``, so the exact PROJ string
#: is required for correct georeferencing.
_EE_CRS_RECOVERY: dict[str, str] = {
    "sr-org:6974": "+proj=sinu +lon_0=0 +x_0=0 +y_0=0 +R=6371007.181 +units=m +no_defs",
}


def _normalise_crs_identifier(identifier: str) -> str:
    """Normalise a ``<authority><sep><code>`` CRS identifier to the map key.

    :data:`_CRS_IDENTIFIER_RE` captures an ``<authority>:<code>`` or ``<authority>/<code>``
    token (e.g. ``sr-org/6974`` from the spatialreference.org URL, or ``SR-ORG:6974``);
    both normalise to the lower-cased, colon-separated map key ``sr-org:6974``.

    Args:
        identifier: A CRS identifier token captured by :data:`_CRS_IDENTIFIER_RE`.

    Returns:
        The lower-cased ``authority:code`` map key.
    """
    return identifier.strip().strip("/").lower().replace("/", ":")


#: Matches an ``<authority>:<code>`` / ``<authority>/<code>`` CRS identifier anywhere in
#: a warning — e.g. ``sr-org/6974`` inside ``http://spatialreference.org/ref/sr-org/6974/``
#: or a bare ``SR-ORG:6974``. Recovery keys off this (stable) identifier rather than the
#: EEDAI driver's *undocumented, version-dependent* warning wording, so a reworded or
#: re-cased message in a future GDAL still recovers. Verified against GDAL 3.13.3 (bundled
#: in pyramids-gis 0.69), whose MODIS warning is
#: ``Unrecognized crs: http://spatialreference.org/ref/sr-org/6974/``. The recovery table
#: (not the pattern) is what filters to a known identifier, so no tighter anchor is
#: needed. The authority class carries no digits, so it cannot overlap the trailing
#: ``\d+`` code, and each class abuts a disjoint one — matching is linear.
_CRS_IDENTIFIER_RE = re.compile(r"([a-z][a-z-]*[:/]\d+)", re.IGNORECASE)


def _recover_source_crs(warnings: list[str]) -> str | None:
    """Recover an injectable WKT for a CRS the EEDAI driver left unparsed.

    Scans the driver ``warnings`` captured during the open for a CRS identifier
    (:data:`_CRS_IDENTIFIER_RE` — a ``spatialreference.org`` URL or an authority token,
    matched case-insensitively and independently of the driver's warning phrasing) and
    maps it, via :data:`_EE_CRS_RECOVERY`, to a known ``osr``-resolvable definition.

    Args:
        warnings: The driver messages collected while opening the asset.

    Returns:
        The recovered CRS as WKT, or ``None`` when no warning names a CRS the recovery
        table knows how to resolve.
    """
    for message in warnings:
        for candidate in _CRS_IDENTIFIER_RE.findall(message):
            proj = _EE_CRS_RECOVERY.get(_normalise_crs_identifier(candidate))
            if proj is not None:
                # Build the SRS through pyramids' CRS layer rather than raw ``osr``;
                # ``str(...)`` pins the return to ``str`` (osgeo's bindings are untyped).
                return str(create_sr_from_proj(proj, string_type="PROJ4").ExportToWkt())
    return None


def _stash_recovered_crs(dataset: Dataset, warnings: list[str]) -> None:
    """Recover and stash the source CRS for an asset the driver left unprojected.

    EEDAI datasets are read-only, so a recovered CRS cannot be set on ``dataset``
    itself; stash it (``_eo_source_crs``) for :func:`_source_crs` to apply on the
    windowed read, or stash the driver detail (``_eo_crs_detail``) when the CRS is one
    the recovery table does not know — a windowed read then fails with a clear
    ``ReaderError`` (:func:`_native_pixel_window`) instead of the bare
    ``OGR Error: Corrupt data`` the empty string used to cause, while a whole-asset lazy
    read still returns the raw (ungeoreferenced) pixels as before (#108). A dataset that
    already carries a CRS is left untouched.

    Args:
        dataset: The freshly opened EEDAI source.
        warnings: The driver messages captured during the open.
    """
    if dataset.crs:
        return
    recovered = _recover_source_crs(warnings)
    if recovered:  # truthy: a non-empty WKT; else keep the detail for the fallback
        dataset._eo_source_crs = recovered  # type: ignore[attr-defined]
    else:
        dataset._eo_crs_detail = (  # type: ignore[attr-defined]
            "; ".join(warnings) or "the driver reported no CRS"
        )


def _source_crs(ee: Dataset) -> str:
    """The CRS to read the source with: the recovered one if injected, else the driver's.

    :func:`_open_eedai` stashes a recovered WKT on ``ee`` when the EEDAI driver left the
    projection empty but the CRS is one the recovery table resolves (#108). EEDAI
    datasets are read-only, so the CRS cannot be set on the source itself; every read of
    the source CRS goes through here so the stashed value is honoured.

    Args:
        ee: The opened EEDAI source wrapped as a pyramids ``Dataset``.

    Returns:
        The recovered WKT when one was stashed, otherwise the driver's own projection
        (which is ``""`` for an asset whose CRS could not be recovered).
    """
    return getattr(ee, "_eo_source_crs", "") or ee.crs


def _materialize(ee: Dataset, bbox: BBox, crs: str) -> Dataset:
    """Read the EEDAI window covering ``bbox`` into a clean native-res ``Dataset``.

    EEDAI cannot serve a window that crosses a 256-px block boundary, and its
    overviews are unreliable — so ``gdal.Warp``-ing an EEDAI dataset directly
    corrupts the result. This reads the source at native resolution one
    block-aligned tile at a time (each ``RasterIO`` stays inside a single block),
    stitches the tiles into one array, and lets pyramids build the georeferenced
    copy that :func:`_window` can safely warp.

    Args:
        ee: The opened EEDAI source as a pyramids ``Dataset`` (from
            :func:`_open_eedai`).
        bbox: AOI ``(min_x, min_y, max_x, max_y)`` in ``crs``.
        crs: The CRS ``bbox`` is expressed in.

    Returns:
        A pyramids ``Dataset`` in the source CRS covering ``bbox`` (padded one pixel
        for resampling), holding correct native-resolution pixels for every band.
        The copy carries **no band scale/offset**: it is rebuilt from raw blocks via
        :meth:`Dataset.from_array`, which declares no packing. Every downstream reader
        of a :func:`_window` result (``_read_mixed_resolution``, ``_composite``,
        ``_read_tile_with_halo``) therefore reads identity-scale data, so a plain
        ``read_array()`` returns the raw store — the invariant those store-copies rely
        on to re-declare the source's raw no-data. (The ``gdal.Warp`` in ``_window``
        preserves band scale/offset; it is this ``from_array``, not the warp, that
        drops it.) A change here that carried the source packing through would
        silently make those reads return physical units.
    """
    geotransform = ee.geotransform
    x0, y0, x1, y1 = _native_pixel_window(ee, bbox, crs)
    # Include the geotransform rotation/shear cross-terms so the sub-window origin
    # is correct even for a non-north-up source (north-up assets have gt[2]=gt[4]=0).
    subwindow_geo = (
        geotransform[0] + x0 * geotransform[1] + y0 * geotransform[2],
        geotransform[1],
        geotransform[2],
        geotransform[3] + x0 * geotransform[4] + y0 * geotransform[5],
        geotransform[4],
        geotransform[5],
    )
    # An ImageCollection's scenes share one per-band nodata, so the first band's is
    # representative for the whole asset.
    nodata = ee.no_data_value[0]
    # The block-aligned native read is the one step that must stay on raw GDAL bands
    # (the EEDAI corruption workaround), so it takes the underlying ``.raster``.
    data = _read_native_blocks(ee.raster, x0, y0, x1, y1)
    # Hand the block-stitched native pixels to pyramids to build the georeferenced
    # raster — no manual MEM driver or per-band juggling. The source projection is
    # passed through as WKT so a non-EPSG Earth Engine grid round-trips exactly
    # (``_source_crs`` supplies a recovered CRS when the driver left the source's own
    # empty, #108), and ``no_data_value=None`` leaves the bands without a nodata
    # sentinel.
    return Dataset.from_array(
        data,
        geo_ref=GeoReference(geo=subwindow_geo, epsg=_source_crs(ee)),
        no_data_value=nodata,
    )


def _native_pixel_window(
    ee: Dataset, bbox: BBox, crs: str
) -> tuple[int, int, int, int]:
    """Map an AOI ``bbox`` in ``crs`` to a block-padded native pixel window.

    The AOI boundary (corners + edge midpoints) is reprojected into the source CRS
    and mapped to pixel coordinates with the dataset's own ``rowcol`` (which handles
    rotated grids); the enclosing window is padded one pixel for resampling and
    clamped to the source extent.

    Args:
        ee: The opened EEDAI source wrapped as a pyramids ``Dataset``.
        bbox: AOI ``(min_x, min_y, max_x, max_y)`` in ``crs``.
        crs: The CRS ``bbox`` is expressed in.

    Returns:
        The pixel window ``(x0, y0, x1, y1)`` — top-left inclusive, bottom-right
        exclusive.

    Raises:
        ReaderError: The geotransform is non-invertible; the source has no usable CRS
            (none set, or one the driver could not parse and the reader cannot
            recover); or the AOI misses the asset.
    """
    geotransform = ee.geotransform
    # A zero affine determinant means the grid cannot be inverted to pixel indices.
    if (
        abs(geotransform[1] * geotransform[5] - geotransform[2] * geotransform[4])
        < 1e-15
    ):
        raise ReaderError("Earth Engine asset has a non-invertible geotransform.")
    # Resolve the source CRS, honouring a recovered one stashed by `_open_eedai`. An
    # empty result means the EEDAI driver parsed no CRS and the reader could not recover
    # it; fail with a clear ReaderError here — where the bare ``OGR Error: Corrupt
    # data`` from feeding "" to ``ImportFromWkt`` used to surface — naming the asset and
    # the driver detail (#108), rather than that opaque message.
    source_wkt = _source_crs(ee)
    if not source_wkt:
        asset = ee.file_name or "the Earth Engine asset"
        detail = getattr(ee, "_eo_crs_detail", "") or "the driver reported no CRS"
        raise ReaderError(
            f"{asset} opened with no usable CRS (none set, or one the EEDAI driver "
            f"could not parse), so a windowed read cannot be georeferenced. The driver "
            f"reported: {detail}. Assets whose projection is not a plain EPSG code — "
            f"e.g. MODIS' sinusoidal grid, served as a spatialreference.org URL — are "
            f"the usual cause; a recoverable one can be added to the reader's CRS "
            f"recovery table."
        )
    source_srs = osr.SpatialReference()
    source_srs.ImportFromWkt(source_wkt)
    source_srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    target_srs = osr.SpatialReference()
    target_srs.SetFromUserInput(crs)
    target_srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)

    min_x, min_y, max_x, max_y = bbox
    # Sample the AOI boundary (corners + edge midpoints) rather than just the four
    # corners, so a reprojected / distorted envelope is captured — for a large or
    # high-distortion AOI the true envelope can bulge past the corners on an edge.
    steps = [index / 4 for index in range(5)]
    boundary = (
        [(min_x + s * (max_x - min_x), min_y) for s in steps]
        + [(min_x + s * (max_x - min_x), max_y) for s in steps]
        + [(min_x, min_y + s * (max_y - min_y)) for s in steps]
        + [(max_x, min_y + s * (max_y - min_y)) for s in steps]
    )
    if not source_srs.IsSame(target_srs):
        transform = osr.CoordinateTransformation(target_srs, source_srs)
        boundary = [transform.TransformPoint(x, y)[:2] for x, y in boundary]

    # Map the boundary to pixel coordinates with the dataset's own rowcol. It floors
    # to whole pixels, so pad the far edge by an extra pixel to cover the remainder.
    rows_, cols_ = ee.cell.rowcol([x for x, _ in boundary], [y for _, y in boundary])
    x0 = max(0, int(np.min(cols_)) - 1)
    y0 = max(0, int(np.min(rows_)) - 1)
    x1 = min(ee.columns, int(np.max(cols_)) + 2)
    y1 = min(ee.rows, int(np.max(rows_)) + 2)
    if x1 <= x0 or y1 <= y0:
        raise ReaderError(f"AOI {bbox} does not intersect the Earth Engine asset.")
    return x0, y0, x1, y1


def _read_native_blocks(
    src: gdal.Dataset, x0: int, y0: int, x1: int, y1: int
) -> np.ndarray:
    """Read a native pixel window one block-aligned tile at a time and stitch it.

    Each ``RasterIO`` is kept inside a single EEDAI block (a read that crosses a
    block boundary corrupts the result), so the window is walked block by block and
    assembled into one ``(bands, rows, cols)`` array. The stride is read from the
    source's own block size, so it always matches however the asset was opened
    (:func:`_open_eedai`'s ``block_size``) — no separate constant to keep in sync.

    Args:
        src: The opened EEDAI source dataset.
        x0: Left pixel of the window (inclusive).
        y0: Top pixel of the window (inclusive).
        x1: Right pixel of the window (exclusive).
        y1: Bottom pixel of the window (exclusive).

    Returns:
        The stitched native-resolution pixels, shaped ``(bands, y1 - y0, x1 - x0)``.

    Raises:
        ReaderError: A block read returned ``None``.
    """
    width, height = x1 - x0, y1 - y0
    band_count = src.RasterCount
    # EEDAI's BLOCK_SIZE is a single square value, so the x block size drives the stride
    # on BOTH axes here. This assumes square blocks — which EEDAI always has; a
    # (hypothetical) non-square block would make the y walk cross block boundaries, the
    # very corruption this block-aligned read exists to avoid.
    block = src.GetRasterBand(1).GetBlockSize()[0]
    data: np.ndarray | None = None
    for band_index in range(band_count):
        source_band = src.GetRasterBand(band_index + 1)
        for by in range((y0 // block) * block, y1, block):
            for bx in range((x0 // block) * block, x1, block):
                rx0, ry0 = max(bx, x0), max(by, y0)
                rx1, ry1 = min(bx + block, x1), min(by + block, y1)
                tile = source_band.ReadAsArray(rx0, ry0, rx1 - rx0, ry1 - ry0)
                if tile is None:
                    raise ReaderError(
                        "Earth Engine block read failed at "
                        f"({rx0}, {ry0}): {gdal.GetLastErrorMsg() or 'no detail'}"
                    )
                if data is None:
                    data = np.empty((band_count, height, width), dtype=tile.dtype)
                data[band_index, ry0 - y0 : ry1 - y0, rx0 - x0 : rx1 - x0] = tile
    assert data is not None  # band_count >= 1 over a non-empty window
    return data


def _window(source: Dataset, window: Window) -> Dataset:
    """Read ``source`` over ``window`` at the requested CRS / resolution / shape.

    The EEDAI window is first materialised block-aligned into a clean native-res
    ``Dataset`` (:func:`_materialize`) — reading EEDAI directly through ``gdal.Warp``
    corrupts the result — and that copy is then warped to the target grid. The warp
    is the one GDAL primitive kept here on purpose: it reprojects to an arbitrary
    ``crs`` and lands the exact ``bbox`` + ``shape`` grid in a single pass, which
    pyramids' step-wise reproject/resample does not reproduce pixel-for-pixel.

    Args:
        source: The source EEDAI ``Dataset`` to window.
        window: The output window (bounds + CRS + grid + resampler); its ``bbox`` must
            be set (this is a windowed read, not the whole-asset path).

    Returns:
        The warped pyramids ``Dataset``.

    Raises:
        ReaderError: The read or warp failed.
    """
    bbox = window.bbox
    assert bbox is not None  # a windowed read always has an AOI
    native = _materialize(source, bbox, window.crs)
    warp_kwargs: dict[str, object] = {
        "format": "MEM",
        "outputBounds": list(bbox),
        "outputBoundsSRS": window.crs,
        "dstSRS": window.crs,
        "resampleAlg": _resample_alg(window.resample),
    }
    if window.shape is not None:
        rows, cols = window.shape
        warp_kwargs["width"] = cols
        warp_kwargs["height"] = rows
    elif window.scale is not None:
        warp_kwargs["xRes"] = window.scale
        warp_kwargs["yRes"] = window.scale

    out = gdal.Warp("", native.raster, **warp_kwargs)
    if out is None:
        raise ReaderError(
            f"Earth Engine read failed while windowing to {bbox} in {window.crs}: "
            f"{gdal.GetLastErrorMsg() or 'no detail'}"
        )
    return Dataset(out)


def _read_mixed_resolution(
    asset_id: str,
    *,
    bands: list[str],
    window: Window,
    credentials: EarthEngineCredentials,
    block_size: int | None,
) -> Dataset:
    """Read bands that span EEDAI subdataset (resolution) groups onto one grid.

    When an asset's requested bands differ in resolution / georeferencing — Sentinel-2's
    10 m, 20 m and 60 m groups, say — a single EEDAI open with all of them silently
    returns only one, because the driver exposes the groups as separate subdatasets and
    cannot serve them together. This reads each band on its own and warps every one to
    the *same* target ``window``, so they align exactly, then stacks them in the
    requested order into one multi-band ``Dataset``.

    A shared target grid is required: with the bands at different native resolutions
    there is no single "native" grid to fall back to, so the window's ``scale`` or
    ``shape`` must be given.

    Args:
        asset_id: The EE image asset id.
        bands: The requested band names, spanning >1 resolution group.
        window: The shared output window every band is warped to.
        credentials: Resolved credentials.
        block_size: EEDAI block size, or ``None`` for the default.

    Returns:
        One multi-band ``Dataset`` on the shared target grid, bands in request order.

    Raises:
        ReaderError: No ``scale`` / ``shape`` defines the shared grid, or a band read
            produced a grid that does not match the others.
    """
    if window.scale is None and window.shape is None:
        raise ReaderError(
            f"The requested bands {bands} span multiple Earth Engine resolution groups "
            "(subdatasets); pass 'scale' or 'shape' to resample them onto one grid, or "
            "request a single-resolution band set."
        )
    layers: list[np.ndarray] = []
    reference: Dataset | None = None
    for band in bands:
        with credentials.activate():
            single = _open_eedai(
                asset_id, bands=[band], credentials=credentials, block_size=block_size
            )
            try:
                windowed = _window(single, window)
            finally:
                single = None  # release the per-band EEDAI source
        array = np.asarray(windowed.io.read_array())
        layers.append(array if array.ndim == 2 else array[0])
        if reference is None:
            reference = windowed
        elif (
            windowed.shape[-2:] != reference.shape[-2:]
        ):  # pragma: no cover - defensive
            raise ReaderError(
                f"Band {band!r} windowed to {windowed.shape[-2:]}, which does not match "
                f"the shared grid {reference.shape[-2:]}."
            )
    assert reference is not None  # bands is non-empty, so the loop ran at least once
    stacked = np.stack(layers, axis=0)
    return Dataset.from_array(
        stacked,
        geo_ref=GeoReference(geo=reference.geotransform, epsg=reference.crs),
        no_data_value=reference.no_data_value[0],
    )


def _iso(value: str) -> str:
    """Normalise a date/datetime string to an ISO datetime for the lower bound.

    A bare date (``"2024-06-01"``) gains a midnight time component so it compares
    correctly against the catalog's ``startTime`` datetimes.

    Args:
        value: An ISO date or datetime string.

    Returns:
        An ISO datetime string (with a ``T`` time component).
    """
    return value if "T" in value else f"{value}T00:00:00"


def _end_clause(end: str) -> str:
    """Build the inclusive upper-bound filter fragment for ``startTime``.

    A bare ``end`` date resolves to a **next-day, exclusive** midnight bound
    (``startTime < <end+1day>T00:00:00``) so every scene acquired on the end date is
    kept regardless of its sub-second/timezone serialisation — avoiding the lexical
    edge of comparing against an ``end-of-day`` literal. An explicit ``end``
    datetime is treated as an inclusive instant (``startTime <= <end>``).

    Args:
        end: An ISO date or datetime string (already validated).

    Returns:
        An OGR attribute-filter fragment bounding ``startTime`` from above.
    """
    if "T" in end:
        return f"startTime <= '{end}'"
    next_day = (datetime.fromisoformat(end) + timedelta(days=1)).date().isoformat()
    return f"startTime < '{next_day}T00:00:00'"


def _require_iso(label: str, value: str) -> None:
    """Reject a non-ISO ``start``/``end`` before it reaches the catalog filter.

    Validating the date/datetime (it is interpolated into an OGR attribute-filter
    string) both catches typos early and blocks a stray quote from altering the
    filter.

    Args:
        label: The parameter name, for the error message.
        value: The candidate ISO date/datetime string.

    Raises:
        ReaderError: ``value`` is not a valid ISO date/datetime.
    """
    try:
        datetime.fromisoformat(value)
    except (ValueError, TypeError) as exc:
        raise ReaderError(
            f"{label!r} must be an ISO date or datetime, got {value!r}."
        ) from exc


def _bbox_to_4326(bbox: BBox, crs: str) -> BBox:
    """Reproject an AOI to EPSG:4326 for the EEDA catalog spatial filter.

    The EEDA catalog is queried in lon/lat, so a ``bbox`` expressed in another CRS
    is transformed to its EPSG:4326 envelope.

    Args:
        bbox: AOI ``(min_x, min_y, max_x, max_y)`` in ``crs``.
        crs: The CRS ``bbox`` is expressed in.

    Returns:
        The AOI's envelope in EPSG:4326 lon/lat.
    """
    # Short-circuit any CRS pyramids' resolver identifies as EPSG:4326 — the uppercase
    # and lowercase codes, ``"WGS84"`` and the whitespace-separated ``"WGS 84"`` (the
    # form ``osr.SpatialReference.GetName()`` emits, which ``SetFromUserInput`` rejects
    # with ``OGR Error: Corrupt data``), WKT whose datum is WGS84, and the
    # ``urn:ogc:def:crs:EPSG::4326`` form. Inputs the resolver cannot identify as a
    # specific EPSG code (e.g. ``OGC:CRS84``, plain-CRS84 URNs, projected CRSes without
    # an EPSG) still work — they just take the full transform path below, where
    # ``SetFromUserInput`` handles them (``OGC:CRS84`` round-trips as identity under
    # ``OAMS_TRADITIONAL_GIS_ORDER``) or raises if genuinely invalid.
    try:
        if epsg_from_user_input(crs) == 4326:
            return bbox
    except CRSError:  # resolver cannot identify the CRS; try the transform path
        pass
    source = osr.SpatialReference()
    source.SetFromUserInput(crs)
    source.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    target = osr.SpatialReference()
    target.ImportFromEPSG(4326)
    target.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    transform = osr.CoordinateTransformation(source, target)
    min_x, min_y, max_x, max_y = bbox
    # Densify each edge (not just the four corners) so an edge that bows outward under
    # the projection is fully captured. ``TransformBounds`` walks each edge with
    # ``_BBOX_DENSIFY_POINTS`` samples and returns the true envelope (#97).
    west, south, east, north = transform.TransformBounds(
        min_x, min_y, max_x, max_y, _BBOX_DENSIFY_POINTS
    )
    # ``TransformBounds`` returns ``(inf, inf, inf, inf)`` for a bbox outside the
    # projection domain, where the pre-densify four-corner path would raise
    # ``Point outside of projection domain``. Preserve that fail-loud guarantee rather
    # than smuggle infinities into ``SetSpatialFilterRect`` downstream (#97).
    if not all(math.isfinite(v) for v in (west, south, east, north)):
        raise ReaderError(
            f"Bbox {bbox} is outside the projection domain of {crs!r}; "
            f"back-transform to EPSG:4326 produced a not-finite envelope."
        )
    # ``TransformBounds`` signals an antimeridian wrap by returning ``west > east``.
    # Carry that signal through unchanged; :func:`_discover_scenes` detects it and
    # splits the EEDA spatial filter into east and west halves — tighter than widening
    # to ``(-180, 180)`` here would be for a narrow dateline-crossing AOI (#97).
    return (west, south, east, north)


def _geometry_bounds(geometry: object) -> BBox:
    """Return the ``(min_x, min_y, max_x, max_y)`` envelope of a polygon AOI.

    Args:
        geometry: A polygon AOI exposing ``total_bounds`` (a geopandas
            ``GeoDataFrame`` / ``GeoSeries``).

    Returns:
        The geometry's bounding box.

    Raises:
        ReaderError: The geometry does not expose ``total_bounds``.
    """
    bounds = getattr(geometry, "total_bounds", None)
    if bounds is None:
        raise ReaderError(
            "Pass a 'bbox', or a 'geometry' exposing 'total_bounds' (e.g. a "
            "geopandas GeoDataFrame)."
        )
    return (float(bounds[0]), float(bounds[1]), float(bounds[2]), float(bounds[3]))


def _geometry_in_crs(geometry: object, crs: str) -> object:
    """Reproject a polygon AOI to ``crs`` so its bounds and cutline align.

    A geopandas geometry that carries its own CRS is reprojected to ``crs`` (a
    no-op when already in it). A geometry without a ``crs`` / ``to_crs`` is
    assumed to already be in ``crs`` and returned unchanged.

    Args:
        geometry: The polygon AOI.
        crs: The target CRS (the reader's ``crs`` argument).

    Returns:
        The geometry expressed in ``crs``.
    """
    if getattr(geometry, "crs", None) is not None and hasattr(geometry, "to_crs"):
        return geometry.to_crs(crs)
    return geometry


def _apply_geometry(dataset: Dataset, geometry: object | None) -> Dataset:
    """Clip ``dataset`` to a polygon cutline, or return it unchanged.

    Args:
        dataset: The windowed dataset.
        geometry: A polygon mask (geopandas ``GeoDataFrame`` / pyramids
            ``FeatureCollection``), or ``None`` for no clip.

    Returns:
        The clipped dataset, or ``dataset`` when ``geometry`` is ``None``.
    """
    if geometry is None:
        return dataset
    return dataset.spatial.crop(mask=geometry)


def _clip_mosaic_to_geometry(
    merged: Dataset, geometry: object | None, path: str | Path
) -> Dataset:
    """Clip a file-backed mosaic to a polygon cutline, swapping the file in place.

    The tiled paths mosaic to ``path`` first, then (for a polygon AOI) apply the cutline
    to the finished mosaic. The mosaic handle still holds ``path`` open, so the clipped
    result is written to a sibling file and swapped in with ``os.replace`` — it cannot be
    overwritten in place. ``geometry`` of ``None`` returns ``merged`` unchanged.

    Args:
        merged: The file-backed mosaic ``Dataset`` reading ``path``.
        geometry: The polygon cutline, or ``None`` for no clip.
        path: The mosaic's on-disk path.

    Returns:
        A file-backed ``Dataset`` reading the clipped mosaic (or ``merged`` unchanged).
    """
    if geometry is None:
        return merged
    clipped = _apply_geometry(merged, geometry)
    tmp_clipped = f"{path}.cut.tif"
    clipped.io.to_file(tmp_clipped)
    clipped.close()
    merged.close()
    os.replace(tmp_clipped, str(path))
    return Dataset.read_file(str(path))


def _apply_nodata(
    dataset: Dataset,
    nodata: float | int | None,
    credentials: EarthEngineCredentials | None = None,
) -> Dataset:
    """Tag ``dataset``'s bands with a fill value, or return it unchanged.

    The EEDAI driver reports no no-data value (``GetNoDataValue()`` is ``None`` and
    the mask claims every pixel valid), so a real fill sentinel — e.g. GSW
    ``occurrence``'s ``-128`` — has to be supplied from the Earth Engine catalog by
    the caller. This marks that value as no-data on every band and, for the intended
    case — an **untagged integer** EEDAI source — recognises the sentinel without
    altering any pixel, so downstream masking treats fill as fill. ``None`` leaves the
    dataset untagged — an unknown fill is left explicit rather than guessed.

    Two edge cases the caller should know (``nodata`` is meant for the single-image
    EEDAI read, where neither applies): on a **float** source any ``NaN`` cells are
    remapped to the new sentinel (pixels change), and on a dataset that **already
    carries a different nodata** only the metadata is re-tagged — the existing fill
    pixels are not remapped, so they are left unrecognised.

    Args:
        dataset: The dataset to tag.
        nodata: The fill value to mark as no-data, or ``None`` to leave it untagged.
        credentials: Credentials to re-pin onto a re-read file-backed result (so the
            swap preserves the ``_retain_credentials`` pin every other return path
            carries), or ``None`` to skip re-pinning.

    Returns:
        The tagged dataset. An in-memory result is tagged in place; a file-backed
        result (``path`` write / tiled mosaic) has the tag streamed into its file and a
        fresh file-backed dataset reading it is returned.
    """
    if nodata is None:
        return dataset
    backing = dataset.raster.GetDescription()
    if backing and os.path.isfile(backing):
        # File-backed result: stream the tag into a sibling file and swap it in, so the
        # on-disk file carries the fill and the returned dataset stays file-backed — and
        # a tiled read keeps its bounded memory. An in-place tag would instead CreateCopy
        # the whole raster into RAM (MEM driver) and leave the on-disk file untagged.
        tagged_tmp = f"{backing}.nodata.tif"
        tagged = dataset.bands.change_no_data_value(nodata, path=tagged_tmp)
        tagged.close()
        dataset.close()
        os.replace(tagged_tmp, backing)
        reread = Dataset.read_file(backing)
        # Re-pin credentials the fresh read would otherwise drop, so a path+nodata read
        # matches every other return path (which carry the _retain_credentials pin).
        if credentials is not None:
            _retain_credentials(reread, credentials)
        return reread
    return dataset.bands.change_no_data_value(nodata, inplace=True)


def _retain_credentials(obj: object, credentials: EarthEngineCredentials) -> object:
    """Pin ``credentials`` onto a returned object so its resources outlive it.

    An inline-JSON :class:`EarthEngineCredentials` owns a temp key file removed by
    a finalizer when the credentials are collected. The returned
    ``Dataset``/``DatasetCollection`` only captures ``gdal_env()`` (the path
    string), so without this the file would vanish while the object still names
    it. Attaching the credentials keeps them (and the file) alive for the object's
    lifetime.
    """
    obj._ee_credentials = credentials  # type: ignore[attr-defined]
    return obj


def _field_int(feature: object, key: str) -> int:
    """Read an EEDA feature field as an ``int``, tolerating absence/blanks.

    The catalog's numeric cost fields serialise as strings; a missing or empty
    field (or an unparseable one) yields ``0`` so a scene record is always complete.
    """
    raw = feature.GetFieldAsString(key)  # type: ignore[attr-defined]
    try:
        return int(float(raw)) if raw else 0
    except (TypeError, ValueError):
        return 0


def _field_float(feature: object, key: str) -> float:
    """Read an EEDA feature field as a ``float``, tolerating absence/blanks.

    A missing/empty/unparseable field yields ``0.0`` (see :func:`_field_int`).
    """
    raw = feature.GetFieldAsString(key)  # type: ignore[attr-defined]
    try:
        return float(raw) if raw else 0.0
    except (TypeError, ValueError):
        return 0.0


def _discover_scenes(
    asset_id: str,
    *,
    start: str,
    end: str,
    bbox_4326: BBox,
    credentials: EarthEngineCredentials,
    property_filter: str | None = None,
) -> list[_Scene]:
    """Discover ``ImageCollection`` scenes over a date range + AOI via EEDA.

    This is a network seam: tests monkeypatch it so CI needs no live account.

    Args:
        asset_id: EE ``ImageCollection`` id (e.g. ``"COPERNICUS/S2_SR_HARMONIZED"``).
        start: Inclusive ISO start of the acquisition window.
        end: Inclusive ISO end of the acquisition window.
        bbox_4326: AOI envelope in EPSG:4326 lon/lat.
        credentials: Resolved credentials whose config authorises the query.
        property_filter: Optional OGR attribute-filter fragment on the collection's
            own property fields (e.g. ``"CLOUDY_PIXEL_PERCENTAGE < 20"``), ANDed with
            the time/space selection. Evaluated client-side over the fetched page (see
            Note), so it trims pixel fetches, not the catalog query. Interpolated
            verbatim into the OGR filter and not escaped/validated (unlike the dates,
            which ``_require_iso`` validates) — must not be built from untrusted input.

    Returns:
        Scenes intersecting the AOI within the window, sorted by acquisition time,
        each carrying its EEDA cost metadata (band count, dimensions, size).

    Note:
        Both bounds filter on ``startTime`` (acquisition start), which preserves the
        window's inclusive-end intent for the point-in-time scenes these collections
        hold. Only ``startTime >=`` is pushed to the EEDA server; the ``startTime``
        upper bound and any ``property_filter`` are evaluated client-side over the
        returned page. Moving the upper bound to a server-side ``endTime <=`` would
        push both ends down, but it selects a *different* set at the boundary for
        scenes whose acquisition spans the end instant (start before, end after), so
        it is a deliberate semantic change and is not adopted here (see #67).

    Raises:
        ReaderError: The EEDA collection could not be opened, or ``start`` / ``end``
            is not a valid ISO date/datetime.
    """
    _require_iso("start", start)
    _require_iso("end", end)
    with credentials.activate():
        catalog = gdal.OpenEx(
            _EEDA_PREFIX,
            gdal.OF_VECTOR | gdal.OF_VERBOSE_ERROR,
            open_options=[f"COLLECTION={asset_id}"],
        )
    if catalog is None:
        raise ReaderError(
            f"Earth Engine collection {asset_id!r} could not be opened via EEDA: "
            f"{gdal.GetLastErrorMsg() or 'no detail'}"
        )
    layer = catalog.GetLayer(0)
    # Select by acquisition time (``startTime``): lower bound at the start date's
    # midnight, upper bound as a next-day-exclusive midnight for a bare end date so
    # every scene acquired on the end date is kept regardless of serialisation. A
    # caller ``property_filter`` (e.g. cloud cover) is ANDed on; OGR evaluates it
    # client-side over the page since the EEDA server pushes down only the time bound.
    time_filter = f"startTime >= '{_iso(start)}' AND {_end_clause(end)}"
    attribute_filter = (
        f"{time_filter} AND ({property_filter})" if property_filter else time_filter
    )
    layer.SetAttributeFilter(attribute_filter)
    min_x, min_y, max_x, max_y = bbox_4326
    # :func:`_bbox_to_4326` reports an antimeridian-crossing AOI by returning
    # ``west > east`` — OGR's ``SetSpatialFilterRect`` would normalise that to
    # ``[min(w, e), max(w, e)]`` (the wrong half of the globe), so split into the
    # east and west halves and run two filter+scan passes. For a non-wrapping AOI
    # the single-pass shape is preserved. Scenes whose geometry falls on the
    # dateline would be returned by both passes, so dedupe by
    # ``(startTime, connection)`` (#97).
    if min_x > max_x:
        rects = [
            (-180.0, min_y, max_x, max_y),
            (min_x, min_y, 180.0, max_y),
        ]
    else:
        rects = [(min_x, min_y, max_x, max_y)]
    scenes: list[_Scene] = []
    seen: set[tuple[str, str]] = set()
    for rect in rects:
        layer.SetSpatialFilterRect(*rect)
        for feature in layer:
            connection = feature.GetFieldAsString("gdal_dataset")
            if not connection:
                continue
            start_time = feature.GetFieldAsString("startTime")
            key = (start_time, connection)
            if key in seen:
                continue
            seen.add(key)
            scenes.append(
                _Scene(
                    connection=connection,
                    time=start_time,
                    band_count=_field_int(feature, "band_count"),
                    width=_field_int(feature, "band_max_width"),
                    height=_field_int(feature, "band_max_height"),
                    pixel_size=_field_float(feature, "band_min_pixel_size"),
                    crs=feature.GetFieldAsString("band_crs"),
                    size_bytes=_field_int(feature, "sizeBytes"),
                )
            )
    return sorted(scenes, key=lambda s: (s.time, s.connection))


def _read_scenes_aligned(
    scenes: list[_Scene],
    *,
    window: Window,
    bands: list[str] | None,
    credentials: EarthEngineCredentials,
    block_size: int | None = None,
) -> list[Dataset]:
    """Read every scene windowed to one common grid.

    When neither ``scale`` nor ``shape`` is given, the first scene's native
    windowed size fixes the grid and the rest are resampled to match — so the
    stack is always alignable into a cube / reducible into a composite.

    Args:
        scenes: The scenes to read.
        window: The output window (bounds + CRS + grid + resampler) shared by every
            scene.
        bands: Band names to request, or ``None`` for all.
        credentials: Resolved credentials.
        block_size: EEDAI block size (pixels per side) for each scene's open, or
            ``None`` for the conservative default.

    Returns:
        One windowed pyramids ``Dataset`` per scene, all on the same grid.

    Raises:
        ReaderError: A scene's requested bands span multiple resolution groups
            (subdatasets), which cannot be aligned across scenes (#58).
    """
    windowed: list[Dataset] = []
    target = window
    for scene in scenes:
        src = _open_eedai(
            scene.connection,
            bands=bands,
            credentials=credentials,
            block_size=block_size,
        )
        # Release the EEDAI source handle whether the window succeeds or raises;
        # the windowed result is a self-contained in-memory copy that no longer
        # needs it.
        try:
            # A single EEDAI open cannot serve bands from different subdataset
            # (resolution) groups — it silently returns just one. Detect the drop by
            # band count and fail loudly here too (#58), rather than compositing /
            # stacking a silent subset the way the single-image path used to.
            if bands is not None and src.band_count < len(bands):
                raise ReaderError(
                    f"The requested bands {bands} span multiple Earth Engine "
                    "resolution groups (subdatasets), which the composite/collection "
                    "reader cannot align across scenes; request a single-resolution "
                    "band set."
                )
            windowed_scene = _window(src, target)
            if target.shape is None and target.scale is None:
                # First scene's native window fixes the grid for the rest.
                target = target._replace(
                    shape=(windowed_scene.rows, windowed_scene.columns)
                )
            windowed.append(windowed_scene)
        finally:
            src = None
    return windowed


def _reduce_mosaic(stack: np.ndarray, nodata: float | None) -> np.ndarray:
    """Mosaic reducer: per pixel, the first non-nodata value down the scene axis."""
    if nodata is None:
        return np.asarray(stack[0])
    masked = np.ma.masked_equal(stack, nodata)
    result = np.ma.masked_all(stack.shape[1:], dtype=stack.dtype)
    for index in range(stack.shape[0]):
        fill = result.mask & ~np.ma.getmaskarray(masked)[index]
        result[fill] = masked[index][fill]
    return np.ma.filled(result, nodata)


def _reduce_mode(stack: np.ndarray, nodata: float | None) -> np.ndarray:
    """Mode reducer: per pixel, the most frequent (non-nodata) value.

    Ties resolve to the smallest value. Windows are small, so a per-pixel
    ``Counter`` over the scene axis is fast enough.
    """
    from collections import Counter

    def _pick(values: np.ndarray) -> object:
        kept = [v for v in values.tolist() if nodata is None or v != nodata]
        if not kept:
            # ``kept`` is only empty when every sample equals ``nodata`` (with
            # ``nodata`` unset, the filter keeps everything).
            return nodata
        counts = Counter(kept)
        top = max(counts.values())
        return min(v for v, c in counts.items() if c == top)

    return np.apply_along_axis(_pick, 0, stack)


def _reduce(stack: np.ndarray, reducer: str, nodata: float | None) -> np.ndarray:
    """Reduce a scene stack over its leading (scene) axis.

    Args:
        stack: Array shaped ``(scenes, ...)`` — the aligned scene stack.
        reducer: One of :data:`REDUCERS` (``"median"`` / ``"mean"`` / ``"min"`` /
            ``"max"`` / ``"sum"`` / ``"mode"`` / ``"mosaic"``).
        nodata: Nodata value to mask out before reducing, or ``None``.

    Returns:
        The reduced array (scene axis removed). Value-preserving reducers
        (``min`` / ``max`` / ``mode`` / ``mosaic``) keep the stack dtype;
        ``mean`` / ``median`` keep NumPy's (floating) result dtype so they are
        not truncated, and ``sum`` keeps its widened accumulator dtype so it does
        not overflow.

    Raises:
        ValueError: ``reducer`` is not a known reducer.
    """
    if reducer in _STAT_REDUCERS:
        masked_fn, plain_fn = _STAT_REDUCERS[reducer]
        if nodata is None:
            reduced = plain_fn(stack, axis=0)
        else:
            reduced = np.ma.filled(
                masked_fn(np.ma.masked_equal(stack, nodata), axis=0), nodata
            )
    elif reducer == "mosaic":
        reduced = _reduce_mosaic(stack, nodata)
    elif reducer == "mode":
        reduced = _reduce_mode(stack, nodata)
    else:
        raise ValueError(
            f"Unknown reducer {reducer!r}; choose from {sorted(REDUCERS)}."
        )
    reduced = np.asarray(reduced)
    if reducer in _VALUE_PRESERVING_REDUCERS:
        # These only ever return values already present in the stack, so casting
        # back to its dtype is lossless (and keeps e.g. an int band integral).
        return reduced.astype(stack.dtype)
    # mean/median (fractional) and sum (can exceed the stack range) return float64
    # so they are neither truncated nor overflowed (float64 represents integer
    # sums exactly up to 2**53, well beyond any realistic pixel total).
    return reduced.astype(np.float64)


def _composite(
    windowed: list[Dataset],
    reducer: str,
    credentials: EarthEngineCredentials,
    geometry: object | None = None,
) -> Dataset:
    """Reduce aligned scenes into a single composite ``Dataset``.

    The per-band nodata is taken from the **first** scene and applied to every
    band of the composite — an ``ImageCollection``'s scenes share a per-band nodata
    by construction, so this holds for real collections.

    Args:
        windowed: Aligned windowed scene datasets (all on the same grid).
        reducer: The client-side reducer to apply over the scene axis.
        credentials: Resolved credentials (carried onto the returned ``Dataset``).
        geometry: Optional polygon cutline to clip the composite to.

    Returns:
        A single composite pyramids ``Dataset``.

    Raises:
        ReaderError: The scenes have mismatched band counts.
    """
    template = windowed[0]
    band_count = template.band_count
    for scene in windowed[1:]:
        if scene.band_count != band_count:
            raise ReaderError(
                "Earth Engine scenes have mismatched band counts "
                f"({band_count} vs {scene.band_count}); cannot composite."
            )
    nodatas = [template.no_data_value[index] for index in range(band_count)]
    stack = np.stack([scene.io.read_array() for scene in windowed], axis=0)
    if stack.ndim == 4:
        # (scenes, bands, rows, cols) — reduce each band with its own nodata.
        reduced = np.stack(
            [
                _reduce(stack[:, band], reducer, nodatas[band])
                for band in range(band_count)
            ],
            axis=0,
        )
    else:
        reduced = _reduce(stack, reducer, nodatas[0])
    # Scenes of one ImageCollection share a per-band nodata, so collapse the list to
    # a single sentinel (or ``None`` for no nodata) and let pyramids build the raster.
    band_nodata = nodatas[0] if len(set(nodatas)) == 1 else nodatas
    composite = Dataset.from_array(
        reduced,
        geo_ref=GeoReference(
            geo=template.geotransform, epsg=crs_spec(template.epsg, template.crs)
        ),
        no_data_value=band_nodata,
    )
    return _apply_geometry(composite, geometry)


def _composite_read(
    asset_id: str,
    *,
    bands: list[str] | None,
    window: Window,
    start: str | None,
    end: str | None,
    reducer: str | None,
    geometry: object | None,
    credentials: EarthEngineCredentials,
    path: str | Path | None = None,
    block_size: int | None = None,
    property_filter: str | None = None,
    tile_size: int | None = None,
) -> Dataset:
    """Reduce an ``ImageCollection`` over a date range into one composite ``Dataset``.

    The ``ImageCollection`` branch of :func:`from_earthengine`; see it for the
    argument semantics. When ``path`` is given the composite is written there and a
    file-backed ``Dataset`` reading it is returned. When ``tile_size`` is given the
    reduction streams to disk tile by tile (:func:`_tiled_composite_read`).

    Raises:
        ValueError: ``reducer`` is missing or the ``start``/``end``/``bbox`` trio is
            incomplete.
        ReaderError: The date range + AOI matched no scenes.
    """
    if reducer is None:
        raise ValueError(
            "'start'/'end' select an ImageCollection; pass 'reducer' for a single "
            "composite, or use collection_from_earthengine() for a DatasetCollection."
        )
    if start is None or end is None or window.bbox is None:
        raise ValueError(
            "The composite mode requires 'start', 'end', and a 'bbox' or 'geometry'."
        )
    if tile_size is not None:
        # from_earthengine's validation guarantees a path accompanies tile_size.
        if path is None:  # pragma: no cover - guaranteed by from_earthengine
            raise ReaderError("A tiled composite requires a 'path'.")
        return _tiled_composite_read(
            asset_id,
            bands=bands,
            window=window,
            start=start,
            end=end,
            reducer=reducer,
            geometry=geometry,
            credentials=credentials,
            path=path,  # required by from_earthengine when tile_size is set
            block_size=block_size,
            property_filter=property_filter,
            tile_size=tile_size,
        )
    scenes = _discover_scenes(
        asset_id,
        start=start,
        end=end,
        bbox_4326=_bbox_to_4326(window.bbox, window.crs),
        credentials=credentials,
        property_filter=property_filter,
    )
    if not scenes:
        raise ReaderError(
            f"No Earth Engine scenes for {asset_id!r} in [{start}, {end}] over "
            f"{window.bbox}."
        )
    # Keep the credential config in effect across the scene reads (the EEDAI pixel
    # fetch is the ``gdal.Warp`` inside `_read_scenes_aligned`), then restore it.
    with credentials.activate():
        windowed = _read_scenes_aligned(
            scenes,
            window=window,
            bands=bands,
            credentials=credentials,
            block_size=block_size,
        )
    composite = _composite(windowed, reducer, credentials, geometry)
    if path is not None:
        composite.io.to_file(str(path))
        composite = Dataset.read_file(str(path))
    return _retain_credentials(composite, credentials)


def _read_scene_tile(
    scenes: list[_Scene],
    *,
    fill_source: Dataset,
    tile: Window,
    cell_x: float,
    cell_y: float,
    halo: tuple[int, int, int, int],
    bands: list[str] | None,
    credentials: EarthEngineCredentials,
    block_size: int | None,
) -> list[Dataset]:
    """Warp every scene to one tile grid, filling scenes whose footprint misses it.

    The tiled composite reduces the *global* scene set on each tile; a scene whose
    footprint does not reach this tile contributes an all-fill tile — exactly what the
    un-tiled warp lays down where a scene does not cover — so the per-tile reduction is
    identical to the un-tiled reduction over that ground. Each covering scene is read
    with the per-edge ``halo`` (:func:`_read_tile_with_halo`): the scenes reproject to
    ``crs``, so a warped output pixel next to a seam needs source neighbours from the
    adjacent tile to sample identically to the un-tiled read.

    Args:
        scenes: The globally-discovered scenes, in order.
        fill_source: An opened scene (for band count / dtype / fill) used to build the
            all-fill tile for a non-intersecting scene.
        tile: The tile's ``Window`` (its ``bbox`` / ``shape`` are the tile's sub-bounds
            and ``(rows, cols)``).
        cell_x: Output pixel width in ``crs`` units.
        cell_y: Output pixel height in ``crs`` units.
        halo: Per-edge ``(left, right, top, bottom)`` margins in output pixels.
        bands: Band names to request, or ``None`` for all.
        credentials: Resolved credentials.
        block_size: EEDAI block size, or ``None`` for the default.

    Returns:
        One windowed ``Dataset`` per scene, all on the tile grid.
    """
    assert tile.bbox is not None and tile.shape is not None
    windowed: list[Dataset] = []
    for scene in scenes:
        src = _open_eedai(
            scene.connection,
            bands=bands,
            credentials=credentials,
            block_size=block_size,
        )
        try:
            tile_ds = _read_tile_with_halo(
                src, tile, cell_x=cell_x, cell_y=cell_y, halo=halo
            )
        except ReaderError as exc:
            if "does not intersect" not in str(exc):
                raise
            tile_ds = _nodata_tile(
                fill_source,
                tile.bbox,
                tile.shape,
                tile.crs,
                fill_source.no_data_value[0],
            )
        finally:
            src = None
        windowed.append(tile_ds)
    return windowed


def _iter_tiles(
    window: Window, tile_size: int, halo_size: int
) -> Iterator[tuple[Window, tuple[int, int, int, int], float, float]]:
    """Yield each tile of ``window``'s grid: its ``Window``, per-edge halo, cell sizes.

    Splits the output grid into ``tile_size`` blocks and, for each, produces the tile's
    window (sub-bounds at the tile's exact shape) and a per-edge
    ``(left, right, top, bottom)`` halo that is ``halo_size`` only on edges shared with a
    neighbouring tile — the outer window edges keep a zero halo so the mosaic border
    matches the un-tiled read. ``cell_x`` / ``cell_y`` (constant across tiles) are the
    grid's output pixel sizes, needed to grow a tile by its halo.

    Args:
        window: The full output window to tile (its ``bbox`` must be set).
        tile_size: Maximum tile size in pixels per side.
        halo_size: The per-edge halo in output pixels for an interior edge.

    Yields:
        ``(tile, halo, cell_x, cell_y)`` per tile, in row-major order.
    """
    assert window.bbox is not None
    rows, cols, cell_x, cell_y = _tile_grid(window.bbox, window.scale, window.shape)
    min_x, _, _, max_y = window.bbox
    for row0, row1 in _tile_edges(rows, tile_size):
        for col0, col1 in _tile_edges(cols, tile_size):
            sub_bbox = (
                min_x + col0 * cell_x,
                max_y - row1 * cell_y,
                min_x + col1 * cell_x,
                max_y - row0 * cell_y,
            )
            tile = window._for_tile(sub_bbox, (row1 - row0, col1 - col0))
            halo = (
                halo_size if col0 > 0 else 0,
                halo_size if col1 < cols else 0,
                halo_size if row0 > 0 else 0,
                halo_size if row1 < rows else 0,
            )
            yield tile, halo, cell_x, cell_y


def _tiled_composite_read(
    asset_id: str,
    *,
    bands: list[str] | None,
    window: Window,
    start: str,
    end: str,
    reducer: str,
    geometry: object | None,
    credentials: EarthEngineCredentials,
    path: str | Path,
    block_size: int | None,
    property_filter: str | None,
    tile_size: int,
) -> Dataset:
    """Stream an oversize ``ImageCollection`` composite to disk, tile by tile.

    The output grid over ``bbox`` is split into ``tile_size`` blocks. The scenes are
    discovered **once** over the whole window, and **each tile reduces that same scene
    stack over its own sub-window** (:func:`_read_scene_tile`) — the reduction happens
    wholly within a tile, so a seam is a mosaic boundary, never a reduction boundary,
    and the mosaic is identical to the un-tiled composite for every reducer. Tiles are
    written to temporary rasters and mosaicked with :func:`_mosaic_tiles`; a polygon
    ``geometry`` is applied as a cutline to the finished mosaic (its envelope having
    bounded the tiling), as in the single-image tiled path.

    Performance: every scene is re-opened for **every** tile (``_read_scene_tile`` opens
    each scene's EEDAI handle per tile), i.e. ``O(n_tiles × n_scenes)`` opens — each a
    network round-trip / egress in live use. This is the price of the bounded per-tile
    memory; a large scene stack over many tiles multiplies the open cost, so size
    ``tile_size`` with the scene count in mind.

    Args:
        asset_id: EE ``ImageCollection`` id.
        bands: Band names to request, or ``None`` for all.
        window: The output window (bounds + CRS + grid + resampler) to tile.
        start: Inclusive ISO start of the acquisition window.
        end: Inclusive ISO end of the acquisition window.
        reducer: Client-side reducer applied to each tile's scene stack.
        geometry: Optional polygon cutline applied to the finished mosaic.
        credentials: Resolved credentials.
        path: Destination raster path for the mosaic.
        block_size: EEDAI block size, or ``None`` for the default.
        property_filter: Optional scene property filter, applied at discovery.
        tile_size: Maximum tile size in pixels per side.

    Returns:
        A file-backed pyramids ``Dataset`` reading the mosaic at ``path``.

    Raises:
        ReaderError: The date range + AOI matched no scenes anywhere in the window.
    """
    assert window.bbox is not None  # a tiled composite always has an AOI
    # Confirm the window has scenes and grab a nodata/band-count reference from the
    # first scene's metadata (no pixel fetch), used to fill tiles no scene covers.
    scenes = _discover_scenes(
        asset_id,
        start=start,
        end=end,
        bbox_4326=_bbox_to_4326(window.bbox, window.crs),
        credentials=credentials,
        property_filter=property_filter,
    )
    if not scenes:
        raise ReaderError(
            f"No Earth Engine scenes for {asset_id!r} in [{start}, {end}] over "
            f"{window.bbox}."
        )
    # Scenes reproject to ``crs``, so even a ``nearest`` warp needs a small halo at a
    # seam to sample the same source pixel the un-tiled warp does; floor it at 2.
    halo_size = max(2, _resample_halo(window.resample))
    tmp_dir = tempfile.mkdtemp(prefix="ee_composite_tiles_")
    tile_paths: list[str] = []
    tile_nodata: float | None = None
    try:
        with credentials.activate():
            probe = _open_eedai(
                scenes[0].connection,
                bands=bands,
                credentials=credentials,
                block_size=block_size,
            )
            try:
                # Cross-subdataset (resolution-group) bands come back as a silent
                # one-band subset from a single EEDAI open; fail loudly here too (#58),
                # as the un-tiled composite / single-image paths do, rather than
                # mosaicking a dropped-band composite. The probe scene is representative
                # (a collection's scenes share a band structure).
                if bands is not None and probe.band_count < len(bands):
                    raise ReaderError(
                        f"The requested bands {bands} span multiple Earth Engine "
                        "resolution groups (subdatasets), which the tiled composite "
                        "reader cannot align across scenes; request a single-resolution "
                        "band set."
                    )
                for index, (tile, halo, cell_x, cell_y) in enumerate(
                    _iter_tiles(window, tile_size, halo_size)
                ):
                    # Reduce the SAME globally-discovered scenes over this tile (filling
                    # a scene whose footprint misses it, as the un-tiled warp does), so
                    # the tiled composite equals the un-tiled one and each reduction
                    # stays wholly within a tile (a seam is a mosaic boundary).
                    windowed = _read_scene_tile(
                        scenes,
                        fill_source=probe,
                        tile=tile,
                        cell_x=cell_x,
                        cell_y=cell_y,
                        halo=halo,
                        bands=bands,
                        credentials=credentials,
                        block_size=block_size,
                    )
                    tile_ds = _composite(windowed, reducer, credentials, None)
                    if tile_nodata is None:
                        tile_nodata = tile_ds.no_data_value[0]
                    tile_path = os.path.join(tmp_dir, f"tile_{index}.tif")
                    tile_ds.io.to_file(tile_path)
                    tile_ds.close()
                    tile_paths.append(tile_path)
            finally:
                probe = None  # release the reference scene handle
        _mosaic_tiles(tile_paths, str(path), tile_nodata)
    finally:
        gc.collect()
        shutil.rmtree(tmp_dir, ignore_errors=True)
    merged = Dataset.read_file(str(path))
    merged = _clip_mosaic_to_geometry(merged, geometry, path)
    return _retain_credentials(merged, credentials)


def _read_whole_asset(
    asset_id: str,
    *,
    window: Window,
    bands: list[str] | None,
    credentials: EarthEngineCredentials,
    block_size: int | None,
) -> Dataset:
    """Lazily open a whole EE asset (no ``bbox``) as a ``Dataset``.

    A whole-asset read has no target grid, so any windowing option (a non-default CRS /
    scale / shape / resample) is rejected, and bands that span resolution groups cannot
    be aligned — they fail loudly rather than the driver silently returning one group
    (#58). The lazy ``Dataset``'s deferred pixel reads authenticate from its own
    ``gdal_env`` (attached by ``_open_eedai``), never the process-global config (#68).

    Args:
        asset_id: The EE image asset id.
        window: The requested window — its ``bbox`` is ``None`` here; its other fields
            must be at their defaults (no windowing without a ``bbox``).
        bands: Band names to request, or ``None`` for all.
        credentials: Resolved credentials.
        block_size: EEDAI block size, or ``None`` for the default.

    Returns:
        The whole-asset ``Dataset``, credential-pinned.

    Raises:
        ReaderError: A windowing option was set without a ``bbox``, or the requested
            bands span multiple resolution groups.
    """
    if (
        window.scale is not None
        or window.shape is not None
        or window.crs != _DEFAULT_CRS
        or window.resample != "nearest"
    ):
        raise ReaderError(
            "A 'bbox' is required to window an Earth Engine asset when 'crs', 'scale', "
            "'shape', or 'resample' is set (assets are global/huge)."
        )
    dataset = _open_eedai(
        asset_id, bands=bands, credentials=credentials, block_size=block_size
    )
    if bands is not None and dataset.band_count < len(bands):
        raise ReaderError(
            f"The requested bands {bands} span multiple Earth Engine resolution "
            "groups (subdatasets), so a whole-asset read cannot return them together. "
            "Pass a 'bbox' with a 'scale' or 'shape' to resample them onto one grid, "
            "or request a single-resolution band set."
        )
    return _retain_credentials(dataset, credentials)


def _single_image_read(
    asset_id: str,
    *,
    bands: list[str] | None,
    window: Window,
    geometry: object | None,
    credentials: EarthEngineCredentials,
    tile_size: int | None = None,
    path: str | Path | None = None,
    block_size: int | None = None,
) -> Dataset:
    """Read a single EE ``Image`` asset into a ``Dataset``.

    The single-``Image`` branch of :func:`from_earthengine`; see it for the
    argument semantics.

    Raises:
        ReaderError: A windowing option is set without a ``bbox``, or the asset
            could not be opened / windowed.
    """
    if window.bbox is None:
        return _read_whole_asset(
            asset_id,
            window=window,
            bands=bands,
            credentials=credentials,
            block_size=block_size,
        )

    # Keep the credential config in effect across the open AND the windowing read
    # (the EEDAI pixel fetch is the block-aligned RasterIO inside `_window`), then
    # restore it — no process-global leak for the windowed path.
    with credentials.activate():
        src = _open_eedai(
            asset_id, bands=bands, credentials=credentials, block_size=block_size
        )
        try:
            # A single EEDAI open cannot serve bands from different subdataset
            # (resolution) groups: it silently returns just one. Detect the drop by
            # band count and route to the per-band resample path instead of returning
            # a silent subset (#58).
            mixed_resolution = bands is not None and src.band_count < len(bands)
            if mixed_resolution and tile_size is not None:
                raise ReaderError(
                    "The requested bands span multiple Earth Engine resolution groups "
                    "(subdatasets), which the 'tile_size' streamer does not support; "
                    "request a single-resolution band set to tile."
                )
            if mixed_resolution:
                windowed_single = None  # built after the source is released, below
            elif tile_size is not None:
                # Stream a large window to disk one tile at a time (bounded memory),
                # reusing the single open EEDAI handle for every tile. from_earthengine
                # guarantees a path accompanies tile_size.
                if path is None:  # pragma: no cover - guaranteed by from_earthengine
                    raise ReaderError("A tiled read requires a 'path'.")
                merged = _tiled_windowed_read(
                    src, window=window, tile_size=tile_size, path=path
                )
                # A polygon AOI tiles its envelope, then the cutline is applied to the
                # assembled mosaic — so the tiled result matches the un-tiled cutline
                # read, pixels outside the polygon masked (#64).
                merged = _clip_mosaic_to_geometry(merged, geometry, path)
                return _retain_credentials(merged, credentials)
            else:
                windowed_single = _window(src, window)
        finally:
            src = None  # release the EEDAI source whether the window succeeds or not
    if mixed_resolution:
        assert bands is not None  # mixed_resolution is only set for a band request
        # Read each band on its own and warp them all to the same target grid, then
        # stack — the bands align because they share the window.
        windowed_single = _read_mixed_resolution(
            asset_id,
            bands=bands,  # non-empty (mixed_resolution requires it)
            window=window,
            credentials=credentials,
            block_size=block_size,
        )
    # ``windowed_single`` is a fully-materialised in-memory Dataset (the warp read
    # every pixel eagerly), so it needs no credential env for any deferred read.
    windowed_dataset = _apply_geometry(windowed_single, geometry)
    if path is not None:
        # Persist the windowed result and hand back a file-backed Dataset.
        windowed_dataset.io.to_file(str(path))
        windowed_dataset = Dataset.read_file(str(path))
    return _retain_credentials(windowed_dataset, credentials)


def _tile_edges(size: int, tile_size: int) -> list[tuple[int, int]]:
    """Split ``[0, size)`` into consecutive ``(start, end)`` blocks of ``tile_size``.

    Args:
        size: Total number of pixels along the axis.
        tile_size: Maximum block length; the final block may be shorter.

    Returns:
        ``(start, end)`` pairs (end exclusive) covering ``[0, size)`` in order.

    Examples:
        - A grid that does not divide evenly keeps a short final block:
            ```python
            >>> from pyramids_eo.earthengine.reader import _tile_edges
            >>> _tile_edges(10, 4)
            [(0, 4), (4, 8), (8, 10)]

            ```
        - An exact multiple splits into equal blocks:
            ```python
            >>> _tile_edges(6, 3)
            [(0, 3), (3, 6)]

            ```
    """
    return [(i, min(i + tile_size, size)) for i in range(0, size, tile_size)]


def _nodata_tile(
    source: Dataset,
    sub_bbox: BBox,
    shape: tuple[int, int],
    crs: str,
    nodata: float | None,
) -> Dataset:
    """Build an all-nodata tile for a sub-window fully outside the asset footprint.

    Reproduces what the un-tiled warp puts there: the source's band count and dtype,
    filled with its nodata (or ``0`` when the source has none, matching the warp's
    default fill), on the tile's exact grid.

    Args:
        source: The opened EEDAI source ``Dataset`` (for band count and dtype).
        sub_bbox: The tile's bounds ``(min_x, min_y, max_x, max_y)`` in ``crs``.
        shape: The tile's ``(rows, cols)``.
        crs: Target CRS.
        nodata: The source nodata to fill with, or ``None`` for a no-nodata source.

    Returns:
        An in-memory pyramids ``Dataset`` covering ``sub_bbox`` filled with nodata.
    """
    rows, cols = shape
    min_x, min_y, max_x, max_y = sub_bbox
    fill = nodata if nodata is not None else 0
    array = np.full((source.band_count, rows, cols), fill, dtype=source.numpy_dtype[0])
    geo = (min_x, (max_x - min_x) / cols, 0.0, max_y, 0.0, -(max_y - min_y) / rows)
    return Dataset.from_array(
        array, geo_ref=GeoReference(geo=geo, epsg=crs), no_data_value=nodata
    )


def _tile_grid(
    bbox: BBox, scale: float | None, shape: tuple[int, int] | None
) -> tuple[int, int, float, float]:
    """Compute the tiled output grid ``(rows, cols, cell_x, cell_y)`` over ``bbox``.

    A ``shape`` read fits the grid exactly to the bbox (as ``gdal.Warp`` does with
    width/height + outputBounds). A ``scale`` read keeps the pixel size == ``scale``
    and sizes the grid the way ``gdal.Warp`` does with ``xRes``/``yRes`` — round-half-up
    via GDAL's exact ``int((extent + res/2) / res)`` (bit-identical), extent =
    origin + n*scale (which may extend past the bbox) — reproducing the un-tiled
    scale read exactly.

    Args:
        bbox: Output bounds ``(min_x, min_y, max_x, max_y)``.
        scale: Output pixel size, or ``None`` when ``shape`` is set.
        shape: Output ``(rows, cols)``, or ``None`` when ``scale`` is set.

    Returns:
        ``(rows, cols, cell_x, cell_y)`` for the full output grid.
    """
    min_x, min_y, max_x, max_y = bbox
    if shape is not None:
        rows, cols = shape
        return rows, cols, (max_x - min_x) / cols, (max_y - min_y) / rows
    if scale is None:  # pragma: no cover - from_earthengine guarantees scale/shape
        raise ReaderError("A tiled scale read requires a 'scale'.")
    cols = max(1, int(((max_x - min_x) + scale / 2) / scale))
    rows = max(1, int(((max_y - min_y) + scale / 2) / scale))
    return rows, cols, scale, scale


def _mosaic_tiles(tile_paths: list[str], path: str, nodata: float | None) -> None:
    """Mosaic grid-aligned tile files into ``path`` with correct nodata handling.

    Non-overlapping, grid-aligned tiles fully cover the window, so the merge is exact
    placement. The source nodata is carried through (treated as transparent and
    stamped on the output); when the source has none, it is unset on the mosaic
    (``no_data_value=None``) to match the un-tiled read, with a 0 fill that never triggers GDAL's
    "cannot represent nan" cast warning. A float source with a NaN nodata takes the
    same with-nodata branch (``n=init=no_data_value=nan``), relying on GDAL's
    NaN-aware nodata matching; EE assets are effectively always integer nodata.

    Args:
        tile_paths: The temporary tile raster paths to mosaic.
        path: Destination raster path.
        nodata: The shared source nodata, or ``None`` for a no-nodata source.
    """
    if nodata is not None:
        merge_rasters(
            tile_paths,
            path,
            no_data_value=nodata,
            n=nodata,
            init=nodata,
            method="first",
        )
    else:
        merge_rasters(tile_paths, path, no_data_value=None, n=0, init=0, method="first")


def _resample_halo(resample: str) -> int:
    """Halo margin (output pixels per tile edge) a resampling kernel needs.

    An interpolating warp reads source pixels around each output pixel, so a tiled read
    must grow every tile by the kernel's radius, warp, then trim the margin — otherwise
    output pixels next to a seam lack the neighbours the un-tiled read had, and the
    mosaic differs there. ``nearest`` (and ``mode``) map each output pixel from one
    source pixel and need no halo, keeping their zero-overhead path.

    The halo is a small count of **output** pixels. This assumes the reader's design of
    output no finer than native resolution (downsampling), where one output pixel spans
    many source pixels so the halo comfortably covers the kernel's source-pixel reach.
    For an upsampling tiled read (a ``scale`` finer than native) the fixed output-pixel
    halo could under-cover an interpolating kernel at a seam — an untested, latent edge.

    Args:
        resample: The resampling algorithm name.

    Returns:
        The per-edge halo in output pixels (``0`` for the point samplers).
    """
    return {
        "nearest": 0,
        "mode": 0,
        "bilinear": 1,
        "average": 1,
        "cubic": 2,
        "cubicspline": 2,
        "lanczos": 3,
    }.get(resample, 2)


def _read_tile_with_halo(
    source: Dataset,
    tile: Window,
    *,
    cell_x: float,
    cell_y: float,
    halo: tuple[int, int, int, int],
) -> Dataset:
    """Warp one tile, growing it by ``halo`` output pixels per edge, then trim.

    ``halo`` is ``(left, right, top, bottom)`` — the per-edge margin in output pixels.
    An interpolating tile is grown by its halo on each side, warped, and the margin
    sliced off, so every core pixel keeps the neighbours the un-tiled read gives it.
    The halo is grown **only on edges shared with another tile**: the outer window
    boundary keeps a zero halo, so the mosaic's outer pixels are computed exactly as the
    un-tiled read's are (which also stop at the window, not beyond it). An all-zero halo
    — ``nearest`` / ``mode`` — is a plain :func:`_window` of the tile, no overhead.

    Args:
        source: The opened EEDAI source ``Dataset``.
        tile: The tile's ``Window`` (its ``bbox`` and ``shape`` are the tile's exact
            sub-bounds and ``(rows, cols)``).
        cell_x: Output pixel width in ``crs`` units.
        cell_y: Output pixel height in ``crs`` units.
        halo: Per-edge ``(left, right, top, bottom)`` margins in output pixels.

    Returns:
        A pyramids ``Dataset`` holding just the tile's cells on its exact grid.
    """
    left, right, top, bottom = halo
    if not any(halo):
        return _window(source, tile)
    assert tile.bbox is not None and tile.shape is not None
    min_x, min_y, max_x, max_y = tile.bbox
    tile_rows, tile_cols = tile.shape
    grown_bbox = (
        min_x - left * cell_x,
        min_y - bottom * cell_y,
        max_x + right * cell_x,
        max_y + top * cell_y,
    )
    grown_shape = (tile_rows + top + bottom, tile_cols + left + right)
    grown = _window(source, tile._replace(bbox=grown_bbox, shape=grown_shape))
    array = np.asarray(grown.io.read_array())
    if array.ndim == 2:
        array = array[None, :, :]
    core = array[:, top : top + tile_rows, left : left + tile_cols]
    gt = grown.geotransform
    core_geo = (
        gt[0] + left * gt[1],
        gt[1],
        gt[2],
        gt[3] + top * gt[5],
        gt[4],
        gt[5],
    )
    return Dataset.from_array(
        core,
        geo_ref=GeoReference(geo=core_geo, epsg=grown.crs),
        no_data_value=grown.no_data_value[0],
    )


def _tiled_windowed_read(
    source: Dataset,
    *,
    window: Window,
    tile_size: int,
    path: str | Path,
) -> Dataset:
    """Read a large window as grid-aligned tiles and mosaic them to ``path``.

    The output grid over ``bbox`` is split into blocks of at most ``tile_size``
    pixels per side. Each block is read through the normal windowed path (its own
    block-aligned EEDAI materialise + warp), written to a temporary raster and
    released, then the tiles are mosaicked with pyramids ``merge_rasters`` into
    ``path``. Each tile is warped to its exact grid-aligned sub-window; for ``nearest``
    (each output pixel from one source pixel) that reproduces the un-tiled read exactly
    with no overhead, and for an interpolating ``resample`` each tile is grown by a
    kernel-sized halo, warped, and trimmed (:func:`_read_tile_with_halo`) so seam
    pixels keep the neighbours the un-tiled read had. The exact-reproduction guarantee
    holds when the warp does not reproject (``crs`` == source CRS); a reprojecting
    interpolating tiled read may differ from the un-tiled read by a few LSBs at a
    handful of seam pixels (a GDAL warp-numerics property), not an alignment error.

    Memory/cost notes: the per-tile step (not the whole output) is what is bounded,
    but each tile's :func:`_materialize` still reads the tile's **native-resolution**
    window into memory, so peak memory is governed by that native window — pick
    ``tile_size`` relative to native resolution. The z-order ``merge_rasters`` opens
    all tile files at once, and the read is O(n_tiles) independent
    materialise/warp/write round-trips (re-fetching the block-aligned + 1-px pad at
    every seam), so very large tile counts are correct but not free.

    Args:
        source: The opened EEDAI source ``Dataset`` (reused for every tile).
        window: The output window (bounds + CRS + grid + resampler) to tile.
        tile_size: Maximum tile size in pixels per side.
        path: Destination raster path for the mosaic.

    Returns:
        A file-backed pyramids ``Dataset`` reading the mosaic at ``path``.
    """
    # An interpolating resampler needs neighbours across each seam; read every tile
    # with a kernel-sized halo and trim it, so the mosaic matches the un-tiled read.
    halo_size = _resample_halo(window.resample)
    # All tiles inherit the source's per-band nodata, so read it once here.
    nodata = source.no_data_value[0]
    tmp_dir = tempfile.mkdtemp(prefix="ee_tiles_")
    tile_paths: list[str] = []
    any_covered = False
    try:
        for index, (tile, halo, cell_x, cell_y) in enumerate(
            _iter_tiles(window, tile_size, halo_size)
        ):
            try:
                tile_ds = _read_tile_with_halo(
                    source, tile, cell_x=cell_x, cell_y=cell_y, halo=halo
                )
                any_covered = True
            except ReaderError as exc:
                if "does not intersect" not in str(exc):
                    raise
                # A tile fully outside the asset footprint: emit an all-nodata tile,
                # matching how the un-tiled warp nodata-fills that region (the un-tiled
                # read clamps the window and fills the overhang).
                assert tile.bbox is not None and tile.shape is not None
                tile_ds = _nodata_tile(source, tile.bbox, tile.shape, tile.crs, nodata)
            tile_path = os.path.join(tmp_dir, f"tile_{index}.tif")
            tile_ds.io.to_file(tile_path)
            tile_ds.close()  # release the GDAL handle so the temp file can be removed
            tile_paths.append(tile_path)
        if not any_covered:
            # No tile intersected the asset — the whole AOI is off the footprint,
            # the same case the un-tiled read rejects.
            raise ReaderError(
                f"AOI {window.bbox} does not intersect the Earth Engine asset."
            )
        _mosaic_tiles(tile_paths, str(path), nodata)
    finally:
        # merge_rasters opens the tile files (and holds them via GC-managed handles);
        # force their release before removing the temp dir, or Windows leaves the
        # ``ee_tiles_*`` directory behind (a delete-while-open failure that
        # ``ignore_errors`` would otherwise hide and accumulate).
        gc.collect()
        shutil.rmtree(tmp_dir, ignore_errors=True)
    return Dataset.read_file(str(path))


#: Extensions GDAL can only write by copy, which `merge_rasters` (the tiled write
#: path) refuses outright. `Dataset.to_file` (the un-tiled path) accepts them and
#: narrows a float asset to Byte with only a warning, so accepting them would make
#: the destination's legality depend on `tile_size`. Both paths take the stricter
#: answer.
_WRITE_BY_COPY_EXTENSIONS = frozenset(
    {".png", ".jpg", ".jpeg", ".jp2", ".j2k", ".asc", ".vrt"}
)


def _validate_read_request(
    *,
    scale: float | None,
    shape: tuple[int, int] | None,
    resample: str,
    path: str | Path | None,
    bbox: BBox | None,
    geometry: object | None,
    tile_size: int | None,
    reducer: str | None,
    start: str | None,
    end: str | None,
    property_filter: str | None = None,
) -> None:
    """Validate a :func:`from_earthengine` option combination before any network call.

    Args:
        scale: Requested output pixel size, or ``None``.
        shape: Requested output ``(rows, cols)``, or ``None``.
        resample: Resampling algorithm name.
        path: Output raster path, or ``None``.
        bbox: AOI bounds, or ``None``.
        geometry: Polygon AOI, or ``None``.
        tile_size: Oversize tile size, or ``None``.
        reducer: Composite reducer, or ``None``.
        start: Composite start date, or ``None``.
        end: Composite end date, or ``None``.
        property_filter: Scene property filter, or ``None`` — only meaningful for the
            ``ImageCollection`` (composite) mode that discovers scenes.

    Raises:
        ValueError: An incompatible or incomplete option combination, an unknown
            ``resample`` name, or a ``path`` whose extension names a format the
            tiled write path cannot produce.
    """
    if scale is not None and shape is not None:
        raise ValueError("Pass at most one of 'scale' or 'shape', not both.")
    _resample_alg(resample)  # rejects an unknown resample name up front
    if (
        property_filter is not None
        and reducer is None
        and start is None
        and end is None
    ):
        raise ValueError(
            "'property_filter' selects among ImageCollection scenes; it needs the "
            "composite mode ('start'/'end' and 'reducer'), not the single-image read."
        )
    if path is not None and bbox is None and geometry is None:
        raise ValueError(
            "'path' needs a 'bbox' or 'geometry'; the whole-asset read is lazy."
        )
    if path is not None:
        suffix = Path(path).suffix.lower()
        if suffix in _WRITE_BY_COPY_EXTENSIONS:
            raise ValueError(
                f"'path' extension {suffix!r} names a format that cannot be written "
                "by the tiled mosaic path, so the same call would succeed or fail "
                "depending on 'tile_size'. Write a GeoTIFF ('.tif') and convert."
            )
    if tile_size is None:
        return
    if tile_size <= 0:
        raise ValueError("'tile_size' must be a positive number of pixels.")
    # tile_size still needs a defined output grid and somewhere to stream — these are
    # the combinations that genuinely cannot tile. A polygon 'geometry' (cutline
    # applied to the mosaic, #64), an interpolating 'resample' (halo margin, #65) and
    # the ImageCollection composite (each tile reduces its own stack, #59) are now all
    # supported alongside tile_size.
    if scale is None and shape is None:
        raise ValueError(
            "'tile_size' needs 'scale' or 'shape' to define the output grid."
        )
    if path is None:
        raise ValueError("'tile_size' needs 'path' to stream the mosaic to disk.")


def from_earthengine(
    asset_id: str,
    *,
    window: Window = Window(),
    bands: list[str] | None = None,
    geometry: object | None = None,
    start: str | None = None,
    end: str | None = None,
    reducer: str | None = None,
    credentials: CredentialsLike = None,
    tile_size: int | None = None,
    path: str | Path | None = None,
    block_size: int | None = None,
    property_filter: str | None = None,
    nodata: float | int | None = None,
) -> Dataset:
    """Read an Earth Engine ``Image`` (or reduced ``ImageCollection``) into a ``Dataset``.

    Two modes:

    * **Single ``Image``** (default): opens ``asset_id`` through the GDAL EEDAI
      driver and, when a ``bbox`` is given, warps it to ``crs`` at the requested
      resolution.
    * **``ImageCollection`` composite**: when ``start`` / ``end`` + ``reducer`` are
      given, discovers the collection's scenes over the AOI + date range (EEDA),
      reads them aligned, and reduces them **client-side** into one composite
      ``Dataset``. Server-side EE reducers are out of scope.

    Args:
        asset_id: EE image asset id (single mode) or ``ImageCollection`` id
            (composite mode), e.g. ``"USGS/SRTMGL1_003"`` /
            ``"COPERNICUS/S2_SR_HARMONIZED"``.
        bands: Band names to request; ``None`` reads every band. When the requested
            bands span multiple resolution groups (EEDAI exposes them as separate
            subdatasets — e.g. Sentinel-2's 10 m / 20 m / 60 m bands), a single open
            can only return one group. Rather than silently drop the rest, the reader
            resamples every requested band onto one grid **when a target grid is given**
            (the window's ``bbox`` with ``scale`` or ``shape``), stacking them in request
            order; if no target grid resolves the ambiguity (a whole-asset read, or a
            windowed read without ``scale``/``shape``) it raises rather than return a
            subset. A
            single-resolution band set is read in one pass, unchanged.
        window: The output window — a :class:`Window` grouping the AOI ``bbox`` with the
            ``crs`` / ``scale`` / ``shape`` / ``resample`` grid spec. ``Window()`` (the
            default) reads the whole asset lazily. For an asset whose CRS the EEDAI
            driver cannot parse (e.g. MODIS' sinusoidal grid served as a
            spatialreference.org URL, #108), a *windowed* read recovers and applies the
            CRS, but the whole-asset lazy read returns the raw, un-georeferenced pixels
            (``crs == ""``) — pass a ``bbox`` to obtain the recovered CRS. The AOI's
            coordinates are read in the
            window's ``crs`` — degrees under the default ``"EPSG:4326"``, the
            projection's metres under a projected ``crs`` (e.g. ``"EPSG:32645"``); the
            box is reprojected to EPSG:4326 to bound the source and the pixels warped
            back to ``crs``, so the same ground is read either way (passing lon/lat under
            a projected ``crs``, or metres under 4326, silently reads the wrong ground).
            ``scale`` and ``shape`` are mutually exclusive; ``resample`` is one of
            ``"nearest"`` (default), ``"bilinear"``, ``"cubic"``, ``"average"``,
            ``"mode"`` (a *resampling* algorithm, distinct from the ``"mode"`` composite
            ``reducer``). A ``bbox`` is required to window (single mode) and for the
            composite mode, unless a ``geometry`` supplies it.
        geometry: Optional polygon AOI (a geopandas ``GeoDataFrame`` / pyramids
            ``FeatureCollection``). A geometry carrying its own CRS is reprojected to the
            window's ``crs``; one without is assumed to already be in it. Its envelope
            drives the read window and the result is clipped to the polygon cutline.
            Takes the place of the window's ``bbox`` when that is omitted.
        start: Inclusive ISO start of the acquisition window (composite mode).
        end: Inclusive ISO end of the acquisition window (composite mode).
        reducer: Client-side reducer for the composite mode — one of ``"median"``,
            ``"mean"``, ``"min"``, ``"max"``, ``"sum"``, ``"mode"``, ``"mosaic"``.
            ``mode`` is computed per pixel in Python, so it is slower than the
            others over a large AOI.
        credentials: An
            :class:`~pyramids_eo.earthengine.credentials.EarthEngineCredentials`, a
            path to a service-account JSON key, or ``None`` for ADC.
        tile_size: Maximum tile size (pixels per side) for an oversize read. When
            set, the output grid is split into grid-aligned tiles of at most this
            size, each read and written to disk in turn, then mosaicked into
            ``path`` — bounding the peak of the per-tile warp/write step rather than
            materialising the whole output at once. When no reprojection is involved
            (``crs`` equals the source/scene CRS) the mosaic reproduces the equivalent
            un-tiled read: ``nearest`` exactly and with no overhead, and an
            interpolating ``resample`` via a kernel-sized halo read and trimmed per tile
            so seam pixels match (#65). Under a **reprojecting** ``crs`` a tiled read
            (interpolating single-image or composite) can differ from the un-tiled read
            by a few LSBs at a handful of seam pixels — GDAL's warp is not bit-exact
            between a per-tile and a whole-window pass — so it is a close but not
            bit-exact reproduction there. It works with a ``geometry`` cutline — the
            envelope is tiled and the cutline applied to the finished mosaic (#64) — and
            with the composite mode (``start``/``end`` + ``reducer``), where each tile
            reduces its own scene stack so a seam is a mosaic boundary, not a reduction
            boundary (#59). Requires a ``bbox`` or ``geometry``, a
            ``path``, and ``scale`` or ``shape`` (the combinations that genuinely
            cannot tile). Peak memory is still governed by each tile's
            **native-resolution** window (see the Performance note), so choose
            ``tile_size`` relative to the asset's native resolution.
        path: Output raster path. When given, the result is written there and a
            file-backed ``Dataset`` reading it is returned instead of an in-memory
            one; required when ``tile_size`` is set, and honoured for the single-image
            and composite paths alike. Needs a ``bbox`` or ``geometry`` (the
            whole-asset read is lazy). Its extension names the format, and must be
            one GDAL can create directly — a write-by-copy-only format (``.png``,
            ``.jpg``, ``.jp2``, ``.asc``, ``.vrt``) is refused, because the tiled
            mosaic path cannot produce it and the destination's legality would
            otherwise depend on ``tile_size``.
        block_size: EEDAI transfer block size (pixels per side); ``None`` uses the
            conservative default (256). A larger block reads a window in fewer round
            trips; pixels are unchanged (verified byte-identical across sizes).
        property_filter: OGR attribute-filter fragment on the collection's own
            property fields (e.g. ``"CLOUDY_PIXEL_PERCENTAGE < 20"``), used only in the
            ``ImageCollection`` composite mode to constrain which scenes are reduced.
            Filtered client-side over the discovered scene page (it trims pixel
            fetches, not the catalog query), so it is not server-side filtering. It is
            interpolated verbatim into the OGR attribute filter and is **not** escaped
            or validated, so build it in code — never from untrusted / user input.
        nodata: Fill value to tag on the returned dataset's bands. EEDAI exposes no
            no-data value, so a real sentinel (e.g. GSW ``occurrence``'s ``-128``) has
            to be supplied from the Earth Engine catalog. For the single-image EEDAI
            read this targets — an untagged integer source — the value is recognised
            without altering any pixel, so downstream masking treats fill as fill (it
            is not intended for the composite/collection paths, where a source that
            already carries a nodata would only be re-tagged in metadata). ``None``
            (default) leaves the dataset untagged — an unknown fill stays explicit
            rather than guessed. Scale/offset and band descriptions are carried through
            by the read where the source provides them; the EEDAI driver provides none.

    Returns:
        A pyramids :class:`~pyramids.dataset.Dataset` — the windowed image or the
        reduced composite (file-backed when ``path`` is given).

    Note:
        A service-account credential is bound **per read**, never left in the
        process-global GDAL config. The windowed and composite paths scope it to the
        eager read and restore it afterward; the no-bbox lazy wrap carries it as the
        returned ``Dataset``'s own ``gdal_env``, which pyramids re-applies and restores
        around every deferred pixel read. So two different service accounts can be read
        in one process — each ``Dataset`` keeps its own credential — and nothing leaks
        into unrelated GDAL work. (GDAL's EEDAI ``VSI_PATH_FOR_AUTH`` open option is not
        used: in the bundled GDAL it does not resolve a path-specific service-account
        key, falling back to metadata-server auth; the per-``Dataset`` ``gdal_env`` is
        the mechanism that actually binds credentials per-open here.) See also the
        thread-safety note on :meth:`EarthEngineCredentials.activate`.

    Note:
        **Performance.** The EEDAI driver's overviews are unreliable, so the reader
        always fetches the AOI at the asset's **native resolution** (block by
        block) and downsamples locally with ``resample`` (nearest by default). A
        small ``shape``/``scale`` output from a fine-resolution asset over a wide
        AOI therefore still transfers the full native window — e.g. a 32x32 read of
        10 m Sentinel-2 over a 0.1° box pulls ~1100x1100 native pixels. It is
        correct but can be slow/data-heavy; keep the AOI tight for fine-resolution
        assets.

    Raises:
        ValueError: ``scale`` and ``shape`` are both given; ``start`` / ``end`` are
            given without a ``reducer`` (use :func:`collection_from_earthengine` for
            a ``DatasetCollection``); the composite mode is missing
            ``start`` / ``end`` / ``bbox``; ``path`` is given without a
            ``bbox`` / ``geometry``; or ``tile_size`` is invalid or set without its
            required ``path`` / ``scale`` or ``shape``.
        ReaderError: The asset could not be opened or windowed, or the composite
            date range + AOI matched no scenes.

    Examples:
        - Read a small SRTM window (requires Earth Engine credentials, so skipped
          offline):
            ```python
            >>> from pyramids_eo import from_earthengine, Window
            >>> ds = from_earthengine(  # doctest: +SKIP
            ...     "USGS/SRTMGL1_003",
            ...     window=Window(bbox=(86.9, 27.9, 87.0, 28.0)),
            ... )

            ```
        - A median composite over an ``ImageCollection`` date range (skipped
          offline):
            ```python
            >>> from pyramids_eo import from_earthengine, Window
            >>> composite = from_earthengine(  # doctest: +SKIP
            ...     "COPERNICUS/S2_SR_HARMONIZED",
            ...     window=Window(bbox=(86.9, 27.9, 87.0, 28.0)),
            ...     start="2024-06-01",
            ...     end="2024-06-30",
            ...     reducer="median",
            ... )

            ```
        - Clip to a polygon AOI instead of a bbox (skipped offline):
            ```python
            >>> import geopandas as gpd  # doctest: +SKIP
            >>> from pyramids_eo import from_earthengine
            >>> aoi = gpd.read_file("basin.geojson")  # doctest: +SKIP
            >>> ds = from_earthengine("USGS/SRTMGL1_003", geometry=aoi)  # doctest: +SKIP

            ```
        - Stream an oversize window to disk in 1024-px tiles (skipped offline):
            ```python
            >>> from pyramids_eo import from_earthengine, Window
            >>> ds = from_earthengine(  # doctest: +SKIP
            ...     "USGS/SRTMGL1_003",
            ...     window=Window(bbox=(86.0, 27.0, 88.0, 29.0), scale=0.0003),
            ...     tile_size=1024,
            ...     path="srtm_big.tif",
            ... )

            ```
        - ``tile_size`` without a ``path`` is rejected before any read:
            ```python
            >>> from pyramids_eo import from_earthengine, Window
            >>> from_earthengine(
            ...     "USGS/SRTMGL1_003",
            ...     window=Window(bbox=(86.9, 27.9, 87.0, 28.0), shape=(4096, 4096)),
            ...     tile_size=1024,
            ... )
            Traceback (most recent call last):
                ...
            ValueError: 'tile_size' needs 'path' to stream the mosaic to disk.

            ```
        - Passing both ``scale`` and ``shape`` is rejected before any read:
            ```python
            >>> from pyramids_eo import from_earthengine, Window
            >>> from_earthengine(
            ...     "USGS/SRTMGL1_003",
            ...     window=Window(bbox=(86.9, 27.9, 87.0, 28.0), scale=0.01, shape=(5, 5)),
            ... )
            Traceback (most recent call last):
                ...
            ValueError: Pass at most one of 'scale' or 'shape', not both.

            ```
    """
    _validate_read_request(
        scale=window.scale,
        shape=window.shape,
        resample=window.resample,
        path=path,
        bbox=window.bbox,
        geometry=geometry,
        tile_size=tile_size,
        reducer=reducer,
        start=start,
        end=end,
        property_filter=property_filter,
    )

    creds = EarthEngineCredentials.coerce(credentials)
    if geometry is not None:
        geometry = _geometry_in_crs(geometry, window.crs)
        if window.bbox is None:
            window = window._replace(bbox=_geometry_bounds(geometry))

    if reducer is not None or start is not None or end is not None:
        result = _composite_read(
            asset_id,
            bands=bands,
            window=window,
            start=start,
            end=end,
            reducer=reducer,
            geometry=geometry,
            credentials=creds,
            path=path,
            block_size=block_size,
            property_filter=property_filter,
            tile_size=tile_size,
        )
    else:
        result = _single_image_read(
            asset_id,
            bands=bands,
            window=window,
            geometry=geometry,
            credentials=creds,
            tile_size=tile_size,
            path=path,
            block_size=block_size,
        )
    return _apply_nodata(result, nodata, credentials=creds)


def collection_from_earthengine(
    asset_id: str,
    *,
    start: str,
    end: str,
    window: Window = Window(),
    geometry: object | None = None,
    bands: list[str] | None = None,
    credentials: CredentialsLike = None,
    block_size: int | None = None,
    property_filter: str | None = None,
    nodata: float | int | None = None,
) -> DatasetCollection:
    """Read an Earth Engine ``ImageCollection`` into a ``DatasetCollection``.

    Discovers the collection's scenes over the AOI + date range via the GDAL EEDA
    catalog driver, then reads each one (EEDAI) windowed to a common grid — one
    aligned :class:`~pyramids.dataset.Dataset` per scene, in acquisition order.

    Args:
        asset_id: EE ``ImageCollection`` id (e.g. ``"COPERNICUS/S2_SR_HARMONIZED"``).
        start: Inclusive ISO start of the acquisition window.
        end: Inclusive ISO end of the acquisition window.
        window: The output window — a :class:`Window` grouping the AOI ``bbox`` with the
            ``crs`` / ``scale`` / ``shape`` / ``resample`` grid spec shared by every
            scene. A ``bbox`` is required (to bound scene discovery) unless a
            ``geometry`` is given. When both ``scale`` and ``shape`` are omitted the
            first scene's native windowed grid is used for every scene. See
            :func:`from_earthengine` for the CRS/units contract.
        geometry: Optional polygon AOI (a geopandas ``GeoDataFrame`` / pyramids
            ``FeatureCollection``). A geometry carrying its own CRS is reprojected to
            the window's ``crs``; one without is assumed to already be in it. Its
            envelope bounds scene discovery and each scene is clipped to the polygon
            cutline. Takes the place of the window's ``bbox`` when that is omitted.
        bands: Band names to request; ``None`` reads every band.
        credentials: An
            :class:`~pyramids_eo.earthengine.credentials.EarthEngineCredentials`, a
            path to a service-account JSON key, or ``None`` for ADC.
        block_size: EEDAI transfer block size (pixels per side); ``None`` uses the
            conservative default. See :func:`from_earthengine`.
        property_filter: OGR attribute-filter fragment on the collection's own
            property fields (e.g. ``"CLOUDY_PIXEL_PERCENTAGE < 20"``) constraining
            which scenes are read. Filtered client-side over the discovered scene
            page (trims pixel fetches, not the catalog query), not server-side. It is
            interpolated verbatim and not escaped/validated — build it in code, never
            from untrusted input.
        nodata: Fill value to tag on every scene's bands (EEDAI exposes none). See
            :func:`from_earthengine`; ``None`` leaves the scenes untagged.

    Returns:
        A pyramids :class:`~pyramids.dataset.DatasetCollection`, one timestep per
        scene, with the acquisition times as its time axis. The scenes are held in
        memory (``files is None``), which `pyramids-core` >= 0.73.0 reduces directly:
        ``reduce_time`` and ``mean`` / ``min`` / ``max`` / ``sum`` need no spill to
        disk. Two caveats:

        * **Gaps must be ``NaN`` first.** Those reductions do not mask the scenes'
          declared nodata — including anything passed as ``nodata=`` above — so a
          sentinel cell is reduced as an ordinary value. With ``nodata=-32768`` and
          one gapped cell, ``sum`` over scenes 10/20/30 returns ``-32728`` for that
          cell against ``60`` elsewhere, and ``min`` returns ``-32768``.
        * **Memory.** The in-memory cube reads every scene's array eagerly (only the
          time stack is lazy), so the whole series is resident. For a series larger
          than RAM, write the scenes out and reduce a file-backed collection, which
          reads tile-by-tile.

        The reductions read ``DatasetCollection.data``, which needs dask, so they are
        gated behind this package's ``lazy`` extra — install
        ``pip install 'pyramids-eo[lazy]'`` or accessing ``.data`` raises
        ``pyramids.errors.OptionalPackageDoesNotExist``. ``to_zarr`` /
        ``to_kerchunk`` still require a file-backed collection; write the scenes out
        (e.g. ``to_cog_stack`` + ``DatasetCollection.from_files``) for those.

    Raises:
        ValueError: ``scale`` and ``shape`` are both given, or neither ``bbox``
            nor ``geometry`` is given.
        ReaderError: The catalog could not be opened, or the date range + AOI
            matched no scenes.

    Examples:
        - Read a Sentinel-2 collection over a date range (skipped offline):
            ```python
            >>> from pyramids_eo import collection_from_earthengine, Window
            >>> collection = collection_from_earthengine(  # doctest: +SKIP
            ...     "COPERNICUS/S2_SR_HARMONIZED",
            ...     start="2024-06-01",
            ...     end="2024-06-10",
            ...     window=Window(bbox=(86.9, 27.9, 87.0, 28.0)),
            ... )

            ```
    """
    if window.scale is not None and window.shape is not None:
        raise ValueError("Pass at most one of 'scale' or 'shape', not both.")
    _resample_alg(window.resample)  # validate up front, before any network call
    if geometry is not None:
        geometry = _geometry_in_crs(geometry, window.crs)
    if window.bbox is None:
        if geometry is None:
            raise ValueError("Pass a 'bbox' or a 'geometry'.")
        window = window._replace(bbox=_geometry_bounds(geometry))
    assert window.bbox is not None  # resolved above from bbox or the geometry envelope

    creds = EarthEngineCredentials.coerce(credentials)
    scenes = _discover_scenes(
        asset_id,
        start=start,
        end=end,
        bbox_4326=_bbox_to_4326(window.bbox, window.crs),
        credentials=creds,
        property_filter=property_filter,
    )
    if not scenes:
        raise ReaderError(
            f"No Earth Engine scenes for {asset_id!r} in [{start}, {end}] over "
            f"{window.bbox}."
        )
    # Keep the credential config in effect across the scene reads, then restore it.
    with creds.activate():
        windowed = _read_scenes_aligned(
            scenes,
            window=window,
            bands=bands,
            credentials=creds,
            block_size=block_size,
        )
    env = creds.gdal_env()
    # ``windowed`` scenes are already fully-materialised pyramids Datasets (the warp
    # read every pixel eagerly), so they need no re-wrapping or credential env.
    datasets = [
        _retain_credentials(
            _apply_nodata(_apply_geometry(scene, geometry), nodata), creds
        )
        for scene in windowed
    ]
    collection = DatasetCollection(
        datasets[0],
        time_length=len(datasets),
        datasets=datasets,
        time=[scene.time for scene in scenes],
        gdal_env=env,
    )
    return _retain_credentials(collection, creds)


class ReadCost(NamedTuple):
    """A pre-read cost estimate for an ``ImageCollection`` window, from EEDA metadata.

    Every figure is read from the EEDA catalog's own per-scene fields — no pixels are
    fetched — so a caller can size a read (and its EE egress) before paying for it.

    Attributes:
        scene_count: Number of scenes the date range + AOI (and any ``property_filter``)
            select.
        total_size_bytes: Sum of the scenes' reported storage sizes (``sizeBytes``); a
            scene the catalog does not size contributes ``0``.
        max_width: Widest scene band width across the selection, in pixels.
        max_height: Tallest scene band height across the selection, in pixels.
        max_band_count: Largest per-scene band count across the selection.
        min_pixel_size: Finest ground pixel size across the selection (``0.0`` when the
            catalog reports none).
        scenes: The per-scene records (connection, acquisition time, and cost fields),
            in acquisition order.

    Examples:
        - Read the aggregate figures and derive the transfer size in megabytes:
            ```python
            >>> from pyramids_eo import ReadCost
            >>> cost = ReadCost(
            ...     scene_count=2,
            ...     total_size_bytes=300_000_000,
            ...     max_width=10980,
            ...     max_height=10980,
            ...     max_band_count=24,
            ...     min_pixel_size=10.0,
            ...     scenes=[],
            ... )
            >>> cost.scene_count
            2
            >>> round(cost.total_size_bytes / 1e6)
            300
            >>> cost.max_width, cost.min_pixel_size
            (10980, 10.0)

            ```
        - A pixel budget for the widest scene, all bands:
            ```python
            >>> from pyramids_eo import ReadCost
            >>> cost = ReadCost(1, 0, 5490, 5490, 13, 20.0, [])
            >>> cost.max_width * cost.max_height * cost.max_band_count
            391821300

            ```
    """

    scene_count: int
    total_size_bytes: int
    max_width: int
    max_height: int
    max_band_count: int
    min_pixel_size: float
    scenes: list[_Scene]


def estimate_earthengine_cost(
    asset_id: str,
    *,
    start: str,
    end: str,
    bbox: BBox | None = None,
    geometry: object | None = None,
    crs: str = _DEFAULT_CRS,
    credentials: CredentialsLike = None,
    property_filter: str | None = None,
) -> ReadCost:
    """Estimate what an ``ImageCollection`` read would cost, without fetching pixels.

    Runs only the EEDA scene discovery (the catalog query) and aggregates the cost
    fields the catalog reports per scene — band count, pixel dimensions, pixel size and
    storage size — into a :class:`ReadCost`. This answers "how big is this read" as a
    fact about the actual scenes rather than a guess from asset-level metadata.

    Args:
        asset_id: EE ``ImageCollection`` id (e.g. ``"COPERNICUS/S2_SR_HARMONIZED"``).
        start: Inclusive ISO start of the acquisition window.
        end: Inclusive ISO end of the acquisition window.
        bbox: AOI ``(min_x, min_y, max_x, max_y)`` in ``crs``. Required unless a
            ``geometry`` is given.
        geometry: Optional polygon AOI whose envelope bounds scene discovery (its CRS
            is honoured as in :func:`collection_from_earthengine`).
        crs: The CRS ``bbox`` is expressed in. Defaults to ``"EPSG:4326"``.
        credentials: Credentials authorising the catalog query (see
            :func:`collection_from_earthengine`).
        property_filter: Optional scene property filter (e.g. cloud cover), applied
            client-side over the discovered page — the same selection a matching read
            would see. Interpolated verbatim into the OGR filter and not
            escaped/validated, so build it in code, never from untrusted input.

    Returns:
        A :class:`ReadCost` for the selected scenes.

    Raises:
        ValueError: Neither ``bbox`` nor ``geometry`` is given.
        ReaderError: The catalog could not be opened, or the date range + AOI matched
            no scenes.

    Examples:
        - Size a Sentinel-2 window before fetching any pixels (needs live credentials):
            ```python
            >>> from pyramids_eo import estimate_earthengine_cost
            >>> cost = estimate_earthengine_cost(  # doctest: +SKIP
            ...     "COPERNICUS/S2_SR_HARMONIZED",
            ...     start="2024-06-01",
            ...     end="2024-06-30",
            ...     bbox=(86.90, 27.90, 86.94, 27.94),
            ... )
            >>> cost.scene_count, cost.max_band_count  # doctest: +SKIP
            (6, 24)

            ```
        - Narrow the estimate to low-cloud scenes with a property filter:
            ```python
            >>> from pyramids_eo import estimate_earthengine_cost
            >>> clear = estimate_earthengine_cost(  # doctest: +SKIP
            ...     "COPERNICUS/S2_SR_HARMONIZED",
            ...     start="2024-06-01",
            ...     end="2024-06-30",
            ...     bbox=(86.90, 27.90, 86.94, 27.94),
            ...     property_filter="CLOUDY_PIXEL_PERCENTAGE < 20",
            ... )
            >>> clear.scene_count <= 6  # doctest: +SKIP
            True

            ```

    See Also:
        collection_from_earthengine: Actually read the selected scenes into a
            ``DatasetCollection``.
    """
    if geometry is not None:
        geometry = _geometry_in_crs(geometry, crs)
    if bbox is None:
        if geometry is None:
            raise ValueError("Pass a 'bbox' or a 'geometry'.")
        bbox = _geometry_bounds(geometry)

    creds = EarthEngineCredentials.coerce(credentials)
    scenes = _discover_scenes(
        asset_id,
        start=start,
        end=end,
        bbox_4326=_bbox_to_4326(bbox, crs),
        credentials=creds,
        property_filter=property_filter,
    )
    if not scenes:
        raise ReaderError(
            f"No Earth Engine scenes for {asset_id!r} in [{start}, {end}] over {bbox}."
        )
    pixel_sizes = [s.pixel_size for s in scenes if s.pixel_size > 0]
    return ReadCost(
        scene_count=len(scenes),
        total_size_bytes=sum(s.size_bytes for s in scenes),
        max_width=max(s.width for s in scenes),
        max_height=max(s.height for s in scenes),
        max_band_count=max(s.band_count for s in scenes),
        min_pixel_size=min(pixel_sizes) if pixel_sizes else 0.0,
        scenes=list(scenes),
    )

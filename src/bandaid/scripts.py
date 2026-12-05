"""
Batch photometry driver.

Each image in a batch is photometered at fixed sky positions, and four prep
items are constant across the whole batch (same field, same SeeStar 50 camera):
the Gaia source list, the contaminant-filtered subset of it used as the
photometry/centroiding points, the CNN centroiding model, and the Bayer masks.

`prepare_batch` computes these once -- deriving the field pointing, plate scale,
FOV, Bayer pattern, and (via one cheap detection pass on the prep frame) the
FWHM -- and returns them as a `BatchPrep` bundle. The prep frame is the frame
the batch is prepared from: the first frame, in batch order, that the
preparation accepts. `process_frame` photometers one frame against that bundle
and reports the outcome as a `FrameResult`; `process_batch` loops the frames
through it, writes the outputs and the QA manifest. The split keeps the
once-per-batch work and the per-frame work as separate, single-trigger
functions: no shared mutable state, no "is it done yet?" bookkeeping.
"""

import csv
import glob
import logging
import os
import time
import traceback
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from enum import StrEnum
from pathlib import Path

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.time import Time

from .ballet import Ballet
from .catalog import query_field_catalog
from .config import InstrumentProfile, PhotometryConfig
from .exceptions import (
    BatchPrepError,
    ClockChangeError,
    FrameError,
    FrameMetadataError,
    GainSettingError,
    InstrumentDetectionError,
    NoUsableStarsError,
    PSFFitError,
    TooFewStarsError,
    WCSSolveError,
)
from .image2sl_qt import generate_bayer_masks
from .instruments import (
    StarFlagInputs,
    _combine_channel_flags,
    detect_instrument,
    resolve_config_instrument,
    star_flaggers_for,
)
from .photometry import (
    N_GAIA_STARS_ALIGN_RETRY,
    LoadedFrame,
    _check_output_metadata,
    _load_frame,
    _obs_datetime,
    _solve_pool_near,
    _tzinfo_from_time_zone,
    calibration_sequence,
    estimate_center_from_header,
    good_star_mask,
    metadata_from_header,
    neighbor_contamination_flag_sky,
    process_one_image,
)
from .writers import usable_filters, write_starlist_set

# Per-frame QA manifest written alongside the starlists in write-to-disk mode.
# The columns are the run-quality signals the pipeline already computes; a
# degrading night (clouds, rising airmass) shows up at a glance and the manifest
# enables a future partial-batch resume. QA_MANIFEST_COLUMNS is also the key set
# of every FrameResult.qa record: adding, removing or renaming a column bumps
# FrameResult.schema_version.
QA_MANIFEST_FILENAME = "qa_manifest.csv"
QA_MANIFEST_COLUMNS = (
    "file",
    "status",
    "n_detected",
    "sky_median",
    "fwhm",
    "wcs_solved",
    "pointing_offset_deg",
    "wcs_pixscale",
    "solve_offset_deg",
    "n_good_stars",
    "n_snr20",
    "dropped_filters",
    "n_centroid_drift",
    "n_drift_rejected",
    "n_forced_measured",
    "n_edge_dropped",
    "g_cut",
    "n_cnn_class",
    "plane_fallback",
    "plane_n_used",
    "plane_n_clipped",
    "plane_rms",
    "plane_dx_center",
    "plane_dy_center",
    "plane_dx_slope_x",
    "plane_dx_slope_y",
    "plane_dy_slope_x",
    "plane_dy_slope_y",
    "n_core_replaced",
)
# The QA manifest columns filled from a frame's centroid-policy summary.
_CENTROID_MODEL_COLUMNS = (
    "g_cut",
    "n_cnn_class",
    "plane_fallback",
    "plane_n_used",
    "plane_n_clipped",
    "plane_rms",
    "plane_dx_center",
    "plane_dy_center",
    "plane_dx_slope_x",
    "plane_dx_slope_y",
    "plane_dy_slope_x",
    "plane_dy_slope_y",
)

# The manifest columns written with 6 significant figures; every other column
# is written as recorded. Significant figures rather than fixed decimals
# because the columns span magnitudes, from a Gaia cut near 12 to plane slopes
# near 1e-3.
_ROUNDED_COLUMNS = frozenset(
    (
        "pointing_offset_deg",
        "wcs_pixscale",
        "solve_offset_deg",
        *_CENTROID_MODEL_COLUMNS,
    )
)

# SNR at or above which a star counts toward the manifest's ``n_snr20`` solve-quality
# proxy (separates good, degraded and false plate solves).
QA_SNR_THRESHOLD = 20

logger = logging.getLogger(__name__)

__all__ = [
    "QA_MANIFEST_COLUMNS",
    "BatchPrep",
    "FrameOutcome",
    "FrameResult",
    "LoadedFrame",
    "check_frame_consistency",
    "estimate_center_from_header",
    "expand_frame_paths",
    "photometer_frames",
    "prepare_batch",
    "process_batch",
    "process_frame",
    "qa_record_error",
    "qa_record_ok",
    "qa_record_skipped",
    "write_qa_manifest",
]

# Filename endings treated as FITS frames when expanding directory/glob arguments.
# Seestar writes ``.fit``; the others (and their gzip-compressed forms, which
# astropy opens transparently) are accepted for telescopes that use them.
_FITS_SUFFIXES = (
    ".fit",
    ".fits",
    ".fts",
    ".fit.gz",
    ".fits.gz",
    ".fts.gz",
)


def _is_fits(path):
    """
    Return whether ``path`` ends with a recognised FITS suffix.

    Uses the whole name (not :attr:`pathlib.Path.suffix`) so the compound
    compressed forms such as ``.fits.gz`` are matched as well.

    Parameters
    ----------
    path : str or pathlib.Path
        The path to test.

    Returns
    -------
    bool
        True if the name ends with one of `_FITS_SUFFIXES`.
    """
    return str(path).lower().endswith(_FITS_SUFFIXES)


def expand_frame_paths(paths):
    """
    Expand the raw positional path arguments into a sorted list of frame paths.

    Parameters
    ----------
    paths : collections.abc.Iterable of str
        The raw positional arguments: directories, glob patterns, and/or file
        paths.

    Returns
    -------
    list of str
        The expanded, de-duplicated, lexically sorted (resolved) frame paths.

    Raises
    ------
    FileNotFoundError
        If a literal (non-glob) path does not exist.
    ValueError
        If a literal path exists but is not a FITS frame.

    Notes
    -----
    Each argument may be a directory (expanded to the FITS frames it contains), a
    glob pattern (expanded against the filesystem, then filtered to FITS frames),
    or a literal file path. Directory and glob matches that are not FITS *files*
    are silently skipped -- including a directory or symlink whose name merely
    ends in a FITS suffix (e.g. ``bundle.fits/``), which would otherwise blow up
    later in `~bandaid.photometry._load_frame`. A literal path is validated to
    exist and to be a FITS file, so a typo fails here with a clear error rather
    than as a traceback deep in ``prepare_batch``.

    The combined result is de-duplicated by *resolved* path -- so the same file
    reached two ways (a directory and an explicit path, ``a.fit`` vs ``./a.fit``)
    appears once, while two distinct files that merely share a basename in
    different directories are both kept -- and returned sorted so a batch is
    processed in a deterministic order.
    """
    # Map resolved path -> the path object, so duplicates collapse by identity.
    seen = {}
    for raw in paths:
        path = Path(raw)
        if path.is_dir():
            candidates = [
                child for child in path.iterdir() if child.is_file() and _is_fits(child)
            ]
        elif glob.has_magic(raw):
            candidates = [
                match
                for match in map(Path, glob.glob(raw))  # noqa: PTH207 -- need glob
                if match.is_file() and _is_fits(match)
            ]
        else:
            if not path.exists():
                msg = f"no such file: {raw}"
                raise FileNotFoundError(msg)
            if not path.is_file() or not _is_fits(path):
                msg = f"{raw} is not a FITS frame (expected one of {_FITS_SUFFIXES})"
                raise ValueError(msg)
            candidates = [path]
        for candidate in candidates:
            seen.setdefault(candidate.resolve(), candidate)
    return [str(resolved) for resolved in sorted(seen)]


@dataclass(frozen=True)
class BatchPrep:
    """
    Reusable, once-per-batch photometry inputs.

    Attributes
    ----------
    radecs : numpy.ndarray
        Full Gaia source list (``(N, 2)`` RA/Dec in degrees) used for per-frame
        WCS alignment.
    photometry_coords : astropy.coordinates.SkyCoord
        Contaminant-filtered subset of ``radecs`` used as the centroiding and
        photometry targets.
    cnn : object
        The centroiding model to use for every frame: any object with a
        ``centroid(cutouts) -> (N, 2)`` method, such as
        `~bandaid.ballet.Ballet`.
    bayer_masks : dict
        Mapping of filter name to Bayer mask, as returned by
        `generate_bayer_masks`.
    center : tuple of float
        ``(ra, dec)`` in degrees (ICRS) of the field center the Gaia catalog was
        queried for (the header pointing converted by
        `estimate_center_from_header`). `check_frame_consistency`
        compares each frame's estimated center against it to reject frames that
        drifted off the field.
    fov_rad : float
        Field radius in degrees; the maximum allowed offset of a frame's
        estimated center from ``center``. The catalog covers this radius plus
        the instrument's ``cone_radius_margin``, so a frame offset by more
        than the margin is only partly covered (and warned about).
    shape : tuple of int
        Expected ``(height, width)`` of every frame.
    config : PhotometryConfig
        The photometry configuration to apply to every frame in the batch.
        ``config.instrument`` must already be resolved (not None):
        `prepare_batch` is the only place meant to build a ``BatchPrep``, and
        it always resolves the instrument (explicitly or by detection) before
        constructing one -- see `__post_init__`.
    forced_targets : astropy.coordinates.SkyCoord or None
        The ICRS forced-target sky positions appended to
        ``photometry_coords`` by `prepare_batch`. None when the batch was
        prepared without any.
    instrument_auto_detected : bool
        Whether ``config.instrument`` was resolved by
        `~bandaid.instruments.detect_instrument` (the incoming config's
        ``instrument`` was None) rather than given explicitly
        (``--instrument``/``--profile``/``--config`` with a concrete
        instrument, or ``config=PhotometryConfig(instrument=...)``).
        `check_frame_consistency`'s batch-mixing guard applies to both, with
        one difference: an explicit selection is exempt from a header that
        matches *no* registered instrument (missing or malformed), whereas a
        header that positively identifies a *different* registered
        instrument, or is ambiguous between several, is rejected either way.
        An auto-detected batch is never exempt. Default False.
    build_l4 : bool
        Whether each frame also gets the full-frame "L4" luminance channel,
        built from the TR/TG/TB tables; handed to ``process_one_image``.
        Default True.
    gaia_g : numpy.ndarray or None
        Gaia G magnitude of each row of ``photometry_coords``, in the same
        order (NaN for a forced target, which has none). None when the batch
        was built without magnitudes. Default None.
    g_cut : float or None
        The batch's CNN-class magnitude cut: a star with ``G <= g_cut`` keeps
        its CNN centroid on every frame (see
        `~bandaid.photometry.centroid_with_catalog_model`).
        ``inf`` when the field has fewer than ``cnn_class_size`` targets in the
        cut circle; None when the policy is off. Default None.
    prep_file : str or Path or None
        The path, as given to `prepare_batch`, of the frame the batch is
        prepared from: the first frame, in batch order, that the preparation
        accepts. None when the bundle was not built by `prepare_batch`.
        Default None.
    prep_metadata : collections.abc.Mapping
        The metadata of that frame, resolved through the instrument's
        ``header_map`` (``height``, ``width``, ``largest_usable_adu_value``,
        ...) with ``user_specific_metadata`` applied on top: the same mapping
        a frame's ``StarFlagInputs.metadata`` carries, as each star flagger's
        ``prepare`` gets it. Empty when the bundle was not built by
        `prepare_batch`. Default empty.
    star_flag_state : collections.abc.Mapping
        Star-flagger name to the per-batch state that flagger's ``prepare``
        built (see `~bandaid.instruments.StarFlagger`), handed to every
        frame. A flagger without an entry gets None. Default empty.
    """

    radecs: np.ndarray
    photometry_coords: SkyCoord
    cnn: object
    bayer_masks: dict
    center: tuple
    fov_rad: float
    shape: tuple
    config: PhotometryConfig
    forced_targets: SkyCoord | None = None
    instrument_auto_detected: bool = False
    build_l4: bool = True
    gaia_g: np.ndarray | None = None
    g_cut: float | None = None
    prep_file: str | os.PathLike | None = None
    prep_metadata: Mapping = field(default_factory=dict)
    star_flag_state: Mapping = field(default_factory=dict)

    def __post_init__(self) -> None:
        """
        Verify ``config.instrument`` was resolved and ``gaia_g`` is row-aligned.

        Raises
        ------
        ValueError
            If ``config.instrument`` is None, or ``gaia_g`` is given with a
            different length from ``photometry_coords``.

        Notes
        -----
        Constructing a ``BatchPrep`` with an unresolved (``None``) instrument
        would make `check_frame_consistency` re-run detection per frame
        instead of once for the batch -- so reject it here instead.
        """
        if self.config.instrument is None:
            msg = (
                "BatchPrep.config.instrument must be resolved (not None) -- "
                "construct BatchPrep via prepare_batch"
            )
            raise ValueError(msg)
        if self.gaia_g is not None and len(self.gaia_g) != len(self.photometry_coords):
            msg = (
                f"BatchPrep.gaia_g has {len(self.gaia_g)} entries but "
                f"photometry_coords has {len(self.photometry_coords)}: "
                "they must be row-aligned"
            )
            raise ValueError(msg)


def _with_forced_target_g(gaia_g, forced_targets):
    """
    Extend the targets' Gaia G with a NaN for each forced target.

    Parameters
    ----------
    gaia_g : numpy.ndarray
        Gaia G of the contamination-filtered targets.
    forced_targets : astropy.coordinates.SkyCoord or None
        The forced targets appended after those targets, or None.

    Returns
    -------
    numpy.ndarray
        `gaia_g` followed by one NaN per forced target: a forced target is
        absent from Gaia, so it has no magnitude.
    """
    if forced_targets is None:
        return gaia_g
    return np.concatenate([gaia_g, np.full(len(forced_targets), np.nan)])


def _cnn_class_g_cut(coords, gaia_g, center, shape, pixscale, class_size):
    """
    Return the Gaia G at or brighter than which a target is CNN-class.

    Parameters
    ----------
    coords : astropy.coordinates.SkyCoord
        Sky positions of the targets.
    gaia_g : numpy.ndarray
        Gaia G of each of `coords`; NaN rows (forced targets) are ignored.
    center : tuple of float
        ``(ra, dec)`` of the batch center, in degrees.
    shape : tuple of int
        ``(height, width)`` of the frame, in pixels.
    pixscale : float
        Plate scale, in arcseconds per pixel.
    class_size : int
        Number of targets that are CNN-class.

    Returns
    -------
    float
        The G of the `class_size`-th brightest target inside the circle, or
        ``inf`` when the circle holds fewer than `class_size` targets.

    Notes
    -----
    The circle is centred on `center` and has the area of the frame, so it
    holds about as many targets as a frame does and does not depend on where
    the frame's edges fall. The cut is a property of the catalog and the
    field, never of one frame, so a star's class is the same on every frame.
    """
    height, width = shape
    radius_deg = np.sqrt(height * width / np.pi) * pixscale / 3600.0
    ra, dec = center
    inside = coords.separation(SkyCoord(ra * u.deg, dec * u.deg)).deg <= radius_deg
    g_inside = np.sort(gaia_g[inside & np.isfinite(gaia_g)])
    if len(g_inside) < class_size:
        return float("inf")
    return float(g_inside[class_size - 1])


def _batch_g_cut(centroid_config, coords, gaia_g, center, shape, pixscale):
    """
    Compute and log the batch's CNN-class magnitude cut, or None if the policy is off.

    Parameters
    ----------
    centroid_config : `~bandaid.config.CentroidConfig`
        The centroid policy settings.
    coords : astropy.coordinates.SkyCoord
        Sky positions of the catalog targets.
    gaia_g : numpy.ndarray
        Gaia G of each of `coords`.
    center : tuple of float
        ``(ra, dec)`` of the batch center, in degrees.
    shape : tuple of int
        ``(height, width)`` of the frame, in pixels.
    pixscale : float
        Plate scale, in arcseconds per pixel.

    Returns
    -------
    float or None
        The cut from `_cnn_class_g_cut`, or None when the policy is off.
    """
    if not centroid_config.model_faint_positions:
        return None
    g_cut = _cnn_class_g_cut(
        coords, gaia_g, center, shape, pixscale, centroid_config.cnn_class_size
    )
    if np.isfinite(g_cut):
        logger.info(
            "CNN-class magnitude cut: G <= %.2f (%d targets)",
            g_cut,
            centroid_config.cnn_class_size,
        )
    else:
        logger.warning(
            "fewer than %d catalog targets within the frame-area circle: "
            "every star is CNN-class and keeps its CNN centroid",
            centroid_config.cnn_class_size,
        )
    return g_cut


def _check_edge_margin_fits_frame(edge_margin_px, metadata):
    """
    Reject an edge margin that leaves no usable area on the frame.

    Parameters
    ----------
    edge_margin_px : float
        The configured ``PhotometryConfig.edge_margin_px``.
    metadata : dict
        Frame metadata with integer ``height`` and ``width`` entries.

    Raises
    ------
    BatchPrepError
        If `edge_margin_px` is at or above half the smaller frame dimension.

    Notes
    -----
    Such a margin leaves no position at least that far from every edge, so
    every frame would raise `NoUsableStarsError` and finish as a skipped
    manifest row. Failing the batch up front names the cause once.
    """
    smaller_side = min(metadata["height"], metadata["width"])
    if edge_margin_px >= smaller_side / 2:
        msg = (
            f"edge_margin_px={edge_margin_px:g} leaves no usable area on a "
            f"{metadata['width']}x{metadata['height']} px frame; it must be "
            f"below half the smaller side ({smaller_side / 2:g} px)"
        )
        raise BatchPrepError(msg)


def _batch_time_zone(instrument, user_specific_metadata):
    """
    Return the user metadata's ``time_zone``, checked for a local-time instrument.

    Parameters
    ----------
    instrument : InstrumentProfile
        The batch instrument.
    user_specific_metadata : dict or None
        The run's user metadata.

    Returns
    -------
    str or float or None
        The ``time_zone`` the user metadata gives, if any.

    Raises
    ------
    BatchPrepError
        If ``instrument.obs_time_zone`` is ``"local"`` and `time_zone` is
        neither a known zone name nor a UTC offset in hours.
    """
    time_zone = (user_specific_metadata or {}).get("time_zone")
    if instrument.obs_time_zone == "local":
        try:
            _tzinfo_from_time_zone(time_zone)
        except FrameMetadataError as exc:
            msg = (
                f"instrument {instrument.name!r} stamps frames in local time; "
                f"{exc.reason}"
            )
            raise BatchPrepError(msg) from exc
    return time_zone


def _resolve_batch_instrument(config, header, file, photometry_faint_mag_limit):
    """
    Resolve ``config.instrument`` for the batch, wrapping a detection failure.

    Parameters
    ----------
    config : PhotometryConfig
        The config whose ``instrument`` may need resolving.
    header : astropy.io.fits.Header
        The first candidate frame's header to detect from; only consulted when
        ``config.instrument`` is None.
    file : str or Path
        The frame ``header`` came from, named in the error message.
    photometry_faint_mag_limit : float or None
        Replaces the resolved profile's ``photometry_faint_mag_limit``; None
        keeps it. A value that is not a finite number raises pydantic's
        ``ValidationError``.

    Returns
    -------
    config : PhotometryConfig
        ``config`` unchanged if ``instrument`` was already set and no limit is
        given, otherwise a copy with the resolved profile.
    auto_detected : bool
        True if ``instrument`` was resolved by detection.

    Raises
    ------
    BatchPrepError
        If ``config.instrument`` is None and ``header`` matches zero or more
        than one bundled/registered instrument profile.

    Notes
    -----
    `~bandaid.exceptions.InstrumentDetectionError` is a `FrameMetadataError`
    (recoverable per-frame) by declaration, but `prepare_batch` is the one
    caller that wants the fatal behavior: an unresolvable *first* frame leaves
    the whole batch with no detection/PSF settings to prepare with. So it is
    wrapped here instead of relying on inheritance. The message names ``file``
    because callers do not add the path.
    """
    try:
        config, auto_detected = resolve_config_instrument(config, header)
    except InstrumentDetectionError as exc:
        msg = f"{file}: {exc}"
        raise BatchPrepError(msg) from exc
    if photometry_faint_mag_limit is not None:
        # Validated, so a non-finite limit is refused like the profile's own.
        instrument = InstrumentProfile.model_validate(
            {
                **config.instrument.model_dump(),
                "photometry_faint_mag_limit": photometry_faint_mag_limit,
            }
        )
        config = config.model_copy(update={"instrument": instrument})
    return config, auto_detected


def _check_solve_pool_floor(
    target_radecs, center, fov_rad, instrument, mag_limit, file
):
    """
    Require enough target stars inside the solve pool of the prep frame.

    Parameters
    ----------
    target_radecs : numpy.ndarray
        Target RA/Dec in degrees, shape ``(N, 2)``.
    center : tuple of float
        ``(ra, dec)`` in degrees of the field center.
    fov_rad : float
        Field radius in degrees.
    instrument : InstrumentProfile
        Supplies ``solve_pool_radius_scale``.
    mag_limit : float
        The target magnitude limit, used in the error message.
    file : str or Path
        The frame the batch is prepared from, named in the error message.

    Raises
    ------
    BatchPrepError
        If fewer than the minimum number of stars lie in the pool.

    Notes
    -----
    Only the stars inside the pool are counted: the widened cone also holds
    edge stars that no frame's per-frame solve pool can use.
    """
    pool_radius = fov_rad * instrument.solve_pool_radius_scale
    n_in_pool = int(
        np.sum(_solve_pool_near(target_radecs, center[0], center[1], pool_radius))
    )
    if n_in_pool < N_GAIA_STARS_ALIGN_RETRY:
        msg = (
            f"Gaia returned only {n_in_pool} stars brighter than "
            f"{mag_limit} within the solve pool radius of {file} "
            f"({pool_radius:.3f} deg) for the field at {center}; need at least "
            f"{N_GAIA_STARS_ALIGN_RETRY} to solve a WCS"
        )
        raise BatchPrepError(msg)


def _calibrate_first_usable(
    candidates, first_loaded, cnn, instrument, instrument_auto_detected, time_zone
):
    """
    Run the calibration on each candidate until the preparation accepts one.

    The first candidate is passed over only for a
    `~bandaid.exceptions.TooFewStarsError`, a
    `~bandaid.exceptions.PSFFitError` or a
    `~bandaid.exceptions.ClockChangeError`; a later one for any
    `~bandaid.exceptions.FrameError`.

    Parameters
    ----------
    candidates : list of (str or Path)
        The frames to try, in batch order.
    first_loaded : LoadedFrame
        The already-loaded contents of ``candidates[0]``; later candidates are
        loaded here.
    cnn : object
        The centroiding model used to measure the FWHM.
    instrument : InstrumentProfile
        The resolved instrument profile for detection and PSF fitting.
    instrument_auto_detected : bool
        Whether ``instrument`` was auto-detected; passed to the batch-mixing
        guard run on every candidate after the first.
    time_zone : str or float or None
        The observer's time zone from the user metadata, for a local header
        time.

    Returns
    -------
    prep_file : str or Path
        The candidate the preparation accepted, as given.
    calibration : CalibrationResult
        Its calibration result.
    n_passed_over : int
        How many earlier candidates were passed over.

    Raises
    ------
    BatchPrepError
        If no candidate is accepted; the last candidate's
        `~bandaid.exceptions.FrameError` (one of the three the first
        candidate is passed over for, when there is only one candidate) is
        chained as ``__cause__``.
    FrameError
        Raised unchanged from the first candidate when it is none of those
        three.
    """
    for position, prep_file in enumerate(candidates):
        prep_frame = first_loaded if position == 0 else _load_frame(prep_file)
        if position > 0:
            try:
                _check_instrument_mixing(
                    prep_file, prep_frame.header, instrument_auto_detected, instrument
                )
            except FrameError as exc:
                # Keep the error for the final message, not the pixels its
                # traceback frames reference (see process_frame).
                traceback.clear_frames(exc.__traceback__)
                last_error = exc
                if position + 1 < len(candidates):
                    logger.warning(
                        "%s does not resolve to the batch instrument (%s); "
                        "trying the next frame to prepare the batch",
                        prep_file,
                        exc.reason,
                    )
                continue
        try:
            # Pass the CNN so the FWHM (which sizes the photometry aperture) is
            # measured by re-centroiding detections, decoupling it from the
            # detection opening. detect_on_bayer_balanced and fwhm_n_stars must
            # match the per-frame call in process_one_image (which detects on
            # bayer-balanced data by default), so the batch-gating FWHM is
            # measured in the same detection regime as the photometry it
            # protects.
            calibration = calibration_sequence(
                prep_file,
                detect_on_bayer_balanced=True,
                cnn=cnn,
                profile=instrument,
                frame=prep_frame,
                time_zone=time_zone,
            )
        except FrameError as exc:
            no_fwhm = isinstance(exc, (TooFewStarsError, PSFFitError))
            # A clock-change hour says nothing about the frames after it.
            if position == 0 and not (no_fwhm or isinstance(exc, ClockChangeError)):
                raise
            # Keep the error for the final message, not the pixels its
            # traceback frames reference (the pixel array and the images
            # derived from it). The line numbers still format.
            traceback.clear_frames(exc.__traceback__)
            last_error = exc
            if position + 1 < len(candidates):
                logger.warning(
                    "%s %s (%s); trying the next frame to prepare the batch",
                    "no FWHM from" if no_fwhm else "cannot prepare the batch from",
                    prep_file,
                    exc.reason,
                )
        else:
            # A kept error's traceback reaches back to this frame, so drop it
            # here rather than leave a cycle for the collector.
            last_error = None
            return prep_file, calibration, position
    if len(candidates) == 1:
        msg = f"cannot measure an FWHM on {prep_file}: {last_error.reason}"
    else:
        msg = (
            f"tried all {len(candidates)} frames; "
            f"the last, {prep_file}, failed with: {last_error.reason}"
        )
    raise BatchPrepError(msg) from last_error


def _active_star_flaggers(config, instrument):
    """
    Return the star flaggers a batch runs: the profile's, unless switched off.

    Parameters
    ----------
    config : PhotometryConfig
        The run's configuration; its ``instrument_star_flags`` is the switch.
    instrument : InstrumentProfile
        The batch's resolved instrument.

    Returns
    -------
    tuple of (str, StarFlagger)
        ``(name, flagger)`` pairs in the profile's order; empty when the
        switch is off or the profile names no flagger.

    Raises
    ------
    ValueError
        If the switch is on and the profile names a flagger that is not
        registered (see `~bandaid.instruments.star_flaggers_for`).

    Notes
    -----
    Every batch stage that touches the flaggers (loading the state frames,
    resolving names in `prepare_batch`, building their state) goes through
    this helper, so the switch off means no flagger work at all, and an
    unknown name is never looked up.
    """  # noqa: DOC502
    if not config.instrument_star_flags:
        return ()
    return star_flaggers_for(instrument)


def _batch_star_flaggers(config, instrument, state_frames, incremental_star_flags):
    """
    Check the star-flag arguments, resolve the active flaggers and log them once.

    Parameters
    ----------
    config : PhotometryConfig
        The run's configuration.
    instrument : InstrumentProfile
        The batch's resolved instrument.
    state_frames : collections.abc.Sequence of numpy.ndarray
        The caller's ``state_frames``.
    incremental_star_flags : bool
        The caller's ``incremental_star_flags``.

    Returns
    -------
    tuple of (str, StarFlagger)
        As from `_active_star_flaggers`.

    Raises
    ------
    ValueError
        If ``state_frames`` is not empty and ``incremental_star_flags`` is true.

    Notes
    -----
    The INFO line shows what will run, which matters for a profile copied
    from the bundled Seestar50 one for another camera. `_active_star_flaggers`
    raises `ValueError` for an unknown name when the switch is on.
    """
    if incremental_star_flags and len(state_frames):
        msg = "state_frames cannot be combined with incremental_star_flags"
        raise ValueError(msg)
    flaggers = _active_star_flaggers(config, instrument)
    if flaggers:
        logger.info(
            "Instrument star flaggers: %s", ", ".join(name for name, _ in flaggers)
        )
    return flaggers


def _star_flag_state(flaggers, state_frames, shape, metadata):
    """
    Build each stateful star flagger's per-batch state from the raw frames.

    Parameters
    ----------
    flaggers : tuple of (str, StarFlagger)
        The batch's active flaggers, from `_active_star_flaggers`.
    state_frames : collections.abc.Sequence of numpy.ndarray
        Raw frame arrays from the start of the batch.
    shape : tuple of int
        The batch's ``(height, width)``, from the prep frame.
    metadata : collections.abc.Mapping
        The prep frame's metadata with the user's overrides applied, handed to
        each ``prepare``.

    Returns
    -------
    dict
        Flagger name to the state its ``prepare`` built from the first
        ``n_state_frames`` of the frames of ``shape`` and ``metadata``; empty
        when no flagger asks for state or no frame has ``shape``.

    Raises
    ------
    BatchPrepError
        If a flagger's ``prepare`` raises; the message names the flagger and
        the original is chained as ``__cause__``.

    Notes
    -----
    A frame of another shape is left out, with one WARNING that counts them:
    the batch may be prepared from a frame after the first, and a state of the
    wrong shape cannot be indexed at the batch's star positions.
    """
    stateful = [
        (name, flagger)
        for name, flagger in flaggers
        if flagger.prepare is not None and flagger.n_state_frames > 0
    ]
    if not stateful or not len(state_frames):
        return {}
    matching = [frame for frame in state_frames if np.shape(frame) == tuple(shape)]
    if len(matching) < len(state_frames):
        logger.warning(
            "%d of the %d state frames differ in shape from the batch's %s and "
            "are left out of the instrument star-flag state",
            len(state_frames) - len(matching),
            len(state_frames),
            tuple(shape),
        )
    if not matching:
        return {}
    state = {}
    for name, flagger in stateful:
        try:
            state[name] = flagger.prepare(matching[: flagger.n_state_frames], metadata)
        except Exception as exc:
            msg = f"star flagger {name!r} failed to build its state: {exc}"
            raise BatchPrepError(msg) from exc
    return state


def _start_star_flag_builders(flaggers, metadata):
    """
    Start each star flagger's incremental builder.

    Parameters
    ----------
    flaggers : tuple of (str, StarFlagger)
        The batch's active flaggers, from `_active_star_flaggers`.
    metadata : collections.abc.Mapping
        The prep frame's metadata with the user's overrides applied, handed to
        each ``start``.

    Returns
    -------
    dict
        Flagger name to the builder its ``start`` returned; flaggers without a
        ``start`` are left out.

    Raises
    ------
    BatchPrepError
        If a flagger's ``start`` raises; the message names the flagger and
        the original is chained as ``__cause__``.
    """
    builders = {}
    for name, flagger in flaggers:
        if flagger.start is None:
            continue
        try:
            builders[name] = flagger.start(metadata)
        except Exception as exc:
            msg = f"star flagger {name!r} failed to start: {exc}"
            raise BatchPrepError(msg) from exc
    return builders


def _load_state_frames(frames, prep, first_frame):
    """
    Load the raw frames the batch's star flaggers build their state from.

    Parameters
    ----------
    frames : list of str
        The batch's frames, in batch order.
    prep : BatchPrep
        The batch's preparation: its resolved instrument, how that was chosen,
        and the batch shape decide which frames are admitted.
    first_frame : LoadedFrame
        The already-loaded ``frames[0]``.

    Returns
    -------
    tuple of numpy.ndarray
        The raw data of the frames among the first ``K`` that load, pass the
        batch's instrument check and have the batch's shape, where ``K`` is
        the largest ``n_state_frames`` among the active flaggers; empty when
        ``instrument_star_flags`` is off or no flagger asks for state.

    Notes
    -----
    A frame that cannot be read, whose header does not resolve to the batch's
    instrument (`_check_instrument_mixing`, with its exemption for an explicit
    selection), or whose shape differs from ``prep.shape`` is left out with a
    warning; `process_batch` reports it again when it reaches it. Frames past
    the first ``K`` are never read to make up the number. The shape is the
    prep frame's, which is not ``frames[0]`` when the preparation passed over
    the first frame.
    """
    instrument = prep.config.instrument
    n_state_frames = max(
        (
            flagger.n_state_frames
            for _, flagger in _active_star_flaggers(prep.config, instrument)
            if flagger.prepare is not None
        ),
        default=0,
    )
    raw = []
    for position, file in enumerate(frames[:n_state_frames]):
        # A truncated uncompressed frame makes astropy raise ValueError, not
        # OSError; any failure here only costs the state one frame.
        try:
            loaded = first_frame if position == 0 else _load_frame(file)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "%s: could not read it for the instrument star-flag state, "
                "leaving it out: %s",
                file,
                exc,
            )
            continue
        try:
            _check_instrument_mixing(
                file, loaded.header, prep.instrument_auto_detected, instrument
            )
        except FrameError as exc:
            logger.warning(
                "%s: left out of the instrument star-flag state: %s", file, exc
            )
            continue
        if np.shape(loaded.data) != tuple(prep.shape):
            logger.warning(
                "%s: its shape %s differs from the batch's %s, so it is left "
                "out of the instrument star-flag state",
                file,
                np.shape(loaded.data),
                tuple(prep.shape),
            )
            continue
        raw.append(loaded.data)
    return tuple(raw)


def prepare_batch(
    files,
    *,
    cnn,
    config=None,
    build_l4=True,
    forced_targets=None,
    frame=None,
    user_specific_metadata=None,
    state_frames=(),
    photometry_faint_mag_limit=None,
    incremental_star_flags=False,
):
    """
    Compute the once-per-batch photometry inputs from the prep frame.

    The prep frame is the frame the batch is prepared from: the first frame of
    ``files``, in batch order, that the preparation accepts. Runs a single
    detection pass on it (no WCS solve) to obtain the FWHM and image metadata,
    queries Gaia for the field (propagating the J2016.0 DR3 positions to the
    frame's observation epoch via proper motions), drops contaminated sources,
    and builds the Bayer masks. The query cone is the field radius widened by
    the instrument's ``cone_radius_margin``; it is filtered to the instrument's
    ``photometry_faint_mag_limit`` plus ``source_selection.contaminant_mag_offset``
    and carries a row limit with a truncation check
    (`~bandaid.catalog.query_field_catalog`).

    Parameters
    ----------
    files : str or Path or sequence of (str or Path)
        The batch's FITS frames, or a single path (treated as a one-frame
        batch). The order matters: it fixes which frame is tried first. The
        batch is prepared from the first frame, in batch order, that the
        preparation accepts; that frame supplies the field pointing/FOV, plate
        scale, Bayer pattern, image shape, observation epoch, and FWHM. All
        frames in the batch are assumed to share these.
    cnn : object
        The centroiding model to carry through to every frame: any object with
        a ``centroid(cutouts) -> (N, 2)`` method, such as
        `~bandaid.ballet.Ballet`.
    config : PhotometryConfig or None, optional
        Photometry configuration carried on the returned `BatchPrep` and applied
        to every frame. Its ``instrument`` settings drive the FWHM
        detection and the contamination flagging here (evaluated at the largest
        ``apertures`` radius, with the prep frame's FWHM padded by the
        instrument's ``contamination_seeing_margin``). The instrument's
        ``photometry_faint_mag_limit`` is the Gaia target limit, and
        ``source_selection.contaminant_mag_offset`` sets how much deeper the
        contaminant catalog runs. If None (default), a default
        ``PhotometryConfig`` is used.
    build_l4 : bool, optional
        Whether each frame also gets a full-frame "L4" luminance channel,
        recorded on the returned `BatchPrep`. Default True.
    forced_targets : astropy.coordinates.SkyCoord or None, optional
        Extra sky positions to photometer that are absent from the Gaia
        catalog (e.g. a nova or supernova) -- appended to
        ``photometry_coords`` only, never to ``radecs`` (the WCS-solve
        reference catalog). They bypass contamination flagging (there is no
        Gaia magnitude to size that model against) but are still subject to
        every downstream quality cut. Any frame is accepted (e.g. FK5) and
        transformed to ICRS, matching ``photometry_coords``. A scalar
        `~astropy.coordinates.SkyCoord` (e.g. from
        `~astropy.coordinates.SkyCoord.from_name`) is accepted and treated as
        one target. None (default) adds nothing.
    frame : LoadedFrame or None, optional
        The already-loaded contents of ``files[0]`` (or of the single path);
        later candidates are always loaded here. None (default) loads that
        frame here too.
    user_specific_metadata : dict or None, optional
        Values that override the prep frame's header-map metadata, as
        `process_batch` applies them to every frame. Here they count toward
        the check that the output metadata is complete and reach the star
        flaggers' ``prepare`` (stored as ``prep_metadata``). Its ``time_zone``
        converts a local header time. None (default) adds nothing.
    state_frames : collections.abc.Sequence of numpy.ndarray, optional
        Raw frame arrays (the camera's integers, as read from the FITS file)
        to build the instrument's star-flagger state from. Those with the
        prep frame's shape are kept; each flagger with a ``prepare`` and a
        positive ``n_state_frames`` gets the first ``n_state_frames`` of them,
        and the result is stored by flagger name in the returned bundle's
        ``star_flag_state``. Empty (default) builds no state, and every
        flagger then gets None.
    photometry_faint_mag_limit : float or None, optional
        Replaces the resolved instrument's ``photometry_faint_mag_limit`` for
        this batch, on the instrument the returned `BatchPrep` carries. None
        (default) keeps the profile's value.
    incremental_star_flags : bool, optional
        If True, each active flagger with a ``start`` has its builder started
        from the prep frame's metadata and stored by flagger name in the
        returned bundle's ``star_flag_state``, to be filled frame by frame.
        Cannot be combined with ``state_frames``. False (default) starts
        nothing.

    Returns
    -------
    BatchPrep
        The reusable prep bundle for the batch; its ``prep_file`` names the
        frame it was built from.

    Raises
    ------
    BatchPrepError
        If no frame in ``files`` can prepare the batch: too few stars are
        detected to measure an FWHM, or no usable PSF can be fit to them
        (`~bandaid.exceptions.PSFFitError`), or its local time falls in a
        clock-change hour, or, for a frame after the first,
        any other `~bandaid.exceptions.FrameError`; the last frame's error is
        chained as ``__cause__``. Also raised if ``config.edge_margin_px`` is at or
        above half the smaller frame dimension, which would leave no usable
        area on any frame, and if fewer than the minimum number of target stars
        lie within the prep frame's solve pool radius, if the Gaia query hit
        its row limit before reaching the target magnitude limit (a
        `~bandaid.exceptions.CatalogTruncationError`, raised unchanged), if
        the Gaia query fails (original chained as ``__cause__``), and if
        ``config.instrument`` is None and the first frame's header does not
        resolve to exactly one instrument profile (the message names that
        frame): `prepare_batch` is the one caller that treats that as fatal.
        Also raised if a star flagger's ``prepare`` raises while building its
        state from ``state_frames``: the message names the flagger and the
        original is chained as ``__cause__``; likewise if a flagger's ``start``
        raises. Also raised, before any frame is
        walked, if the instrument's ``obs_time_zone`` is ``"local"`` and
        ``user_specific_metadata`` has no ``time_zone`` or one that names no
        zone.
    FrameMetadataError
        If the prep frame's metadata has no parseable observation time
        (``obs_time``, usually mapped from ``DATE-OBS``), which is needed to
        propagate the Gaia positions to the observation epoch. Also raised if
        a key the output schema requires (``observer`` or ``site_elev``, say)
        is missing or None in the prep frame's metadata after
        ``user_specific_metadata`` is applied; the message names the keys.
    ValueError
        If ``config.instrument_star_flags`` is True and the instrument names
        a star flagger that is not registered (see
        `~bandaid.instruments.star_flaggers_for`), or if
        ``photometry_faint_mag_limit`` is not a finite number, or if
        ``state_frames`` is given together with ``incremental_star_flags``.

    Notes
    -----
    A frame that yields no FWHM (a clouded or obstructed frame, say) is passed
    over with a warning and the next frame is tried, in the order given, until
    one is accepted or the list runs out. On the first frame only
    `~bandaid.exceptions.TooFewStarsError`,
    `~bandaid.exceptions.PSFFitError` and
    `~bandaid.exceptions.ClockChangeError` advance the walk, and any other
    `~bandaid.exceptions.FrameError` from it is raised unchanged; on a later
    frame any `~bandaid.exceptions.FrameError` does (unreadable header metadata
    or a degenerate Bayer channel, say), since `process_batch` would skip that
    frame anyway. Every other failure stays fatal for the batch and never advances
    it: a frame file that cannot be read, an undetectable instrument (resolved
    once, from the first frame's header), a missing or unparsable observation
    time on the prep frame, an edge margin too large for the frame, a Gaia
    failure, or too few Gaia stars in the solve pool.

    The passed-over frames are not removed from the batch. `process_batch`
    still visits them, skips each through the normal per-frame path, and gives
    it a row in the QA manifest.

    Instrument detection always uses the first frame; everything else comes
    from the prep frame.

    ``state_frames`` are used as given, except that a frame whose shape
    differs from the prep frame's is left out with a WARNING: the prep frame
    is not added to them, they need not include it, and their headers are not
    checked against the batch instrument. A caller that passes no
    ``state_frames`` (then `process_batch` or `process_frame`) gets no flagger
    state: for the bundled Seestar50 flagger, no static replacement map.
    `photometer_frames` passes none and builds the state itself once this
    function returns, so the raw frames are not held during the preparation.

    With ``config.instrument_star_flags`` True, the instrument's flagger
    names are resolved here, before any frame is walked, and the active
    flaggers are logged once at INFO; with it False none is resolved, an
    unknown name included, and no state is built.
    """  # noqa: DOC503
    candidates = [files] if isinstance(files, str | os.PathLike) else list(files)

    config = config or PhotometryConfig()
    # The instrument is resolved once, from the first candidate's header, so a
    # header that matches nothing fails the batch before any frame is walked
    # past. Carry the instrument forward on the config stored on the returned
    # BatchPrep -- one resolution covers every frame in the batch (see also
    # prepare_image, the other resolution point, for direct
    # prepare_image/calibration_sequence callers). instrument_auto_detected
    # goes to the batch-mixing guard, run by _calibrate_first_usable on every
    # candidate after the first and by check_frame_consistency on every frame,
    # and tells it whether to exempt a header that matches no registered
    # instrument (explicit selections are exempt; auto-detected ones are not).
    # See _resolve_batch_instrument for why an unresolvable header here
    # becomes a fatal BatchPrepError.
    first_loaded = frame if frame is not None else _load_frame(candidates[0])
    config, instrument_auto_detected = _resolve_batch_instrument(
        config, first_loaded.header, candidates[0], photometry_faint_mag_limit
    )
    instrument = config.instrument
    # Resolve the flagger names now, so a typo in star_flaggers fails the
    # batch before any frame is walked, even for a caller passing no state
    # frames.
    flaggers = _batch_star_flaggers(
        config, instrument, state_frames, incremental_star_flags
    )

    # A local-time instrument needs the observer's zone for every frame, so a
    # missing or unknown one fails the batch before any frame is walked rather
    # than failing every frame.
    prep_file, calibration, n_passed_over = _calibrate_first_usable(
        candidates,
        first_loaded,
        cnn,
        instrument,
        instrument_auto_detected,
        _batch_time_zone(instrument, user_specific_metadata),
    )
    metadata = calibration.metadata
    if n_passed_over:
        logger.warning(
            "preparing the batch from %s after passing over %d frame(s) that "
            "could not prepare it; they are still processed and skipped per frame",
            prep_file,
            n_passed_over,
        )
    else:
        logger.info("preparing the batch from %s", prep_file)

    _check_edge_margin_fits_frame(config.edge_margin_px, metadata)

    # Gaia DR3 positions are J2016.0; propagate them to the observation epoch so
    # high-proper-motion stars are placed where the frames actually see them.
    # https://github.com/mwcraig/bandaid/issues/56
    # Validate obs_time up front: a frame without DATE-OBS resolves it to None,
    # and letting that fail inside the Gaia try block below would surface a
    # metadata problem as a misleading "could not query Gaia" error.
    if (obs_time := metadata.get("obs_time")) is None:
        msg = (
            "no observation time in the metadata of the frame the batch is "
            "prepared from (obs_time, "
            "usually mapped from DATE-OBS); it is needed to propagate Gaia "
            "positions to the observation epoch"
        )
        raise FrameMetadataError(msg, file=prep_file)
    obs_epoch = Time(_obs_datetime(obs_time, file=prep_file))

    # Every frame must fill the output schema from the same metadata, so check
    # the prep frame once here: one clear error instead of every frame skipped.
    # The prep frame's metadata as process_batch completes every frame's: the
    # output check and the star flaggers' prepare both see it.
    _check_output_metadata(
        prep_metadata := {**metadata, **(user_specific_metadata or {})}, prep_file
    )

    # Center the Gaia cone on the header pointing converted to ICRS.
    # fov_rad is a field *radius*; query_field_catalog takes a radius too and
    # widens it by the instrument's cone margin, so a frame that drifts a little
    # from the prep frame's pointing is still covered by the catalog.
    # estimate_center_from_header knows a bad pointing but not which file it came
    # from; attach prep_file so the failure names the frame, like the obs_time/
    # metadata_from_header labelling above.
    try:
        center = estimate_center_from_header(metadata, instrument)
    except FrameMetadataError as exc:
        exc.file = prep_file
        raise
    logger.info("field center from header pointing: %s", center)
    # The target/contaminant magnitude limits bound the catalog query itself
    # (see query_field_catalog) and are used again below to split the result.
    gaia_mag_limit = instrument.photometry_faint_mag_limit
    contaminant_mag_limit = (
        gaia_mag_limit + config.source_selection.contaminant_mag_offset
    )
    # A Gaia query failure (network/service error) is fatal for the whole batch;
    # surface it as a BatchPrepError instead of a raw astroquery/requests error.
    # A BatchPrepError raised by the query itself (row-limit truncation) already
    # carries a precise message and passes through unchanged.
    try:
        radecs, mags = query_field_catalog(
            center,
            metadata["fov_rad"],
            cone_margin=instrument.cone_radius_margin,
            obs_epoch=obs_epoch,
            gaia_mag_limit=gaia_mag_limit,
            contaminant_mag_limit=contaminant_mag_limit,
            row_limit=config.source_selection.gaia_row_limit,
        )
    except BatchPrepError:
        raise
    except Exception as exc:
        msg = (
            "could not query Gaia for the field at "
            f"({center[0]:.4f}, {center[1]:.4f}): {exc}"
        )
        raise BatchPrepError(msg) from exc
    # Decouple the stars we *measure* (targets, cut at the faint limit) from the
    # stars that can *contaminate* them (a deeper list down to
    # contaminant_mag_limit). A real star fainter than the photometry limit still
    # spills into a brighter target's aperture, so flagging runs against the
    # deeper list -- but only targets are ever flagged/dropped.

    target = mags <= gaia_mag_limit
    contaminant = mags <= contaminant_mag_limit
    target_radecs = radecs[target]

    # Without enough reference stars no frame can solve a WCS, so fail the batch
    # now with a clear message rather than letting every frame fail later.
    _check_solve_pool_floor(
        target_radecs,
        center,
        metadata["fov_rad"],
        instrument,
        gaia_mag_limit,
        prep_file,
    )

    # The flag is computed once, from the prep frame's FWHM, but applied to
    # every frame of the batch, so evaluate it at a pessimistically softened
    # seeing (FWHM * contamination_seeing_margin): pairs that would become
    # contaminated as seeing degrades during the night are dropped up front.
    # https://github.com/mwcraig/bandaid/issues/64
    flag_fwhm_arcsec = (
        calibration.fwhm * metadata["pixscale"] * instrument.contamination_seeing_margin
    )
    # Asymmetric flagging: only targets can be flagged, but the deeper contaminant
    # list supplies the (possibly fainter) neighbors that can contaminate them.
    # The contamination model scales with the aperture area, so it is evaluated
    # at the largest configured aperture radius.
    flagged = neighbor_contamination_flag_sky(
        radecs[contaminant],
        mags[contaminant],
        flag_fwhm_arcsec,
        tolerance=instrument.contamination_tolerance,
        beta=instrument.moffat_beta,
        aperture_radius_fwhm=max(config.apertures.radii),
        target_mask=target[contaminant],
    )
    flagged_target = flagged[target[contaminant]]
    photometry_coords = SkyCoord(target_radecs[~flagged_target], unit="deg")
    # Forced targets (novae/supernovae -- absent from Gaia) go into
    # photometry_coords only, never radecs: they aren't astrometric
    # references for the WCS solve. Two deliberate properties follow, and
    # both cut in each direction:
    # (1) contamination flagging is bypassed for them -- it needs a Gaia
    # magnitude to size the separation model, and a forced target has none,
    # so a forced target sitting on top of a bright star is not flagged. The
    # reverse direction is equally invisible: a bright forced target (the
    # nova itself) near a Gaia comparison star does not size a flag radius
    # against that comp star either, so the comp star's contamination goes
    # unflagged too. Accepted -- a user forcing a target is expected to have
    # already weighed potential contamination.
    # (2) every downstream quality cut still applies unchanged, the edge
    # margin included; an off-frame forced target is silently dropped, by
    # design, not an error.
    if forced_targets is not None:
        # A scalar SkyCoord (e.g. SkyCoord.from_name(...) for a single nova)
        # has no len(); reshape to a 1-element array so it concatenates like
        # any other forced-target list.
        forced_targets = forced_targets.reshape(-1)
        # photometry_coords is plain ICRS (SkyCoord(..., unit="deg") above);
        # transform any other frame (e.g. FK5) before concatenating, else
        # np.concatenate raises a confusing frame-mismatch error. Rebuild a
        # bare SkyCoord from the transformed ra/dec rather than keeping
        # ``.icrs`` directly: astropy's SkyCoord remembers "extra" frame
        # attributes (e.g. FK5's equinox) across a transform, and
        # np.concatenate then rejects the mismatch against photometry_coords,
        # which carries none.
        icrs = forced_targets.icrs
        forced_targets = SkyCoord(icrs.ra, icrs.dec)
        # astropy.coordinates.concatenate is pending deprecation in favor of
        # np.concatenate, which SkyCoord supports directly. An empty
        # forced_targets is a no-op here (astropy's own concatenate
        # semantics); the CLI already rejects an empty forced-targets table
        # before it reaches this function.
        photometry_coords = np.concatenate([photometry_coords, forced_targets])
        logger.info(
            "appended %d forced target(s) to the photometry coords",
            len(forced_targets),
        )

    gaia_g = _with_forced_target_g(mags[target][~flagged_target], forced_targets)

    return BatchPrep(
        radecs=target_radecs,
        photometry_coords=photometry_coords,
        cnn=cnn,
        bayer_masks=generate_bayer_masks(
            (metadata["height"], metadata["width"]),
            metadata,
        ),
        center=center,
        fov_rad=metadata["fov_rad"],
        shape=(metadata["height"], metadata["width"]),
        config=config,
        forced_targets=forced_targets,
        instrument_auto_detected=instrument_auto_detected,
        build_l4=build_l4,
        gaia_g=gaia_g,
        prep_file=prep_file,
        prep_metadata=prep_metadata,
        star_flag_state=(
            _start_star_flag_builders(flaggers, prep_metadata)
            if incremental_star_flags
            else _star_flag_state(
                flaggers,
                state_frames,
                (metadata["height"], metadata["width"]),
                prep_metadata,
            )
        ),
        g_cut=_batch_g_cut(
            config.centroid,
            photometry_coords,
            gaia_g,
            center,
            (metadata["height"], metadata["width"]),
            metadata["pixscale"],
        ),
    )


def _check_instrument_mixing(file, header, instrument_auto_detected, batch_instrument):
    """
    Reject a frame whose header does not resolve to the batch's instrument.

    Parameters
    ----------
    file : str or Path
        The frame being checked (attached to any raised error).
    header : astropy.io.fits.Header
        The frame's FITS header.
    instrument_auto_detected : bool
        Whether the batch instrument was auto-detected rather than chosen
        explicitly; this gates whether a header matching no registered
        instrument is exempted (see Notes).
    batch_instrument : InstrumentProfile or None
        the batch's resolved instrument, supplying the ``header_match`` rules
        checked against.

    Raises
    ------
    FrameError
        If the guard is enforced and ``header`` does not resolve to
        ``batch_instrument`` (subject to the no-match exemption described in
        Notes).

    Notes
    -----
    A later frame whose header does not resolve, through
    `~bandaid.instruments.detect_instrument`, to the same profile
    `prepare_batch` resolved is rejected -- e.g. a night with a different
    telescope's frames accidentally interleaved. Using `detect_instrument`
    (rather than only checking the batch instrument's own ``header_match``
    rules) means a header that is *ambiguous* across the registered profiles
    is rejected too, not just one that matches a definite other instrument.
    Enforced whenever ``batch_instrument.header_match`` is
    non-empty (a bare/custom profile with no rules carries no device-identity
    claim to check in the first place); a bare ``batch_instrument`` (or None)
    skips the guard entirely.

    An explicitly chosen instrument (``--instrument``/``--profile``/
    ``--config``, or ``config=PhotometryConfig(instrument=...)`` --
    ``instrument_auto_detected`` is False) is exempted only from the
    no-match outcome: a header that resolves to *no* registered instrument at
    all (missing/malformed) is trusted, the deliberate override's intended
    escape hatch. A header that positively identifies a *different,
    registered* instrument is rejected even under an explicit selection --
    otherwise a scripted workflow that always passes a fixed
    ``--instrument`` would get zero protection against a second telescope's
    frames riding along on the same batch. An auto-detected batch (the
    default) is never exempted: any outcome other than a match to
    ``batch_instrument`` is rejected.

    `check_frame_consistency` calls this before the header is otherwise
    resolved, so a frame from a genuinely different instrument is rejected
    with this diagnostic message rather than the less informative
    `FrameMetadataError` that resolving its header through the *batch*
    instrument's ``header_map`` would likely raise first.
    """
    guard_active = batch_instrument is not None and batch_instrument.header_match
    if guard_active:
        try:
            detected = detect_instrument(header)
        except InstrumentDetectionError as exc:
            detected = None
            detection_error = exc
        else:
            detection_error = None

        no_match = detection_error is not None and not detection_error.matched
        if no_match and not instrument_auto_detected:
            # The explicit-selection escape hatch: a header that resolves to
            # no registered instrument at all is trusted, not just one that
            # merely fails to name the batch instrument. An ambiguous header
            # (two or more matches) is still rejected.
            mismatched = False
        else:
            mismatched = detected is None or detected.name != batch_instrument.name
        if mismatched:
            # Distinguish "the header never carried any of the identifying
            # keywords at all" from "it carried at least one, with the wrong
            # value" (a present-but-different value more strongly suggests a
            # genuinely different instrument's frame, rather than an
            # incomplete header). header_match is OR semantics, so this must
            # check that *none* of the rules' keywords are present -- one
            # absent keyword does not mean that keyword was required, when
            # another rule's keyword is present but simply didn't match.
            missing = [rule.keyword for rule in batch_instrument.header_match]
            none_present = all(
                header.get(rule.keyword) is None
                for rule in batch_instrument.header_match
            )
            origin = "auto-detected batch" if instrument_auto_detected else "batch"
            if none_present:
                msg = (
                    f"frame header is missing {missing}, required by the "
                    f"{origin} instrument {batch_instrument.name}'s "
                    "header_match rules"
                )
            else:
                msg = (
                    f"frame header does not match the {origin} "
                    f"instrument {batch_instrument.name}'s header_match "
                    "rules -- possibly a frame from a different instrument "
                    "mixed into this batch"
                )
            if detection_error is not None:
                msg = f"{msg} ({detection_error})"
                raise FrameError(msg, file=file) from detection_error
            raise FrameError(msg, file=file)


def check_frame_consistency(file, header, prep):
    """
    Reject a frame whose pointing, shape, or instrument disagrees with the batch prep.

    `prepare_batch` derives the field pointing, FOV, and image shape from the
    prep frame and queries Gaia once for that field. A later frame that drifted
    off the field (a slew, a meridian flip, the wrong target) or has a different
    shape would be photometered against a catalog that no longer covers it,
    producing silently wrong results -- so reject it instead. A frame whose
    pointing drifted only partway off is kept but warned about.

    The batch-mixing guard (`_check_instrument_mixing`) runs first, needing
    only ``header`` and the batch instrument: a later frame whose header does
    not resolve to the batch instrument is rejected.

    The header is then resolved through the batch instrument's ``header_map``
    (``prep.config.instrument``), the same dialect that resolved the prep's
    ``center``/``shape`` from the prep frame -- so an instrument whose pointing
    lives under different keywords than the Seestar's is compared consistently
    (issue #59). The frame's header pointing is converted to ICRS with
    :func:`estimate_center_from_header` before the comparison, the same way
    ``prep.center`` was.

    Parameters
    ----------
    file : str or Path
        The frame being checked (attached to any raised error).
    header : astropy.io.fits.Header
        The frame's FITS header.
    prep : BatchPrep
        The batch prep whose ``center``, ``fov_rad``, and ``shape`` the frame is
        checked against; whose ``config.instrument`` supplies the
        ``header_map`` dialect used to read the header and the
        ``header_match`` rules used for the batch-mixing guard; whose
        ``instrument_auto_detected`` decides whether a no-match header is
        exempt; and whose ``prep_metadata`` supplies the observer's
        ``time_zone`` for a local header time.

    Returns
    -------
    float
        The offset in degrees of the frame's estimated center from
        ``prep.center``.

    Raises
    ------
    FrameError
        If the frame's shape, pointing, or instrument is inconsistent with
        the prep. A pointing rejection carries the offset in degrees as
        ``pointing_offset``.
    FrameMetadataError
        If the header cannot be resolved into the metadata needed to perform
        the checks.
    GainSettingError
        If the profile states a ``gain_setting`` and the frame's differs.

    Notes
    -----
    The Gaia catalog covers the field radius plus the instrument's
    ``cone_radius_margin``. An offset up to the margin keeps the whole frame
    inside the catalog and is silent. An offset beyond the margin but within
    the field radius leaves the frame's edge partly uncovered: the frame is
    still processed, with a logged warning naming the offset and margin, since
    the per-frame solve pool uses only the central part of the field. Beyond
    the field radius the frame is rejected.
    """
    # Batch-mixing guard: needs only header and the batch instrument, so it
    # runs before the header is otherwise resolved; see
    # _check_instrument_mixing.
    batch_instrument = prep.config.instrument
    _check_instrument_mixing(
        file, header, prep.instrument_auto_detected, batch_instrument
    )

    try:
        metadata = metadata_from_header(
            header,
            profile=batch_instrument,
            time_zone=prep.prep_metadata.get("time_zone"),
        )
    except FrameMetadataError as exc:
        # metadata_from_header has only the header, not the path; label it here.
        exc.file = file
        raise
    gain_setting = metadata.get("gain_setting")
    if batch_instrument.gain_setting not in (None, gain_setting):
        msg = (
            f"{file}: taken at gain setting {gain_setting}, but the "
            f"{batch_instrument.name} profile is for gain setting "
            f"{batch_instrument.gain_setting}"
        )
        raise GainSettingError(msg)
    shape = (metadata["height"], metadata["width"])
    if shape != tuple(prep.shape):
        msg = f"frame shape {shape} does not match batch shape {tuple(prep.shape)}"
        raise FrameError(msg, file=file)

    # An "@KEY" directive whose keyword is absent resolves to None rather than
    # raising, so the missing-pointing case must be caught explicitly.
    ra = metadata.get("ra")
    dec = metadata.get("dec")
    if ra is None or dec is None:
        msg = "header resolved no pointing (ra/dec) through the instrument header_map"
        raise FrameMetadataError(msg, file=file)
    # prep.center is the prep frame's header pointing converted to ICRS, so
    # convert this frame's the same way before comparing.
    # The None case is caught by the explicit guard above; a present-but-non-
    # numeric pointing surfaces from estimate_center_from_header, which sits
    # outside the metadata_from_header try/except, so label it with the file here.
    try:
        frame_ra, frame_dec = estimate_center_from_header(
            metadata, prep.config.instrument
        )
    except FrameMetadataError as exc:
        exc.file = file
        raise
    frame_center = SkyCoord(frame_ra, frame_dec, unit="deg")
    center = SkyCoord(prep.center[0], prep.center[1], unit="deg")
    offset = float(center.separation(frame_center).deg)
    if offset > prep.fov_rad:
        msg = (
            f"frame pointing drifted: its field center is {offset:.3f} deg from "
            f"the batch center, beyond the {prep.fov_rad:.3f} deg field radius"
        )
        exc = FrameError(msg, file=file)
        # Carried to the QA manifest: this is the frame whose offset matters most.
        exc.pointing_offset = offset
        raise exc
    margin = batch_instrument.cone_radius_margin
    if offset > margin:
        logger.warning(
            "%s: field center is %.3f deg from the batch center, beyond the "
            "%.3f deg catalog margin; the frame is only partly covered by the "
            "catalog",
            file,
            offset,
            margin,
        )
    return offset


def qa_record_ok(file, by_filter, *, forced_targets=None, pointing_offset=None):
    """
    Build the QA record for a frame that processed cleanly.

    Parameters
    ----------
    file : str or Path
        The processed input frame, or its label.
    by_filter : dict of {str: astropy.table.Table}
        The ``process_one_image`` result for this frame.
    forced_targets : astropy.coordinates.SkyCoord or None, optional
        The batch's forced targets (`BatchPrep.forced_targets`), used only to
        compute ``n_forced_measured``. None (default) records it as blank.
    pointing_offset : float or None, optional
        The frame's header-center offset from the batch center in degrees, as
        returned by `check_frame_consistency`. None (default) records it as
        blank.

    Returns
    -------
    dict
        One record keyed by `QA_MANIFEST_COLUMNS`, every value a plain Python
        ``str``, ``int``, ``float``, ``bool`` or None at full precision
        (`write_qa_manifest` does the rounding for the CSV).

    Notes
    -----
    Diagnostics are pulled from a representative channel (L4 if present, else
    the first). Every table must carry the columns and ``full_image_meta``
    bounds `~bandaid.photometry.good_star_mask` needs; a column that is only
    sometimes present (``stars_in_exp``, ``bkgd_count``, ``snr``,
    ``centroid_drift``) records a blank when missing.

    ``dropped_filters`` names the filters `~bandaid.writers.usable_filters`
    rejects, evaluated across every filter and not just the representative
    channel, so the frame can still be ``status`` ``"ok"`` (with even
    ``n_good_stars`` at 0) when the representative channel itself is the one
    starved but a sibling filter carried the frame.

    ``n_centroid_drift`` and ``n_drift_rejected`` instrument the
    `centroid_drift` flag (see `centroid_drift_flag`) without wiring it into
    filtering: ``n_centroid_drift`` is every flagged star in the frame, and
    ``n_drift_rejected`` is the subset that is also `good_star_mask`-passing --
    the marginal effect a future gate would have, since most drifted stars are
    already dropped by the flux/error/bounds cuts. Data recorded before catalog
    positions were propagated for proper motion overcounts both: the flag fired
    preferentially on
    high-proper-motion stars whose *catalog* position was stale, not on genuine
    drift.

    ``n_forced_measured`` counts how many of ``forced_targets`` landed on a
    `good_star_mask`-passing row of the representative channel, matched by
    sky position within a generous 1 arcsec tolerance -- photometry runs at
    the catalog positions themselves, so a real match is essentially exact
    and 1 arcsec is only slack for float precision, not a real search radius.
    It is None (blank) when the batch was prepared without forced targets.

    ``wcs_pixscale`` (solved plate scale, arcsec/pixel) and ``solve_offset_deg``
    (solved frame center to the frame's own header center, in degrees) are read
    from the table ``meta`` that `process_one_image` stamps; either is blank
    when absent. ``n_snr20`` counts the
    representative channel's `good_star_mask`-passing rows with ``snr >= 20``,
    and is blank when the table has no ``snr`` column.

    ``n_edge_dropped`` is the number of catalog stars the frame's edge margin
    removed before measurement, read from the table ``meta`` like
    ``wcs_pixscale``; blank when absent.

    ``n_core_replaced`` is the number of stars the ``core_replaced`` column
    marks, read from the first table that has one (the instrument star flags
    are stamped identically on every table); blank when no table has it (the
    flagger did not run), like the other columns of a step that did not run.

    ``g_cut`` and the ``n_cnn_class`` and ``plane_*`` columns summarise the
    centroid policy (see `~bandaid.photometry.centroid_with_catalog_model`) for the
    frame: the batch's magnitude cut, the number of CNN-class stars, whether the
    no-plane fallback fired, and the fitted plane's star counts, rms, centre
    offset and slopes in pixels. They are blank when the policy did not run
    and the ``plane_*`` columns are blank when the frame had no plane.
    """
    if "L4" in by_filter:
        representative = by_filter["L4"]
    else:
        representative = next(iter(by_filter.values()))
    meta = representative.meta
    full_meta = meta.get("full_image_meta", {})
    cols = set(representative.colnames)

    n_detected = (
        int(representative["stars_in_exp"][0]) if "stars_in_exp" in cols else None
    )
    # An edge-of-frame or fully-masked annulus yields a NaN bkgd_count (see the
    # NaN contract in measure_photometry); keep those rows out of the median so
    # one bad annulus cannot poison the frame's QA value.
    sky_median = None
    if "bkgd_count" in cols:
        bkgd = np.asarray(representative["bkgd_count"])
        finite = bkgd[np.isfinite(bkgd)]
        if len(finite):
            sky_median = float(np.median(finite))
    # min_snr is read from table meta on purpose, not threaded in from the
    # run config: the writer applies the stamped value, and reading the
    # same stamp here keeps the QA count aligned with what was actually
    # written -- even for tables produced under a different config.
    good = good_star_mask(representative, full_meta, min_snr=meta.get("min_snr"))
    n_good_stars = int(np.sum(good))
    n_snr20 = None
    if "snr" in cols:
        snr = np.asarray(representative["snr"])
        n_snr20 = int(np.sum(good & (snr >= QA_SNR_THRESHOLD)))

    usable = usable_filters(by_filter)
    dropped_filters_value = ";".join(name for name in by_filter if name not in usable)

    # The drift flag is computed from centroid_coords/aligned_coords/fwhm before
    # channel masking, so it is identical across TR/TG/TB/L4 and the
    # representative table alone is enough -- no cross-channel bookkeeping.
    n_centroid_drift = None
    n_drift_rejected = None
    if "centroid_drift" in cols:
        drift = np.asarray(representative["centroid_drift"], dtype=bool)
        n_centroid_drift = int(np.sum(drift))
        n_drift_rejected = int(np.sum(drift & good))

    # The star-flag mechanism is generic, but the QA column reports one
    # flag by name: the Seestar's core-pixel replacement, "core_replaced".
    n_core_replaced = next(
        (
            int(np.sum(np.asarray(table["core_replaced"], dtype=bool)))
            for table in by_filter.values()
            if "core_replaced" in table.colnames
        ),
        None,
    )

    n_forced_measured = None
    if forced_targets is not None and {"ra", "dec"} <= cols:
        good_rows = representative[good]
        if len(good_rows) == 0:
            n_forced_measured = 0
        else:
            good_coords = SkyCoord(good_rows["ra"], good_rows["dec"], unit="deg")
            _idx, sep2d, _ = forced_targets.match_to_catalog_sky(good_coords)
            n_forced_measured = int(np.sum(sep2d < 1 * u.arcsec))

    return {
        "file": str(file),
        "status": "ok",
        "n_detected": n_detected,
        "sky_median": sky_median,
        "fwhm": _plain(meta.get("fwhm")),
        "wcs_solved": True,
        "pointing_offset_deg": _float_or_none(pointing_offset),
        "wcs_pixscale": _float_or_none(meta.get("wcs_pixscale")),
        "solve_offset_deg": _float_or_none(meta.get("solve_offset_deg")),
        "n_good_stars": n_good_stars,
        "n_snr20": n_snr20,
        "dropped_filters": dropped_filters_value,
        "n_centroid_drift": n_centroid_drift,
        "n_drift_rejected": n_drift_rejected,
        "n_forced_measured": n_forced_measured,
        "n_edge_dropped": _plain(meta.get("n_edge_dropped")),
        **_centroid_model_record(meta.get("centroid_model")),
        "n_core_replaced": n_core_replaced,
    }


def _centroid_model_record(summary):
    """
    Build the centroid-policy columns of a QA manifest row.

    Parameters
    ----------
    summary : dict or None
        The frame's plane summary from `centroid_with_catalog_model`, as stamped on its
        tables, or None when the policy did not run.

    Returns
    -------
    dict
        The policy columns of the QA manifest, floats as plain Python floats
        and every value None (blank) when there is no summary.
    """
    summary = summary or {}
    return {column: _plain(summary.get(column)) for column in _CENTROID_MODEL_COLUMNS}


def _plain(value):
    """
    Convert a numpy scalar to the equivalent plain Python value.

    Parameters
    ----------
    value : object
        A value taken from table metadata.

    Returns
    -------
    object
        ``value.item()`` for a `numpy.generic`, otherwise ``value`` unchanged.
    """
    return value.item() if isinstance(value, np.generic) else value


def _float_or_none(value):
    """
    Coerce a measured QA value to a plain Python float, passing None through.

    Parameters
    ----------
    value : float or None
        The value to record, or None when it was not measured.

    Returns
    -------
    float or None
        ``float(value)``, or None.
    """
    return None if value is None else float(value)


def qa_record_skipped(file, exc, *, pointing_offset=None):
    """
    Build the QA record of a frame skipped for a `FrameError`.

    Parameters
    ----------
    file : str or Path
        The input frame, or its label.
    exc : FrameError
        The frame-quality error the frame was skipped for.
    pointing_offset : float or None, optional
        The frame's header-center offset in degrees if it got past the
        pointing comparison; None (default) leaves it blank. An offset carried
        by ``exc`` itself (a pointing-drift rejection) takes precedence.

    Returns
    -------
    dict
        One ``skipped: <type>`` record keyed by `QA_MANIFEST_COLUMNS`.

    Notes
    -----
    ``wcs_solved`` is False for a `WCSSolveError` and blank otherwise (the
    frame failed before, or unrelated to, the solve). A solve rejected for
    its scale still records the ``wcs_pixscale`` it measured, and a frame
    rejected for its offset plane records its ``plane_rms``, read from the
    error.
    """
    return {
        **dict.fromkeys(QA_MANIFEST_COLUMNS),
        "file": str(file),
        "status": f"skipped: {type(exc).__name__}",
        "wcs_solved": False if isinstance(exc, WCSSolveError) else None,
        "pointing_offset_deg": _float_or_none(
            getattr(exc, "pointing_offset", pointing_offset)
        ),
        "wcs_pixscale": _float_or_none(getattr(exc, "measured_scale", None)),
        "plane_rms": _float_or_none(getattr(exc, "plane_rms", None)),
    }


def qa_record_error(file, exc, *, pointing_offset=None):
    """
    Build the QA record of a frame that hit an unexpected error.

    Parameters
    ----------
    file : str or Path
        The input frame, or its label.
    exc : Exception
        The error, one that is not a `FrameError`.
    pointing_offset : float or None, optional
        The frame's header-center offset in degrees if it got past the
        pointing comparison; None (default) leaves it blank.

    Returns
    -------
    dict
        One ``error: <type>`` record keyed by `QA_MANIFEST_COLUMNS`.
    """
    return {
        **dict.fromkeys(QA_MANIFEST_COLUMNS),
        "file": str(file),
        "status": f"error: {type(exc).__name__}",
        "pointing_offset_deg": _float_or_none(pointing_offset),
    }


def _warn_frame_skip(file, exc):
    """
    Log an expected per-frame failure, attaching the file to it when missing.

    Parameters
    ----------
    file : str or pathlib.Path
        The input frame being skipped.
    exc : FrameError
        The frame-quality error. Some raisers (``build_photometry_table``,
        ``eloy_to_starlist``) do not know the path, so it is attached here
        when missing.
    """
    # exc.reason is the human-readable headline; exc_info=exc captures the
    # traceback and chained __cause__ (e.g. the original twirl traceback) so
    # no detail is lost.
    if exc.file is None:
        exc.file = file
    logger.warning("skipping %s: %s", file, exc.reason, exc_info=exc)


def _log_frame_stages(file, record):
    """
    Log a processed frame's measured star counts and background at DEBUG.

    Parameters
    ----------
    file : str or pathlib.Path
        The processed input frame.
    record : dict
        The frame's QA manifest row from `qa_record_ok`.

    Notes
    -----
    The counts come from the manifest row so they are the very numbers written to
    the QA manifest: stars detected for the plate solve, catalog stars dropped by
    the edge margin, stars passing the quality cuts, stars with a signal-to-noise
    of at least `QA_SNR_THRESHOLD` and the median background count.
    """
    sky_median = record.get("sky_median")
    logger.debug(
        "%s: %s detected, %s catalog stars dropped at the edge, %s pass the "
        "quality cuts (%s with SNR >= %g), median background %s",
        file,
        record.get("n_detected"),
        record.get("n_edge_dropped"),
        record.get("n_good_stars"),
        record.get("n_snr20"),
        QA_SNR_THRESHOLD,
        None if sky_median is None else round(sky_median, 1),
    )


def _log_frame_summary(file, record, elapsed, idx, total):
    """
    Log one INFO line giving the outcome of a frame.

    Parameters
    ----------
    file : str or pathlib.Path
        The input frame.
    record : dict
        The frame's QA manifest row.
    elapsed : float
        Seconds the frame took.
    idx : int
        One-based position of the frame in the batch.
    total : int
        Number of frames in the batch.

    Notes
    -----
    A frame that was measured reports its star count and FWHM; one that was
    skipped or failed reports its ``status`` and whether its WCS solved
    (``solved``, ``not solved`` or ``unknown``). Each line starts with the
    frame's ``[idx/total]`` position.
    """
    if record["status"] == "ok":
        fwhm = record.get("fwhm")
        logger.info(
            "[%d/%d] %s: ok, WCS solved, %s stars measured, FWHM %s px, %.1f s",
            idx,
            total,
            file,
            record.get("n_good_stars"),
            "unknown" if fwhm is None else f"{fwhm:.2f}",
            elapsed,
        )
    else:
        logger.info(
            "[%d/%d] %s: %s, WCS %s, %.1f s",
            idx,
            total,
            file,
            record["status"],
            {True: "solved", False: "not solved"}.get(
                record.get("wcs_solved"), "unknown"
            ),
            elapsed,
        )


def write_qa_manifest(path, records):
    """
    Write per-frame QA records to a CSV manifest.

    Parameters
    ----------
    path : pathlib.Path
        Destination CSV path.
    records : list of dict
        Per-frame records keyed by `QA_MANIFEST_COLUMNS`, as built by
        `qa_record_ok`, `qa_record_skipped` and `qa_record_error` (or carried
        by `FrameResult.qa`).

    Notes
    -----
    ``None`` is written as an empty cell. The pointing offset, solved scale,
    solve offset and the plane columns are written with 6 significant figures
    (``format(value, ".6g")``, so a trailing ``.0`` is dropped and a value
    below 1e-4 takes exponent form); every other value is written as recorded.
    """
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=QA_MANIFEST_COLUMNS)
        writer.writeheader()
        for record in records:
            writer.writerow(
                {
                    key: _manifest_cell(key, record.get(key))
                    for key in QA_MANIFEST_COLUMNS
                }
            )


def _manifest_cell(column, value):
    """
    Format one QA record value for the CSV manifest.

    Parameters
    ----------
    column : str
        The manifest column.
    value : object
        The recorded value.

    Returns
    -------
    object
        ``""`` for None, the value formatted to 6 significant figures for a
        float in one of the rounded columns, otherwise the value itself.
    """
    if value is None:
        return ""
    if column in _ROUNDED_COLUMNS and isinstance(value, float):
        return f"{value:.6g}"
    return value


def _unique_output_paths(files, output_dir, suffix):
    """
    Map each input frame to a unique output path under ``output_dir``.

    Parameters
    ----------
    files : list of str or pathlib.Path
        The input frames, in the order they will be written.
    output_dir : str or pathlib.Path
        Directory the output paths live in.
    suffix : str
        Suffix for the output files (e.g. ``".star"``).

    Returns
    -------
    dict
        Mapping of each input frame to its unique output `~pathlib.Path`.

    Notes
    -----
    Output names are kept flat and clean in the common case and grow structure
    only when needed:

    * When every frame comes from a single directory -- the typical "one night,
      one folder" run -- the basenames are already unique, so each output is a
      flat ``output_dir/<stem><suffix>``.
    * When frames come from a mix of directories the source tree is mirrored as
      ``output_dir/<dirname>/<stem><suffix>``, so identically named frames from
      different directories stay distinct without munging the file name. Two
      distinct source directories that share a basename are disambiguated with a
      numeric suffix on the subdirectory.

    A residual basename collision within a single output directory (e.g. the same
    frame referenced twice, or two inputs differing only by extension) falls back
    to a numeric suffix on the file name.
    """
    output_dir = Path(output_dir)
    paths = [Path(file) for file in files]
    parents = [path.resolve().parent for path in paths]

    # A single source directory writes flat names; a mix mirrors the tree, so
    # assign each distinct directory a unique subdirectory name up front.
    subdir_for = {}
    if len(set(parents)) > 1:
        used_subdirs = set()
        for parent in sorted(set(parents), key=str):
            base = parent.name or "root"
            name = base
            index = 1
            while name in used_subdirs:
                name = f"{base}_{index}"
                index += 1
            used_subdirs.add(name)
            subdir_for[parent] = name

    mapping = {}
    used = set()
    for file, path, parent in zip(files, paths, parents, strict=True):
        target_dir = output_dir / subdir_for[parent] if subdir_for else output_dir
        stem = path.stem
        name = stem + suffix
        index = 1
        while target_dir / name in used:
            name = f"{stem}_{index}{suffix}"
            index += 1
        used.add(target_dir / name)
        mapping[file] = target_dir / name
    return mapping


def _ensure_output_dirs(output_dir, output_paths):
    """
    Create ``output_dir`` and every subdirectory the planned outputs require.

    Doing this once, up front, makes a missing or unwritable parent fail fast
    rather than partway through the batch, and creates the per-source-directory
    subdirectories the mirrored-tree layout needs (see `_unique_output_paths`).

    Parameters
    ----------
    output_dir : str or pathlib.Path
        The root output directory.
    output_paths : dict
        Mapping of input frame to planned output `~pathlib.Path`, as returned by
        `_unique_output_paths`.
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    for output_path in output_paths.values():
        output_path.parent.mkdir(parents=True, exist_ok=True)


class FrameOutcome(StrEnum):
    """How `process_frame` ended for a frame."""

    OK = "ok"
    SKIPPED = "skipped"
    ERROR = "error"


@dataclass(frozen=True)
class FrameResult:
    """
    The outcome of `process_frame` for one frame.

    Attributes
    ----------
    file : str
        The frame as given to `process_frame` (its label when one was given).
    outcome : FrameOutcome
        ``ok`` when the frame was photometered, ``skipped`` for a
        `FrameError` and ``error`` for an unexpected error.
    by_filter : dict of {str: astropy.table.Table}
        The photometry tables, one per filter; empty unless ``ok``. The
        tables are unfiltered: every measured target has a row, whether or
        not it passes the quality cuts. A consumer that wants only the rows
        the ``.star`` writer keeps applies `good_star_mask` itself, as
        ``good_star_mask(table, table.meta["full_image_meta"],
        min_snr=table.meta.get("min_snr"))``. A row's ``ra`` and ``dec`` are
        the ``float64`` values of ``prep.photometry_coords`` for its target,
        untouched, so they are an exact join key to the batch's targets; a
        copy that went through a text format such as CSV should be matched by
        tolerance instead.
    dropped_filters : tuple of str
        The filters of ``by_filter`` with no star surviving the quality cuts
        (see `~bandaid.writers.usable_filters`); empty unless ``ok``.
    error : BaseException or None
        The error the frame was skipped or failed for; None when ``ok``.
    qa : dict
        The frame's QA record keyed by `QA_MANIFEST_COLUMNS`, every value a
        plain Python ``str``, ``int``, ``float``, ``bool`` or None at full
        precision, so it serialises as JSON as is.
    pointing_offset : float or None
        The frame's header-center offset from the batch center in degrees, or
        None when the frame failed before it was known.
    elapsed_s : float
        Seconds the frame took, loading included.
    schema_version : int
        The version of this result's layout, 2.

    Notes
    -----
    ``qa`` and ``by_filter`` are ordinary mutable containers handed to the
    caller. The dataclass is frozen, so the fields cannot be rebound, but their
    contents can be changed. `process_batch` writes ``qa`` as the frame's
    manifest row, except for a frame whose write raises a `FrameError`, which
    gets a ``skipped`` row instead.

    The values of ``qa`` are plain Python types, but a float may be non-finite:
    ``g_cut`` is ``inf`` when fewer targets than the CNN class size fall on the
    frame, and ``fwhm`` and ``solve_offset_deg`` can be NaN. Python's
    `json.dumps` writes them as ``Infinity`` and ``NaN``, which JavaScript's
    ``JSON.parse`` rejects, so a consumer that needs strict JSON should map
    non-finite floats to null (``json.dumps(qa, allow_nan=False)`` raises
    instead).
    """

    file: str
    outcome: FrameOutcome
    by_filter: dict
    dropped_filters: tuple
    error: BaseException | None
    qa: dict
    pointing_offset: float | None
    elapsed_s: float
    schema_version: int = 2

    @property
    def ok(self):
        """
        Whether the frame was photometered.

        Returns
        -------
        bool
            True when ``outcome`` is ``ok``.
        """
        return self.outcome is FrameOutcome.OK

    @property
    def reason_type(self):
        """
        The class name of ``error``.

        Returns
        -------
        str or None
            The name, e.g. ``"WCSSolveError"``; None when ``ok``.
        """
        return None if self.error is None else type(self.error).__name__


# pydoclint's DOC503 is silenced on the docstring because the NoUsableStarsError
# raised in the body is caught by the except FrameError below, so it never
# leaves this function and does not belong in the Raises section.
def process_frame(
    file,
    prep,
    *,
    user_specific_metadata=None,
    frame=None,
    label=None,
    fail_fast=True,
):
    """
    Photometer one frame against a shared `BatchPrep` and report the outcome.

    Parameters
    ----------
    file : str or pathlib.Path
        The FITS frame to process.
    prep : BatchPrep
        The reusable prep bundle from `prepare_batch`.
    user_specific_metadata : dict or None, optional
        User-specific metadata recorded with the output. None (default) is an
        empty dict. A ``time_zone`` in ``prep.prep_metadata`` (the one given
        to `prepare_batch`) replaces any given here.
    frame : LoadedFrame or None, optional
        The already-loaded contents of ``file``. None (default) loads it here.
    label : str or os.PathLike or None, optional
        The name to report the frame under: in `FrameResult.file`, the QA
        record, the log lines and the ``file`` of a raised `FrameError`. None
        (default) uses ``str(file)``.
    fail_fast : bool, optional
        How to handle an *unexpected* error (one that is not a `FrameError`).
        If True (default), re-raise it so genuine bugs surface. If False, log
        it at ERROR and report it as an ``error`` outcome. Expected per-frame
        failures (`FrameError` and its subclasses) are always logged and
        reported as ``skipped`` regardless of this flag.

    Returns
    -------
    FrameResult
        The frame's outcome, tables and QA record.

    Raises
    ------
    GainSettingError
        If the frame was taken at a gain setting other than the profile's,
        whatever ``fail_fast`` says.
    Exception
        Any unexpected (non-`FrameError`) error raised while processing the
        frame, when ``fail_fast`` is True (the default).

    Notes
    -----
    The frame is checked against the batch (`check_frame_consistency`),
    aligned and photometered (`process_one_image`), and reported ``skipped``
    for `NoUsableStarsError` when no star survives the quality cuts in any
    filter, keeping the diagnostics it computed. The default writer can still
    raise `StarListValidationError` afterwards; a custom ``write_frame`` may
    raise any `FrameError`.

    A ``skipped`` or ``error`` result keeps its error and traceback, but the
    traceback's frames are cleared and the loaded frame is dropped, so holding
    the result does not hold the pixels.
    """  # noqa: DOC503
    started = time.perf_counter()
    name = str(file) if label is None else str(label)
    # Stays None for a frame that fails before its pointing offset is known.
    pointing_offset = None
    qa = None
    try:
        if frame is None:
            frame = _load_frame(file)
        # From here on the frame is loaded, so `file` is only its name:
        # report it under the label.
        pointing_offset = check_frame_consistency(name, frame.header, prep)
        user_metadata = user_specific_metadata or {}
        # One zone per frame: the one prepare_batch checked, which the
        # consistency check above also reads.
        if "time_zone" in prep.prep_metadata:
            user_metadata = {
                **user_metadata,
                "time_zone": prep.prep_metadata["time_zone"],
            }
        by_filter = process_one_image(
            name,
            user_metadata,
            prep.radecs,
            prep.cnn,
            prep.bayer_masks,
            config=prep.config,
            input_photometry_coords=prep.photometry_coords,
            input_gaia_g=prep.gaia_g,
            g_cut=prep.g_cut,
            frame=frame,
            build_l4=prep.build_l4,
            star_flag_state=prep.star_flag_state,
        )
        qa = qa_record_ok(
            name,
            by_filter,
            forced_targets=prep.forced_targets,
            pointing_offset=pointing_offset,
        )
        # Logged before the usable-filters check so a starless frame still
        # reports its stage counts ahead of the skip warning.
        _log_frame_stages(name, qa)
        usable = usable_filters(by_filter)
        if not usable:
            # Raised inside the try on purpose: a starless frame is an
            # expected per-frame failure and takes the same FrameError path as
            # the other skips below, so the outcome is final on return.
            msg = "no stars survived photometry filtering in any filter"
            raise NoUsableStarsError(msg)  # noqa: TRY301
    except GainSettingError:
        raise
    except FrameError as exc:
        # Expected per-frame failure: report the skip.
        _warn_frame_skip(name, exc)
        # The result keeps the error, so clear the locals of the frames its
        # traceback holds (the line numbers still format): they reference the
        # pixel array and the images derived from it.
        traceback.clear_frames(exc.__traceback__)
        # A pointing-drift rejection carries the offset on the error; coerced
        # as the QA row coerces it, so the two agree in type too.
        pointing_offset = _float_or_none(
            getattr(exc, "pointing_offset", pointing_offset)
        )
        skipped = qa_record_skipped(name, exc, pointing_offset=pointing_offset)
        if qa is not None:
            skipped = {**qa, "status": skipped["status"]}
        return FrameResult(
            file=name,
            outcome=FrameOutcome.SKIPPED,
            by_filter={},
            dropped_filters=(),
            error=exc,
            qa=skipped,
            pointing_offset=pointing_offset,
            elapsed_s=time.perf_counter() - started,
        )
    except Exception as exc:
        # Unexpected error (a bug, not a bad frame): surface it by default;
        # only report-and-return when the caller opted into robust mode.
        if fail_fast:
            raise
        logger.exception("unexpected error on %s", name)
        # As for a skip: keep the error, not the pixels.
        traceback.clear_frames(exc.__traceback__)
        return FrameResult(
            file=name,
            outcome=FrameOutcome.ERROR,
            by_filter={},
            dropped_filters=(),
            error=exc,
            qa=qa_record_error(name, exc, pointing_offset=pointing_offset),
            pointing_offset=pointing_offset,
            elapsed_s=time.perf_counter() - started,
        )
    finally:
        # The pixel array is not needed past the photometry; drop this
        # function's reference however the frame ended, so it stays alive
        # neither through the caller's write step nor on a kept error's
        # traceback (this frame is executing, so clear_frames leaves it).
        frame = None
    return FrameResult(
        file=name,
        outcome=FrameOutcome.OK,
        by_filter=by_filter,
        dropped_filters=tuple(
            filter_name for filter_name in by_filter if filter_name not in usable
        ),
        error=None,
        qa=qa,
        pointing_offset=pointing_offset,
        elapsed_s=time.perf_counter() - started,
    )


def reflag_stars(by_filter, prep):
    """
    Re-flag a frame's stars from the batch's star-flag builders.

    Parameters
    ----------
    by_filter : dict of {str: astropy.table.Table}
        The frame's per-channel tables, as `process_frame` returned them.
        Modified in place when every builder has an answer.
    prep : BatchPrep
        The batch's prep, made with ``incremental_star_flags=True``.

    Returns
    -------
    bool
        True when no builder is still waiting for frames: each has answered
        and its flags are in the tables, or the prep holds none. False when a
        builder has no answer yet, in which case no table was changed.

    Notes
    -----
    A builder is a ``star_flag_state`` entry with a ``reflag`` method. It is
    given the frame's centroids, gate columns and Bayer masks, with
    ``raw=None``. Its per-channel flags are combined with OR and ORed into the
    flagger's column of every table, L4 included, so existing True flags stay
    and a star flagged in one channel is flagged in all.
    """
    tr = by_filter["TR"]
    channels = prep.bayer_masks
    inputs = StarFlagInputs(
        raw=None,
        centroids=np.column_stack([tr["x"], tr["y"]]),
        bayer_masks=channels,
        peak_count={c: np.asarray(by_filter[c]["peak_count"]) for c in channels},
        bkgd_count={c: np.asarray(by_filter[c]["bkgd_count"]) for c in channels},
        metadata=prep.prep_metadata,
    )
    answers = {}
    for name, flagger in _active_star_flaggers(prep.config, prep.config.instrument):
        builder = prep.star_flag_state.get(name)
        if not hasattr(builder, "reflag"):
            continue
        flags = builder.reflag(inputs)
        if flags is None:
            return False
        answers[flagger.column] = _combine_channel_flags(
            name, flags, len(inputs.centroids)
        )
    for column, flags in answers.items():
        for table in by_filter.values():
            table[column] = np.asarray(table[column], dtype=bool) | flags
    return True


def finish_star_flags(prep):
    """
    Tell the batch's star-flag builders that no more frames are coming.

    Parameters
    ----------
    prep : BatchPrep
        The batch's prep, made with ``incremental_star_flags=True``.

    Notes
    -----
    Calls ``finish`` on each ``star_flag_state`` entry that has one, so a
    builder that has not yet answered answers from the frames it has seen, or
    logs why it cannot. Call `reflag_stars` again afterwards for frames still
    held.
    """
    for builder in prep.star_flag_state.values():
        if hasattr(builder, "finish"):
            builder.finish()


def process_batch(
    files,
    prep,
    *,
    user_specific_metadata,
    output_dir=None,
    output_suffix=".star",
    write_frame=write_starlist_set,
    fail_fast=True,
    write_manifest=True,
    qa_manifest_name=QA_MANIFEST_FILENAME,
    first_frame=None,
):
    """
    Photometer every frame in a batch using a shared `BatchPrep`.

    Parameters
    ----------
    files : iterable of str or Path
        FITS frames to process. Each is aligned and photometered independently
        (each solves its own WCS, since pointing drifts frame to frame), reusing
        the prep computed once in `prepare_batch`.
    prep : BatchPrep
        The reusable prep bundle from `prepare_batch`.
    user_specific_metadata : dict
        User-specific metadata recorded with the output for each frame.
    output_dir : str or Path or None, optional
        Directory to write the per-frame photometry results to. Default None,
        which runs in in-memory mode and returns the photometry tables instead
        of writing files. When a directory is given it is created if it does not
        already exist. Frames from a single source directory are written flat as
        ``<stem><output_suffix>``; frames from a mix of directories mirror the
        source tree as ``<dirname>/<stem><output_suffix>`` so identically named
        frames stay distinct (see `_unique_output_paths`).

    output_suffix : str, optional
        Suffix for the output files. Default ".star".
    write_frame : collections.abc.Callable, optional
        The per-frame writer used in write-to-disk mode:
        ``write(frame_result, output_path)`` records one frame's
        ``{filter: Table}`` result and returns what to store as the frame's entry
        in the result mapping (see `bandaid.writers`). Default
        `write_starlist_set` (one `StarListSet` JSON per frame). Ignored in
        in-memory mode (``output_dir`` is None). A `FrameError` raised by the
        writer marks the frame skipped and the batch continues; any other
        writer exception is treated as a systemic write failure and
        propagates, aborting the run.
    fail_fast : bool, optional
        How to handle an *unexpected* error (one that is not a `FrameError`)
        while processing a frame. If True (default), it propagates out of
        `process_frame` so genuine bugs surface. If False, log it at ERROR
        and continue with the next frame -- the robust mode for unattended
        runs. Expected per-frame failures (`FrameError` and its subclasses)
        are always logged and skipped regardless of this flag.
    write_manifest : bool, optional
        Whether to write the per-frame QA manifest in write-to-disk mode.
        Default True -- the manifest is cheap and makes a degrading night
        self-evident the first time it goes bad, before anyone thinks to ask
        for it. Set False to write only the `.star` files and leave the rest
        of ``output_dir`` untouched. Ignored in in-memory mode (no directory
        to write to).
    qa_manifest_name : str, optional
        Filename for the QA manifest within ``output_dir``. Default
        `QA_MANIFEST_FILENAME`.
    first_frame : LoadedFrame or None, optional
        The already-loaded contents of the first file in ``files``. None
        (default) loads the first frame like any other.

    Returns
    -------
    dict
        Mapping of each successfully-processed input file to its result. In
        in-memory mode (``output_dir`` is None) the value is the
        ``{filter: Table}`` photometry result; in write-to-disk mode the value
        is the written output ``Path`` (the tables are not held in memory).
        Frames that raise a `FrameError` (too few stars, unsolvable WCS, no
        star surviving the quality cuts in any filter, ...) are skipped with a
        logged warning and omitted from the result.

        In write-to-disk mode, unless ``write_manifest`` is False, a
        per-frame QA manifest (``qa_manifest_name``) is also written to
        ``output_dir``, with one row per input frame recording its status
        (``ok`` / ``skipped: <FrameError type>`` / ``error: <type>``) and the
        available run-quality signals (`QA_MANIFEST_COLUMNS`).

    Notes
    -----
    Each frame goes through `process_frame`; this function adds the output
    naming, the writer and the QA manifest. Each frame is opened exactly once:
    the first frame reuses ``first_frame`` when the caller provides it, and
    every other frame is loaded fresh here.
    """
    results = {}
    # One QA record per frame (ok/skipped/error), written to a manifest at the
    # end when in write-to-disk mode and the caller has not opted out.
    manifest_records = []
    # Materialize the frames so the output names can be planned up front: two
    # frames sharing a basename must not collide on disk (see _unique_output_paths).
    files = list(files)
    output_paths = (
        _unique_output_paths(files, output_dir, output_suffix)
        if output_dir is not None
        else {}
    )
    # Create the output directory (and the mirrored-tree subdirectories) up
    # front so a missing or unwritable parent fails fast.
    if output_dir is not None:
        _ensure_output_dirs(output_dir, output_paths)
    logger.info(
        "photometering %d frames against %d photometry targets; output to %s",
        len(files),
        len(prep.photometry_coords),
        "memory" if output_dir is None else output_dir,
    )
    for idx, file in enumerate(files, 1):
        # Per-frame progress. Invisible by default (the package logger has only a
        # NullHandler); `bandaid process --verbose` routes it to the terminal via
        # configure_logging, alongside the skip/error warnings process_frame logs.
        logger.debug("processing %d/%d: %s", idx, len(files), file)
        # The summary line times the whole iteration, write included, so it
        # keeps meaning what it meant before the per-frame step was lifted out.
        started = time.perf_counter()
        # Reuse the caller's already-opened first frame when given -- exactly
        # one open per frame for the whole run.
        result = process_frame(
            file,
            prep,
            user_specific_metadata=user_specific_metadata,
            frame=first_frame if idx == 1 else None,
            fail_fast=fail_fast,
        )
        record = result.qa
        if result.ok:
            if output_dir is not None:
                # A write failure (bad output_dir, permissions, full disk) is
                # systemic, not a property of this frame, so it must abort the
                # run rather than be skipped as a "bad frame". A writer can
                # still raise a frame-quality error at write time, though, so
                # split on exception type: a FrameError is this frame's
                # problem and is skipped like any other, everything else
                # propagates.
                try:
                    results[file] = write_frame(result.by_filter, output_paths[file])
                    logger.debug("%s: wrote %s", file, results[file])
                except FrameError as exc:
                    _warn_frame_skip(file, exc)
                    # The frame was photometered: keep its diagnostics.
                    record = {
                        **record,
                        "status": qa_record_skipped(file, exc)["status"],
                    }
            else:
                results[file] = result.by_filter
        manifest_records.append(record)
        _log_frame_summary(file, record, time.perf_counter() - started, idx, len(files))

    # Persist the per-frame QA manifest next to the starlists. Only written in
    # write-to-disk mode (in-memory mode has no directory to write it to) and
    # only when the caller has not opted out.
    if output_dir is not None and write_manifest:
        write_qa_manifest(Path(output_dir) / qa_manifest_name, manifest_records)
        logger.debug("wrote the QA manifest to %s", Path(output_dir) / qa_manifest_name)
    logger.info("finished: %d of %d frames photometered", len(results), len(files))
    return results


def photometer_frames(
    files,
    *,
    config=None,
    cnn=None,
    weights=None,
    user_specific_metadata=None,
    build_l4=True,
    output_dir=".",
    output_suffix=".star",
    write_frame=write_starlist_set,
    fail_fast=False,
    write_manifest=True,
    forced_targets=None,
    photometry_faint_mag_limit=None,
):
    """
    Expand a set of file arguments and measure per-frame photometry for each.

    The high-level convenience behind ``bandaid process``: it does the file-name
    expansion (`expand_frame_paths`), builds the `Ballet` centroider, and
    runs `prepare_batch` (seeded from the first frame, in batch order, that
    the preparation accepts) followed by `process_batch`.
    Driving the whole flow from Python is one call to this function; the CLI is a
    thin dressing over it.

    Parameters
    ----------
    files : collections.abc.Iterable of str
        Raw positional arguments -- directories, glob patterns, and/or file paths
        -- expanded by `expand_frame_paths`.
    config : PhotometryConfig or None, optional
        Configuration carried through the batch. None (default) uses a default
        `PhotometryConfig` whose instrument is auto-detected from the first
        frame's header (see `~bandaid.instruments.detect_instrument`);
        `prepare_batch` raises `~bandaid.exceptions.BatchPrepError` (chaining
        the underlying `~bandaid.exceptions.InstrumentDetectionError` as
        ``__cause__``) if the header does not resolve to exactly one
        registered profile.
    cnn : object or None, optional
        A pre-built centroider: any object with a ``centroid(cutouts) -> (N, 2)``
        method. None (default) builds a `~bandaid.ballet.Ballet` from
        ``weights``.
    weights : str or None, optional
        Path to Ballet weights used when ``cnn`` is None; None downloads the
        defaults from HuggingFace.
    user_specific_metadata : dict or None, optional
        Per-frame user metadata recorded with each output. None (default) is an
        empty dict.
    build_l4 : bool, optional
        Whether to also produce the full-frame L4 luminance channel.
        Default True.
    output_dir : str or pathlib.Path or None, optional
        Directory to write the per-frame ``.star`` files (and QA manifest) into.
        Default ``"."``; None runs in in-memory mode (see `process_batch`).
    output_suffix : str, optional
        Suffix for the per-frame output files. Default ``".star"``.
    write_frame : collections.abc.Callable, optional
        Per-frame writer used in write-to-disk mode (see `process_batch` and
        `bandaid.writers`). Default `write_starlist_set` (the ``.star`` format).
    fail_fast : bool, optional
        Whether to re-raise unexpected per-frame errors instead of skipping the
        frame. Default False (the robust mode for unattended runs).
    write_manifest : bool, optional
        Whether to write a per-frame QA manifest alongside the outputs. Default
        True.
    forced_targets : astropy.coordinates.SkyCoord or None, optional
        Extra sky positions to photometer that are absent from the Gaia
        catalog, forwarded to `prepare_batch`. Any frame is accepted (e.g.
        FK5) and transformed to ICRS; a scalar `~astropy.coordinates.SkyCoord`
        is accepted and treated as one target. None (default) adds nothing.
    photometry_faint_mag_limit : float or None, optional
        Replaces the instrument profile's ``photometry_faint_mag_limit`` for
        this run, forwarded to `prepare_batch`. None (default) keeps the
        profile's value.

    Returns
    -------
    tuple of (list of str, dict)
        The expanded frame list and the `process_batch` result mapping (each
        successfully-processed frame to its output, see `process_batch`).

    Raises
    ------
    ValueError
        If the arguments expand to no FITS frames. `expand_frame_paths` may also
        raise `ValueError`/`FileNotFoundError` for a malformed path argument.
    BatchPrepError
        If `prepare_batch` cannot build the once-per-batch preparation: no
        frame can prepare the batch, or the first frame's header does not resolve to
        exactly one registered instrument profile, among other causes.
        Re-raised here with a batch-level prefix, chaining the original as
        ``__cause__``; the message names the frame concerned. Also raised,
        with the same prefix, if a star flagger's ``prepare`` fails to build
        its per-batch state; that message names the flagger.

    Notes
    -----
    When the instrument's star flaggers build per-batch state (a flagger
    with a positive ``n_state_frames``), the raw data of the first frames of
    the batch -- as many as the largest ``n_state_frames`` -- are read once
    `prepare_batch` has returned, and the state built from them is set on the
    prep handed to `process_batch`. A frame that cannot be read, whose header
    does not resolve to the batch's instrument, or whose shape differs from
    the prepared batch's is left out with a warning and not replaced.
    """
    frames = expand_frame_paths(files)
    if not frames:
        msg = "no FITS frames found in the given files/directories"
        raise ValueError(msg)

    config = config or PhotometryConfig()
    if cnn is None:
        cnn = Ballet(model_file=weights)

    # Open the first frame once and hand the load to both stages --
    # prepare_batch uses it as the first candidate and process_batch photometers
    # it. When prepare_batch is seeded from a later frame, that frame is loaded
    # a second time by process_batch.
    first_frame = _load_frame(frames[0])
    try:
        prep = prepare_batch(
            frames,
            cnn=cnn,
            config=config,
            build_l4=build_l4,
            forced_targets=forced_targets,
            frame=first_frame,
            user_specific_metadata=user_specific_metadata,
            photometry_faint_mag_limit=photometry_faint_mag_limit,
        )
    except BatchPrepError as exc:
        # prepare_batch's messages name the frame they concern (the batch may
        # be prepared from a later frame than the first), so just give the
        # failure a batch-level prefix instead of letting a bare BatchPrepError
        # surface uncaught.
        msg = f"could not prepare the batch: {exc}"
        raise BatchPrepError(msg) from exc
    # The state frames are read only now, against the shape and instrument of
    # the prepared batch, so none is held during the preparation or by its
    # BatchPrepError's traceback. Built inline so no reference to them
    # outlives the state. A prepare that fails is a batch failure like the
    # preparation's own, with the same prefix.
    try:
        star_flag_state = _star_flag_state(
            _active_star_flaggers(prep.config, prep.config.instrument),
            _load_state_frames(frames, prep, first_frame),
            prep.shape,
            prep.prep_metadata,
        )
    except BatchPrepError as exc:
        msg = f"could not prepare the batch: {exc}"
        raise BatchPrepError(msg) from exc
    if star_flag_state:
        prep = replace(prep, star_flag_state=star_flag_state)
    results = process_batch(
        frames,
        prep,
        user_specific_metadata=user_specific_metadata or {},
        output_dir=output_dir,
        output_suffix=output_suffix,
        write_frame=write_frame,
        fail_fast=fail_fast,
        write_manifest=write_manifest,
        first_frame=first_frame,
    )
    return frames, results

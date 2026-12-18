"""
Photometry pipeline for Smart Telescope images.

Provides the per-image processing steps used by the bandaid pipeline: source
detection and FWHM estimation, WCS alignment against a Gaia reference, CNN
centroiding, aperture photometry with annulus background subtraction and error
estimation, bright-neighbor contamination flagging, and conversion of the
resulting tables into a ``StarList``.
"""

import contextlib
import io
import logging
import warnings
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, timedelta, timezone
from typing import NamedTuple
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import astropy.units as u
import numpy as np
from aavso_starlist_schema import StarList
from astropy.coordinates import (
    FK5,
    AltAz,
    EarthLocation,
    Latitude,
    Longitude,
    SkyCoord,
    search_around_sky,
)
from astropy.io import fits
from astropy.modeling import fitting, models
from astropy.stats import SigmaClip, mad_std, sigma_clip
from astropy.table import Table
from astropy.time import Time
from astropy.utils import iers
from astropy.wcs.utils import proj_plane_pixel_scales
from dateutil import parser
from eloy import centroid, photometry, psf, utils
from eloy.centroid import ballet_centroid
from photutils.aperture import ApertureStats, CircularAnnulus, CircularAperture
from pydantic import ValidationError
from scipy import ndimage
from scipy.ndimage import shift as ndshift
from scipy.optimize import minimize
from skimage.measure import label, regionprops
from twirl import compute_wcs

from ._version import __version__
from .config import (
    ApertureConfig,
    CentroidConfig,
    DriftConfig,
    InstrumentProfile,
    PhotometryConfig,
    SourceSelectionConfig,
)
from .exceptions import (
    CentroidPlaneError,
    ClockChangeError,
    DegenerateBayerChannelError,
    FrameMetadataError,
    InstrumentDetectionError,
    NoUsableStarsError,
    PSFFitError,
    StarListValidationError,
    TooFewStarsError,
    WCSPointingError,
    WCSScaleError,
    WCSSolveError,
)
from .image2sl_qt import bayer_balance_image
from .instruments import (
    StarFlagInputs,
    apply_star_flags,
    resolve_config_instrument,
    resolve_profile,
)

logger = logging.getLogger(__name__)

__all__ = [
    "CalibrationResult",
    "ImageData",
    "WCSMeasurement",
    "align",
    "annulus_sigma_clip_stats",
    "build_photometry_table",
    "calculate_l4_quantities",
    "calibration_sequence",
    "centroid_drift_flag",
    "centroid_stars",
    "eloy_to_starlist",
    "estimate_center_from_header",
    "good_star_mask",
    "measure_photometry",
    "metadata_from_header",
    "min_separation_fwhm",
    "neighbor_contamination_flag",
    "neighbor_contamination_flag_sky",
    "prepare_image",
    "process_one_image",
]

# Star counts fed to twirl's asterism matcher in `align` to compute the per-image
# WCS. The image (detected) and Gaia (reference) lists are sliced *independently*
# so the matcher can be handed more references than detections. The two ranked
# lists order by different quantities (measured peak vs catalog G mag), so under
# clouds/color/saturation they diverge; a deeper Gaia pool then raises the
# bright-end overlap and is the documented robustness lever for starved frames.
# DETECTION_OPENING = 3 roughly doubles the detections, which reshuffles the
# brightest N_IMAGE_STARS_ALIGN handed to twirl; on SS Leo that cost 6 frames a
# match at the 15-star pool that all came back at 20. Rather than pay the deeper
# pool on every frame, `align` solves with N_GAIA_STARS_ALIGN first and only
# widens to N_GAIA_STARS_ALIGN_RETRY when that fails -- the ~99% of frames that
# solve immediately keep the cheap search (cost grows ~ C(N, 4), so the retry is
# ~3x slower and is reserved for the few starved frames that need it).
# N_GAIA_STARS_ALIGN_RETRY is also the per-batch minimum reference count
# (scripts.prepare_batch): a field that cannot fill the retry pool can never use
# the deeper search, so the batch fails up front.
N_IMAGE_STARS_ALIGN = 15
N_GAIA_STARS_ALIGN = 15
N_GAIA_STARS_ALIGN_RETRY = 20
# Pixel tolerance handed to twirl's WCS solve.
WCS_MATCH_TOLERANCE = 1

# Minimum number of detected stars required before an image can be processed.
MIN_DETECTED_STARS = 3

# At least two stars are needed before any neighbor pair can exist.
MIN_STARS_FOR_PAIRS = 2

# The user-tunable knobs below now live in `bandaid.config`; the module-level
# names are kept (as the defaults pulled from a default-constructed config) so the
# leaf-function signatures and any existing callers continue to read them. The
# config object is the single source of truth for these values.
_DEFAULT_APERTURES = ApertureConfig()
_DEFAULT_CENTROID = CentroidConfig()
# Residuals with a robust scale below this, in pixels, are round-off, not noise.
_MIN_CLIP_SCALE_PIX = 1e-6
_DEFAULT_DRIFT = DriftConfig()
# A profile's required fields have no default, so the class defaults are read
# without validating.
_DEFAULT_INSTRUMENT = InstrumentProfile.model_construct()
_DEFAULT_SOURCE_SELECTION = SourceSelectionConfig()

# Source-detection threshold (in units of the background sigma) passed to
# `_detect_stars`.
THRESH = _DEFAULT_INSTRUMENT.thresh
# Size of the morphological-opening kernel passed to `_detect_stars`.
# A source must hold a solid opening x opening above-threshold core to survive, so
# this -- not THRESH -- is what gates faint-star detection. bandaid once lowered
# eloy's default (5 -> 3) because opening=5 starved real fields (~10 of ~23 stars),
# breaking the plate solve -- but that was an artifact of detecting on raw RGGB
# data. Production now detects on Bayer-balanced data, where openings 3/4/5 solve
# identically (the bright stars that drive the solve are stable) and 5 yields far
# fewer spurious faint sources, so the default is restored to 5.
DETECTION_OPENING = _DEFAULT_INSTRUMENT.detection_opening
# Half-width (px) of the square cutout used to build the effective PSF for the
# FWHM fit; 25 reproduces the long-standing 50x50 calibration window.
_FWHM_CUTOUT_HALF = _DEFAULT_INSTRUMENT.fwhm_cutout_half
# Cap on how many of the brightest unsaturated detections feed the FWHM fit. The
# fit needs only a few well-exposed stars; the thousands of faint detections that
# bayer-balanced detection now yields just slow the CNN re-centroiding and inflate
# the FWHM (faint sources are mis-centroided, smearing the stacked PSF).
_FWHM_N_STARS = _DEFAULT_INSTRUMENT.fwhm_n_stars
# Maximum fractional deviation of a solved plate scale from the instrument's
# expected pixscale before the WCS is rejected as a wrong-scale solve.
WCS_SCALE_TOLERANCE = _DEFAULT_INSTRUMENT.wcs_scale_tolerance

# Minimum SNR a star must have to reach the output (see `good_star_mask`).
MIN_SNR = _DEFAULT_SOURCE_SELECTION.min_snr

# Relative radii and annulus are multiplied by each image's FWHM to determine the
# actual aperture sizes. Only one radius is needed for STWG, but it must be in an
# iterable.
RELATIVE_RADII = np.array(_DEFAULT_APERTURES.radii)
ANNULUS = _DEFAULT_APERTURES.annulus

# Bright-neighbor rejection. A star is flagged if any brighter neighbor's PSF
# wings would contribute more than CONTAMINATION_TOLERANCE of the target flux
# the photometry aperture encloses (1*FWHM by default; see the
# ``aperture_radius_fwhm`` parameter of `min_separation_fwhm`) -- i.e. of the
# *measured* target flux -- modeled as a Moffat profile of index MOFFAT_BETA.
CONTAMINATION_TOLERANCE = _DEFAULT_INSTRUMENT.contamination_tolerance
MOFFAT_BETA = _DEFAULT_INSTRUMENT.moffat_beta

# Centroid-drift check. A star is flagged if its measured centroid wandered
# more than `min(DRIFT_TOLERANCE_FWHM * fwhm, DRIFT_CAP_PIX)` pixels from its
# aligned/expected position. The FWHM-relative term lets the allowance scale with
# seeing, while the absolute pixel cap keeps a pathologically large FWHM from
# licensing an enormous shift. These defaults are empirical starting points and are
# meant to be tuned against real frames (override via the kwargs on
# `centroid_drift_flag` / `build_photometry_table`).
DRIFT_TOLERANCE_FWHM = _DEFAULT_DRIFT.drift_tolerance_fwhm  # max drift, in FWHM
DRIFT_CAP_PIX = _DEFAULT_DRIFT.drift_cap_pix  # absolute pixel cap on allowed drift


def min_separation_fwhm(
    delta_mag,
    *,
    tolerance=CONTAMINATION_TOLERANCE,
    beta=MOFFAT_BETA,
    aperture_radius_fwhm=1.0,
):
    """
    Minimum target/neighbor separation (in FWHM) for clean aperture photometry.

    Models the neighbor as a Moffat PSF and approximates its intensity as
    constant across the target aperture (good for d >~ 2*FWHM). Returns the
    separation at which the neighbor's spillover into the aperture equals
    `tolerance` times the target flux the aperture actually encloses -- the
    *measured* target flux, not the target's total flux, so `tolerance` bounds
    the fractional contamination of the measurement itself.

    Parameters
    ----------
    delta_mag : float or array-like
        How many magnitudes brighter the neighbor is than the target, i.e.
        ``mag_target - mag_neighbor``. This is *positive* when the neighbor is
        brighter than the target, so a dim star with a bright neighbor has a
        positive ``delta_mag`` and requires a large separation; a faint neighbor
        gives a negative ``delta_mag`` and requires essentially none. For
        example, ``delta_mag=10`` (neighbor 10 mag brighter) needs ~11.6 FWHM
        of separation, while ``delta_mag=-10`` needs zero.
    tolerance : float, optional
        Maximum tolerated fractional flux contamination, relative to the
        target flux enclosed by the aperture (the measured flux).
    beta : float, optional
        Moffat wing index. Smaller beta -> wider wings -> larger separation.
    aperture_radius_fwhm : float, optional
        Radius of the photometry aperture, in units of the FWHM. The neighbor's
        spillover scales with the aperture *area*, so a larger aperture needs a
        larger separation. The default of 1.0 reproduces the historical
        1*FWHM-aperture model.

    Returns
    -------
    ndarray
        Required separation in units of FWHM. Zero where the neighbor is
        not bright enough to require any separation.
    """
    a_factor = 4.0 * (2.0 ** (1.0 / beta) - 1.0)  # (FWHM / alpha)^2 for Moffat
    # (R / alpha)^2 for an aperture of radius R = aperture_radius_fwhm * FWHM.
    # The spillover scales with the aperture area, so this factor -- not
    # a_factor itself, which is its R = 1 FWHM special case -- multiplies the
    # flux ratio (https://github.com/mwcraig/bandaid/issues/53).
    aperture_area_factor = aperture_radius_fwhm**2 * a_factor
    # Fraction of the target's total Moffat flux the aperture encloses
    # (analytic: 1 - (1 + (R/alpha)^2)^(1-beta); ~0.76 at R = 1 FWHM for
    # beta = 3). The measurement in the aperture only contains this fraction
    # of the target, so the tolerance -- a bound on the contamination of the
    # *measured* flux -- is normalized by it (point 3 of
    # https://github.com/mwcraig/bandaid/issues/53).
    enclosed_fraction = 1.0 - (1.0 + aperture_area_factor) ** (1.0 - beta)
    prefactor = aperture_area_factor * (beta - 1.0)
    flux_ratio = 10.0 ** (0.4 * np.asarray(delta_mag))
    rhs = (prefactor * flux_ratio / (tolerance * enclosed_fraction)) ** (1.0 / beta)
    return np.sqrt(np.maximum((rhs - 1.0) / a_factor, 0.0))


def _contamination_flag(
    separations,
    mags,
    min_sep_scale,
    tolerance=CONTAMINATION_TOLERANCE,
    beta=MOFFAT_BETA,
    aperture_radius_fwhm=1.0,
):
    """
    Flag contaminated stars from a precomputed pairwise separation matrix.

    Shared core of `neighbor_contamination_flag` (pixel separations) and
    `neighbor_contamination_flag_sky` (angular separations). Contamination is
    checked symmetrically: each pair (target, neighbor) is evaluated as
    fractional spillover into the *target's* aperture, so the same physical pair
    can flag the fainter star at a larger separation than the brighter one.

    Parameters
    ----------
    separations : ndarray, shape (N, N)
        Pairwise separations between stars, in any unit. ``separations[i, j]`` is
        the separation between target ``i`` and neighbor ``j``.
    mags : array-like, shape (N,)
        Per-star magnitude (zero-point arbitrary; only differences matter).
        Non-finite values are treated as "no contamination" for that star's
        role in the pair.
    min_sep_scale : float
        PSF FWHM expressed in the *same unit as* ``separations`` (pixels for the
        pixel front end, arcsec for the sky front end). Multiplies the unitless
        `min_separation_fwhm` result to put the required separation in that unit.
    tolerance : float, optional
        See `min_separation_fwhm`.
    beta : float, optional
        See `min_separation_fwhm`.
    aperture_radius_fwhm : float, optional
        See `min_separation_fwhm`.

    Returns
    -------
    ndarray of bool, shape (N,)
        True where any neighbor sits inside this star's contamination radius.
    """
    mags = np.asarray(mags, dtype=float)
    n = len(mags)
    if n < MIN_STARS_FOR_PAIRS:
        return np.zeros(n, dtype=bool)

    # Build the pairwise (target i, neighbor j) quantities by broadcasting the
    # (N,) magnitude vector into (N, N) matrices: axis 0 ([:, None]) is the
    # "target" i and axis 1 ([None, :]) is the "neighbor" j. delta_mag[i, j] is
    # how much brighter neighbor j is than target i; valid[i, j] marks pairs where
    # both magnitudes are finite (with the diagonal i==j removed so a star is
    # never its own neighbor).
    delta_mag = mags[:, None] - mags[None, :]

    finite = np.isfinite(mags)
    valid = finite[:, None] & finite[None, :]
    np.fill_diagonal(valid, val=False)

    min_sep = np.zeros_like(separations, dtype=float)
    if valid.any():
        min_sep[valid] = (
            min_separation_fwhm(
                delta_mag[valid],
                tolerance=tolerance,
                beta=beta,
                aperture_radius_fwhm=aperture_radius_fwhm,
            )
            * min_sep_scale
        )

    too_close = valid & (separations < min_sep)
    return too_close.any(axis=1)


def neighbor_contamination_flag(
    coords,
    mags,
    fwhm,
    *,
    tolerance=CONTAMINATION_TOLERANCE,
    beta=MOFFAT_BETA,
    aperture_radius_fwhm=1.0,
):
    """
    Flag stars whose photometry aperture is contaminated by a too-close neighbor.

    Pixel-space front end over `_contamination_flag`: pairwise separations are
    Euclidean pixel distances and the FWHM is in pixels. Equal-brightness pairs
    are flagged inside ~2.30 FWHM for the default 1*FWHM aperture.

    Parameters
    ----------
    coords : array-like, shape (N, 2)
        Pixel coordinates of the stars.
    mags : array-like, shape (N,)
        Per-star magnitude (zero-point arbitrary; only differences matter).
        Non-finite values are treated as "no contamination" for that star's
        role in the pair.
    fwhm : float
        PSF FWHM in pixels.
    tolerance : float, optional
        See `min_separation_fwhm`.
    beta : float, optional
        See `min_separation_fwhm`.
    aperture_radius_fwhm : float, optional
        See `min_separation_fwhm`.

    Returns
    -------
    ndarray of bool, shape (N,)
        True where any neighbor sits inside this star's contamination radius.
    """
    coords = np.asarray(coords)
    dist = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    return _contamination_flag(
        dist,
        mags,
        fwhm,
        tolerance=tolerance,
        beta=beta,
        aperture_radius_fwhm=aperture_radius_fwhm,
    )


def neighbor_contamination_flag_sky(
    radecs,
    mags,
    fwhm_arcsec,
    *,
    tolerance=CONTAMINATION_TOLERANCE,
    beta=MOFFAT_BETA,
    aperture_radius_fwhm=1.0,
    target_mask=None,
):
    """
    Flag contaminated stars directly from sky coordinates and an angular FWHM.

    Sky-space front end of the contamination model: pairwise separations are
    great-circle angular separations (arcsec) and the FWHM is in arcsec, so no
    WCS or pixel projection is needed. Same contamination model and result
    convention as `neighbor_contamination_flag`, but instead of the dense
    ``N x N`` separation matrix it uses a neighbor search capped at the largest
    separation any pair could require, so it stays fast on full Gaia fields
    (~10,000 sources).

    Parameters
    ----------
    radecs : array-like, shape (N, 2)
        Sky coordinates of the stars as ``(ra, dec)`` pairs in degrees.
    mags : array-like, shape (N,)
        Per-star magnitude (zero-point arbitrary; only differences matter).
        Non-finite values are treated as "no contamination" for that star's
        role in the pair.
    fwhm_arcsec : float
        PSF FWHM in arcsec.
    tolerance : float, optional
        See `min_separation_fwhm`.
    beta : float, optional
        See `min_separation_fwhm`.
    aperture_radius_fwhm : float, optional
        See `min_separation_fwhm`.
    target_mask : array-like of bool, shape (N,), optional
        If given, only stars where ``target_mask`` is True are evaluated as
        contamination *targets* (i.e. can be flagged); every star still acts as
        a potential contaminating *neighbor*. This makes the check asymmetric: a
        deeper catalog of faint stars can flag a brighter target without the
        faint stars themselves ever being flagged. If ``None`` (default), every
        star is a target, matching the symmetric all-pairs behavior.

    Returns
    -------
    ndarray of bool, shape (N,)
        True where any neighbor sits inside this star's contamination radius.
        Entries outside ``target_mask`` are always False.
    """
    radecs = np.asarray(radecs, dtype=float)
    mags = np.asarray(mags, dtype=float)
    flagged = np.zeros(len(radecs), dtype=bool)
    if len(radecs) < MIN_STARS_FOR_PAIRS:
        return flagged

    finite = np.isfinite(mags)
    if not finite.any():
        return flagged

    # Targets are the stars eligible to be flagged: every finite-magnitude star
    # by default, or only the finite stars selected by `target_mask`. Neighbors
    # (contaminators) are always drawn from the full finite set.
    targets = finite if target_mask is None else finite & np.asarray(target_mask, bool)
    if not targets.any():
        return flagged

    # The largest separation any target can require is the faintest target with
    # the brightest neighbor; `min_separation_fwhm` is monotonic in delta_mag,
    # so capping the neighbor search there finds every pair the dense N x N
    # separation matrix would flag at a fraction of the time and memory.
    max_delta_mag = np.max(mags[targets]) - np.min(mags[finite])
    max_sep_arcsec = (
        min_separation_fwhm(
            max_delta_mag,
            tolerance=tolerance,
            beta=beta,
            aperture_radius_fwhm=aperture_radius_fwhm,
        )
        * fwhm_arcsec
    )
    if max_sep_arcsec <= 0:
        return flagged

    coords = SkyCoord(radecs[:, 0], radecs[:, 1], unit="deg")
    # Seed the search only from the targets; search_around_sky indexes its first
    # catalog (the target subset), so map those back to full-array rows. Each
    # match is one (target, neighbor) pair, both in full-array coordinates.
    target_rows = np.nonzero(targets)[0]
    subset_target, pair_neighbor, sep2d, _ = search_around_sky(
        coords[target_rows],
        coords,
        max_sep_arcsec * u.arcsec,
    )
    pair_target = target_rows[subset_target]

    # Same pair convention as `_contamination_flag`: a star is never its own
    # neighbor (but distinct stars at zero separation are), and a pair only
    # counts when both magnitudes are finite (targets are finite by construction).
    keep = (pair_target != pair_neighbor) & finite[pair_neighbor]
    pair_target = pair_target[keep]
    pair_neighbor = pair_neighbor[keep]
    sep_arcsec = sep2d.arcsec[keep]

    min_sep = (
        min_separation_fwhm(
            mags[pair_target] - mags[pair_neighbor],
            tolerance=tolerance,
            beta=beta,
            aperture_radius_fwhm=aperture_radius_fwhm,
        )
        * fwhm_arcsec
    )
    flagged[pair_target[sep_arcsec < min_sep]] = True
    return flagged


def centroid_drift_flag(
    centroid_coords,
    aligned_coords,
    fwhm,
    tolerance=DRIFT_TOLERANCE_FWHM,
    cap=DRIFT_CAP_PIX,
):
    """
    Flag stars whose centroid drifted too far from its aligned position.

    Parameters
    ----------
    centroid_coords : array-like, shape (N, 2)
        Measured centroid pixel coordinates.
    aligned_coords : array-like, shape (N, 2)
        Aligned/expected pixel coordinates the centroids are compared against.
    fwhm : float
        PSF FWHM in pixels.
    tolerance : float, optional
        Maximum allowed drift in units of FWHM. Defaults to
        `DRIFT_TOLERANCE_FWHM`.
    cap : float, optional
        Absolute pixel cap on the allowed drift, applied as
        ``min(tolerance * fwhm, cap)``. Defaults to `DRIFT_CAP_PIX`.

    Returns
    -------
    ndarray of bool, shape (N,)
        True where the centroid drifted past the allowed threshold or is
        non-finite.

    Notes
    -----
    The drift is the pixel-space displacement between the measured centroid and
    the aligned/expected position; both inputs are already in pixel space, so no
    WCS round-trip is needed and the metric isolates centroid wander from WCS
    quality. A star is flagged when its drift exceeds
    ``min(tolerance * fwhm, cap)`` pixels. A large drift usually means the WCS is
    wrong, the star was too faint to centroid, or it was blocked by cloud or an
    obstruction. Non-finite centroids (e.g. failed faint-star centroids) are
    treated as drifted.
    """
    drift = np.linalg.norm(
        np.asarray(centroid_coords, dtype=float)
        - np.asarray(aligned_coords, dtype=float),
        axis=-1,
    )
    max_allowed = min(tolerance * fwhm, cap)
    # `nan > max_allowed` is False, so flag non-finite drift explicitly.
    return (drift > max_allowed) | ~np.isfinite(drift)


def _registered_epsf(data, coords_xy, max_adu, half=_FWHM_CUTOUT_HALF):
    """
    Median-stack sub-pixel-registered, peak-normalized cutouts into an effective PSF.

    Each source is cut out, shifted so its center (``coords_xy``) lands on the cutout
    center, peak-normalized, and median-combined. The sub-pixel registration is what
    keeps the stack from broadening when the input centers carry centroid error.

    Parameters
    ----------
    data : numpy.ndarray
        2D image.
    coords_xy : numpy.ndarray, shape (N, 2)
        Source centers as ``(x, y)`` in pixels (may be sub-pixel).
    max_adu : float
        Saturation ceiling; cutouts whose peak reaches it are dropped.
    half : int, optional
        Half-width of the (square) stacked cutout in pixels.

    Returns
    -------
    numpy.ndarray or None
        The ``(2*half, 2*half)`` effective PSF, or None if no usable cutout survived
        (every source off-edge, saturated, or non-finite).
    """
    # Cut a slightly larger box so the sub-pixel shift never pulls in edge fill.
    box = half + 3
    stack = []
    for cx, cy in np.asarray(coords_xy, dtype=float):
        ix, iy = round(cx), round(cy)
        if (
            iy - box < 0
            or ix - box < 0
            or iy + box > data.shape[0]
            or ix + box > data.shape[1]
        ):
            continue
        sub = data[iy - box : iy + box, ix - box : ix + box].astype(float)
        if not np.isfinite(sub).all():
            continue
        peak = sub.max()
        if peak >= max_adu or peak <= 0:
            continue
        # Shift the (off-center) source onto the cutout center before stacking.
        sub = ndshift(sub, shift=(iy - cy, ix - cx), order=3, mode="nearest")
        inner = sub[(box - half) : (box + half), (box - half) : (box + half)]
        stack.append(inner / np.nanmax(inner))
    if not stack:
        return None
    return np.nanmedian(stack, 0)


def _brightest_unsaturated(data, coords_xy, max_adu, n):
    """
    Keep the ``n`` highest-peak unsaturated detections for the FWHM fit.

    The peak is read at each detection's (rounded, in-bounds) centroid pixel.
    Sources whose peak reaches saturation (``>= max_adu``) or is non-positive are
    dropped -- a cheap single-pixel brightness pre-filter, *not* the full
    per-cutout test :func:`_registered_epsf` applies (which reads the peak from
    the cutout max and also excludes off-edge and non-finite cutouts; that test
    still runs downstream on the survivors). The surviving coords are returned
    highest-peak first, truncated to ``n`` (all of them when
    ``len(coords_xy) <= n``).

    Parameters
    ----------
    data : numpy.ndarray
        2D image.
    coords_xy : numpy.ndarray, shape (N, 2)
        Detected source centers as ``(x, y)`` in pixels.
    max_adu : float
        Saturation ceiling; detections at or above it are excluded.
    n : int
        Maximum number of detections to retain.

    Returns
    -------
    numpy.ndarray, shape (M, 2)
        The retained ``(x, y)`` coords, ``M <= n``, ordered brightest first.
    """
    # reshape(-1, 2) keeps empty (-> (0, 2)) and single ((2,) -> (1, 2)) inputs
    # from collapsing to a 1-D array that the column indexing below would reject.
    coords_xy = np.asarray(coords_xy, dtype=float).reshape(-1, 2)
    ix = np.clip(np.round(coords_xy[:, 0]).astype(int), 0, data.shape[1] - 1)
    iy = np.clip(np.round(coords_xy[:, 1]).astype(int), 0, data.shape[0] - 1)
    peaks = data[iy, ix]
    usable = np.flatnonzero((peaks > 0) & (peaks < max_adu))
    # Sort the usable detections by descending peak and keep the top n.
    brightest = usable[np.argsort(peaks[usable])[::-1][:n]]
    return coords_xy[brightest]


def _fwhm_from_coords(
    data,
    coords_xy,
    max_adu,
    *,
    cnn=None,
    fwhm_cutout_half=_FWHM_CUTOUT_HALF,
    n_stars=_FWHM_N_STARS,
):
    """
    Fit the image FWHM (px) from the effective PSF of the given sources.

    With ``cnn=None`` this reproduces the legacy behavior: peak-normalized 50x50
    cutouts taken at ``coords_xy`` (integer-pixel) are median-stacked and fit with a
    Gaussian. The stack inherits any error in ``coords_xy`` as extra width, so a
    detection opening that yields jittery centroids inflates the FWHM -- and hence the
    photometry aperture, which is sized in FWHM.

    With a ``cnn`` (any object with a ``centroid(cutouts) -> (N, 2)`` method,
    e.g. `~bandaid.ballet.Ballet`), the centers are first refined with
    `ballet_centroid` and the cutouts are sub-pixel-registered to them before
    stacking, so the measured FWHM tracks the true PSF regardless of the opening.

    Parameters
    ----------
    data : numpy.ndarray
        2D image.
    coords_xy : numpy.ndarray, shape (N, 2)
        Detected source centers as ``(x, y)`` in pixels.
    max_adu : float
        Saturation ceiling; saturated cutouts are excluded from the fit.
    cnn : object or None, optional
        Centroiding model: any object with a ``centroid(cutouts) -> (N, 2)``
        method. If given, re-centroid sources with the CNN and sub-pixel-register
        the cutouts before fitting. Default None (legacy integer-cutout stack).
    fwhm_cutout_half : int, optional
        Half-width (px) of the square cutout used to build the effective PSF.
        Defaults to ``_FWHM_CUTOUT_HALF`` (a 50x50 window).
    n_stars : int, optional
        Cap on how many of the brightest unsaturated detections feed the fit. The
        cut is applied *before* the CNN re-centroiding so the cost scales with the
        cap, not the (now thousands of) detections, and so faint mis-centroided
        sources cannot smear the stacked PSF. Defaults to ``_FWHM_N_STARS``.

    Returns
    -------
    float or None
        FWHM in pixels, or None if no source was usable for the fit.
    """
    coords_xy = _brightest_unsaturated(data, coords_xy, max_adu, n_stars)
    if cnn is not None:
        coords_xy = ballet_centroid(data, np.asarray(coords_xy, dtype=float), cnn)
        epsf = _registered_epsf(data, coords_xy, max_adu, half=fwhm_cutout_half)
    else:
        cutout_size = (2 * fwhm_cutout_half, 2 * fwhm_cutout_half)
        cutouts = utils.cutout(data, coords_xy, cutout_size)
        cutouts = np.array([c for c in cutouts if np.max(c) < max_adu])
        epsf = (
            None
            if len(cutouts) == 0
            else np.nanmedian(cutouts / np.nanmax(cutouts, (1, 2))[:, None, None], 0)
        )
    if epsf is None:
        return None
    return _gaussian_fwhm(epsf)


# L-BFGS-B settings for the Gaussian fit of the stacked PSF. Default tolerances
# stop at the first per-step decrease below ~2e-9, which on this shallow
# problem is wherever rounding noise happens to put the iterate.
_GAUSSIAN_FIT_OPTIONS = {"ftol": 1e-15, "gtol": 1e-12, "maxcor": 30}


def _gaussian_fwhm(epsf):
    """
    Fit eloy's elliptical Gaussian plus constant to a stacked PSF; return its FWHM.

    Parameters
    ----------
    epsf : numpy.ndarray
        2D peak-normalized effective PSF.

    Returns
    -------
    float
        FWHM in pixels, from the mean of the two fitted sigmas.

    Notes
    -----
    This is ``eloy.psf.fit_gaussian`` (same model, seed and bounds) with a
    tighter optimizer. The stack is wide and sits on a high floor, so the
    sum of squares has a shallow valley in the width and orientation
    parameters. With scipy's default L-BFGS-B tolerances the fit stops where
    the last-bit noise of the input puts it, and the FWHM can shift by a few
    percent between frames whose stacks differ at the 1e-12 level, or land in
    a premature stop next to a second, lower minimum. Running the optimizer
    to floating-point noise, with a longer curvature history, makes it land
    at the same minimum every time (spread below 1e-6 on 196 production
    stacks) at no extra cost.
    """
    x, y = np.indices(epsf.shape)
    keys = ["amplitude", "x", "y", "sigma_x", "sigma_y", "theta", "background"]
    p0 = psf.moments(epsf)
    p0 = [p0[k] for k in keys]
    w = np.max(epsf.shape)
    bounds = [
        (0, 1.5),
        *((0, w),) * 2,
        *((0.5, w),) * 2,
        (-np.pi, np.pi),
        (0, np.mean(epsf)),
    ]

    def nll(params):
        return np.sum((psf.gaussian(x, y, *params) - epsf) ** 2)

    opt = minimize(nll, p0, bounds=bounds, options=_GAUSSIAN_FIT_OPTIONS).x
    sigma_x, sigma_y = opt[3], opt[4]
    return psf.gaussian_sigma_to_fwhm * np.mean([sigma_x, sigma_y])


# eq=False: the dataclass-generated __eq__/__hash__ raise on the numpy field
# (ambiguous array truth value / unhashable array), so keep identity semantics.
@dataclass(frozen=True, eq=False)
class LoadedFrame:
    """A science frame's pixel data and header from a single file open."""

    data: np.ndarray
    header: fits.Header


def _load_frame(file):
    """
    Open a science frame exactly once and return its data and header.

    Parameters
    ----------
    file : str or Path
        Path to the FITS file.

    Returns
    -------
    LoadedFrame
        The frame's pixel data and header, read from the primary HDU.

    Notes
    -----
    ``memmap=False`` plus reading ``.data`` inside the ``with`` block fully
    materializes the array before the file closes -- a memmapped array would
    die with its backing file, and memmapping a compressed (``.gz``) file is
    not possible anyway -- so this is one code path for compressed and
    uncompressed frames.
    """
    with fits.open(file, memmap=False) as hdul:
        return LoadedFrame(data=hdul[0].data, header=hdul[0].header)


def _box_opening(mask, size):
    """
    Binary opening of ``mask`` by a ``size x size`` kernel of ones.

    Bit-identical to ``skimage.morphology.binary_opening(mask, np.ones((size,
    size)))`` -- including at the image border, where skimage pads the erosion
    with True and the dilation with False -- but built from two separable box
    filters instead of two full 2-D morphology passes, which is ~4x faster on a
    2 Mpx frame. ``scipy.ndimage.binary_opening`` is *not* a drop-in: its border
    rule differs from skimage's.

    Parameters
    ----------
    mask : numpy.ndarray of bool
        2-D boolean image to open. A non-boolean mask (e.g. uint8 0/255) is
        not validated and produces silently wrong results rather than raising.
    size : int
        Kernel edge length. Even sizes follow skimage's centering convention.

    Returns
    -------
    numpy.ndarray of bool
        The opened mask, same shape as ``mask``.
    """
    # Erosion: a pixel survives when every pixel in its window is True, i.e. the
    # window mean is 1. Out-of-image pixels count as True (cval=1). Dilation: a
    # pixel is set when any pixel in its window is True, i.e. the window mean is
    # > 0; out-of-image pixels count as False (cval=0). Window means are
    # quantized at 1/size**2, so thresholds at the midpoints between adjacent
    # representable means separate all-True from one-False (and one-True from
    # all-False) at every size, with a margin far above float32 rounding; a
    # fixed 0.999 would misread a one-False window as all-True once size >= 32.
    # skimage dilates with the *reflected* footprint; for an even kernel that
    # shifts the dilation window one pixel up/left relative to the erosion
    # window, which the dilation's origin reproduces (odd kernels are symmetric).
    all_true = 1.0 - 0.5 / (size * size)  # midpoint of means (n-1)/n and 1
    any_true = 0.5 / (size * size)  # midpoint of means 0 and 1/n
    dilation_origin = -1 if size % 2 == 0 else 0
    eroded = (
        ndimage.uniform_filter(
            mask.astype(np.float32), size, mode="constant", cval=1.0, origin=0
        )
        > all_true
    )
    return (
        ndimage.uniform_filter(
            eroded.astype(np.float32),
            size,
            mode="constant",
            cval=0.0,
            origin=dilation_origin,
        )
        > any_true
    )


def _detect_stars(image, threshold=THRESH, opening=DETECTION_OPENING):
    """
    Detect stars by thresholding, binary opening, and labeling.

    A bandaid-side replacement for ``eloy.detection.stars_detection`` with the
    same algorithm and identical output (regions, centroids, and order) at about
    half the cost; the opening dominated eloy's runtime and is the win.

    Parameters
    ----------
    image : numpy.ndarray
        2-D image. Non-finite pixels are treated as sky: filled with the
        median of the finite pixels before thresholding, with the threshold
        estimator itself (median and core sigma) computed over the finite
        pixels only -- matching eloy's ``nanmedian``/``nanstd`` behavior on a
        frame that contains NaN.
    threshold : float, optional
        Detection threshold in units of the sky sigma above the median. By
        default ``THRESH``.
    opening : int, optional
        Edge length of the square opening kernel; a source must hold a solid
        ``opening x opening`` above-threshold core to survive. By default
        ``DETECTION_OPENING``.

    Returns
    -------
    list of skimage.measure._regionprops.RegionProperties
        Detected regions sorted by ``intensity_max``, brightest first. Empty
        for an all-NaN, all-non-finite, or constant image.

    Notes
    -----
    One deliberate divergence from eloy: a frame containing +/-inf is
    detected here on its finite pixels, whereas eloy's ``nanstd``/``nanmedian``
    estimator does not exclude inf, so its threshold goes NaN and it returns
    zero regions -- a fail-closed rejection downstream, versus a real
    detection list here.
    """
    bad = ~np.isfinite(image)
    if bad.any():
        if bad.all():
            return []
        flat = image[~bad]  # a copy, but only taken on the rare non-finite path
        image = np.where(bad, np.median(flat), image)
    else:
        flat = image.ravel()  # a view; eloy's flatten() copied 2 Mpx per frame
    # Threshold at threshold * std(core) + median, where core is the pixels
    # within one std of the median so bright sources do not inflate the sky
    # sigma -- the same estimator as eloy's stars_detection.
    median = np.median(flat)
    core = flat[np.abs(flat - median) < np.std(flat)]
    # A constant image has an empty core (nothing is within 0 of the median);
    # treat its sigma as 0 so the threshold is the median and nothing detects,
    # rather than letting np.std warn and return NaN.
    core_std = np.std(core) if core.size else 0.0
    mask = _box_opening(image > threshold * core_std + median, opening)
    regions = regionprops(label(mask), image)
    return sorted(regions, key=lambda r: r.intensity_max, reverse=True)


def _resolve_detection_defaults(
    profile, *, threshold, opening, fwhm_cutout_half, fwhm_n_stars
):
    """
    Back any of ``calibration_sequence``'s four unset detection/FWHM knobs.

    Each of ``threshold``/``opening``/``fwhm_cutout_half``/``fwhm_n_stars`` that
    is None falls back to ``profile``'s matching field.

    Parameters
    ----------
    profile : InstrumentProfile
        The resolved instrument profile to default from.
    threshold : float or None
        `calibration_sequence`'s ``threshold``; None means "use
        ``profile.thresh``".
    opening : int or None
        `calibration_sequence`'s ``opening``; None means "use
        ``profile.detection_opening``".
    fwhm_cutout_half : int or None
        `calibration_sequence`'s ``fwhm_cutout_half``; None means "use
        ``profile.fwhm_cutout_half``".
    fwhm_n_stars : int or None
        `calibration_sequence`'s ``fwhm_n_stars``; None means "use
        ``profile.fwhm_n_stars``".

    Returns
    -------
    tuple of (float, int, int, int)
        ``(threshold, opening, fwhm_cutout_half, fwhm_n_stars)``, each either
        the caller's own value (if not None) or ``profile``'s matching field.
    """
    return (
        profile.thresh if threshold is None else threshold,
        profile.detection_opening if opening is None else opening,
        profile.fwhm_cutout_half if fwhm_cutout_half is None else fwhm_cutout_half,
        profile.fwhm_n_stars if fwhm_n_stars is None else fwhm_n_stars,
    )


# eq=False for the same reason as LoadedFrame: the array fields make the
# generated __eq__/__hash__ unusable.
@dataclass(frozen=True, eq=False)
class CalibrationResult:
    """What `calibration_sequence` found in one frame."""

    calibrated_data: np.ndarray
    metadata: dict
    coords: np.ndarray
    fwhm: float
    regions: list
    detection_image: np.ndarray


def calibration_sequence(
    file,
    threshold=None,
    opening=None,
    *,
    detect_on_bayer_balanced=False,
    cnn=None,
    fwhm_cutout_half=None,
    fwhm_n_stars=None,
    profile=None,
    frame=None,
    time_zone=None,
) -> CalibrationResult:
    """
    Find sources and compute FWHM for an image.

    When ``detect_on_bayer_balanced`` is True the detection-time array is a
    Bayer-balanced *copy* of ``calibrated_data`` (which stays unbalanced for
    photometry). `prepare_image` needs that same balanced array for centroiding,
    so rather than paying for a second `bayer_balance_image` call on a fresh
    copy it takes the result's ``detection_image``. Nothing downstream of
    detection mutates the array, so sharing the reference is safe. A
    `DegenerateBayerChannelError` raised by that single balance call is
    labeled with ``file`` here, which is the whole of issue #61's contract
    now that no second call site exists.

    Parameters
    ----------
    file : str
        Path to the FITS file.
    threshold : float or None, optional
        Detection threshold for star finding. None (the default) uses the
        resolved ``profile``'s own ``thresh``, so a direct call on a
        non-Seestar profile detects at that profile's tuning rather than a
        fixed literal.
    opening : int or None, optional
        Size of the morphological-opening kernel passed to `_detect_stars`;
        gates faint-star detection. None (the default) uses the resolved
        ``profile``'s own ``detection_opening``.
    detect_on_bayer_balanced : bool, optional
        When True, run source detection and the FWHM fit on a Bayer-balanced
        *copy* of the data. The returned ``calibrated_data`` is always the
        original unbalanced array, so downstream photometry still measures real
        counts. Default False preserves detection on the raw data.
    cnn : object or None, optional
        Centroiding model: any object with a ``centroid(cutouts) -> (N, 2)``
        method. If given, the FWHM is measured by re-centroiding detections with
        the CNN and sub-pixel-registering their cutouts before the PSF fit, so
        the FWHM (and the FWHM-sized photometry aperture) is independent of the
        detection ``opening``.
        Default None preserves the legacy integer-cutout FWHM. See
        `_fwhm_from_coords`.
    fwhm_cutout_half : int or None, optional
        Half-width (px) of the square cutout used to build the effective PSF for
        the FWHM fit. None (the default) uses the resolved ``profile``'s own
        ``fwhm_cutout_half``.
    fwhm_n_stars : int or None, optional
        Cap on how many of the brightest unsaturated detections feed the FWHM
        fit; forwarded to `_fwhm_from_coords` as its ``n_stars``. None (the
        default) uses the resolved ``profile``'s own ``fwhm_n_stars``.
    profile : InstrumentProfile or None, optional
        The instrument whose ``header_map`` resolves the frame metadata, and
        whose own ``thresh``/``detection_opening``/``fwhm_cutout_half``/
        ``fwhm_n_stars`` back any of those four parameters left as None. None
        (the default) means "resolve from the header"; see Notes.
    frame : LoadedFrame or None, optional
        Pre-loaded frame; when None the file is opened once via the loader.
    time_zone : str or float or None, optional
        The observer's time zone, passed to `metadata_from_header` to convert
        a local header time. Default None.

    Returns
    -------
    CalibrationResult
        The calibrated data, metadata, region coordinates, FWHM, regions, and
        the array detection actually used (``detection_image``: balanced when
        ``detect_on_bayer_balanced`` is True, the ``calibrated_data`` object
        itself otherwise).

    Raises
    ------
    TooFewStarsError
        If fewer than ``MIN_DETECTED_STARS`` are detected, or every detected
        source is saturated, so no usable PSF can be fit.
    PSFFitError
        If the fitted FWHM exceeds ``fwhm_cutout_half``, as happens on a frame
        with no real star image.
    FrameMetadataError
        If the header is missing a required keyword (propagated from
        `metadata_from_header`, with the source file attached). Also raised,
        with the source file attached, when ``profile`` is None and the
        header matches zero or more than one bundled/registered instrument
        profile: `resolve_profile` raises the subclass
        `~bandaid.exceptions.InstrumentDetectionError` there, which
        propagates as a `FrameMetadataError` since it is one.
    DegenerateBayerChannelError
        If ``detect_on_bayer_balanced`` is True and a CFA sub-grid sample is
        empty or has zero variance (propagated from `bayer_balance_image`,
        with the source file attached).

    Notes
    -----
    When ``profile`` is None, `resolve_profile` detects it once, up front, and
    the same resolved profile backs both `metadata_from_header` and the four
    detection/FWHM defaults, so a direct call on a non-Seestar frame is tuned
    for the instrument that actually resolved.
    """
    if frame is None:
        frame = _load_frame(file)
    data = frame.data
    header = frame.header

    try:
        # Resolve the profile once, up front, so the detection/FWHM defaults
        # below and metadata_from_header's header dialect both come from the
        # same profile -- not just the latter, as before. Passing the
        # now-resolved profile through keeps
        # metadata_from_header's own resolve_profile call a no-op rather than
        # a second auto-detection.
        resolved_profile, _ = resolve_profile(profile, header)
        metadata = metadata_from_header(
            header, profile=resolved_profile, time_zone=time_zone
        )
    except FrameMetadataError as exc:
        # metadata_from_header has only the header, not the path; label it
        # here. InstrumentDetectionError is itself a FrameMetadataError, so
        # this also catches an unresolvable header without a separate
        # wrapping branch.
        exc.file = file
        raise
    threshold, opening, fwhm_cutout_half, fwhm_n_stars = _resolve_detection_defaults(
        resolved_profile,
        threshold=threshold,
        opening=opening,
        fwhm_cutout_half=fwhm_cutout_half,
        fwhm_n_stars=fwhm_n_stars,
    )
    max_adu = metadata["largest_usable_adu_value"]

    # Multiplying by 1 should force conversion from int to float data
    calibrated_data = 1.0 * data

    # Detection and the FWHM fit run on the Bayer-balanced data when requested
    # (the channel imbalance otherwise biases both), but photometry must see the
    # real counts, so balance a *copy* and keep calibrated_data untouched.
    if detect_on_bayer_balanced:
        detection_image = calibrated_data.copy()
        try:
            bayer_balance_image(detection_image)
        except DegenerateBayerChannelError as exc:
            # bayer_balance_image has only the array, not the path; label it.
            exc.file = file
            raise
    else:
        detection_image = calibrated_data

    regions = _detect_stars(detection_image, threshold=threshold, opening=opening)

    # in case we detect fewer than the minimum number of stars
    if len(regions) < MIN_DETECTED_STARS:
        msg = f"only {len(regions)} stars detected (need at least {MIN_DETECTED_STARS})"
        raise TooFewStarsError(msg, file=file)

    region_coords_xy = np.array([(r.centroid[1], r.centroid[0]) for r in regions])

    # Saturated sources are excluded inside the helper; if none survive there is
    # nothing to fit a PSF to.
    fwhm = _fwhm_from_coords(
        detection_image,
        region_coords_xy,
        max_adu,
        cnn=cnn,
        fwhm_cutout_half=fwhm_cutout_half,
        n_stars=fwhm_n_stars,
    )
    if fwhm is None:
        msg = "all detected sources are saturated"
        raise TooFewStarsError(msg, file=file)
    if fwhm > fwhm_cutout_half:
        msg = (
            f"no usable PSF: fitted FWHM {fwhm:.1f} px exceeds the "
            f"{fwhm_cutout_half} px cutout half-width"
        )
        raise PSFFitError(msg, file=file)

    logger.debug(
        "%s: %d sources detected, FWHM %.2f px (bayer-balanced detection: %s)",
        file,
        len(regions),
        fwhm,
        detect_on_bayer_balanced,
    )
    return CalibrationResult(
        calibrated_data=calibrated_data,
        metadata=metadata,
        coords=region_coords_xy,
        fwhm=fwhm,
        regions=regions,
        detection_image=detection_image,
    )


def _airmass_from_metadata(metadata, *, obs_datetime=None):
    """
    Return the frame airmass from the resolved metadata, deriving it if absent.

    Seestar ``.fit`` headers carry no airmass but do record the pointing
    (``ra``/``dec``), site (``site_lat``/``site_lon``, optionally
    ``site_elev``) and time (``obs_time``) -- enough to compute the field-center
    airmass via an AltAz transform. A resolved ``airmass`` value (mapped from
    the header via the instrument's ``header_map``, e.g. ``"@AIRMASS"``) is
    preferred when present. Working from the resolved metadata rather than raw
    header keywords keeps this dialect-aware: an instrument whose headers name
    these quantities differently only needs a ``header_map`` (issue #59).

    The relative optical airmass is computed with the Kasten & Young (1989)
    formula, which stays accurate at the high airmass (up to ~4) these frames
    reach -- where the plane-parallel ``sec(z)`` overestimates by several percent.

    The Kasten & Young formula is written for the *apparent* (refracted)
    altitude, but the ``AltAz`` frame here is built without atmospheric
    pressure, so the altitude fed to it is unrefracted. The resulting airmass
    error is bounded: it vanishes overhead and stays below ~0.5% even at
    airmass ~4, so no refraction correction is applied (issue #57).

    Parameters
    ----------
    metadata : dict
        The frame metadata resolved by `metadata_from_header`. Uses
        ``airmass`` when present, otherwise ``ra``, ``dec``, ``site_lat``,
        ``site_lon``, ``obs_time``, and (optionally) ``site_elev``.
    obs_datetime : datetime.datetime or None, optional
        A pre-parsed ``obs_time``, reused instead of re-parsing
        ``metadata["obs_time"]``. Callers that already parsed ``obs_time`` for
        another purpose (e.g. the mid-exposure time column) can pass it here to
        avoid parsing the same string twice. If None (default), ``obs_time``
        is parsed from `metadata` as before.

    Returns
    -------
    float
        The resolved ``airmass`` value, or the derived Kasten-Young airmass. NaN
        if the derived field center is below the horizon.

    Raises
    ------
    FrameMetadataError
        If the metadata has neither a parseable ``airmass`` nor the
        pointing/site/time values needed to derive one. Airmass is a standard
        input for extinction work, so an undiagnosable frame is skipped rather
        than carried with a NaN.
    """
    # Only the metadata reads and the date-string parse can fail *because of
    # the frame*; keep exactly those inside the try so a well-understood
    # missing or malformed value maps to a skipped frame, while a bug in the
    # astropy object construction or the airmass formula below surfaces as
    # itself. A "@KEY" directive whose keyword is absent resolves to None, so
    # None values must fail like missing keys -- float(None)/parse(None) raise
    # TypeError, which is caught below.
    try:
        airmass = metadata.get("airmass")
        if airmass is not None:
            return float(airmass)
        site_lat = float(metadata["site_lat"])
        site_lon = float(metadata["site_lon"])
        raw_elev = metadata.get("site_elev")
        site_elev = float(raw_elev) if raw_elev is not None else 0.0
        ra = float(metadata["ra"])
        dec = float(metadata["dec"])
        if obs_datetime is None:
            obs_datetime = parser.parse(metadata["obs_time"])
    # OverflowError: dateutil raises it for all-digit strings too large for a
    # C long (a corrupted numeric obs_time), documented in parser.parse.
    except (KeyError, ValueError, TypeError, OverflowError) as exc:
        msg = (
            "cannot determine airmass: metadata has no parseable airmass and "
            "is missing/unparsable ra/dec/site_lat/site_lon/obs_time"
        )
        raise FrameMetadataError(msg) from exc

    location = EarthLocation(
        lat=site_lat * u.deg, lon=site_lon * u.deg, height=site_elev * u.m
    )
    pointing = SkyCoord(ra=ra * u.deg, dec=dec * u.deg)
    # Bundled IERS tables are accurate far beyond what airmass needs, so keep the
    # transform off the network and tolerate stale predictions. Scoped to this
    # call so a host application's astropy configuration is left alone.
    with (
        iers.conf.set_temp("auto_download", value=False),
        iers.conf.set_temp("auto_max_age", value=None),
    ):
        altaz = pointing.transform_to(
            AltAz(obstime=Time(obs_datetime), location=location)
        )

    # Kasten & Young (1989) relative optical airmass:
    #   X = 1 / (sin(h) + 0.50572 * (h + 6.07995)**-1.6364),  h = apparent
    #   altitude in degrees. Accurate to high airmass where the plane-parallel
    #   sec(z) breaks down (sec(z) is ~3% high at airmass ~5.7).
    # Kasten & Young 1989, Applied Optics 28(22), 4735; doi:10.1364/AO.28.004735
    alt_deg = altaz.alt.to_value(u.deg)
    if alt_deg < 0.0:
        logger.warning(
            "Field center is %.1f deg below the horizon, so airmass is undefined "
            "and set to NaN; check site_lat and site_lon (and ra/dec/obs_time) "
            "in the frame metadata.",
            -alt_deg,
        )
        return float("nan")
    airmass = 1.0 / (
        np.sin(np.deg2rad(alt_deg)) + 0.50572 * (alt_deg + 6.07995) ** -1.6364
    )
    return float(airmass)


def _resolve_template_value(key, value, header, defaults):
    """
    Resolve one ``header_map`` directive against a FITS header.

    Parameters
    ----------
    key : str
        The metadata key being resolved (used in error messages).
    value : object
        The directive: ``"@KEY"`` header lookup, ``"!KEY func ..."`` function
        call, or a plain literal passed through untouched.
    header : astropy.io.fits.Header or dict
        FITS header to look up values in.
    defaults : dict
        Fallback values collected from the template's ``#key`` entries.

    Returns
    -------
    object
        The resolved metadata value.

    Raises
    ------
    FrameMetadataError
        If a ``!`` directive references a header keyword that is missing or has
        an unexpected shape.
    """
    if isinstance(value, str) and value.startswith("@"):
        return header.get(value[1:], defaults.get(key))
    if isinstance(value, str) and value.startswith("!"):
        parts = value[1:].split()
        header_key = parts[0]
        index = int(parts[2])
        # A missing keyword (KeyError) or an unexpected value shape
        # (AttributeError/IndexError) is a per-frame metadata problem.
        try:
            return header[header_key].split()[index]
        except (KeyError, AttributeError, IndexError) as exc:
            msg = f"could not read header keyword {header_key!r} for {key!r}"
            raise FrameMetadataError(msg) from exc
    return value


def _channel_egain(egain, filter_name):
    """
    Return the system gain of one Bayer channel.

    Parameters
    ----------
    egain : float or collections.abc.Mapping
        The frame's ``egain`` metadata: one gain for every channel, or a
        mapping of filter name (``"TR"``, ``"TG"``, ``"TB"``) to that
        channel's gain, both in e-/ADU.
    filter_name : str or None
        The channel whose gain is wanted. Ignored when `egain` is a single
        number.

    Returns
    -------
    float
        The gain of `filter_name`.

    Raises
    ------
    FrameMetadataError
        If `egain` is a mapping with no entry for `filter_name`.
    ValueError
        If `egain` is a mapping and `filter_name` is None.

    Notes
    -----
    On a color sensor the channels can have different gains (on the Seestar
    S50 the red channel's is about 0.046 e-/ADU, the green channel's 0.076
    and the blue channel's 0.078), so a profile may give one per channel. Every
    consumer of the gain goes through this function so that both forms work.
    """
    if not isinstance(egain, Mapping):
        return float(egain)
    if filter_name is None:
        msg = "a per-channel egain mapping needs the filter name to pick a gain"
        raise ValueError(msg)
    try:
        return float(egain[filter_name])
    except KeyError as exc:
        msg = (
            f"system gain (egain) has no entry for channel {filter_name!r}; "
            f"the mapping covers {sorted(egain)}"
        )
        raise FrameMetadataError(msg) from exc


def metadata_from_header(header, *, profile=None, time_zone=None):
    """
    Build a metadata dictionary from an instrument's header dialect and a header.

    Parameters
    ----------
    header : astropy.io.fits.Header or dict
        FITS header to look up values in.
    profile : InstrumentProfile or None, optional
        The instrument whose ``header_map`` resolves the header. None (the
        default) means "resolve from the header": `~bandaid.instruments.
        resolve_profile` detects it (and logs the detected name), the same
        "auto-detect" semantics as
        `~bandaid.config.PhotometryConfig.instrument`.
    time_zone : str or float or None, optional
        The observer's time zone, used when the profile's ``obs_time_zone`` is
        ``"local"``: an IANA zone name such as ``"America/Chicago"`` or a UTC
        offset in hours. Default None.

    Returns
    -------
    dict
        Metadata dictionary with header lookups resolved, and ``obs_time``
        converted to the UTC start of the exposure.

    Raises
    ------
    FrameMetadataError
        If a required header keyword is missing or cannot be parsed, or if the
        system gain (``egain``) is absent with no template default. Also raised
        if ``obs_time`` cannot be converted to the UTC start of the exposure
        (the subclass `~bandaid.exceptions.ClockChangeError` for a local time
        in a clock-change hour); see `_obs_time_utc_start`. If ``profile`` is
        None and ``header``
        matches zero or more than one bundled/registered instrument profile,
        the subclass `~bandaid.exceptions.InstrumentDetectionError` propagates
        instead (from `~bandaid.instruments.resolve_profile`).

    Notes
    -----
    With the profile's ``obs_time_marks`` ``"start"`` and ``obs_time_zone``
    ``"utc"`` (the defaults), ``obs_time`` is the header value, untouched.
    Otherwise it is rewritten as an ISO UTC string such as
    ``"2021-06-15T03:45:00"``, and everything downstream reads that.
    """
    profile, _ = resolve_profile(profile, header)
    template = profile.header_map

    # Collect fallback values from "#key" entries
    defaults = {
        key[1:]: value for key, value in template.items() if key.startswith("#")
    }

    # Comment/internal "_"/"#" keys are skipped; everything else is a directive.
    metadata = {
        key: _resolve_template_value(key, value, header, defaults)
        for key, value in template.items()
        if not key.startswith(("_", "#"))
    }

    try:
        metadata["width"] = header["NAXIS1"]
        metadata["height"] = header["NAXIS2"]
    except KeyError as exc:
        msg = f"missing required header keyword {exc.args[0]!r}"
        raise FrameMetadataError(msg) from exc

    _check_egain(metadata)
    metadata["obs_time"] = _obs_time_utc_start(metadata, profile, time_zone)

    return metadata


def _obs_datetime(obs_time, *, file=None):
    """
    Parse a header observation time as a `datetime.datetime`.

    Parameters
    ----------
    obs_time : str
        The ``obs_time`` metadata value (usually from ``DATE-OBS``).
    file : str or Path, optional
        The frame to attach to the error.

    Returns
    -------
    datetime.datetime
        The parsed time, with a zone only if the string carries an offset.

    Raises
    ------
    FrameMetadataError
        If ``obs_time`` cannot be parsed.

    Notes
    -----
    ``dateutil`` mirrors `build_photometry_table`'s tolerant ``DATE-OBS``
    parsing, so every consumer accepts the same header date forms.
    """
    try:
        when = parser.parse(obs_time)
        # dateutil reads some times (a UTC offset over a day, say) that
        # neither astropy nor a conversion to UTC can place.
        Time(when)
    # OverflowError: dateutil raises it for all-digit strings too large for a
    # C long (e.g. a corrupted numeric DATE-OBS), documented in parser.parse.
    except (ValueError, TypeError, OverflowError) as exc:
        msg = f"could not parse observation time (obs_time) {obs_time!r}"
        raise FrameMetadataError(msg, file=file) from exc
    return when


def _tzinfo_from_time_zone(time_zone):
    """
    Return the `datetime.tzinfo` for the observer's ``time_zone``.

    Parameters
    ----------
    time_zone : str or float or None
        An IANA zone name such as ``"America/Chicago"``, or a UTC offset in
        hours.

    Returns
    -------
    datetime.tzinfo
        The named zone, or a fixed offset.

    Raises
    ------
    FrameMetadataError
        If ``time_zone`` is None, a name no zone has, or an offset of a day or
        more.
    """
    try:
        if isinstance(time_zone, str):
            return ZoneInfo(time_zone)
        return timezone(timedelta(hours=time_zone))
    # TypeError covers None; OverflowError an infinite offset.
    except (ZoneInfoNotFoundError, ValueError, TypeError, OverflowError) as exc:
        msg = (
            "give the observer's zone as time_zone in the user metadata (an IANA "
            'name such as "America/Chicago", or a UTC offset in hours), not '
            f"{time_zone!r}"
        )
        raise FrameMetadataError(msg) from exc


def _obs_time_utc_start(metadata, profile, time_zone):
    """
    Return the frame's ``obs_time`` as the UTC start of the exposure.

    Parameters
    ----------
    metadata : dict
        The frame metadata resolved from the header.
    profile : InstrumentProfile
        Supplies ``obs_time_marks`` and ``obs_time_zone``.
    time_zone : str or float or None
        The observer's time zone; see `metadata_from_header`.

    Returns
    -------
    object
        ``metadata["obs_time"]`` itself for a ``"start"``/``"utc"`` profile
        or a missing time; otherwise an ISO UTC string with no offset suffix.

    Raises
    ------
    FrameMetadataError
        If the time cannot be parsed; if it carries no UTC offset, the
        profile's zone is ``"local"`` and ``time_zone`` is not a zone; or, for
        a profile whose time is not the start, if the frame is stacked.
    ClockChangeError
        If the time falls in the hour a clock change repeats or skips in
        ``time_zone``.
    """
    obs_time = metadata.get("obs_time")
    default = profile.obs_time_marks == "start" and profile.obs_time_zone == "utc"
    if default or obs_time is None:
        return obs_time
    when = _obs_datetime(obs_time)
    # Checked before the zone, so a stacked frame in a clock-change hour is
    # reported as stacked: prepare_batch walks past the other.
    if profile.obs_time_marks != "start" and float(metadata.get("stack") or 1) > 1:
        msg = (
            f"frame is a stack of {metadata['stack']} exposures, and "
            f"obs_time_marks {profile.obs_time_marks!r} is for unstacked "
            "frames only"
        )
        raise FrameMetadataError(msg)

    if when.tzinfo is None:
        zone = (
            UTC if profile.obs_time_zone == "utc" else _tzinfo_from_time_zone(time_zone)
        )
        # The two folds differ only in the hour the clocks repeat or skip.
        if (
            when.replace(tzinfo=zone, fold=0).utcoffset()
            != when.replace(tzinfo=zone, fold=1).utcoffset()
        ):
            msg = (
                f"observation time {obs_time!r} falls in the hour the clocks "
                f"change in {time_zone}, so it names no single time"
            )
            raise ClockChangeError(msg)
        when = when.replace(tzinfo=zone)

    # To UTC before the shift: subtracting from a zoned time moves the wall
    # clock, which is off by the clock change when the exposure spans one.
    when = when.astimezone(UTC)
    if profile.obs_time_marks != "start":
        fraction = 0.5 if profile.obs_time_marks == "middle" else 1.0
        when -= timedelta(seconds=fraction * float(metadata["exposure"]))

    return when.replace(tzinfo=None).isoformat()


# The StarList metadata keys the header map or the user must supply: every
# required schema field except the ones bandaid fills itself. Optional fields
# may be absent and take their schema defaults. Derived from the schema so a
# required field added upstream is checked without a change here.
_BANDAID_FILLED_KEYS = frozenset(
    {"width", "height", "filter", "fwhm", "staritems", "photometry_software"}
)
_REQUIRED_USER_KEYS = tuple(
    key
    for key, info in StarList.model_fields.items()
    if key not in _BANDAID_FILLED_KEYS and info.is_required()
)

# Metadata keys that are not star-list fields but that bandaid reads or the
# bundled profiles map; they are left out of the output.
_NON_STARLIST_KEYS = frozenset(
    {
        "airmass",
        "bayerpat",
        "dec",
        "fov_rad",
        "object",
        "pixscale",
        "ra",
        "roworder",
        "system_id",
        "time_zone",
        "xbayroff",
        "ybayroff",
    }
)


def _check_output_metadata(metadata, file=None):
    """
    Fail early if the metadata cannot fill the output schema.

    Parameters
    ----------
    metadata : dict
        Frame metadata from `metadata_from_header`, already merged with any
        user-supplied values.
    file : str or pathlib.Path, optional
        The frame, attached to the error. Default None.

    Raises
    ------
    FrameMetadataError
        If a key the output schema requires is absent or None, or a key is
        neither a star-list field nor in `_NON_STARLIST_KEYS` and does not
        start with ``_``. The message names the keys.

    Notes
    -----
    The schema rejects these for each frame, which would skip every frame
    without a clear cause.
    """
    bad = [key for key in _REQUIRED_USER_KEYS if metadata.get(key) is None]
    if bad:
        msg = (
            f"the metadata of the frame the batch is prepared from lacks "
            f"required output keys: {', '.join(sorted(bad))}; map them in the "
            f"instrument profile's header_map or supply them with "
            f"--user-metadata"
        )
        raise FrameMetadataError(msg, file=file)
    if unknown := sorted(
        key
        for key in set(metadata) - set(StarList.model_fields) - _NON_STARLIST_KEYS
        if not key.startswith("_")
    ):
        msg = (
            f"unknown metadata keys: {', '.join(unknown)}; check the spelling in "
            f"the instrument profile's header_map and in --user-metadata"
        )
        raise FrameMetadataError(msg, file=file)


def _check_egain(metadata, file=None, channels=()):
    """
    Fail the frame if its ``egain`` metadata cannot serve every channel.

    Parameters
    ----------
    metadata : dict
        Frame metadata, as built by `metadata_from_header` and possibly
        updated with user-supplied values.
    file : str or pathlib.Path, optional
        The frame, attached to the error. Default None.
    channels : iterable of str, optional
        The filter names the frame will be measured in; a per-channel
        mapping must have an entry for each. Default (), no coverage check.

    Raises
    ------
    FrameMetadataError
        If ``egain`` is missing or None, or is a per-channel mapping with a
        None entry or without an entry for one of `channels`.

    Notes
    -----
    egain feeds the photometry noise model; a None value would silently
    corrupt every SNR downstream, so the frame fails here with a clear
    message instead. The one function serves the header, the user override
    in `prepare_image` and the per-frame channel check in `process_one_image`.
    """
    egain = metadata.get("egain")
    if egain is None:
        msg = "system gain (egain) is missing from the header and has no default"
        raise FrameMetadataError(msg, file=file)
    if isinstance(egain, Mapping):
        if empty := sorted(name for name, value in egain.items() if value is None):
            msg = f"system gain (egain) has no value for channel(s) {empty}"
            raise FrameMetadataError(msg, file=file)
        if missing := sorted(set(channels) - set(egain)):
            msg = (
                f"system gain (egain) has no entry for channel(s) {missing}; "
                f"the mapping covers {sorted(egain)}"
            )
            raise FrameMetadataError(msg, file=file)


def eloy_to_starlist(eloy_table, metadata, *, min_snr=None):
    """
    Convert a single-image photometry table from eloy to a StarList.

    Parameters
    ----------
    eloy_table : astropy.table.Table
        Table containing photometry data from eloy for one image.
        Each row is one star. Must include columns matching StarItem fields:
        tot_count, count_err, bkgd_count, peak_count, x, y, ra, dec.
        Table meta must include fwhm.
    metadata : dict
        Dictionary of StarList metadata fields not available in the eloy table.
        Required keys: obs_time, site_lat, site_lon, site_elev, observer,
        filter, block_filter, exposure, tel_manufac, tel_model, tel_firmware,
        adc_depth, largest_usable_adu_value, egain, width, height, refframe.
    min_snr : float or None, optional
        Minimum SNR a star must have to survive, passed through to
        `good_star_mask`. If None (default), the module-level `MIN_SNR`
        (the `~bandaid.config.SourceSelectionConfig` default, 2.0) applies.

    Returns
    -------
    StarList

    Raises
    ------
    NoUsableStarsError
        If no rows survive filtering, so the frame would produce an empty
        StarList. The source file is not known here; the caller attaches it.
    StarListValidationError
        If a surviving row fails schema validation in ``StarList.from_table``
        -- a constraint `good_star_mask` does not mirror. Translated from the
        pydantic ``ValidationError`` so the batch loop skips the frame instead
        of aborting the run.

    Notes
    -----
    The keys bandaid reads itself or the bundled profiles map
    (`_NON_STARLIST_KEYS`) and keys starting with ``_``, which are comments,
    are dropped; any other key goes to the schema, which refuses one that is
    not a StarList field. ``photometry_software`` is set to
    ``["bandaid <version>"]``.
    """
    good = good_star_mask(eloy_table, metadata, min_snr=min_snr)
    if not np.any(good):
        msg = "no stars survived photometry filtering"
        raise NoUsableStarsError(msg)
    try:
        return StarList.from_table(
            eloy_table[good],
            metadata={
                **{
                    k: v
                    for k, v in metadata.items()
                    if k not in _NON_STARLIST_KEYS and not k.startswith("_")
                },
                "photometry_software": [f"bandaid {__version__}"],
            },
        )
    except ValidationError as exc:
        msg = f"starlist schema rejected the frame: {exc}"
        raise StarListValidationError(msg) from exc


# Ballet centroids inside a 15x15 cutout (eloy.centroid.ballet_centroid). A
# position more than ~7.5 px off-frame has no overlap with its cutout, so eloy
# substitutes an all-zero stand-in whose per-cutout normalization is NaN and
# ballet_centroid falls back to the input coordinate -- still off-frame, so
# good_star_mask drops it. Pad the pre-centroid in-frame cut by 8 px so every
# star it removes would have come back off-frame anyway.
CENTROID_PAD_PIX = 8.0


def _within_frame(x, y, width, height, pad=0.0):
    """
    Boolean mask of pixel-center coordinates inside the frame, expanded by `pad`.

    At ``pad=0.0`` this is exactly the in-bounds test `good_star_mask` applies:
    the upper bound is ``width - 0.5`` (pixel 0 spans ``[-0.5, 0.5)``, so the last
    column ends at ``width - 0.5``) and the lower bound is ``0.0`` rather than the
    geometrically-matching ``-0.5`` because the AAVSO starlist schema declares
    ``StarItem.x``/``.y`` as ``ge=0`` (see the comment on `good_star_mask`'s bounds
    cut). A positive `pad` widens both bounds symmetrically, e.g. to admit stars
    that a subsequent centroiding step could still pull into bounds.

    Parameters
    ----------
    x : numpy.ndarray or astropy.table.Column
        Pixel-center x coordinates.
    y : numpy.ndarray or astropy.table.Column
        Pixel-center y coordinates.
    width : float
        Frame width in pixels.
    height : float
        Frame height in pixels.
    pad : float, optional
        Amount (in pixels) to expand the bounds by on every side. By default
        0.0 (the bare `good_star_mask` bounds).

    Returns
    -------
    numpy.ndarray
        Boolean array, ``True`` where the coordinate falls within the padded
        frame bounds.
    """
    x = np.asarray(x)
    y = np.asarray(y)
    return (
        (x >= -pad) & (x < width - 0.5 + pad) & (y >= -pad) & (y < height - 0.5 + pad)
    )


def good_star_mask(eloy_table, metadata, *, min_snr=None):
    """
    Boolean mask of rows that survive photometry filtering.

    Parameters
    ----------
    eloy_table : astropy.table.Table
        Per-image photometry table; one row per star. Must include
        ``tot_count``, ``count_err``, ``x``, and ``y`` (and optionally
        ``peak_count``, ``snr``, and ``contaminated``, each checked only when
        present, and any column named in ``meta["reject_flags"]``).
    metadata : dict
        Must include the frame ``width`` and ``height`` used for the in-bounds
        test.
    min_snr : float or None, optional
        Minimum SNR a star must have to survive, checked only when ``eloy_table``
        has an ``snr`` column. If None (default), the module-level `MIN_SNR`
        (the `~bandaid.config.SourceSelectionConfig` default, 2.0) applies.

    Returns
    -------
    numpy.ndarray
        Boolean array, ``True`` for rows that pass the filter.

    Notes
    -----
    A star is "good" when it has a finite, positive net count and error, lies
    in-bounds (its pixel-center coordinate falls within
    ``[0, width - 0.5)`` in x and ``[0, height - 0.5)`` in y), has a finite,
    nonnegative peak count, meets the minimum SNR floor, is not flagged as
    contaminated, and is not flagged by any column the table's
    ``meta["reject_flags"]`` names (the instrument star flags stamped by
    `~bandaid.instruments.apply_star_flags`). A boolean column that is not
    named there is ignored. This is the same predicate `eloy_to_starlist` uses to decide
    which rows reach the output StarList, so QA tooling can count good stars
    without rebuilding the StarList.
    """
    good = ~np.isnan(eloy_table["tot_count"])
    good &= eloy_table["tot_count"] > 0
    good &= np.isfinite(eloy_table["count_err"])
    good &= eloy_table["count_err"] > 0
    # x/y are pixel-center coordinates: pixel 0 spans [-0.5, 0.5), so the last
    # column ends at width - 0.5; the old ``< width`` test admitted a center up
    # to a pixel past it (issue #57).
    #
    # Geometrically the lower bound is the matching -0.5, but the cut is made
    # at 0.0 instead: the AAVSO starlist schema declares StarItem.x and .y as
    # ``ge=0``, so a star centered in the leftmost/bottom half-pixel cannot be
    # represented in the output at all. Passing it through here raises a
    # pydantic ValidationError in `eloy_to_starlist`, which loses the *entire
    # frame* instead of the one star. The cost is a half-pixel-wide strip on
    # two edges; the alternative is losing whole frames. See `_within_frame`.
    good &= _within_frame(
        eloy_table["x"], eloy_table["y"], metadata["width"], metadata["height"]
    )
    # StarItem.peak_count is also ge=0, and the raw (non-background-subtracted)
    # peak box can legitimately produce a negative value for a faint star in a
    # noise-dominated region, or NaN when every pixel in the box is masked.
    # Same call as the half-pixel strip above: the star cannot be represented
    # in the output, so drop the row rather than lose the frame.
    if "peak_count" in eloy_table.colnames:
        peak = eloy_table["peak_count"]
        good &= np.isfinite(peak) & (peak >= 0.0)
    if "snr" in eloy_table.colnames:
        threshold = MIN_SNR if min_snr is None else min_snr
        good &= eloy_table["snr"] >= threshold
    if "contaminated" in eloy_table.colnames:
        good &= ~eloy_table["contaminated"]
    for name in eloy_table.meta.get("reject_flags", ()):
        good &= ~np.asarray(eloy_table[name], dtype=bool)
    return np.asarray(good)


@dataclass
class ImageData:
    """Per-image detection, alignment, and centroiding results."""

    calibrated_data: np.ndarray
    coords: np.ndarray
    fwhm: float
    centroid_coords: np.ndarray
    aligned_coords: np.ndarray
    wcs: object
    header: fits.Header
    input_photometry_coords: object = None
    metadata: dict = None
    # Plate scale (arcsec/px) of the solved WCS and separation (deg) of its frame
    # center from this frame's own header center, as measured by the solve
    # validation. The offset is None when no header center was available.
    wcs_pixscale: float | None = None
    solve_offset_deg: float | None = None
    # Catalog stars removed by the edge margin (see `_drop_edge_catalog_stars`).
    n_edge_dropped: int = 0
    # How each centroid row was obtained (None means every row came from the
    # CNN), the position a CNN centroid is expected at for the drift flag (None
    # means the aligned position) and the frame's offset-plane summary for the
    # QA manifest (None when the centroid policy did not run).
    centroid_method: np.ndarray | None = None
    centroid_expected: np.ndarray | None = None
    centroid_model: dict | None = None
    # Populated lazily by the first `resolve_time_airmass` call for this frame
    # and reused by the later calls (one per RGB channel) that share this same
    # `ImageData`, so the obs_time parse and airmass derivation run once per
    # frame rather than once per channel (issue #61).
    _time_airmass_cache: tuple | None = field(
        default=None, repr=False, init=False, compare=False
    )
    # Per-frame, channel-independent values shared by the RGB channel loop,
    # populated lazily like `_time_airmass_cache`. The peak cutouts depend only
    # on fields fixed for the frame; the geometry also depends on the requested
    # radii/annulus, so it holds one ``(key, value)`` pair and is recomputed
    # when the key changes.
    _peak_cutouts_cache: np.ndarray | None = field(
        default=None, repr=False, init=False, compare=False
    )
    _aperture_geometry_cache: tuple | None = field(
        default=None, repr=False, init=False, compare=False
    )

    def resolve_time_airmass(self):
        """
        Resolve and cache this frame's ``(start_jd, airmass)`` from `metadata`.

        Parsed once per frame and reused by every `build_photometry_table` call
        for this image (one per RGB channel), instead of re-parsing
        ``metadata["obs_time"]`` and re-deriving the airmass on every call
        (issue #61).

        Returns
        -------
        tuple of (float, float)
            ``(start_jd, airmass)``: the observation start time as a Julian
            Date, and the frame airmass (see `_airmass_from_metadata`).

        Raises
        ------
        FrameMetadataError
            If ``metadata["obs_time"]`` is missing or unparsable.
        """
        if self._time_airmass_cache is None:
            metadata = self.metadata or {}
            try:
                obs_datetime = parser.parse(metadata["obs_time"])
            # OverflowError: dateutil raises it for all-digit strings too large
            # for a C long (a corrupted numeric obs_time), per parser.parse.
            except (KeyError, ValueError, TypeError, OverflowError) as exc:
                msg = "missing or unparsable observation time (obs_time) metadata"
                raise FrameMetadataError(msg) from exc
            start_jd = Time(obs_datetime).jd
            # Reuse the already-parsed obs_datetime instead of having
            # _airmass_from_metadata parse metadata["obs_time"] again.
            airmass = _airmass_from_metadata(metadata, obs_datetime=obs_datetime)
            self._time_airmass_cache = (start_jd, airmass)
        return self._time_airmass_cache

    def peak_cutouts(self):
        """
        Return and cache this frame's raw peak-count box cutouts.

        Returns
        -------
        numpy.ndarray or None
            The unmasked cutouts from `_peak_box_cutouts`, computed at most once
            per frame and reused by every `build_photometry_table` call for this
            image (one per RGB channel). None when no centroid is finite; that
            case is re-checked on each call, which costs one ``isfinite`` pass.
        """
        if self._peak_cutouts_cache is None:
            self._peak_cutouts_cache = _peak_box_cutouts(
                self.calibrated_data, self.centroid_coords, self.fwhm
            )
        return self._peak_cutouts_cache

    def aperture_geometry(self, radii, annulus):
        """
        Return and cache this frame's pixel aperture and annulus geometry.

        Parameters
        ----------
        radii : array-like or float
            Aperture radii in units of FWHM.
        annulus : tuple of float
            Background annulus ``(inner, outer)`` radii in units of FWHM.

        Returns
        -------
        ApertureGeometry
            The geometry from `_aperture_annulus_geometry` for this frame's
            FWHM.

        Notes
        -----
        A malformed `radii` or `annulus`, or one that leaves no usable annulus,
        raises the ``ValueError`` of `_aperture_annulus_geometry`.

        One ``(key, value)`` pair is kept, keyed on the plain-float values of
        `radii` and `annulus`, and recomputed whenever a call asks for
        different values. The usual case, every channel of a frame asking for
        the configured radii and annulus, computes once.
        """
        try:
            key = (
                tuple(np.atleast_1d(radii).astype(float).tolist()),
                tuple(float(a) for a in annulus),
            )
        except (TypeError, ValueError):
            # Malformed input: the computation below raises the actionable error.
            return _aperture_annulus_geometry(self.fwhm, radii, annulus)
        if self._aperture_geometry_cache is None or (
            self._aperture_geometry_cache[0] != key
        ):
            self._aperture_geometry_cache = (
                key,
                _aperture_annulus_geometry(self.fwhm, radii, annulus),
            )
        return self._aperture_geometry_cache[1]


def _wcs_pixscale_arcsec(wcs):
    """
    Return the mean plate scale of a WCS in arcsec/pixel.

    Averages the two axis scales from :func:`proj_plane_pixel_scales` (degrees,
    for the TAN WCS twirl produces) and converts to arcsec.
    """
    return float(np.mean(proj_plane_pixel_scales(wcs))) * 3600.0


class WCSMeasurement(NamedTuple):
    """
    Plate scale and header-pointing offset measured on a solved WCS.

    Attributes
    ----------
    pixscale : float
        Mean plate scale in arcsec/pixel.
    offset_deg : float or None
        Separation in degrees from the solved frame center to the expected
        center (NaN when the frame center cannot be projected); None when no
        expected center or image shape was given.
    """

    pixscale: float
    offset_deg: float | None


def _measure_wcs(wcs, shape, expected_center):
    """
    Measure a WCS's plate scale and frame-center offset from an expected center.

    Parameters
    ----------
    wcs : astropy.wcs.WCS
        Solved WCS.
    shape : tuple of int or None
        Image shape ``(height, width)`` defining the frame center.
    expected_center : astropy.coordinates.SkyCoord or None
        Sky location to measure from (the frame header's pointing).

    Returns
    -------
    WCSMeasurement
        The plate scale and, when `shape` and `expected_center` are given, the
        offset of the frame center from `expected_center`.
    """
    offset_deg = None
    if expected_center is not None and shape is not None:
        height, width = shape
        frame_center = wcs.pixel_to_world((width - 1) / 2, (height - 1) / 2)
        offset_deg = float(frame_center.separation(expected_center).deg)
    return WCSMeasurement(_wcs_pixscale_arcsec(wcs), offset_deg)


def _validate_solved_wcs(
    wcs, expected_pixscale, scale_tolerance, expected_center, shape, pointing_tolerance
):
    """
    Validate a solved WCS against the expected plate scale and pointing.

    Parameters
    ----------
    wcs : astropy.wcs.WCS
        Candidate solved WCS.
    expected_pixscale : float or None
        Expected plate scale (arcsec/pixel); see :func:`align`.
    scale_tolerance : float
        Maximum fractional deviation from ``expected_pixscale``.
    expected_center : astropy.coordinates.SkyCoord or None
        Sky location the Gaia catalog was queried at; see :func:`align`.
    shape : tuple of int or None
        Image shape ``(height, width)`` defining the frame center for the
        pointing check.
    pointing_tolerance : float or None
        Maximum separation, in degrees, between the solved frame center and
        ``expected_center``; None allows one field radius.

    Returns
    -------
    wcs : astropy.wcs.WCS or None
        The input WCS when it passes both checks, otherwise None.
    bad_scale : float or None
        The measured plate scale (arcsec/pixel) when the scale check failed.
    bad_center : tuple of float or None
        ``(separation_deg, limit_deg)`` between the solved frame center and
        ``expected_center`` when the pointing check failed; ``limit_deg`` is
        `pointing_tolerance`, or the field radius when that is None.
    measured : WCSMeasurement
        The plate scale and center offset measured on the candidate, whether or
        not it passed.

    Notes
    -----
    twirl can return a non-None, self-consistent but geometrically wrong WCS
    (a false asterism match) that nothing downstream would catch: its plate
    scale is off, and/or it places the frame far from the sky location the
    Gaia catalog was queried at. The scale check runs first so a wrong-scale
    solve is reported as such rather than as a pointing failure. Either check
    is skipped when its expectation (`expected_pixscale`, or `expected_center`
    with `shape`) is None.

    The pointing check holds the solved frame center to `pointing_tolerance`
    degrees from `expected_center`. That angle is the header-pointing error plus
    the drift between the header and the solve, so it is independent of the
    frame size; a false asterism match typically lands a fraction of a field
    away, well inside a field-radius limit, and would pass one. When
    `pointing_tolerance` is None the limit is one field radius (the frame
    half-diagonal at the solved scale): the header target can legitimately sit
    at, or drift a few arcmin past, the frame edge, so demanding the queried
    center project strictly on-frame rejects correct solves.
    """
    measured = _measure_wcs(wcs, shape, expected_center)
    if expected_pixscale is not None and abs(measured.pixscale - expected_pixscale) > (
        scale_tolerance * expected_pixscale
    ):
        return None, measured.pixscale, None, measured
    if measured.offset_deg is not None:
        limit = pointing_tolerance
        if limit is None:
            height, width = shape
            limit = np.hypot(height - 1, width - 1) / 2 * measured.pixscale / 3600
        # NaN comparisons are False, so an unprojectable frame center fails.
        if not (measured.offset_deg <= limit):
            return None, None, (measured.offset_deg, float(limit)), measured
    return wcs, None, None, measured


def _solve_wcs(
    coords,
    radecs,
    expected_pixscale,
    scale_tolerance=WCS_SCALE_TOLERANCE,
    expected_center=None,
    shape=None,
    pointing_tolerance=None,
):
    """
    Solve a WCS from detections and Gaia references, with scale and pointing checks.

    Extracted from :func:`align` so the alignment path stays under ruff's C901
    complexity limit; kept private because the checked, shallow-then-deep
    pool solve is an implementation detail of `align`.

    Parameters
    ----------
    coords : numpy.ndarray
        Detected pixel coordinates, sliced by N_IMAGE_STARS_ALIGN.
    radecs : numpy.ndarray
        Gaia reference RA/Decs, sliced by the per-attempt Gaia pool size.
    expected_pixscale : float or None
        Expected plate scale (arcsec/pixel); see :func:`align`.
    scale_tolerance : float, optional
        Maximum fractional deviation from ``expected_pixscale`` before a solve is
        rejected as wrong-scale. Defaults to the module-level
        ``WCS_SCALE_TOLERANCE``; see :func:`align`.
    expected_center : astropy.coordinates.SkyCoord or None, optional
        Sky location the Gaia catalog was queried at (the frame header's
        pointing); see :func:`align`. By default None (check skipped).
    shape : tuple of int or None, optional
        Image shape ``(height, width)``; the solved frame center must lie
        within `pointing_tolerance` of ``expected_center``. By default None
        (check skipped).
    pointing_tolerance : float or None, optional
        Maximum separation in degrees between the solved frame center and
        ``expected_center`` before a solve is rejected as mispointed; None (the
        default) allows one field radius. See :func:`align`.

    Returns
    -------
    wcs : astropy.wcs.WCS
        The solved, validated WCS.
    measured : WCSMeasurement
        The plate scale and center offset the validation measured on it.

    Raises
    ------
    WCSSolveError
        If twirl returns None or raises a too-few-stars error for every pool.
    WCSScaleError
        If every pool solves at a plate scale out of tolerance (a subclass of
        `WCSSolveError`).
    WCSPointingError
        If every pool's solve puts the frame center more than
        `pointing_tolerance` from ``expected_center`` (a subclass of
        `WCSSolveError`).

    Notes
    -----
    twirl matches by geometric (quad) shape, so `coords` and `radecs` need not be
    in the same order or even the same length -- there is no per-index
    correspondence, and the matcher may be handed more references than detections.
    The cheap shallow Gaia pool is tried first and only widens to the deeper retry
    pool on failure (the pool-size strategy is described at ``N_GAIA_STARS_ALIGN``);
    a pool that returns None, raises a too-few-stars error, or solves at the wrong
    plate scale or pointing is a failure to retry, and the last failure decides
    which error is raised if every pool fails.
    """
    this_wcs = None
    last_exc = None
    last_bad_scale = None
    last_bad_center = None
    for n_gaia in (N_GAIA_STARS_ALIGN, N_GAIA_STARS_ALIGN_RETRY):
        last_exc = None
        last_bad_scale = None
        last_bad_center = None
        try:
            # twirl prints timing/diagnostic lines to stdout; silence them.
            with contextlib.redirect_stdout(io.StringIO()):
                this_wcs = compute_wcs(
                    coords[0:N_IMAGE_STARS_ALIGN],
                    radecs[0:n_gaia],
                    tolerance=WCS_MATCH_TOLERANCE,
                )
        except (IndexError, ValueError) as exc:
            # twirl's two too-few-stars exits (empty cross_match index ->
            # IndexError; too few matched points -> ValueError from
            # fit_wcs_from_points). Surface either as a recoverable frame error;
            # anything else propagates as an unexpected bug.
            last_exc = exc
            this_wcs = None
        # A geometrically bad solve is nulled like any other pool failure so
        # the loop retries the deeper Gaia pool, which usually recovers the
        # correct match (see #83).
        if this_wcs is not None:
            this_wcs, last_bad_scale, last_bad_center, measured = _validate_solved_wcs(
                this_wcs,
                expected_pixscale,
                scale_tolerance,
                expected_center,
                shape,
                pointing_tolerance,
            )
        if this_wcs is not None:
            return this_wcs, measured
    if last_exc is not None:
        msg = "twirl raised while solving the WCS"
        raise WCSSolveError(msg) from last_exc
    if last_bad_scale is not None:
        msg = (
            f"twirl solved a WCS at {last_bad_scale:.3g} arcsec/px, far from the "
            f"expected {expected_pixscale:.3g} arcsec/px "
            f"(> {scale_tolerance * 100:g}% off); rejected as a wrong-scale solve"
        )
        raise WCSScaleError(msg, measured_scale=last_bad_scale)
    if last_bad_center is not None:
        msg = (
            "twirl solved a WCS whose frame center is "
            f"{last_bad_center[0]:.3g} deg from the frame's header pointing "
            f"(> the {last_bad_center[1]:.3g} deg pointing tolerance); rejected "
            "as a mispointed solve"
        )
        raise WCSPointingError(msg)
    msg = "twirl produced no acceptable WCS for any Gaia pool"
    raise WCSSolveError(msg)


def align(
    coords,
    radecs=None,
    *,
    photometry_coords=None,
    wcs=None,
    expected_pixscale=None,
    scale_tolerance=WCS_SCALE_TOLERANCE,
    expected_center=None,
    shape=None,
    pointing_tolerance=None,
):
    """
    Compute per-image WCS and align reference coordinates into pixel space.

    When `wcs` is None the WCS is solved by :func:`_solve_wcs`, which propagates a
    `WCSSolveError` (or its `WCSScaleError` subclass) when no acceptable WCS can be
    found; callers attach the source file to the error before re-raising.

    Parameters
    ----------
    coords : numpy.ndarray
        Detected star **pixel** coordinates (x, y) in this image. Used for WCS
        alignment and, if photometry_coords is None, returned as the aligned
        coordinates as well.
    radecs : numpy.ndarray or None, optional
        Gaia reference sky coordinates (RA/Dec), paired against `coords` by
        twirl's asterism matcher to solve the WCS. Required only when `wcs` is
        None; ignored when a precomputed `wcs` is supplied. By default None.
    photometry_coords : `astropy.coordinates.SkyCoord` or None, optional
        If provided, these sky coordinates are projected through the WCS to
        produce the aligned pixel coordinates. By default None (aligned
        coordinates are just `coords`).
    wcs : astropy.wcs.WCS or None, optional
        If provided, this WCS is used instead of computing a new one from
        `coords` and `radecs`. By default None (WCS is computed from
        `coords` and `radecs`).
    expected_pixscale : float or None, optional
        Expected plate scale (arcsec/pixel) for this instrument. When provided,
        a *computed* WCS whose scale deviates from it by more than
        `scale_tolerance` (fractional) is rejected as a wrong-scale solve. None
        (default) skips the check. A caller-supplied `wcs` is trusted and never
        scale-checked.
    scale_tolerance : float, optional
        Maximum fractional deviation of a computed plate scale from
        `expected_pixscale` before the WCS is rejected. Defaults to the
        module-level `WCS_SCALE_TOLERANCE`; the pipeline passes the batch
        instrument's ``wcs_scale_tolerance``. Ignored when `expected_pixscale`
        is None or a `wcs` is supplied.
    expected_center : astropy.coordinates.SkyCoord or None, optional
        Sky location the Gaia catalog was queried at (the frame header's
        pointing). When provided together with `shape`, a *computed* WCS whose
        frame center lies more than `pointing_tolerance` from this location is
        rejected as a mispointed solve. None (default) skips the check. A
        caller-supplied `wcs` is trusted and never checked.
    shape : tuple of int or None, optional
        Image shape ``(height, width)`` used with `expected_center` for the
        pointing check. None (default) skips the check.
    pointing_tolerance : float or None, optional
        Maximum separation in degrees between a computed WCS's frame center and
        `expected_center` before the WCS is rejected. None (default) allows one
        field radius (the frame half-diagonal at the solved scale); the pipeline
        passes the batch instrument's ``wcs_pointing_tolerance``. Ignored when
        `expected_center` or `shape` is None or a `wcs` is supplied.

    Returns
    -------
    aligned_coords : numpy.ndarray
        Aligned star coordinates in pixel space.
    this_wcs : astropy.wcs.WCS
        World Coordinate System for the image.
    measured : WCSMeasurement
        The plate scale and header-pointing offset of `this_wcs`, as measured
        by the validation for a solved WCS (and directly for a supplied one).
    """
    if wcs is None:
        this_wcs, measured = _solve_wcs(
            coords,
            radecs,
            expected_pixscale,
            scale_tolerance,
            expected_center=expected_center,
            shape=shape,
            pointing_tolerance=pointing_tolerance,
        )
    else:
        this_wcs = wcs
        measured = _measure_wcs(wcs, shape, expected_center)

    if photometry_coords is not None:
        aligned_coords = this_wcs.world_to_pixel(photometry_coords)
        aligned_coords = np.array(aligned_coords).T
    else:
        aligned_coords = coords

    return aligned_coords, this_wcs, measured


def centroid_stars(calibrated_data, aligned_coords, cnn):
    """
    Centroid stars at the given pixel coordinates.

    Parameters
    ----------
    calibrated_data : numpy.ndarray
        Calibrated image data.
    aligned_coords : numpy.ndarray
        Pixel coordinates at which to centroid.
    cnn : object
        Centroiding CNN model: any object with a ``centroid(cutouts) -> (N, 2)``
        method.

    Returns
    -------
    centroid_coords : numpy.ndarray
        Centroided star coordinates in pixel space.
    """
    return centroid.ballet_centroid(calibrated_data, aligned_coords, cnn)


def _normalized_xy(xy, shape):
    """
    Scale pixel coordinates so each runs from -1 to 1 across the frame.

    Parameters
    ----------
    xy : numpy.ndarray
        ``(N, 2)`` pixel coordinates.
    shape : tuple of int
        ``(height, width)`` of the frame.

    Returns
    -------
    numpy.ndarray
        ``(2, N)`` array: ``(x - w/2) / (w/2)`` then ``(y - h/2) / (h/2)``.
    """
    height, width = shape
    return np.array(
        [
            (xy[:, 0] - width / 2.0) / (width / 2.0),
            (xy[:, 1] - height / 2.0) / (height / 2.0),
        ]
    )


@dataclass(frozen=True)
class OffsetPlane:
    """
    A frame's fitted offset from projected catalog positions to CNN centroids.

    Attributes
    ----------
    coeffs_x : numpy.ndarray
        ``(3,)`` coefficients of the x offset: its value at the frame center,
        then its change from the center to the right-hand and top edges (the
        coordinates are scaled to run from -1 to 1 across the frame).
    coeffs_y : numpy.ndarray
        ``(3,)`` coefficients of the y offset, in the same form.
    shape : tuple of int
        ``(height, width)`` of the frame the plane was fitted on.
    n_used : int
        Number of stars that defined the fit after clipping.
    n_clipped : int
        Number of stars removed by the clip.
    rms : float
        Radial rms of the fit residuals over the stars used, in pixels.
    """

    coeffs_x: np.ndarray
    coeffs_y: np.ndarray
    shape: tuple
    n_used: int
    n_clipped: int
    rms: float

    def offsets(self, xy):
        """
        Evaluate the plane at the given pixel positions.

        Parameters
        ----------
        xy : numpy.ndarray
            ``(N, 2)`` pixel coordinates.

        Returns
        -------
        numpy.ndarray
            ``(N, 2)`` offsets to add to `xy`.
        """
        nx, ny = _normalized_xy(np.asarray(xy, dtype=float), self.shape)
        return np.column_stack(
            [
                self.coeffs_x[0] + self.coeffs_x[1] * nx + self.coeffs_x[2] * ny,
                self.coeffs_y[0] + self.coeffs_y[1] * nx + self.coeffs_y[2] * ny,
            ]
        )


def _fit_plane_models(nx, ny, delta):
    """
    Fit the x and y offsets as a two-model first-order polynomial set.

    Parameters
    ----------
    nx : numpy.ndarray
        ``(N,)`` frame-normalized x coordinates of the stars.
    ny : numpy.ndarray
        ``(N,)`` frame-normalized y coordinates of the stars.
    delta : numpy.ndarray
        ``(2, N)`` CNN-minus-projected offsets, x row then y row.

    Returns
    -------
    fitted : `~astropy.modeling.polynomial.Polynomial2D`
        The fitted two-model set.
    resid : numpy.ndarray
        ``(2, N)`` residuals of the fit.
    """
    fitted = fitting.LinearLSQFitter()(
        models.Polynomial2D(degree=1, n_models=2), nx, ny, delta
    )
    # A model set evaluates one input row per model.
    return fitted, delta - fitted(np.tile(nx, (2, 1)), np.tile(ny, (2, 1)))


def _robust_scale(values, axis=None):
    """
    Return the robust standard deviation, or infinity where it is round-off.

    Parameters
    ----------
    values : numpy.ndarray
        Residuals to measure.
    axis : int or None, optional
        Axis along which to measure. By default None (all values).

    Returns
    -------
    float or numpy.ndarray
        1.4826 times the median absolute deviation, replaced by infinity where
        it is below `_MIN_CLIP_SCALE_PIX` so that nothing is clipped there.
    """
    scale = mad_std(values, axis=axis)
    return np.where(scale > _MIN_CLIP_SCALE_PIX, scale, np.inf)


def _fit_offset_plane(
    projected,
    measured,
    shape,
    *,
    min_fit_stars=_DEFAULT_CENTROID.min_fit_stars,
    clip_sigma=_DEFAULT_CENTROID.clip_sigma,
):
    """
    Fit the per-frame plane of CNN-minus-projected offsets.

    Parameters
    ----------
    projected : numpy.ndarray
        ``(N, 2)`` WCS-projected catalog positions of the fit stars.
    measured : numpy.ndarray
        ``(N, 2)`` CNN centroids of the same stars.
    shape : tuple of int
        ``(height, width)`` of the frame.
    min_fit_stars : int, optional
        Fewest stars that may define the fit, before and after clipping.
    clip_sigma : float, optional
        Clipping threshold, in robust standard deviations (1.4826 times the
        median absolute deviation) of the residuals about their median.

    Returns
    -------
    OffsetPlane or None
        The fitted plane, or None when fewer than `min_fit_stars` stars were
        usable or survived the clip.

    Notes
    -----
    The x and y offsets are fitted together as a two-model set of first-order
    `~astropy.modeling.polynomial.Polynomial2D` by unweighted linear least
    squares, in coordinates scaled to run from -1 to 1 across the frame. Stars
    whose CNN result is not finite, or equals the input position exactly (the
    CNN's fallback when a cutout is unusable), are not measurements and are
    left out. The fit is then clipped once: a star is dropped if either axis's
    residual lies more than `clip_sigma` robust standard deviations from that
    axis's median residual, and the plane is refitted on the rest. A robust
    scale is used because with the plain standard deviation a few gross
    outliers inflate it enough to hide themselves. An axis whose residuals are
    at round-off level (a robust scale below `_MIN_CLIP_SCALE_PIX`) clips
    nothing.
    """
    projected = np.asarray(projected, dtype=float)
    measured = np.asarray(measured, dtype=float)
    usable = np.isfinite(measured).all(axis=1) & (measured != projected).any(axis=1)
    if usable.sum() < min_fit_stars:
        return None
    nx, ny = _normalized_xy(projected[usable], shape)
    delta = (measured[usable] - projected[usable]).T
    _, resid = _fit_plane_models(nx, ny, delta)
    clipped = sigma_clip(
        resid,
        sigma=clip_sigma,
        maxiters=1,
        cenfunc="median",
        stdfunc=_robust_scale,
        axis=1,
    )
    keep = ~np.ma.getmaskarray(clipped).any(axis=0)
    if keep.sum() < min_fit_stars:
        return None
    fitted, resid = _fit_plane_models(nx[keep], ny[keep], delta[:, keep])
    return OffsetPlane(
        coeffs_x=np.array([fitted.c0_0[0], fitted.c1_0[0], fitted.c0_1[0]]),
        coeffs_y=np.array([fitted.c0_0[1], fitted.c1_0[1], fitted.c0_1[1]]),
        shape=tuple(shape),
        n_used=int(keep.sum()),
        n_clipped=int(len(keep) - keep.sum()),
        rms=float(np.sqrt((resid**2).sum(axis=0).mean())),
    )


@dataclass(frozen=True)
class CentroidResult:
    """
    Positions for one frame plus how each was obtained.

    Attributes
    ----------
    coords : numpy.ndarray
        ``(N, 2)`` pixel positions, row-aligned with the input coordinates.
    method : numpy.ndarray
        ``(N,)`` array of strings naming how each row's position was obtained:
        ``"cnn"`` (the CNN centroid of a CNN-class star, or of any star when the
        policy did not run), ``"plane"`` (projected position plus the frame's
        offset plane, for a star outside the CNN class or a class star the CNN
        could not measure) or ``"fallback_cnn"`` (a star outside the CNN class that
        took its CNN centroid because the frame had no plane). On a frame without
        a plane a class star the CNN could not measure keeps the ``"cnn"`` label at
        its projected position, which is then the modeled position as well.
    expected : numpy.ndarray
        ``(N, 2)`` positions a CNN centroid is expected at: the projected
        position plus the offset plane, or the projected position alone when the
        frame has no plane or the policy did not run.
    plane : OffsetPlane or None
        The offset plane fitted for this frame, or None when there was none.
    fallback : bool
        Whether the policy ran but the frame had no plane, so it was centroided
        entirely by the CNN.
    active : bool
        Whether the policy ran for this frame (it needs Gaia G and a batch cut,
        and is switchable in the config).
    """

    coords: np.ndarray
    method: np.ndarray
    expected: np.ndarray
    plane: OffsetPlane | None = None
    fallback: bool = False
    active: bool = False


def centroid_with_catalog_model(
    calibrated_data,
    aligned_coords,
    cnn,
    *,
    max_plane_rms_pix,
    gaia_g=None,
    g_cut=None,
    config=None,
):
    """
    Centroid stars, using the modeled-position plane for those outside the CNN class.

    Parameters
    ----------
    calibrated_data : numpy.ndarray
        Calibrated image data.
    aligned_coords : numpy.ndarray
        ``(N, 2)`` WCS-projected catalog pixel coordinates.
    cnn : object
        Centroiding CNN model, as for `centroid_stars`.
    max_plane_rms_pix : float
        Largest post-clip rms, in pixels, the frame's offset plane may have:
        the instrument profile's ``max_plane_rms_pix``.
    gaia_g : numpy.ndarray or None, optional
        Gaia G magnitude of each row, ``(N,)``, NaN where a row has none (a
        forced target). When None the policy does not run and every star is
        sent to the CNN.
    g_cut : float or None, optional
        The batch's CNN-class magnitude cut: a star with ``G <= g_cut`` is
        CNN-class. When None the policy does not run.
    config : `~bandaid.config.CentroidConfig` or None, optional
        Policy settings; None uses the defaults.

    Returns
    -------
    CentroidResult
        The positions, row-aligned with `aligned_coords`, and how each was
        obtained.

    Raises
    ------
    CentroidPlaneError
        If the frame's offset plane fits its own stars with an rms above
        ``max_plane_rms_pix``.

    Notes
    -----
    A star is CNN-class when its Gaia G is at or brighter than `g_cut`, or it
    has no G (a forced target). The class is decided from the catalog alone, so
    it is the same on every frame of a batch. A CNN-class star keeps its CNN
    centroid, unless the CNN returned its input position exactly (its fallback
    for an unusable cutout), in which case the star is output at the plane
    position like the stars outside the class.

    The offset plane is fitted to the CNN centroids of the
    ``config.fit_n_stars`` brightest stars with a G on this frame, whether or
    not they are CNN-class (see `_fit_offset_plane`). A fit star outside the
    class is centroided only to define the plane and is output at the plane
    position, as is every other star outside the class. The CNN is called once,
    through `centroid_stars`, on the class and the fit set together, and never
    with an empty array.

    A frame whose fit leaves fewer than ``config.min_fit_stars`` stars has no
    plane: every star is then centroided by the CNN, and the result records
    the fallback.
    """
    config = config or _DEFAULT_CENTROID
    projected = np.asarray(aligned_coords, dtype=float)
    if gaia_g is None or g_cut is None or not config.model_faint_positions:
        coords = centroid_stars(calibrated_data, aligned_coords, cnn)
        return CentroidResult(
            coords=coords,
            method=np.full(len(coords), "cnn"),
            expected=projected,
        )

    gaia_g = np.asarray(gaia_g, dtype=float)
    # `nan > g_cut` is False, so a row without a G lands in the class.
    cnn_class = ~(gaia_g > g_cut)
    with_g = np.flatnonzero(np.isfinite(gaia_g))
    fit_rows = with_g[np.argsort(gaia_g[with_g], kind="stable")[: config.fit_n_stars]]
    fit_mask = np.zeros(len(projected), dtype=bool)
    fit_mask[fit_rows] = True

    measured_rows = cnn_class | fit_mask
    measured = np.full(projected.shape, np.nan)
    measured[measured_rows] = centroid_stars(
        calibrated_data, projected[measured_rows], cnn
    )
    plane = _fit_offset_plane(
        projected[fit_rows],
        measured[fit_rows],
        calibrated_data.shape[:2],
        min_fit_stars=config.min_fit_stars,
        clip_sigma=config.clip_sigma,
    )

    if plane is not None and plane.rms > max_plane_rms_pix:
        msg = (
            f"offset plane rms {plane.rms:.2f} px exceeds "
            f"{max_plane_rms_pix:g} px on {plane.n_used} fit stars"
        )
        raise CentroidPlaneError(msg, plane_rms=plane.rms, n_fit_stars=plane.n_used)

    coords = projected.copy()
    if plane is None:
        coords[measured_rows] = measured[measured_rows]
        rest = ~measured_rows
        if rest.any():
            coords[rest] = centroid_stars(calibrated_data, projected[rest], cnn)
        method = np.where(cnn_class, "cnn", "fallback_cnn")
        expected = projected
    else:
        expected = projected + plane.offsets(projected)
        coords = expected.copy()
        # A CNN result equal to its input is the network's unusable-cutout
        # fallback, not a measurement: such a star is modeled like the rest.
        unmeasured = (measured == projected).all(axis=1)
        keeps_cnn = cnn_class & ~unmeasured
        coords[keeps_cnn] = measured[keeps_cnn]
        method = np.where(keeps_cnn, "cnn", "plane")
    return CentroidResult(
        coords=coords,
        method=method,
        expected=expected,
        plane=plane,
        fallback=plane is None,
        active=True,
    )


def _centroid_model_summary(result, g_cut):
    """
    Summarize a frame's centroid policy and offset plane for the QA manifest.

    Parameters
    ----------
    result : CentroidResult
        The frame's `centroid_with_catalog_model` result.
    g_cut : float or None
        The batch's CNN-class magnitude cut.

    Returns
    -------
    dict or None
        None when the policy did not run. Otherwise the cut, the number of
        CNN-class stars, whether the no-plane fallback fired, and the plane's
        star counts, rms, center offset and slopes (None where there is no
        plane). The slopes are the change in offset from the frame center to
        the right-hand (``slope_x``) and top (``slope_y``) edges, in pixels.
    """
    if not result.active:
        return None
    plane = result.plane
    summary = {
        "g_cut": g_cut,
        "n_cnn_class": int(np.sum(result.method == "cnn")),
        "plane_fallback": result.fallback,
        "plane_n_used": 0 if plane is None else plane.n_used,
        "plane_n_clipped": 0 if plane is None else plane.n_clipped,
    }
    names = (
        "plane_rms",
        "plane_dx_center",
        "plane_dx_slope_x",
        "plane_dx_slope_y",
        "plane_dy_center",
        "plane_dy_slope_x",
        "plane_dy_slope_y",
    )
    values = (
        (None,) * len(names)
        if plane is None
        else (plane.rms, *plane.coeffs_x, *plane.coeffs_y)
    )
    for name, value in zip(names, values, strict=True):
        summary[name] = None if value is None else float(value)
    return summary


def annulus_sigma_clip_stats(data, coords, r_in, r_out, input_mask=None, sigma=3):
    """
    Compute the sigma-clipped mean and standard deviation in an annulus.

    Parameters
    ----------
    data : numpy.ndarray
        2D image data.
    coords : numpy.ndarray
        Array of (x, y) coordinates.
    r_in : float
        Inner radius of the annulus.
    r_out : float
        Outer radius of the annulus.
    input_mask : numpy.ndarray or None, optional
        Optional mask to apply to the data (e.g., Bayer mask), by default None.
    sigma : float, optional
        Sigma for sigma-clipping, by default 3.

    Returns
    -------
    bkg_mean : numpy.ndarray
        Sigma-clipped mean background per pixel for each coordinate.
    bkg_std : numpy.ndarray
        Sigma-clipped standard deviation per pixel for each coordinate.

    Notes
    -----
    The sigma clip is what rejects contaminating stars in the annulus. With
    the outliers removed, the mean is the unbiased estimate of the remaining
    sky level, while the median of a skewed, low-count sample sits below it
    and, on integer-valued ADU data, is quantized to integer or half-integer
    levels. On a Bayer-masked channel only a quarter (red, blue) or half
    (green) of the annulus pixels are available, which makes both effects
    larger than on a full-resolution image.
    """
    annulus = CircularAnnulus(coords, r_in, r_out)
    sigclip = SigmaClip(sigma=sigma)
    aperstats = ApertureStats(data, annulus, mask=input_mask, sigma_clip=sigclip)

    return aperstats.mean, aperstats.std


def _peak_box_side(fwhm):
    """
    Compute the peak-count cutout box side, in pixels.

    Parameters
    ----------
    fwhm : float
        FWHM of the PSF in pixels.

    Returns
    -------
    int
        ``~2*fwhm``, rounded up and floored at 2 px so the box keeps at
        least one pixel of every Bayer channel.
    """
    return max(int(np.ceil(2 * fwhm)), 2)


def _finite_centroids(centroid_coords):
    """
    Promote centroid coordinates to 2D and flag rows with a finite centroid.

    Shared by `_peak_box_cutouts` and `measure_photometry` so the two only
    ever compute one definition of "finite row" between them.

    Parameters
    ----------
    centroid_coords : array-like
        Centroided star coordinates.

    Returns
    -------
    centroid_xy : numpy.ndarray
        `centroid_coords` as an at-least-2D float array.
    finite_centroid : numpy.ndarray
        Boolean mask, one entry per row of `centroid_xy`, True where both of
        that row's coordinates are finite.
    """
    centroid_xy = np.atleast_2d(np.asarray(centroid_coords, dtype=float))
    finite_centroid = np.all(np.isfinite(centroid_xy), axis=1)
    return centroid_xy, finite_centroid


def _peak_box_cutouts(calibrated_data, centroid_coords, fwhm):
    """
    Extract the raw (unmasked) peak-count box cutouts.

    Parameters
    ----------
    calibrated_data : numpy.ndarray
        Calibrated image data.
    centroid_coords : numpy.ndarray
        Centroided star coordinates.
    fwhm : float
        FWHM of the PSF in pixels, sizing the box (~2*FWHM per side, floored
        at 2 px -- the same rule `measure_photometry` uses internally).

    Returns
    -------
    numpy.ndarray or None
        The extracted box cutouts for the finite-centroid rows, shaped
        ``(n_finite, box_side, box_side)``. None if no row has a finite
        centroid (nothing to cut).

    Notes
    -----
    The box is channel-independent -- only the subsequent per-channel mask
    application and ``nanmax`` differ -- so it can be computed once per frame
    and reused instead of every channel call re-extracting the same cutout.
    """
    centroid_xy, finite_centroid = _finite_centroids(centroid_coords)
    if not np.any(finite_centroid):
        return None
    box_side = _peak_box_side(fwhm)
    return utils.cutout(
        calibrated_data,
        centroid_xy[finite_centroid],
        (box_side, box_side),
    )


def _coerce_radii(radii):
    """
    Coerce aperture radii to an at-least-1D float array.

    Parameters
    ----------
    radii : array-like or float
        Aperture radii, or a single radius.

    Returns
    -------
    numpy.ndarray
        `radii` as an at-least-1D float array.

    Notes
    -----
    Shared by `_aperture_annulus_geometry` (the `radii` argument, before it is
    scaled by `fwhm`) and `measure_photometry`'s caller-supplied `geometry`
    path (its already fwhm-scaled `apertures_radii`), so a bare scalar (e.g.
    ``1.0``) is treated as a single radius rather than a 0-d array, which is
    not iterable.
    """
    return np.atleast_1d(np.asarray(radii, dtype=float))


def _check_ordered_pair(pair, msg):
    """
    Unpack a 2-element ``(inner, outer)`` pair, requiring ``outer > inner``.

    Parameters
    ----------
    pair : sequence
        A 2-element ``(inner, outer)`` sequence.
    msg : str
        The message to raise as ``ValueError`` if `pair` does not unpack to
        two elements or ``outer <= inner``.

    Returns
    -------
    tuple
        ``(inner, outer)``, unpacked from `pair`.

    Raises
    ------
    ValueError
        If `pair` is not a 2-element sequence, or its second element is not
        larger than its first.

    Notes
    -----
    Turns both a `pair` that fails to unpack into exactly two values
    (`TypeError` for a non-sequence, `ValueError` for the wrong length) and an
    ``outer <= inner`` ordering into the same actionable ``ValueError(msg)``.
    Shared by `_aperture_annulus_geometry` (its `annulus` argument) and
    `measure_photometry`'s caller-supplied `geometry` path (its
    `annulus_radii`) so both apply the identical check.
    """
    try:
        inner, outer = pair
    except (TypeError, ValueError):
        raise ValueError(msg) from None
    if outer <= inner:
        raise ValueError(msg)
    return inner, outer


def _clamp_annulus_to_apertures(apertures_radii, annulus_radii):
    """
    Push a background annulus's inner radius out to the largest aperture radius.

    Parameters
    ----------
    apertures_radii : numpy.ndarray
        Aperture radii in pixels.
    annulus_radii : tuple of float
        ``(inner, outer)`` background annulus radii in pixels, with
        ``outer > inner``.

    Returns
    -------
    tuple of float
        ``(r_in, r_out)`` background annulus radii in pixels, with ``r_in``
        pushed out to at least the largest aperture radius.

    Raises
    ------
    ValueError
        If, after expanding ``r_in`` to the largest aperture radius, ``r_out``
        is not larger than ``r_in``.

    Notes
    -----
    Shared by `_aperture_annulus_geometry` (the computed path, called with
    fwhm-scaled pixel radii) and `_coerce_geometry` (the caller-supplied
    `geometry` path) so the photometry aperture can never overlap the
    background annulus regardless of which path produced the geometry -- the
    two cannot drift apart into applying different overlap guards.
    """
    inner, outer = annulus_radii
    r_in = np.max([np.max(apertures_radii), inner])
    r_out = outer
    if r_out <= r_in:
        radius_msg = (
            f"no usable background annulus: outer radius ({r_out}) is not larger "
            f"than the inner radius ({r_in}) after expanding it to the largest "
            "aperture. Use a larger annulus or smaller radii."
        )
        raise ValueError(radius_msg)
    return r_in, r_out


def _coerce_geometry(geometry):
    """
    Unpack, coerce, and validate a caller-supplied ``geometry`` argument.

    Parameters
    ----------
    geometry : tuple
        A 2-element ``(apertures_radii, annulus_radii)`` sequence, as
        returned by `_aperture_annulus_geometry` or hand-built by a caller.

    Returns
    -------
    apertures_radii : numpy.ndarray
        `geometry`'s aperture radii, coerced to an at-least-1D float array.
    annulus_radii : tuple
        `geometry`'s ``(inner, outer)`` annulus radii, clamped to the largest
        aperture radius.

    Raises
    ------
    ValueError
        If `geometry` is not a 2-element sequence, if its `annulus_radii` is
        not a 2-element ``(inner, outer)`` sequence with ``outer > inner``, or
        if the annulus is not usable after clamping its inner radius to the
        largest aperture radius (see `_clamp_annulus_to_apertures`).

    Notes
    -----
    Mirrors the coercion `_aperture_annulus_geometry` applies to the computed
    path: `apertures_radii` is coerced to an at-least-1D float array (see
    `_coerce_radii`), `annulus_radii` is checked for ``outer > inner`` (see
    `_check_ordered_pair`), and the annulus is then clamped to the largest
    aperture radius (see `_clamp_annulus_to_apertures`) -- so a caller-supplied
    `geometry` is validated and clamped identically to the computed path,
    rather than only checked for raw ordering, and produces the same
    actionable ``ValueError`` instead of a downstream photutils/numpy error or
    a silently overlapping annulus.
    """
    msg = (
        "geometry must be a 2-element (apertures_radii, annulus_radii) "
        f"sequence; got {geometry!r}."
    )
    try:
        apertures_radii, annulus_radii = geometry
    except (TypeError, ValueError):
        raise ValueError(msg) from None
    apertures_radii = _coerce_radii(apertures_radii)
    annulus_msg = (
        f"geometry annulus_radii must satisfy outer > inner; got {annulus_radii!r}."
    )
    annulus_radii = _check_ordered_pair(annulus_radii, annulus_msg)
    annulus_radii = _clamp_annulus_to_apertures(apertures_radii, annulus_radii)
    return apertures_radii, annulus_radii


class ApertureGeometry(NamedTuple):
    """
    Pixel-unit aperture and background annulus radii for one frame.

    Only `_aperture_annulus_geometry` produces these, so the field names
    document that the radii are in pixels, not in units of FWHM.
    """

    apertures_radii_px: np.ndarray
    annulus_radii_px: tuple


def _aperture_annulus_geometry(fwhm, radii, annulus):
    """
    Compute the fwhm-scaled aperture radii and background annulus radii.

    Parameters
    ----------
    fwhm : float
        FWHM of the PSF in pixels.
    radii : array-like or float
        Aperture radii in units of FWHM; multiplied by `fwhm` to get the
        actual aperture sizes. A scalar is treated as a single radius.
    annulus : tuple of float
        Background annulus ``(inner, outer)`` radii in units of FWHM, with
        ``outer > inner``.

    Returns
    -------
    ApertureGeometry
        ``apertures_radii_px``, the fwhm-scaled aperture radii as an at least
        1D array, and ``annulus_radii_px``, the ``(r_in, r_out)`` background
        annulus radii in pixels, with ``r_in`` pushed out to at least the
        largest aperture radius.

    Notes
    -----
    Depends only on ``fwhm``/``radii``/``annulus``, never the mask, so it is
    bit-identical across Bayer channels for a given frame.

    Raises a ``ValueError`` if `annulus` is not a 2-element (inner, outer)
    sequence with the outer radius larger than the inner (see
    `_check_ordered_pair`), or if the resulting annulus is not larger than
    the largest aperture after the inner radius is pushed out to it (see
    `_clamp_annulus_to_apertures`).
    """
    msg = (
        "annulus must be a 2-element (inner, outer) sequence with "
        f"outer > inner; got {annulus!r}."
    )
    inner, outer = _check_ordered_pair(annulus, msg)
    apertures_radii = _coerce_radii(radii) * fwhm

    # The inner background radius is pushed out to at least the largest aperture
    # so the annulus never overlaps the photometry aperture. If that leaves the
    # outer radius at or inside the inner one, there is no usable annulus.
    annulus_radii = _clamp_annulus_to_apertures(
        apertures_radii, (inner * fwhm, outer * fwhm)
    )
    return ApertureGeometry(apertures_radii, annulus_radii)


def measure_photometry(
    calibrated_data,
    centroid_coords,
    fwhm,
    egain,
    mask,
    *,
    radii=None,
    annulus=None,
    peak_cutouts=None,
    geometry=None,
):
    """
    Perform aperture photometry, background subtraction, and error calculation.

    Parameters
    ----------
    calibrated_data : numpy.ndarray
        Calibrated image data.
    centroid_coords : numpy.ndarray
        Centroided star coordinates. Every measurement, including the
        ``peak_count`` box, is anchored here.
    fwhm : float
        FWHM of the PSF in pixels.
    egain : float
        System gain in e-/adu.
    mask : numpy.ndarray or None
        Bayer mask to apply to the image data.
    radii : array-like or float, optional
        Aperture radii in units of FWHM; multiplied by `fwhm` to get the actual
        aperture sizes. A scalar is treated as a single radius. If None
        (default), the module-level `RELATIVE_RADII`.
    annulus : tuple of float or None, optional
        Background annulus ``(inner, outer)`` radii in units of FWHM, with
        ``outer > inner``. If None (default), the module-level `ANNULUS`.
    peak_cutouts : numpy.ndarray or None, optional
        Precomputed raw (unmasked) peak-count box cutouts for the
        finite-centroid rows, from `_peak_box_cutouts`. If None (default),
        computed internally.
    geometry : tuple or None, optional
        Precomputed ``(apertures_radii, annulus_radii)`` from
        `_aperture_annulus_geometry`, in pixels. It cannot be combined with
        `radii`/`annulus`. If None (default), computed from
        `radii`/`annulus`/`fwhm`.

    Returns
    -------
    dict
        Keys: tot_count, count_err, bkgd_count, peak_count, snr,
        total_bkg, fluxes, aperture_radii, annulus_radii.

    Raises
    ------
    ValueError
        If `geometry` is given together with an explicit `radii` or `annulus`;
        if `geometry` is not a 2-element ``(apertures_radii, annulus_radii)``
        sequence, its `annulus_radii` is not a 2-element ``(inner, outer)``
        sequence with ``outer > inner``, or the annulus is not usable after
        its inner radius is clamped to the largest aperture radius (see
        `_coerce_geometry`); if `geometry` is None and the `annulus` computed
        from `radii`/`annulus`/`fwhm` is malformed or not usable (see
        `_aperture_annulus_geometry`); or if a caller-supplied `peak_cutouts`
        does not have shape ``(n_finite, box_side, box_side)`` for this call's
        `centroid_coords` and `fwhm`.

    Notes
    -----
    When ``geometry`` is None (the default), `_aperture_annulus_geometry`
    computes it from `radii`/`annulus`/`fwhm`, and its ``Raises`` section
    applies unchanged: a malformed `annulus`, or an annulus that is not
    usable after expanding to the largest aperture. A caller-supplied
    ``geometry`` is coerced and validated identically by `_coerce_geometry`:
    checked for shape (a 2-element sequence), its `apertures_radii` coerced to
    an at-least-1D float array (so a bare scalar radius works the same as a
    1-element array), its `annulus_radii` checked for ``outer > inner``, and
    then its inner annulus radius clamped out to at least the largest
    aperture radius -- the same overlap guard `_aperture_annulus_geometry`
    applies to the computed path, enforced rather than assumed, so the two
    paths cannot drift into different overlap behavior.

    The noise model behind ``count_err``/``snr`` sums, in quadrature, the
    source Poisson noise and the per-pixel background scatter (the annulus
    ``bkgd_std``) accumulated over the aperture area. It deliberately omits
    the uncertainty of the background *estimate* itself (roughly
    ``bkgd_std / sqrt(n_annulus_pixels)`` times the aperture area), a
    standard, internally consistent simplification that slightly
    underestimates the error when the annulus holds few pixels relative to
    the aperture. The recombined L4 noise model in `calculate_l4_quantities`
    makes the same simplification (issue #57).

    Per-star ``snr`` (and the noise terms feeding it) may be ``NaN`` for faint
    stars whose annulus background over-subtracts (negative ``net_count``) or for
    stars near the frame edge whose annulus statistics are undefined. These
    ``NaN``s are an accepted part of the contract: they are filtered out
    downstream by `eloy_to_starlist` (which keeps only rows with ``tot_count > 0``,
    finite ``count_err``, and in-bounds ``x``/``y``). The associated
    ``invalid``/``divide`` RuntimeWarnings are deliberately suppressed.

    A row whose centroid is non-finite (a failed centroid) follows the same
    contract: every per-star quantity for that row, including ``peak_count``,
    comes back ``NaN`` instead of raising, and the row is dropped downstream.

    ``peak_count`` is the maximum pixel value in a box of ~2*FWHM per side
    centered on the measured centroid, with the channel ``mask`` applied
    (issue #54): each of the TR/TG/TB peaks samples only its own channel's
    pixels, so a saturated pixel is attributed to the channel it lives in and
    a bright neighbor outside the box cannot masquerade as the target's peak.
    """
    if geometry is not None and (radii is not None or annulus is not None):
        msg = (
            "geometry already fixes the aperture and annulus radii (in pixels); "
            "do not pass radii or annulus (in units of FWHM) with it."
        )
        raise ValueError(msg)
    if geometry is None:
        apertures_radii, annulus_radii = _aperture_annulus_geometry(
            fwhm,
            RELATIVE_RADII if radii is None else radii,
            ANNULUS if annulus is None else annulus,
        )
    else:
        # `_coerce_geometry` unpacks, coerces, and validates `geometry` the
        # same way `_aperture_annulus_geometry` does for the computed path.
        apertures_radii, annulus_radii = _coerce_geometry(geometry)

    # photutils apertures reject non-finite positions outright, but a failed
    # centroid can legitimately be NaN. Give those rows a harmless in-frame
    # placeholder for the aperture calls, then NaN out their per-star outputs
    # below so the rows are dropped downstream per the NaN contract.
    centroid_xy, finite_centroid = _finite_centroids(centroid_coords)
    safe_coords = np.where(finite_centroid[:, None], centroid_xy, 0.0)

    flux = photometry.aperture_photometry(
        calibrated_data,
        safe_coords,
        apertures_radii,
        mask=mask,
    )
    aperture_area = np.array(
        [
            a.area_overlap(calibrated_data, mask=mask)
            for a in [
                CircularAperture(
                    safe_coords,
                    r=r,
                )
                for r in apertures_radii
            ]
        ]
    ).T

    bkg, bkg_std = annulus_sigma_clip_stats(
        calibrated_data,
        safe_coords,
        *annulus_radii,
        input_mask=mask,
    )

    if not np.all(finite_centroid):
        # Replace the placeholder rows' measurements with the NaN the contract
        # promises; everything derived from these below inherits the NaN.
        bad = ~finite_centroid
        flux = np.asarray(flux, dtype=float)
        flux[bad] = np.nan
        aperture_area[bad] = np.nan
        bkg = np.asarray(bkg, dtype=float)
        bkg[bad] = np.nan
        bkg_std = np.asarray(bkg_std, dtype=float)
        bkg_std[bad] = np.nan

    total_bkg = bkg[:, None] * aperture_area

    # Peak measurement (issue #54): read the peak from the same channel the
    # flux is measured on (the Bayer mask applied) and at the same location
    # (the measured centroid), in a box that scales with the PSF. The old
    # fixed 25x25 unmasked box at the catalog-aligned position let a bright
    # neighbor masquerade as the target's peak and made the per-channel
    # TR/TG/TB peaks bit-identical.
    # ~2*FWHM per side, but never below the 2-pixel Bayer period so any fully
    # in-frame box keeps at least one unmasked pixel from every channel.
    box_side = _peak_box_side(fwhm)
    peaks = np.full(centroid_xy.shape[0], np.nan)
    if np.any(finite_centroid):
        box = (box_side, box_side)
        n_finite = int(np.count_nonzero(finite_centroid))
        if peak_cutouts is None:
            peak_cutouts = _peak_box_cutouts(calibrated_data, centroid_coords, fwhm)
        else:
            # Coerce to float, not `calibrated_data`'s dtype: the out-of-frame
            # padding `_peak_box_cutouts` (via `eloy.utils.cutout`) fills is
            # NaN, and casting NaN into an integer `calibrated_data`'s dtype
            # would silently turn that padding into 0 -- which, with
            # ``mask=None``, would flow into the `nanmax` below and corrupt
            # `peak_count` for an edge star instead of being ignored. Every
            # other array this block combines `peak_cutouts` with (the mask
            # cutout, the padding) is float for the same reason.
            peak_cutouts = np.asarray(peak_cutouts, dtype=float)
            expected_shape = (n_finite, box_side, box_side)
            if peak_cutouts.shape != expected_shape:
                msg = (
                    f"peak_cutouts has shape {peak_cutouts.shape} but "
                    f"{expected_shape} (n_finite, box_side, box_side) is "
                    "required; it must be precomputed from the same "
                    "centroid_coords and fwhm as this call."
                )
                raise ValueError(msg)
        if mask is not None:
            # Apply the channel mask at cutout scale rather than NaN-ing a
            # full-frame copy of the image. The mask is cut as float because a
            # boolean array cannot hold the NaN that pads out-of-frame pixels;
            # only exactly-0.0 (in-frame *and* unmasked) survives the
            # comparison, so the padding is excluded just like masked pixels.
            mask_cutouts = utils.cutout(
                np.asarray(mask, dtype=float),
                centroid_xy[finite_centroid],
                box,
            )
            peak_cutouts = np.where(mask_cutouts == 0.0, peak_cutouts, np.nan)
        with warnings.catch_warnings():
            # A star at the frame edge can leave the box without any unmasked
            # pixel; nanmax then returns NaN -- an expected intermediate per
            # the NaN contract -- so silence its all-NaN RuntimeWarning.
            warnings.simplefilter("ignore", category=RuntimeWarning)
            peaks[finite_centroid] = np.nanmax(peak_cutouts, axis=(1, 2))

    net_count = flux - total_bkg
    # Background noise per pixel estimated from the annulus standard deviation
    tot_noise_bkgd = bkg_std[:, None] * np.sqrt(aperture_area)
    # NaN contract: a faint star whose annulus over-subtracts gives net_count < 0
    # (so sqrt yields NaN), and an edge-of-frame annulus can give a NaN
    # background/std that makes tot_noise and snr NaN. These NaNs are *expected*
    # intermediates -- eloy_to_starlist drops such rows downstream (tot_count > 0,
    # finite count_err, in-bounds x/y) -- so suppress the corresponding
    # invalid/divide RuntimeWarnings here rather than letting them spam the logs
    # and obscure real problems.
    with np.errstate(invalid="ignore", divide="ignore"):
        poiss_noise = np.sqrt(egain * net_count) / egain
        tot_noise = np.sqrt(poiss_noise**2 + tot_noise_bkgd**2)
        snr = net_count / tot_noise

    return {
        "tot_count": net_count[:, 0],
        "count_err": tot_noise[:, 0],
        "bkgd_count": bkg,
        "bkgd_std": bkg_std,
        "peak_count": peaks,
        "snr": snr[:, 0],
        "total_bkg": total_bkg,
        "fluxes": flux,
        "aperture_radii": float(apertures_radii[0]),
        "annulus_radii": annulus_radii,
        "aperture_area": aperture_area[:, 0],
    }


def _drop_edge_catalog_stars(
    aligned_coords,
    photometry_coords,
    shape,
    file,
    *,
    edge_margin_px,
    gaia_g=None,
):
    """
    Drop catalog stars projected within a margin of a frame edge or off the frame.

    Parameters
    ----------
    aligned_coords : numpy.ndarray
        ``(N, 2)`` array of aligned pixel coordinates, same length and order
        as `photometry_coords`.
    photometry_coords : astropy.coordinates.SkyCoord or None
        Catalog sky coordinates aligned one-to-one with `aligned_coords`, or
        None when centroiding runs on detected coordinates instead.
    shape : tuple of int
        ``(height, width)`` of the calibrated frame, i.e. `numpy.ndarray.shape`.
    file : str or pathlib.Path
        Source frame, named in the raised error and the debug log.
    edge_margin_px : float
        Minimum distance, in pixels, from every frame edge for a catalog star
        to be kept.
    gaia_g : numpy.ndarray or None, optional
        Gaia G magnitude of each row of `aligned_coords`. Cut with the
        coordinates so it stays row-aligned. By default None.

    Returns
    -------
    numpy.ndarray
        `aligned_coords`, reduced to the kept rows (unchanged if
        `photometry_coords` is None).
    astropy.coordinates.SkyCoord or None
        `photometry_coords`, reduced to the same rows (unchanged if already
        None).
    numpy.ndarray or None
        `gaia_g`, reduced to the same rows (None if `gaia_g` is None).
    int
        Number of catalog stars removed that lie within `edge_margin_px` of a
        frame edge, on either side of it (inside the frame or outside it).
        Stars farther off the frame are dropped but not counted. Zero when
        `photometry_coords` is None.

    Raises
    ------
    NoUsableStarsError
        If no row survives the cut. The source `file` is attached.

    Notes
    -----
    The cut runs right after `align`'s projection and before centroiding, on
    the projected position, so a star near an edge is never handed to the
    centroiding CNN. A star is kept when it lies inside the frame by at least
    `edge_margin_px`: the span is the `good_star_mask` span shrunk by the margin
    on every side, with the same half-open upper bound. One rule applies to
    every row, including any target the caller appended.

    The margin is sized to the CNN's 15x15 cutout, which is fill-padded when it
    overlaps an edge (half-size 7 px), making the centroid unreliable and able
    to land far from the true position. A star that projects off the frame is
    dropped for the same reason (the Gaia cone is a circle of the frame's
    half-diagonal, so roughly half the catalog projects off-frame on any frame).

    The margin does not address background-annulus truncation. With the default
    apertures the annulus spans about 15 to 24 px at a 3 px FWHM, so a star
    10 to 24 px from an edge still has a truncated annulus, which is unchanged
    by this cut: photutils measures the background from the on-frame annulus
    pixels.

    When `photometry_coords` is None, `aligned_coords` are the detected
    coordinates themselves rather than catalog projections, and must stay
    one-to-one with the image's own `coords`; the cut is skipped and both
    arguments are returned unchanged.
    """
    if photometry_coords is None:
        return aligned_coords, photometry_coords, gaia_g, 0
    height, width = shape
    x, y = aligned_coords[:, 0], aligned_coords[:, 1]
    margin = edge_margin_px
    keep = _within_frame(x, y, width, height, pad=-margin)
    if not keep.any():
        msg = (
            f"no catalog star projects onto {file} at least {margin:g} px from "
            f"an edge: all {len(keep)} targets fall outside the frame or "
            "within the edge margin"
        )
        raise NoUsableStarsError(msg, file=file)
    n_edge_dropped = int(np.sum(~keep & _within_frame(x, y, width, height, pad=margin)))
    logger.debug(
        "%s: %d of %d catalog stars kept (edge margin %.1f px, %d dropped by it)",
        file,
        keep.sum(),
        len(keep),
        margin,
        n_edge_dropped,
    )
    return (
        aligned_coords[keep],
        photometry_coords[keep],
        None if gaia_g is None else np.asarray(gaia_g)[keep],
        n_edge_dropped,
    )


def _solve_pool_near(radecs, center_ra, center_dec, radius_deg):
    """
    Boolean mask of the catalog stars within a radius of a sky position.

    Parameters
    ----------
    radecs : numpy.ndarray
        Catalog RA/Dec in degrees, shape ``(N, 2)``.
    center_ra : float
        Right ascension of the cone center, in degrees.
    center_dec : float
        Declination of the cone center, in degrees.
    radius_deg : float
        Cone radius in degrees; stars at exactly this separation are kept.

    Returns
    -------
    numpy.ndarray
        Boolean array of length ``N``, True for stars inside the cone.
    """
    center = SkyCoord(center_ra, center_dec, unit="deg")
    stars = SkyCoord(radecs[:, 0], radecs[:, 1], unit="deg")
    return stars.separation(center).deg <= radius_deg


def _frame_solve_pool(radecs, metadata, center, radius_scale, *, file=None):
    """
    Cut the catalog to the stars near one frame's pointing.

    Parameters
    ----------
    radecs : numpy.ndarray
        Catalog RA/Dec in degrees, shape ``(N, 2)``, brightest first.
    metadata : dict
        Frame metadata; ``fov_rad`` (field radius, degrees) sets the cone size.
    center : astropy.coordinates.SkyCoord
        The frame's pointing in ICRS.
    radius_scale : float
        Cone radius as a fraction of ``fov_rad``.
    file : str or pathlib.Path or None, optional
        The frame, attached to the error raised for an unusable ``fov_rad``.

    Returns
    -------
    solve_radecs : numpy.ndarray
        The catalog stars inside the cone, in their original order.
    pool_radius : float
        The cone radius used, in degrees.

    Raises
    ------
    FrameMetadataError
        If ``fov_rad`` is missing or is not a finite positive number.
    """
    fov_rad = metadata.get("fov_rad")
    # bool is excluded explicitly because float() would accept it.
    try:
        field_radius = np.nan if isinstance(fov_rad, bool) else float(fov_rad)
    except (TypeError, ValueError):
        field_radius = np.nan
    if not np.isfinite(field_radius) or field_radius <= 0:
        msg = (
            "frame metadata has no usable positive 'fov_rad' "
            f"(got {fov_rad!r}); cannot cut the plate-solve pool"
        )
        raise FrameMetadataError(msg, file=file)
    pool_radius = field_radius * radius_scale
    mask = _solve_pool_near(radecs, center.ra.deg, center.dec.deg, pool_radius)
    logger.debug(
        "%s: plate-solving with %d of %d catalog stars within %.2f deg of the "
        "header pointing",
        file,
        np.sum(mask),
        len(radecs),
        pool_radius,
    )
    return radecs[mask], pool_radius


def estimate_center_from_header(metadata, profile):
    """
    Convert a frame's header pointing to an ICRS field center.

    Parameters
    ----------
    metadata : dict
        Frame metadata carrying ``ra``/``dec`` (the header pointing, in
        degrees) and, for an ``"fk5"``/``"date"`` profile, ``obs_time``.
        Numeric-string ``ra``/``dec`` values (the raw ``@RA``/``@DEC`` form) are
        coerced to float.
    profile : InstrumentProfile
        The instrument whose ``header_frame``/``header_equinox`` say how the
        header pointing is written.

    Returns
    -------
    tuple of float
        The ``(ra, dec)`` ICRS center in degrees, with RA wrapped into
        ``[0, 360)``.

    Raises
    ------
    FrameMetadataError
        If the header resolved no numeric ``ra``/``dec`` pointing with a
        declination in ``[-90, 90]``, or the profile needs ``obs_time`` and it
        is missing or unparsable.

    Notes
    -----
    ``"icrs"`` returns the pointing unchanged. ``"fk5"`` interprets it in
    ``FK5(equinox=...)`` -- the equinox being the frame's ``obs_time`` for
    ``"date"``, else the profile's epoch string -- and converts to ICRS; that
    applies precession only. This is the single coercion point for every center
    path (`~bandaid.scripts.prepare_batch`,
    `~bandaid.scripts.check_frame_consistency` and `prepare_image`), so a bad pointing
    surfaces as a labelable metadata error rather than a bare
    ``KeyError``/``TypeError``/``ValueError``.
    """
    try:
        ra = Longitude(float(metadata["ra"]), unit="deg")
        # Latitude raises ValueError for a declination outside [-90, 90].
        dec = Latitude(float(metadata["dec"]), unit="deg")
    except (KeyError, TypeError, ValueError) as exc:
        msg = (
            "header resolved no usable pointing (ra/dec) through the instrument "
            f"header_map: ra={metadata.get('ra')!r}, dec={metadata.get('dec')!r}"
        )
        raise FrameMetadataError(msg) from exc
    if profile.header_frame == "icrs":
        return (float(ra.deg), float(dec.deg))
    if profile.header_equinox == "date":
        obs_time = metadata.get("obs_time")
        if obs_time is None:
            msg = (
                "header_equinox='date' needs the frame's observation time "
                "(obs_time, usually mapped from DATE-OBS), but none was resolved"
            )
            raise FrameMetadataError(msg)
        equinox = Time(_obs_datetime(obs_time))
    else:
        equinox = Time(profile.header_equinox)
    icrs = SkyCoord(ra, dec, frame=FK5(equinox=equinox)).icrs
    return (float(icrs.ra.deg), float(icrs.dec.deg))


def _require_model_inputs(centroid_config, photometry_coords, gaia_g, g_cut):
    """
    Raise if the catalog position policy is on but its inputs are missing.

    Parameters
    ----------
    centroid_config : `~bandaid.config.CentroidConfig`
        The centroid policy settings.
    photometry_coords : astropy.coordinates.SkyCoord or None
        The catalog coordinates being measured, or None when detected
        coordinates are measured instead.
    gaia_g : numpy.ndarray or None
        Gaia G magnitude of each catalog coordinate.
    g_cut : float or None
        The batch's CNN-class magnitude cut.

    Raises
    ------
    ValueError
        If a catalog is measured with ``model_faint_positions`` on and `gaia_g`
        or `g_cut` is None.
    """
    if (
        photometry_coords is not None
        and centroid_config.model_faint_positions
        and (gaia_g is None or g_cut is None)
    ):
        msg = (
            "config.centroid.model_faint_positions is True, which needs both "
            "gaia_g and g_cut: pass them, or set model_faint_positions=False"
        )
        raise ValueError(msg)


def prepare_image(
    file,
    radecs,
    cnn,
    *,
    config=None,
    detect_on_bayer_balanced=False,
    photometry_coords=None,
    user_specific_metadata=None,
    wcs=None,
    frame=None,
    gaia_g=None,
    g_cut=None,
):
    """
    Detect sources, align, and centroid for a single image.

    Parameters
    ----------
    file : str or Path
        Path to the FITS file.
    radecs : numpy.ndarray
        Gaia reference sky coordinates (RA/Dec) used for WCS alignment, brightest
        first. When a WCS is solved, only the stars within this frame's solve
        pool (see Notes) are handed to `align`.
    cnn : object
        Centroiding CNN model: any object with a ``centroid(cutouts) -> (N, 2)``
        method.
    config : PhotometryConfig or None, optional
        Photometry configuration. The ``instrument`` settings (detection
        threshold, opening, and FWHM cutout window) drive the detection call. If
        None (default), a default ``PhotometryConfig`` is used.
    detect_on_bayer_balanced : bool, optional
        Whether to detect sources on Bayer balanced data (default is False).
    photometry_coords : `astropy.coordinates.SkyCoord` or None, optional
        If provided, these are the coordinates used for centroiding instead of those
        detected in this image. This allows for centroiding on a different set of
        coordinates than those used for WCS alignment. By default None (centroiding is
        done on detected coords).
    user_specific_metadata : dict or None, optional
        User-specific metadata to include in the output. Its ``time_zone``, if
        any, converts a local header time. By default None.
    wcs : `astropy.wcs.WCS` or None, optional
        Precomputed WCS to reuse instead of solving one for this image; passed
        through to `align`. By default None.
    frame : LoadedFrame or None, optional
        Pre-loaded frame; when None the file is opened once via the loader.
    gaia_g : numpy.ndarray or None, optional
        Gaia G magnitude of each row of `photometry_coords` (NaN for a forced
        target, which has none). With `g_cut` it selects the stars that keep a
        CNN centroid; see `centroid_with_catalog_model`. Required, with
        `g_cut`, when `photometry_coords` is given and
        ``config.centroid.model_faint_positions`` is True. By default None.
    g_cut : float or None, optional
        The batch's CNN-class magnitude cut. Required under the same
        conditions as `gaia_g`. By default None.

    Returns
    -------
    ImageData
        Per-image detection/alignment results.

    Raises
    ------
    WCSSolveError
        If the per-image WCS cannot be solved. The source `file` is attached to
        the error before it propagates. (`calibration_sequence` may also raise
        `TooFewStarsError`, `PSFFitError` or, when ``detect_on_bayer_balanced``
        is True and a CFA sub-grid sample is empty or has zero variance,
        `DegenerateBayerChannelError` -- all with `file` already attached by
        `calibration_sequence` itself, and `_drop_edge_catalog_stars` may
        raise `NoUsableStarsError` when no catalog star lies inside the frame
        by at least ``config.edge_margin_px``; all of these propagate
        unchanged.)
    FrameMetadataError
        If a WCS must be solved (``wcs`` is None) but the frame metadata has no
        usable numeric ``pixscale`` to scale-check the solve against, no header
        pointing that converts to ICRS, or no finite positive ``fov_rad`` to
        cut the solve pool with. The source `file` is attached before it
        propagates.
    InstrumentDetectionError
        A `FrameMetadataError` subclass, raised with `file` attached when
        ``config.instrument`` is None and the frame's header matches zero or
        more than one bundled/registered instrument profile (propagated from
        `~bandaid.instruments.resolve_config_instrument`).

    Notes
    -----
    The batch catalog can cover a wider cone than any single frame, so each
    frame cuts it to the stars within ``metadata["fov_rad"]`` times
    ``config.instrument.solve_pool_radius_scale`` degrees of its own header
    pointing before solving, keeping brightest-first order. A radius below the
    field radius keeps more of the brightest pool stars on the rectangular
    frame. The cut is skipped (full catalog used) only when a WCS is supplied.

    Every input position, including any target the caller appended to
    `photometry_coords`, is subject to ``config.edge_margin_px``.

    A `ValueError` is raised before any work when `photometry_coords` is given,
    ``config.centroid.model_faint_positions`` is True and `gaia_g` or `g_cut`
    is None: without them the policy cannot tell which stars keep a CNN
    centroid and would silently not run.
    """
    # "calibrate" the data and get initial detections for WCS alignment and
    # FWHM estimation. calibration_sequence raises TooFewStarsError or
    # PSFFitError (both FrameErrors) when the frame is unusable; let it
    # propagate to the batch loop.
    # Pass the CNN so the FWHM that sizes the photometry aperture is measured by
    # re-centroiding detections, keeping it independent of the detection opening.
    if frame is None:
        frame = _load_frame(file)
    config = config or PhotometryConfig()
    # This is the other resolution point (besides prepare_batch, for the batch
    # path) -- a direct caller gets the same auto-detection. process_one_image
    # resolves its config before calling here, so this is a no-op for that
    # caller. prepare_image has no batch-mixing guard to feed, so the "was it
    # detected" flag is not needed here.
    #
    # InstrumentDetectionError is itself a FrameMetadataError, so it already
    # stays inside the FrameError family a caller's `except FrameError` skip
    # loop handles -- just label it with the file, the same as every other
    # FrameMetadataError raised here.
    try:
        config, _ = resolve_config_instrument(config, frame.header)
    except InstrumentDetectionError as exc:
        exc.file = file
        raise
    instrument = config.instrument
    _require_model_inputs(config.centroid, photometry_coords, gaia_g, g_cut)
    calibration = calibration_sequence(
        file,
        detect_on_bayer_balanced=detect_on_bayer_balanced,
        cnn=cnn,
        profile=instrument,
        frame=frame,
        time_zone=(user_specific_metadata or {}).get("time_zone"),
    )
    calibrated_data = calibration.calibrated_data
    metadata = calibration.metadata
    coords, fwhm = calibration.coords, calibration.fwhm

    # The header check in metadata_from_header cannot see what an override
    # replaces, so check again after it.
    if user_specific_metadata is not None:
        metadata.update(user_specific_metadata)
        _check_egain(metadata, file)

    # Balanced or not per detect_on_bayer_balanced; reusing calibration_sequence's
    # own detection-time array avoids balancing a second copy.
    working_image = calibration.detection_image

    # pixscale drives align's wrong-scale WCS rejection and is populated for
    # every frame by metadata_from_header from the instrument profile, so a
    # missing or non-numeric value means a malformed profile. When we are
    # actually solving a WCS, fail loud rather than silently skip the check; a
    # caller-supplied WCS is trusted, so pixscale is not required in that case.
    if wcs is None:
        expected_pixscale = metadata.get("pixscale")
        if not isinstance(expected_pixscale, (int, float)) or isinstance(
            expected_pixscale, bool
        ):
            msg = (
                "frame metadata has no usable numeric 'pixscale' "
                f"(got {expected_pixscale!r}); cannot scale-check the solved WCS"
            )
            raise FrameMetadataError(msg, file=file)
        # The header pointing converted to ICRS is where the frame's solve pool
        # is cut and where align checks the solved WCS lands, so a frame whose
        # pointing is absent or cannot be converted cannot be solved. bool is
        # excluded explicitly because float() would accept it.
        ra, dec = metadata.get("ra"), metadata.get("dec")
        if isinstance(ra, bool) or isinstance(dec, bool):
            msg = (
                "frame metadata has no usable numeric pointing "
                f"(ra={ra!r}, dec={dec!r}); cannot cut the plate-solve pool"
            )
            raise FrameMetadataError(msg, file=file)
        try:
            expected_center = SkyCoord(
                *estimate_center_from_header(metadata, instrument), unit="deg"
            )
        except FrameMetadataError as exc:
            exc.file = file
            raise
        shape = calibrated_data.shape
        # Cut the catalog to this frame's own solve pool: the batch catalog can
        # be wider than the frame, so only stars near the header pointing are
        # offered to the plate solve.
        solve_radecs, pool_radius = _frame_solve_pool(
            radecs,
            metadata,
            expected_center,
            instrument.solve_pool_radius_scale,
            file=file,
        )
    else:
        expected_pixscale = expected_center = shape = pool_radius = None
        solve_radecs = radecs

    try:
        aligned_coords, this_wcs, measured = align(
            coords,
            solve_radecs,
            photometry_coords=photometry_coords,
            wcs=wcs,
            expected_pixscale=expected_pixscale,
            scale_tolerance=instrument.wcs_scale_tolerance,
            expected_center=expected_center,
            shape=shape,
            pointing_tolerance=instrument.wcs_pointing_tolerance,
        )
    except WCSSolveError as exc:
        # align does not know the source file; attach it here so the batch
        # loop can report which frame failed.
        exc.file = file
        if pool_radius is not None:
            exc.reason = (
                f"{exc.reason} (solve pool: {len(solve_radecs)} catalog stars "
                f"within {pool_radius:.2f} deg of the header pointing)"
            )
        raise

    logger.debug(
        "%s: WCS %s: plate scale %.3f arcsec/px (header pixscale %s), "
        "%s deg from the header pointing",
        file,
        "supplied" if wcs is not None else "solved",
        measured.pixscale,
        expected_pixscale,
        "unknown" if measured.offset_deg is None else f"{measured.offset_deg:.3f}",
    )
    # Drop catalog stars projected within the edge margin or off-frame, before
    # centroiding/photometry.
    aligned_coords, photometry_coords, gaia_g, n_edge_dropped = (
        _drop_edge_catalog_stars(
            aligned_coords,
            photometry_coords,
            calibrated_data.shape,
            file,
            edge_margin_px=config.edge_margin_px,
            gaia_g=gaia_g,
        )
    )

    # Without a catalog the aligned coordinates are detections, not projected
    # catalog positions, so there is no modeled position to apply.
    centroided = centroid_with_catalog_model(
        working_image,
        aligned_coords,
        cnn,
        max_plane_rms_pix=instrument.max_plane_rms_pix,
        gaia_g=None if photometry_coords is None else gaia_g,
        g_cut=g_cut,
        config=config.centroid,
    )

    logger.debug(
        "%s: centroided %d stars (%d cnn, %d plane, %d fallback_cnn); offset plane: %s",
        file,
        len(centroided.method),
        np.sum(centroided.method == "cnn"),
        np.sum(centroided.method == "plane"),
        np.sum(centroided.method == "fallback_cnn"),
        "none"
        if centroided.plane is None
        else f"{centroided.plane.n_used} stars used, rms {centroided.plane.rms:.3f} px",
    )
    return ImageData(
        calibrated_data=calibrated_data,
        coords=coords,
        fwhm=fwhm,
        centroid_coords=centroided.coords,
        aligned_coords=aligned_coords,
        wcs=this_wcs,
        header=frame.header,
        input_photometry_coords=photometry_coords,
        metadata=metadata,
        wcs_pixscale=measured.pixscale,
        solve_offset_deg=measured.offset_deg,
        n_edge_dropped=n_edge_dropped,
        centroid_method=centroided.method,
        centroid_expected=centroided.expected,
        centroid_model=_centroid_model_summary(centroided, g_cut),
    )


# Columns `calculate_l4_quantities` copies from TR; the rest of its output is
# recombined from TR/TG/TB. A test in test_build_table.py pins that L4 lacks
# only the columns that cannot be recombined.
_MASK_INDEPENDENT_COLUMNS = (
    "time",
    "airmass",
    "stars_in_exp",
    "ra",
    "dec",
    "x",
    "y",
    "centroid_drift",
    "centroid_method",
)


def _missing_rgb_channels(channels):
    """Return the error message for TR/TG/TB missing from `channels`, else None."""
    missing = {"TR", "TG", "TB"} - set(channels)
    if not missing:
        return None
    return (
        f"the L4 channel requires {sorted(missing)} alongside it; "
        f"got channels {sorted(channels)}."
    )


def build_photometry_table(
    img,
    mask,
    *,
    filter_name=None,
    config=None,
    radii=None,
    annulus=None,
    drift_tolerance=None,
    drift_cap=None,
):
    """
    Run photometry with a given mask and build an output table.

    Parameters
    ----------
    img : ImageData
        Per-image detection/alignment results.
    mask : numpy.ndarray or None
        Bayer mask to apply to the image data.
    filter_name : str or None, optional
        The channel being measured (``"TR"``, ``"TG"``, ``"TB"``), used to
        pick its gain when ``img.metadata["egain"]`` is a per-channel mapping
        (see `_channel_egain`). Not needed with a single gain. Default None.
    config : PhotometryConfig or None, optional
        Photometry configuration supplying the apertures/drift defaults. Any of
        the explicit keyword overrides below take precedence over it. If None
        (default), a default ``PhotometryConfig`` is used.
    radii : array-like or float or None, optional
        Aperture radii in units of FWHM, passed through to `measure_photometry`
        (a scalar is treated as a single radius). If None (default), taken from
        ``config.apertures.radii``.
    annulus : tuple of float or None, optional
        Background annulus inner and outer radii in units of FWHM, passed
        through to `measure_photometry`. If None (default), taken from
        ``config.apertures.annulus``.
    drift_tolerance : float or None, optional
        Maximum allowed centroid drift in units of FWHM, passed to
        `centroid_drift_flag`. If None (default), taken from
        ``config.drift.drift_tolerance_fwhm``.
    drift_cap : float or None, optional
        Absolute pixel cap on the allowed centroid drift, passed to
        `centroid_drift_flag`. If None (default), taken from
        ``config.drift.drift_cap_pix``.

    Returns
    -------
    Table
        Photometry table for this image and mask. Includes a boolean
        ``centroid_drift`` column flagging stars whose centroid wandered too far
        from its aligned position (see `centroid_drift_flag`). The ``time``
        column is the mid-exposure Julian Date: the ``obs_time`` start (mapped
        from the header, usually ``DATE-OBS``, by the instrument's
        ``header_map``) plus half the effective exposure (``exposure * stack``,
        so stacked frames are handled correctly); if the exposure is missing
        from the frame metadata, the start time is recorded (issue #57). The
        start time and airmass are resolved once per frame and cached on
        ``img`` (see `ImageData.resolve_time_airmass`), which may raise
        `FrameMetadataError` if the image metadata has a missing or
        unparsable observation time (``obs_time``); that propagates unchanged.

    Notes
    -----
    The raw peak-count cutouts and the pixel aperture/annulus geometry are
    per-frame and channel-independent, so they are cached on ``img`` (see
    `ImageData.peak_cutouts` and `ImageData.aperture_geometry`) and shared by
    the calls for the RGB channels.
    """
    config = config or PhotometryConfig()
    if radii is None:
        radii = config.apertures.radii
    if annulus is None:
        annulus = config.apertures.annulus
    if drift_tolerance is None:
        drift_tolerance = config.drift.drift_tolerance_fwhm
    if drift_cap is None:
        drift_cap = config.drift.drift_cap_pix
    phot = measure_photometry(
        img.calibrated_data,
        img.centroid_coords,
        img.fwhm,
        _channel_egain(img.metadata["egain"], filter_name),
        mask,
        peak_cutouts=img.peak_cutouts(),
        geometry=img.aperture_geometry(radii, annulus),
    )
    if img.input_photometry_coords is not None:
        # The caller supplied known sky coordinates; use them directly rather
        # than re-deriving RA/Dec from this image's WCS. input_photometry_coords
        # drives aligned_coords -> centroid_coords one-to-one, so rows line up.
        ra_deg = img.input_photometry_coords.ra.degree
        dec_deg = img.input_photometry_coords.dec.degree
    else:
        centroid_ra_dec = img.wcs.pixel_to_world(
            img.centroid_coords[..., 0],
            img.centroid_coords[..., 1],
        )
        ra_deg = centroid_ra_dec.ra.degree
        dec_deg = centroid_ra_dec.dec.degree

    data = Table()
    data["tot_count"] = phot["tot_count"]
    data["total_bkg"] = phot["total_bkg"]
    data["bkgd_count"] = phot["bkgd_count"]
    data["bkgd_std"] = phot["bkgd_std"]
    data["count_err"] = phot["count_err"]
    data["snr"] = phot["snr"]
    data["fluxes"] = phot["fluxes"]
    # The metadata was resolved through the instrument's header_map, so the
    # time and airmass inputs are dialect-aware (issue #59); the raw header is
    # not consulted again here. obs_time is usually mapped from DATE-OBS.
    #
    # `img` is shared across one `build_photometry_table` call per RGB channel
    # (TR/TG/TB; L4 is recombined from those tables and never built here);
    # resolve_time_airmass resolves the obs_time parse and airmass derivation
    # once per frame and caches on `img` for the later channels, instead of
    # re-parsing/re-deriving on every call (issue #61).
    metadata = img.metadata or {}
    start_jd, airmass = img.resolve_time_airmass()
    # obs_time is the exposure *start*. Record mid-exposure instead: for a
    # stacked frame the effective exposure is exposure * stack, so the start
    # time is wrong by minutes (issue #57). Fall back to the start time when
    # the exposure is not in the metadata; a missing stack count means an
    # unstacked frame (one sub).
    exposure_s = float(metadata.get("exposure") or 0.0)
    n_subs = float(metadata.get("stack") or 1)
    data["time"] = start_jd + exposure_s * n_subs / 2.0 / 86400.0
    data["airmass"] = airmass
    data["peak_count"] = phot["peak_count"]
    data["stars_in_exp"] = len(img.coords)
    data["ra"] = ra_deg
    data["dec"] = dec_deg
    data["x"] = img.centroid_coords[..., 0]
    data["y"] = img.centroid_coords[..., 1]
    data["centroid_drift"] = centroid_drift_flag(
        img.centroid_coords,
        img.aligned_coords if img.centroid_expected is None else img.centroid_expected,
        img.fwhm,
        tolerance=drift_tolerance,
        cap=drift_cap,
    )
    data["centroid_method"] = (
        np.full(len(img.centroid_coords), "cnn")
        if img.centroid_method is None
        else img.centroid_method
    )
    data["aperture_area"] = phot["aperture_area"]
    data.meta["fwhm"] = float(img.fwhm)
    data.meta["aperture_radii"] = phot["aperture_radii"]
    data.meta["annulus_radii"] = phot["annulus_radii"]
    data.meta["min_snr"] = config.source_selection.min_snr

    return data


def _starlist_metadata(metadata, egain):
    """
    Return the frame metadata a channel's star list is built from.

    Parameters
    ----------
    metadata : dict
        The frame metadata (``ImageData.metadata``).
    egain : float
        The gain of the channel the star list describes.

    Returns
    -------
    dict
        `metadata` itself when its ``egain`` is one number, else a shallow
        copy with ``egain`` set to `egain`.

    Notes
    -----
    The star-list schema holds one gain per list. A single gain is passed
    through untouched rather than copied, so that path stays as it was.
    """
    if not isinstance(metadata["egain"], Mapping):
        return metadata
    return {**metadata, "egain": egain}


def process_one_image(
    file,
    user_specific_metadata,
    radecs,
    cnn,
    bayer_masks,
    *,
    config=None,
    bayer_balance_detection=True,
    input_photometry_coords=None,
    frame=None,
    build_l4=True,
    input_gaia_g=None,
    g_cut=None,
    star_flag_state=None,
):
    """
    Process a single image file and return one photometry table per input mask.

    Parameters
    ----------
    file : str or Path
        Path to the FITS file.
    user_specific_metadata : dict
        User-specific metadata to include in the output.
    radecs : numpy.ndarray
        Gaia reference sky coordinates (RA/Dec) used for WCS alignment.
    cnn : object
        Centroiding CNN model: any object with a ``centroid(cutouts) -> (N, 2)``
        method.
    bayer_masks : dict of {str: numpy.ndarray or None}
        Dictionary mapping each filter name to the Bayer mask to apply to the
        image. The filter name is stamped into each returned table's metadata so
        the results can be grouped by filter. Each Bayer mask should have the same
        shape as the image data; a mask of None measures the whole frame.
    config : PhotometryConfig or None, optional
        Photometry configuration threaded through to `prepare_image` and
        `build_photometry_table`. If None (default), a default
        ``PhotometryConfig`` is used. If its ``instrument`` is None, it is
        resolved by detection from the frame header before either call, so
        both see the same resolved profile.
    bayer_balance_detection : bool, optional
        Whether to perform source detection on Bayer balanced data. This is usually
        desirable for data with a bayer pattern.
    input_photometry_coords : `astropy.coordinates.SkyCoord` or None, optional
        If provided, these sky coordinates are used for centroiding instead of those
        detected in this image. The sky coordinates passed in are recorded as the
        sky coordinates in the output.
    frame : LoadedFrame or None, optional
        Pre-loaded frame; when None the file is opened once via the loader.
    build_l4 : bool, optional
        Whether to also build the synthetic full-frame "L4" luminance channel,
        returned under the key "L4". It is built from the RGB channels
        (TR/TG/TB) after they are photometered, so those three must be in
        ``bayer_masks``. Default True.
    input_gaia_g : numpy.ndarray or None, optional
        Gaia G magnitude of each row of `input_photometry_coords` (NaN for a
        forced target). Required, with `g_cut`, when `input_photometry_coords`
        is given and ``config.centroid.model_faint_positions`` is True.
        By default None.
    g_cut : float or None, optional
        The batch's CNN-class magnitude cut, handed to `prepare_image`.
        Required under the same conditions as `input_gaia_g`. By default None.
    star_flag_state : collections.abc.Mapping or None, optional
        Star-flagger name to the per-batch state its ``prepare`` built (see
        `~bandaid.scripts.BatchPrep.star_flag_state`), handed to
        `~bandaid.instruments.apply_star_flags`. None (default) gives every
        flagger None.

    Returns
    -------
    dict of {str: Table}
        Dictionary mapping each filter name to the photometry table for that
        filter, plus "L4" when ``build_l4`` is true. If the frame cannot be
        processed, the `FrameError` raised by `prepare_image` (too few stars,
        unsolvable WCS, ...) propagates unchanged; `process_batch` catches it,
        logs it, and skips the frame.

    Raises
    ------
    ValueError
        If ``build_l4`` is true and the TR/TG/TB channels L4 is built from
        are missing from ``bayer_masks``, or (from `prepare_image`) if
        `input_photometry_coords` is given with
        ``config.centroid.model_faint_positions`` True but `input_gaia_g` or
        `g_cut` is None.
    InstrumentDetectionError
        A `FrameMetadataError` subclass, raised with `file` attached when
        ``config.instrument`` is None and the frame's header matches zero or
        more than one bundled/registered instrument profile (propagated from
        `~bandaid.instruments.resolve_config_instrument`), consistent with
        `prepare_image` (this function resolves the instrument itself, before
        calling `prepare_image`, so that call's own resolution is a no-op).

    Notes
    -----
    Every input position, including any target the caller appended to
    `input_photometry_coords`, is subject to ``config.edge_margin_px``.

    L4 is never photometered itself; `calculate_l4_quantities` builds it from
    the TR/TG/TB tables (see its Notes).

    A per-channel ``egain`` mapping that lacks one of the channels in
    `bayer_masks` fails the frame with `FrameMetadataError` (`file` attached)
    before any channel is photometered.

    When ``config.instrument_star_flags`` is True, the instrument profile's
    star flaggers (``star_flaggers``) run once the channel tables exist and
    before L4 is built: a star a flagger marks in any channel gets the
    flagger's column set on every table, L4 included, and is rejected by
    `good_star_mask` (see `~bandaid.instruments.apply_star_flags`).
    """
    # Calculate everything we need for all filters at once. prepare_image raises
    # a FrameError (TooFewStarsError / PSFFitError / WCSSolveError) when the
    # frame is unusable; let it propagate to the batch loop.
    config = config or PhotometryConfig()
    # Resolve the instrument once, here, from the loaded frame's header, and
    # pass the resolved config down -- rather than letting prepare_image
    # resolve its own copy and this function going on to reuse the original,
    # unresolved config for build_photometry_table below. Opening the file
    # here (instead of leaving it to prepare_image) still costs only
    # one open: the loaded frame is passed through via `frame=`.
    if frame is None:
        frame = _load_frame(file)
    # InstrumentDetectionError is itself a FrameMetadataError; just label it
    # with the file, like prepare_image does.
    try:
        config, _ = resolve_config_instrument(config, frame.header)
    except InstrumentDetectionError as exc:
        exc.file = file
        raise
    img = prepare_image(
        file,
        radecs,
        cnn,
        config=config,
        detect_on_bayer_balanced=bayer_balance_detection,
        photometry_coords=input_photometry_coords,
        user_specific_metadata=user_specific_metadata,
        frame=frame,
        gaia_g=input_gaia_g,
        g_cut=g_cut,
    )

    # Reject a malformed mask dict before any photometry: the dict is shared
    # across the batch loop, so a bad one would otherwise cost every frame a
    # full RGB pass before failing.
    if build_l4 and (msg := _missing_rgb_channels(bayer_masks)):
        raise ValueError(msg)

    # With one gain per channel, every channel the frame is measured in needs
    # its own entry; check before the first channel is photometered.
    _check_egain(img.metadata, file, channels=bayer_masks)
    egain = img.metadata["egain"]

    # Solve-quality numbers for the QA manifest, stamped on every table below
    # (the manifest builder only sees the tables).
    by_filter_data = {}
    for filter_name, mask in bayer_masks.items():
        data = build_photometry_table(img, mask, filter_name=filter_name, config=config)
        data.meta["filter"] = filter_name
        data.meta["full_image_meta"] = _starlist_metadata(
            img.metadata, _channel_egain(egain, filter_name)
        )
        data.meta["wcs_pixscale"] = img.wcs_pixscale
        data.meta["solve_offset_deg"] = img.solve_offset_deg
        data.meta["n_edge_dropped"] = img.n_edge_dropped
        data.meta["centroid_model"] = img.centroid_model
        by_filter_data[filter_name] = data
        logger.debug(
            "%s: %s photometry table has %d rows", file, filter_name, len(data)
        )

    # The instrument's star flaggers read the camera's own integers
    # (frame.data), not the float copy photometry ran on. Every channel table
    # has one row per img.centroid_coords row, in order, so the per-channel
    # columns line up with the centroids. Run before L4 so it inherits the
    # flag columns from TR. With the switch off or no flagger named, nothing
    # is built or stamped.
    # The gate columns (peak_count, bkgd_count) are measured on
    # calibrated_data, which today equals the raw integers (1.0 * data), so
    # the flaggers' ADU gates are in raw units, and so is their saturation
    # ceiling, the profile's largest_usable_adu_value. A calibration step that
    # rescales the data would have to hand the flaggers raw-scale values
    # instead.
    if config.instrument_star_flags and config.instrument.star_flaggers:
        apply_star_flags(
            by_filter_data,
            StarFlagInputs(
                raw=frame.data,
                centroids=img.centroid_coords,
                bayer_masks=bayer_masks,
                peak_count={
                    name: np.asarray(table["peak_count"])
                    for name, table in by_filter_data.items()
                },
                bkgd_count={
                    name: np.asarray(table["bkgd_count"])
                    for name, table in by_filter_data.items()
                },
                metadata=img.metadata,
            ),
            config.instrument,
            state=star_flag_state,
        )

    # L4 is a recombination of the RGB tables, so it is built once they all
    # exist; the caller's dict is read, never mutated.
    if build_l4:
        l4 = calculate_l4_quantities(by_filter_data, egain)
        l4.meta["filter"] = "L4"
        l4.meta["full_image_meta"] = _starlist_metadata(
            img.metadata, l4_effective_egain(by_filter_data, egain)
        )
        l4.meta["wcs_pixscale"] = img.wcs_pixscale
        l4.meta["solve_offset_deg"] = img.solve_offset_deg
        l4.meta["n_edge_dropped"] = img.n_edge_dropped
        l4.meta["centroid_model"] = img.centroid_model
        by_filter_data["L4"] = l4

    return by_filter_data


_L4_CHANNELS = ("TR", "TG", "TB")


def _l4_poisson_variance(by_filter_data, egain):
    """
    Return the per-star Poisson variance of the L4 count, in ADU squared.

    Parameters
    ----------
    by_filter_data : dict
        Mapping of filter name to photometry table, holding "TR", "TG", "TB".
    egain : collections.abc.Mapping
        Mapping of filter name to that channel's gain.

    Returns
    -------
    numpy.ndarray
        ``sum(N_c / g_c)`` over the three channels.
    """
    return sum(
        np.asarray(by_filter_data[name]["tot_count"]) / _channel_egain(egain, name)
        for name in _L4_CHANNELS
    )


def l4_effective_egain(by_filter_data, egain):
    """
    Return the single gain that stands for the L4 channel in a star list.

    Parameters
    ----------
    by_filter_data : dict
        Mapping of filter name to photometry table; must hold "TR", "TG" and
        "TB" as built by `build_photometry_table`.
    egain : float or collections.abc.Mapping
        The gain of the image in e-/ADU: one number for every channel, or a
        mapping of filter name to that channel's gain (see `_channel_egain`).

    Returns
    -------
    float
        `egain` itself when it is a single number. Otherwise the median, over
        every measured star with a positive count in each channel (before the
        star-list quality cuts), of the per-star gain
        ``(N_R + N_G + N_B) / (N_R/g_R + N_G/g_G + N_B/g_B)``; NaN when no
        star qualifies.

    Notes
    -----
    L4 sums channels whose gains may differ, so no single gain reproduces
    every star's Poisson variance: each star has its own effective gain, a
    count-weighted harmonic mean of the channel gains that depends on the
    star's color. The star-list schema stores one gain per list, so the
    median across the frame's stars is written there. On Seestar S50 frames
    it sits within a few percent of every star's value, whereas the smallest
    channel gain would overstate the Poisson variance by a third or more.
    The L4 ``count_err`` and ``snr`` columns never use this number; they are
    built from the per-channel terms directly.
    """
    if not isinstance(egain, Mapping):
        return float(egain)
    counts = np.column_stack(
        [np.asarray(by_filter_data[name]["tot_count"]) for name in _L4_CHANNELS]
    )
    gains = np.array([_channel_egain(egain, name) for name in _L4_CHANNELS])
    usable = np.all(counts > 0, axis=1)
    per_star = counts[usable].sum(axis=1) / (counts[usable] / gains).sum(axis=1)
    if per_star.size == 0:
        return float("nan")
    return float(np.median(per_star))


def calculate_l4_quantities(by_filter_data, egain):
    """
    Build the "L4" photometry table from RGB photometry on a Bayer array.

    Parameters
    ----------
    by_filter_data : dict
        Mapping of filter name to photometry table; must hold "TR", "TG" and
        "TB" as built by `build_photometry_table`.
    egain : float or collections.abc.Mapping
        The gain of the image in e-/ADU: one number for every channel, or a
        mapping of filter name to that channel's gain (see `_channel_egain`).

    Returns
    -------
    astropy.table.Table
        The L4 table: `_MASK_INDEPENDENT_COLUMNS`, any columns named in TR's
        ``meta["reject_flags"]``, and the whole ``meta`` copied from TR, plus
        the columns recombined from TR/TG/TB.

    Raises
    ------
    ValueError
        If any of "TR", "TG", or "TB" is missing from `by_filter_data`; the L4
        channel is built from all three.

    Notes
    -----
    L4 has no full-frame photometry pass of its own: every phot-derived column
    is the TR/TG/TB recombination below, and the columns that cannot be
    recombined (``fluxes``, ``total_bkg`` and ``bkgd_std``) are simply not
    present (issue #21). The copied columns and meta derive only from the
    shared `ImageData`/config, never from the mask, so taking them from TR is
    exact, not approximate.
    Copying the meta wholesale also means a key stamped on TR by a caller
    (`process_one_image`'s "filter", say) comes across and is the caller's to
    overwrite.
    """
    # Check before indexing any channel so a missing one gives this actionable
    # error instead of a bare KeyError.
    if msg := _missing_rgb_channels(by_filter_data):
        raise ValueError(msg)

    # Column-list selection returns a new table (data and meta copied). The
    # instrument star-flag columns named in meta["reject_flags"] are stamped
    # identically on every channel, so they come across from TR like the
    # mask-independent columns, keeping the copied reject_flags list valid.
    tr = by_filter_data["TR"]
    final_data = tr[[*_MASK_INDEPENDENT_COLUMNS, *tr.meta.get("reject_flags", ())]]

    # L4 total count is sum of the individual filter total counts
    final_data["tot_count"] = (
        by_filter_data["TR"]["tot_count"]
        + by_filter_data["TG"]["tot_count"]
        + by_filter_data["TB"]["tot_count"]
    )

    # L4 aperture area is the sum of the individual filter aperture areas
    final_data["aperture_area"] = (
        by_filter_data["TR"]["aperture_area"]
        + by_filter_data["TG"]["aperture_area"]
        + by_filter_data["TB"]["aperture_area"]
    )

    # Dropped or blocked stars can sum to zero aperture area, zero error, or a
    # negative net count, so the divisions and sqrt below legitimately produce
    # NaN/inf. Those are expected intermediates filtered downstream (see the NaN
    # contract in `measure_photometry`, which guards its own divisions the same
    # way at egain/SNR time), so silence the matching RuntimeWarnings here too.
    with np.errstate(invalid="ignore", divide="ignore"):
        # Background is the weighted average of the individual filter backgrounds
        final_data["bkgd_count"] = (
            by_filter_data["TR"]["bkgd_count"] * by_filter_data["TR"]["aperture_area"]
            + by_filter_data["TG"]["bkgd_count"] * by_filter_data["TG"]["aperture_area"]
            + by_filter_data["TB"]["bkgd_count"] * by_filter_data["TB"]["aperture_area"]
        ) / final_data["aperture_area"]

        # Peak count is the max over the channel peaks. fmax ignores a NaN
        # channel (an edge-clipped peak box with no unmasked pixel, see
        # `measure_photometry`) whose tot_count is still finite, so one such
        # channel does not turn the L4 peak NaN and lose the star to
        # `good_star_mask`; a star NaN in all three stays NaN, without warning.
        final_data["peak_count"] = np.fmax.reduce(
            [
                by_filter_data["TR"]["peak_count"],
                by_filter_data["TG"]["peak_count"],
                by_filter_data["TB"]["peak_count"],
            ],
            axis=0,
        )

        # For error, add the individual filter background errors in quadrature,
        # multiplied by the aperture areas, then add in quadrature to the Poisson
        # error from the total count (summed per channel when the gains differ).
        poisson_variance = (
            _l4_poisson_variance(by_filter_data, egain)
            if isinstance(egain, Mapping)
            else final_data["tot_count"] / egain
        )
        final_data["count_err"] = np.sqrt(
            (
                by_filter_data["TR"]["bkgd_std"] ** 2
                * by_filter_data["TR"]["aperture_area"]
                + by_filter_data["TG"]["bkgd_std"] ** 2
                * by_filter_data["TG"]["aperture_area"]
                + by_filter_data["TB"]["bkgd_std"] ** 2
                * by_filter_data["TB"]["aperture_area"]
            )
            + poisson_variance
        )

        # SNR from the recombined L4 count and error.
        final_data["snr"] = final_data["tot_count"] / final_data["count_err"]

    return final_data

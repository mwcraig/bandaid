"""
Exception hierarchy for the bandaid pipeline.

Two failure classes are distinguished so the batch driver can react correctly:

* `FrameError` and its subclasses are **recoverable per-frame** failures -- the
  frame cannot be photometered, but the rest of the batch can continue.
  `process_batch` catches this base class, logs it, and skips the frame.
* `BatchPrepError` is **fatal**: the once-per-batch preparation could not be
  built (e.g. no usable Gaia catalog), so the whole run must stop.

`GaiaQueryError` is neither: the catalog query raises it when every Gaia server
has failed, and `prepare_batch` wraps it in a `BatchPrepError`.

Anything that is *not* one of these (a genuine bug) is deliberately left to
propagate, so it is not silently swallowed as a "bad frame".
"""

__all__ = [
    "BandaidError",
    "BatchPrepError",
    "CatalogTruncationError",
    "CentroidPlaneError",
    "ClockChangeError",
    "DegenerateBayerChannelError",
    "FrameError",
    "FrameMetadataError",
    "GaiaQueryError",
    "GainSettingError",
    "InstrumentDetectionError",
    "NoUsableStarsError",
    "PSFFitError",
    "StarListValidationError",
    "TooFewStarsError",
    "WCSPointingError",
    "WCSScaleError",
    "WCSSolveError",
]


class BandaidError(Exception):
    """Base class for all bandaid-specific errors."""


class FrameError(BandaidError):
    """
    A recoverable, per-frame failure: this frame cannot be processed.

    `process_batch` catches this (and its subclasses), logs the reason and the
    chained cause, and skips the frame so the rest of the batch continues.

    Parameters
    ----------
    reason : str
        Human-readable explanation of why the frame was rejected.
    file : str or pathlib.Path or None, optional
        The offending frame. Raisers that do not know the path (e.g. `align`)
        leave it None; the caller that does attaches it before re-raising.

    Notes
    -----
    A pointing rejection raised by ``check_frame_consistency`` carries the
    frame's offset from the batch center in degrees as a ``pointing_offset``
    attribute, which `process_frame` reports on its result and in the QA
    record. Other frame errors have no such attribute.
    """

    def __init__(self, reason, *, file=None) -> None:
        self.reason = reason
        self.file = file
        super().__init__(reason)

    def __str__(self) -> str:
        """
        Render the message from ``file`` and ``reason``.

        Recomputed on each call so it picks up a ``file`` attached after
        construction -- the common "raise here, label at the caller" pattern
        where the source file is set on the error by the caller that knows it.
        """
        return f"{self.file}: {self.reason}" if self.file is not None else self.reason


class PSFFitError(FrameError):
    """
    The fitted FWHM exceeds half the cutout's width, so no usable PSF exists.

    Notes
    -----
    On a frame with no real star image (clouds, an obstruction moving into the
    field) the Gaussian fit to the near-flat stacked cutout is unconstrained
    and can come out wider than the cutout itself. Apertures and annuli are
    sized in FWHM, so letting such a value through would size them to hundreds
    of pixels per star and exhaust memory. The frame is skipped instead.

    `calibration_sequence` raises this when the fitted FWHM exceeds
    ``fwhm_cutout_half``, half the width of the cutout the PSF is fit on.
    """


class TooFewStarsError(FrameError):
    """Too few usable stars were detected to process the frame."""


class WCSSolveError(FrameError):
    """A WCS could not be solved for the frame (twirl failed or found no match)."""


class WCSScaleError(WCSSolveError):
    """
    Every WCS solve for the frame came back at an implausible plate scale.

    twirl can return a self-consistent but geometrically wrong WCS (wrong plate
    scale). Such a solve is normally *recovered*, not dropped: the scale check
    rejects it and retries a deeper Gaia pool, which usually finds the
    correct-scale match. This error is raised only in the residual case where
    *every* pool solves out of tolerance, so the frame cannot be recovered and is
    skipped. It subclasses `WCSSolveError` so the batch loop still skips the
    frame, while staying distinguishable in logs/manifests from a genuine
    "no match".

    Parameters
    ----------
    reason : str
        Human-readable explanation of why the frame was rejected.
    file : str or pathlib.Path or None, optional
        The offending frame.
    measured_scale : float or None, optional
        The last solved plate scale in arcsec/pixel, for the QA manifest.
    """

    def __init__(self, reason, *, file=None, measured_scale=None) -> None:
        super().__init__(reason, file=file)
        self.measured_scale = measured_scale


class WCSPointingError(WCSSolveError):
    """
    Every WCS solve for the frame landed far from the frame's header pointing.

    The Gaia catalog is queried at the frame header's pointing, so a solved WCS
    whose frame center is farther than the pointing tolerance from that
    location is a mispointed (false-asterism) solve -- the catalog would barely
    overlap the frame. Like a wrong-scale solve it is normally *recovered*: the
    pointing check rejects it and retries a deeper Gaia pool. This error is
    raised only when every pool solves mispointed. It subclasses `WCSSolveError`
    so the batch loop still skips the frame, while staying distinguishable in
    logs/manifests.
    """


class FrameMetadataError(FrameError):
    """A required FITS header keyword is missing or could not be parsed."""


class ClockChangeError(FrameMetadataError):
    """A local header time falls in the hour a clock change repeats or skips."""


class NoUsableStarsError(FrameError):
    """No stars survived photometry filtering, so the frame yields no output."""


class CentroidPlaneError(FrameError):
    """
    The frame's offset plane fits its own CNN-centroided stars too poorly to use.

    Parameters
    ----------
    reason : str
        Human-readable explanation of why the frame was rejected.
    file : str or pathlib.Path or None, optional
        The offending frame.
    plane_rms : float or None, optional
        The post-clip rms of the plane fit, in pixels.
    n_fit_stars : int or None, optional
        Number of stars that defined the fit.
    """

    def __init__(self, reason, *, file=None, plane_rms=None, n_fit_stars=None) -> None:
        super().__init__(reason, file=file)
        self.plane_rms = plane_rms
        self.n_fit_stars = n_fit_stars


class StarListValidationError(FrameError):
    """
    A photometry row passed filtering but failed AAVSO starlist validation.

    `good_star_mask` mirrors the schema constraints it knows about (finite
    positive counts, in-bounds nonnegative centers, nonnegative peak), but the
    schema is a git-pinned dependency and can grow constraints the mask does
    not check. This wrapper translates the pydantic ``ValidationError`` raised
    by ``StarList.from_table`` into a `FrameError`, so a schema rejection
    costs at worst the one frame instead of aborting the whole batch.
    """


class DegenerateBayerChannelError(FrameError):
    """A Bayer channel's pixel sample was empty or had zero variance."""


class BatchPrepError(BandaidError):
    """
    The once-per-batch preparation could not be built; the run must stop.

    Raised by `prepare_batch` -- not a `FrameError`, so it is not caught by the
    per-frame loop and instead aborts the whole batch.
    """


class CatalogTruncationError(BatchPrepError):
    """
    The Gaia query hit its row limit before reaching the target magnitude limit.

    Photometry targets brighter than the instrument's
    ``photometry_faint_mag_limit`` were dropped, so the batch cannot be trusted.
    """


class GainSettingError(BandaidError):
    """
    A frame was taken at a gain setting other than its profile's; the run stops.

    Notes
    -----
    The profile's ``egain`` and ``photometry_faint_mag_limit`` hold at its
    ``gain_setting`` only, so a frame at another setting would get wrong
    uncertainties. Not a `FrameError`: the frame is not skipped, whatever
    ``fail_fast`` says.
    """


class GaiaQueryError(BandaidError):
    """
    A Gaia catalog query failed.

    `~bandaid.catalog.cached_gaia_radecs` raises it after every server in its
    fallback list has failed. The message names the servers tried; the chained
    ``__cause__`` is the last server's failure.

    Notes
    -----
    The same class reports one server's error document, with the server's
    text in the message, so the chained cause tells the failure modes apart: a
    ``GaiaQueryError`` is a server that answered with an error, a ``requests``
    exception such as ``ConnectTimeout`` or ``ReadTimeout`` is a network
    failure, and in the browser kernel a ``pyodide.ffi.JsException`` is a
    timeout or blocked (CORS) request. Earlier servers' failures are logged at
    warning level as each one is skipped.

    In the browser the message keeps only the first line of the JavaScript
    error. The per-server timeout there is a single 70 s wall-clock cap, and
    a request that passes it gives ``TimeoutError``. A refused connection, a
    request blocked for want of CORS headers and an error status sent without
    them all give the same ``NetworkError``, so the message cannot tell those
    three apart.
    """


class InstrumentDetectionError(FrameMetadataError):
    """
    A frame header did not resolve to exactly one registered instrument profile.

    Raised by `~bandaid.instruments.detect_instrument` when a
    `~bandaid.config.PhotometryConfig` carries no explicit ``instrument``:
    zero profiles matched the frame's header, or more than one did. The
    message names the header values seen and the candidate profile names
    so the fix (register the right profile, or pass ``--instrument``
    explicitly) is obvious from the error alone.

    Parameters
    ----------
    reason : str
        Human-readable explanation of the failed detection.
    file : str or pathlib.Path or None, optional
        The offending frame.
    matched : tuple of str, optional
        Names of the profiles that matched the header: empty when none did,
        two or more when the header was ambiguous.
    """

    def __init__(self, reason, *, file=None, matched=()) -> None:
        super().__init__(reason, file=file)
        self.matched = tuple(matched)

"""
Tiered, validated configuration for the photometry pipeline.

The photometry pipeline historically carried its tuning knobs as module-level
constants in :mod:`bandaid.photometry`. Those constants fall into three risk
classes that this module makes explicit:

- **Science knobs** a user legitimately sets per run -- aperture radii, the
  background annulus, the contaminant depth and the SNR floor
  (`ApertureConfig`, `SourceSelectionConfig`).
- **Centroid-drift cuts** that flag/drop measurements whose centroid wandered
  (`DriftConfig`).
- **Instrument / per-telescope** settings that depend on the pixel scale, the
  PSF, and the instrument's sensitivity, and should change only when pointing a
  different telescope at the sky -- the detection threshold, the
  morphological-opening kernel, the FWHM-fit window, the bright-neighbour
  contamination model, and the per-frame FITS-header dialect (`header_map`)
  that maps that telescope's headers onto the metadata the pipeline needs
  (`InstrumentProfile`).

The composing :class:`PhotometryConfig` bundles one of each. It is immutable
(frozen) so a batch cannot mutate its inputs mid-run, and its fields are
validated at construction so values that would silently break the pipeline are
rejected up front. The defaults reproduce the legacy constants exactly, so
existing callers that do not pass a config see no change in behaviour.

The solver-internal star counts and match tolerance (the twirl ``N_*_ALIGN``
values, ``WCS_MATCH_TOLERANCE``, ``MIN_DETECTED_STARS``, ``MIN_STARS_FOR_PAIRS``)
are deliberately *not* modelled here: mis-setting them stalls or breaks the WCS
solve, so they stay as locked module constants in :mod:`bandaid.photometry`.
"""

from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType
from typing import Annotated, Literal

from astropy.time import Time
from pydantic import (
    BaseModel,
    Field,
    computed_field,
    field_serializer,
    field_validator,
    model_validator,
)


def _default_seestar_header_map() -> dict:
    """
    Return the Seestar50 per-frame FITS-header dialect.

    Used as the ``header_map`` default for :class:`InstrumentProfile`: the
    historical hard-coded Seestar template. Imported lazily to avoid a circular
    import (``instruments`` imports this module).

    Returns
    -------
    dict
        The Seestar50 ``header_map`` (the old ``basic.json`` content).
    """
    from .instruments import default_header_map  # noqa: PLC0415

    return default_header_map()


class ApertureConfig(BaseModel, frozen=True):
    """
    Aperture photometry geometry, in units of the per-image FWHM.

    Attributes
    ----------
    radii : tuple of float
        Aperture radii in units of FWHM; each is multiplied by the image FWHM to
        get an actual aperture size. All radii must be positive.
    gap : float
        Gap, in units of FWHM, between the largest aperture and the inner edge of
        the background annulus. Must be positive.
    annulus_width : float
        Radial width of the background annulus in units of FWHM. Must be positive.

    Notes
    -----
    The background annulus is parametrised as positive *increments* outward from
    the apertures (``gap``, ``annulus_width``) rather than absolute radii. Because
    both are strictly positive, the invariant the background estimate relies on
    (``max(radii) < inner_annulus < outer_annulus``) holds by construction, so no
    cross-field validator is needed. The derived ``inner_annulus``,
    ``outer_annulus``, and ``annulus`` properties expose the resulting background
    annulus.
    """

    radii: tuple[Annotated[float, Field(gt=0)], ...] = (1.0,)
    gap: Annotated[float, Field(gt=0)] = 4.0
    annulus_width: Annotated[float, Field(gt=0)] = 3.0

    @computed_field
    @property
    def inner_annulus(self) -> float:
        """
        Inner background-annulus radius in units of FWHM.

        Returns
        -------
        float
            ``max(radii) + gap`` -- always larger than the largest aperture
            because ``gap`` is positive.
        """
        return max(self.radii) + self.gap

    @computed_field
    @property
    def outer_annulus(self) -> float:
        """
        Outer background-annulus radius in units of FWHM.

        Returns
        -------
        float
            ``inner_annulus + annulus_width`` -- always larger than the inner
            radius because ``annulus_width`` is positive.
        """
        return self.inner_annulus + self.annulus_width

    @property
    def annulus(self) -> tuple[float, float]:
        """
        Background annulus as an ``(inner, outer)`` pair, in units of FWHM.

        Returns
        -------
        tuple of float
            ``(inner_annulus, outer_annulus)``.
        """
        return (self.inner_annulus, self.outer_annulus)


class SourceSelectionConfig(BaseModel, frozen=True):
    """
    Settings selecting which catalogue stars are flagged and which reach the output.

    These knobs do not perform source *detection* (that is the instrument's
    ``thresh``/``detection_opening``). The photometry *targets* are the Gaia
    stars down to the instrument profile's ``photometry_faint_mag_limit``; the
    *contaminant* catalogue runs ``contaminant_mag_offset`` magnitudes deeper.

    Attributes
    ----------
    contaminant_mag_offset : float
        How many magnitudes deeper than the profile's
        ``photometry_faint_mag_limit`` the *contaminant* catalogue runs. Must be
        positive (and finite), which guarantees the contaminant list is always
        deeper than the target list.
    min_snr : float
        Minimum signal-to-noise ratio a star must have to reach the output (see
        `~bandaid.photometry.good_star_mask`). Must be finite and non-negative;
        ``0`` is the fully permissive floor (no star is dropped on SNR alone).
    gaia_row_limit : int
        Base maximum number of rows the Gaia query may return for an unwidened
        field. It is scaled up with the cone area when ``cone_radius_margin``
        widens the query. A query that hits the limit is checked for
        truncation: a warning when only contaminant-depth stars are lost, an
        error when target-depth stars are lost. Must be ``>= 1``.
    """

    contaminant_mag_offset: Annotated[float, Field(gt=0, allow_inf_nan=False)] = 3.0
    min_snr: Annotated[float, Field(ge=0, allow_inf_nan=False)] = 2.0
    gaia_row_limit: Annotated[int, Field(ge=1)] = 10000

    @model_validator(mode="before")
    @classmethod
    def _reject_moved_gaia_mag_limit(cls, data):
        """Reject ``gaia_mag_limit``, which moved to the instrument profile."""
        if isinstance(data, Mapping) and "gaia_mag_limit" in data:
            msg = (
                "source_selection.gaia_mag_limit has moved to the instrument "
                "profile as photometry_faint_mag_limit; delete it here, and use "
                "--photometry-faint-mag-limit to override the profile for one run"
            )
            raise ValueError(msg)
        return data


class DriftConfig(BaseModel, frozen=True):
    """
    Centroid-drift cuts applied to per-star measurements.

    Attributes
    ----------
    drift_tolerance_fwhm : float
        Maximum allowed centroid drift in units of FWHM.
    drift_cap_pix : float
        Absolute pixel cap on the allowed centroid drift.
    """

    drift_tolerance_fwhm: Annotated[float, Field(gt=0)] = 1.0
    drift_cap_pix: Annotated[float, Field(gt=0)] = 4.0


# ``model_faint_positions`` starts with pydantic's protected ``model_`` prefix.
class CentroidConfig(BaseModel, frozen=True, protected_namespaces=()):
    """
    Settings for the measured-versus-modelled position policy of the centroiding step.

    Attributes
    ----------
    model_faint_positions : bool
        Whether stars outside the CNN class take the WCS-projected catalog
        position plus a per-frame offset plane instead of a CNN centroid. On by
        default; when False every star is centroided by the CNN. When True and a
        catalog is measured, `~bandaid.photometry.prepare_image` and
        `~bandaid.photometry.process_one_image` require both the catalog's Gaia
        G and the batch's magnitude cut, and raise `ValueError` without them;
        `~bandaid.scripts.prepare_batch` supplies both.
    cnn_class_size : int
        Number of catalog targets, brightest by Gaia G inside a circle of the
        frame's area centred on the batch centre, that keep their CNN centroid.
        The Gaia G of the last of them sets the batch's magnitude cut.
    fit_n_stars : int
        Number of brightest (by Gaia G) stars surviving the edge margin on a
        frame whose CNN centroids define that frame's offset plane.
    min_fit_stars : int
        Minimum number of stars that must survive clipping for the plane to be
        used; below it the frame is centroided entirely by the CNN.
    clip_sigma : float
        Per-axis clipping threshold, in robust standard deviations (1.4826
        times the median absolute deviation), for the one clip and refit of
        the plane.

    Notes
    -----
    The plane is fitted to ``CNN - projected`` positions, so it absorbs the
    small systematic offset between the CNN's centroids and the projected
    catalog positions. It is unweighted and of first order in each axis. The
    largest rms a frame's plane may have is the instrument profile's
    ``max_plane_rms_pix``.
    """

    model_faint_positions: bool = True
    # About 25-30 stars keeps the bright target and comparison stars on their
    # own measured centroids while the fainter, noisier ones take the plane.
    cnn_class_size: Annotated[int, Field(ge=1)] = 30
    # The top 30 stars never ran short on the validation fields and the fit
    # error is flat between the top 20 and 50.
    fit_n_stars: Annotated[int, Field(ge=3)] = 30
    # A first-order plane has three coefficients per axis; twelve survivors
    # keeps the fit well-determined after clipping.
    min_fit_stars: Annotated[int, Field(ge=3)] = 12
    clip_sigma: Annotated[float, Field(gt=0, allow_inf_nan=False)] = 3.0

    @model_validator(mode="before")
    @classmethod
    def _reject_moved_max_plane_rms_pix(cls, data):
        """Reject ``max_plane_rms_pix``, which moved to the instrument profile."""
        if isinstance(data, Mapping) and "max_plane_rms_pix" in data:
            msg = (
                "centroid.max_plane_rms_pix has moved to the instrument profile "
                "as max_plane_rms_pix; delete it here and set it in the profile"
            )
            raise ValueError(msg)
        return data

    @model_validator(mode="after")
    def _fit_set_can_reach_minimum(self) -> "CentroidConfig":
        """Require a fit set at least as large as the minimum survivor count."""
        if self.fit_n_stars < self.min_fit_stars:
            msg = (
                f"fit_n_stars ({self.fit_n_stars}) must be at least "
                f"min_fit_stars ({self.min_fit_stars})"
            )
            raise ValueError(msg)
        return self


class HeaderMatchRule(BaseModel, frozen=True):
    """
    One FITS-header keyword/value rule used to auto-detect an instrument.

    A rule matches a header when ``keyword`` is present and its value, after
    stripping surrounding whitespace and casefolding, equals ``pattern``
    treated the same way. No glob or regex support is needed: the values
    involved (e.g. ``INSTRUME``) are short, stable device-identity strings.

    Attributes
    ----------
    keyword : str
        The FITS header keyword to look up (e.g. ``"INSTRUME"``).
    pattern : str
        The expected value for that keyword, compared case-insensitively
        after stripping whitespace from both sides.
    """

    keyword: str
    pattern: str

    def matches(self, header) -> bool:
        """
        Check whether ``header`` satisfies this rule.

        Parameters
        ----------
        header : astropy.io.fits.Header or collections.abc.Mapping
            The FITS header (or header-like mapping) to check.

        Returns
        -------
        bool
            True if ``keyword`` is present in ``header`` and its stripped,
            casefolded value equals the rule's stripped, casefolded
            ``pattern``; False if the keyword is absent or the value differs.

        Notes
        -----
        ``keyword`` is looked up via ``header.get(self.keyword)`` with no
        case-folding of its own: an `astropy.io.fits.Header` is
        case-insensitive on the keyword by its own ``.get``, but a plain
        `collections.abc.Mapping` is not -- ``keyword`` must match one of its
        keys exactly (the FITS convention is uppercase) for the lookup to
        find it.
        """
        value = header.get(self.keyword)
        if value is None:
            return False
        return str(value).strip().casefold() == self.pattern.strip().casefold()


class InstrumentProfile(BaseModel, frozen=True):
    """
    A named telescope: detection/FWHM/PSF settings plus its FITS-header dialect.

    ``photometry_faint_mag_limit``, ``max_plane_rms_pix`` and ``gain_setting``
    have no default and must be given. The other defaults are the Seestar50
    values, except for
    ``header_frame``, ``header_equinox``, ``header_match`` and
    ``star_flaggers``, which default to an ICRS header, no detection rule and
    no flaggers, and the WCS tolerances, which default to looser windows; the
    Seestar50's values for those are set only in its bundled profile. Change
    the tuning values only when pointing a
    different telescope at the sky; they depend on the plate scale, the PSF,
    and the instrument's sensitivity to contamination. A profile bundles the
    two halves of "what a telescope is": the detection tuning knobs *and* the
    ``header_map`` that resolves that telescope's per-frame FITS header into the
    metadata the pipeline needs. Named profiles live in
    :mod:`bandaid.instruments`; use :func:`~bandaid.instruments.load_instrument`
    to fetch a bundled one and :meth:`from_file`/:meth:`to_file` to share a
    user-tuned profile.

    Attributes
    ----------
    name : str
        The instrument's name, used as its registry key.
    photometry_faint_mag_limit : float
        The faintest Gaia G magnitude at which photometry is done at the
        telescope's recommended gain setting and exposure. Gaia stars down to it
        are the photometry targets. Must be finite.
    max_plane_rms_pix : float
        Largest post-clip rms, in pixels, of a frame's position offset plane fit
        to its own stars (see `~bandaid.config.CentroidConfig`). A frame above
        it is skipped rather than photometered. Must be positive and finite.
    gain_setting : int or None
        The camera gain setting the profile was measured at. A frame whose
        ``header_map`` ``gain_setting`` differs stops the run. ``None`` means
        the camera has no adjustable gain, and nothing is checked.
    thresh : float
        Source-detection threshold in units of the background sigma.
    detection_opening : int
        Size of the morphological-opening kernel that gates faint detections.
    fwhm_cutout_half : int
        Half-width (px) of the square cutout used to build the PSF for the FWHM
        fit.
    fwhm_n_stars : int
        Cap on how many of the brightest unsaturated detections feed the single
        FWHM fit. The fit needs only a handful of well-exposed stars; feeding
        every faint detection both slows the CNN re-centroiding and inflates the
        FWHM (the CNN mis-centroids faint sources, smearing the stacked PSF).
    contamination_tolerance : float
        Maximum fractional bright-neighbour spillover into the aperture before a
        star is flagged, relative to the target flux the aperture encloses (the
        *measured* flux). How much spillover is acceptable depends on the
        instrument's sensitivity, so it is an instrument setting rather than a
        per-run science knob.
    moffat_beta : float
        Moffat wing index used to model neighbour spillover -- a property of the
        instrument PSF.
    contamination_seeing_margin : float
        Seeing-pessimism factor for the once-per-batch bright-neighbour
        contamination flag. The flag is computed from the prep frame's FWHM
        but applied to every frame of the batch, so it is evaluated at
        ``prep-frame FWHM * contamination_seeing_margin``: pairs that would
        become contaminated as seeing softens during the night are dropped up
        front. Must be ``>= 1``; ``1.0`` evaluates the flag at exactly the
        prep frame's seeing.
    wcs_scale_tolerance : float
        Maximum fractional deviation of a solved plate scale from the
        instrument's expected pixscale before the WCS is rejected as a
        wrong-scale solve (see :func:`~bandaid.photometry.align`). It is an
        instrument setting because it is a tolerance on *this* telescope's plate
        scale. Because the window can be narrow, the profile's ``pixscale`` must
        be accurate to within it.
    wcs_pointing_tolerance : float or None
        Maximum angular separation, in degrees, between a solved frame center
        and the frame's own header pointing before the WCS is rejected as a
        mispointed solve (see :func:`~bandaid.photometry.align`). It is a fixed
        angle, distinct from ``fov_rad``, which sizes the catalog cone. ``None``
        (the default) allows one field radius (the frame half-diagonal at the
        solved scale) instead.
    header_frame : {"icrs", "fk5"}
        The coordinate frame the header ``ra``/``dec`` pointing is written in.
        ``"icrs"`` (the default) uses it as is; ``"fk5"`` converts it to ICRS
        using ``header_equinox``. Case-insensitive.
    header_equinox : str
        The equinox of an ``"fk5"`` header pointing: ``"date"`` for the equinox
        of the frame's own observation time, or an astropy epoch string such as
        ``"J2000"`` or ``"J2025.5"``. Case-insensitive. ICRS has no equinox, so
        anything but the default is rejected when ``header_frame`` is
        ``"icrs"``.
    obs_time_marks : {"start", "middle", "end"}
        The point of the exposure the header ``obs_time`` marks. ``"start"``
        (the default) is the start; for ``"middle"`` or ``"end"`` the time is
        moved back to the start by half or all of the ``exposure``, and a
        stacked frame (``stack`` above 1) is skipped.
    obs_time_zone : {"utc", "local"}
        The zone of a header ``obs_time`` that carries no UTC offset. ``"utc"``
        (the default) is UTC; ``"local"`` is the zone the observer gives as
        ``time_zone`` in the user metadata. A time that carries its own offset
        is read with that offset either way.
    cone_radius_margin : float
        Extra radius in degrees added to ``fov_rad`` for the once-per-batch Gaia
        query. It is the amount of pointing drift (between any frame and the
        prep frame) that the batch catalogue covers. ``0.0`` queries exactly
        the prep frame's field, which leaves every frame whose header pointing
        differs at all from it partly uncovered.
    solve_pool_radius_scale : float
        Fraction of ``fov_rad`` used as the radius of each frame's plate-solve
        star pool, centred on that frame's own header pointing. Must be ``> 0``.
    header_map : collections.abc.Mapping
        The per-frame FITS-header dialect for this telescope: a mapping of
        metadata key to a directive resolved by
        :func:`~bandaid.photometry.metadata_from_header` (``@KEY`` header
        lookups, ``!`` function calls, ``#key`` fallbacks, and plain literals).
        Stored as a read-only mapping so a shared/cached profile cannot be
        mutated in place; serialises back to a plain ``dict``.
    header_match : tuple of HeaderMatchRule
        FITS-header rules identifying frames from this telescope, used by
        :func:`~bandaid.instruments.detect_instrument` to auto-select a
        profile when none is given explicitly. A profile matches a frame if
        *any* rule matches (OR). Empty by default -- **including on the bare
        class default** -- because device identity must be opt-in: a user's
        custom profile that happens to share the Seestar tuning defaults must
        not accidentally claim to *be* a Seestar. Only the bundled Seestar50
        profile (``meta_json_files/Seestar50/profile.json``) carries a rule
        (``INSTRUME == "Seestar S50"``).
    star_flaggers : tuple of str
        Names of the star flaggers to run on every frame, each registered with
        :func:`~bandaid.instruments.register_star_flagger`. A star flagger is
        instrument-specific code that marks stars whose measurement the camera
        itself has spoiled; a star it flags is dropped from every filter's star
        list for that frame. Empty by default -- **including on the bare class
        default** -- for the same reason as ``header_match``: a user's custom
        profile runs no instrument code unless it names a registered flagger
        (or is registered over a profile that does with ``replace=True``
        without setting ``star_flaggers``; see
        `~bandaid.instruments.register_instrument`). The bundled Seestar50
        profile names one.

    Notes
    -----
    The Seestar writes its header RA/DEC in the equinox of the observation date
    and has no ``EQUINOX``/``RADESYS`` keyword, so the bundled profile declares
    ``header_frame="fk5"`` with ``header_equinox="date"``. The conversion to
    ICRS is ``FK5(equinox=obs time)``, which applies precession only.

    ``solve_pool_radius_scale`` is below 1 because the frame is a rectangle: a
    disk of the full field radius is about half off-frame, so a smaller disk
    puts more of the brightest pool stars actually on the frame. ``0.9`` was
    found to keep the solve rate while eliminating false solves. Because the
    pool is cut per frame, widening the batch query with ``cone_radius_margin``
    does not change which stars the plate solver sees.
    """

    name: str = "Seestar50"
    # Finiteness matters: a nan limit yields an all-False target mask.
    photometry_faint_mag_limit: Annotated[float, Field(allow_inf_nan=False)]
    max_plane_rms_pix: Annotated[float, Field(gt=0, allow_inf_nan=False)]
    gain_setting: int | None
    thresh: Annotated[float, Field(gt=0)] = 0.5
    detection_opening: Annotated[int, Field(ge=1)] = 5
    fwhm_cutout_half: Annotated[int, Field(ge=1)] = 25
    fwhm_n_stars: Annotated[int, Field(ge=1)] = 25
    contamination_tolerance: Annotated[float, Field(gt=0)] = 0.01
    moffat_beta: Annotated[float, Field(gt=0)] = 3.0
    # ge=1: a sub-unity margin would *un*-flag pairs the measured prep-frame
    # seeing already contaminates, silently shipping blended photometry.
    contamination_seeing_margin: Annotated[float, Field(ge=1.0)] = 1.25
    wcs_scale_tolerance: Annotated[float, Field(gt=0)] = 0.05
    wcs_pointing_tolerance: Annotated[float | None, Field(gt=0)] = None
    header_frame: Literal["icrs", "fk5"] = "icrs"
    header_equinox: str = "J2000"
    obs_time_marks: Literal["start", "middle", "end"] = "start"
    obs_time_zone: Literal["utc", "local"] = "utc"
    cone_radius_margin: Annotated[float, Field(ge=0)] = 0.4
    solve_pool_radius_scale: Annotated[float, Field(gt=0)] = 0.9
    header_map: Mapping = Field(
        default_factory=_default_seestar_header_map, validate_default=True
    )
    header_match: tuple[HeaderMatchRule, ...] = ()
    star_flaggers: tuple[str, ...] = ()

    def matches_header(self, header) -> bool:
        """
        Check whether ``header`` identifies this instrument.

        Parameters
        ----------
        header : astropy.io.fits.Header or collections.abc.Mapping
            The frame header (or header-like mapping) to check.

        Returns
        -------
        bool
            True if at least one of ``header_match``'s rules matches
            ``header``; False otherwise (including when ``header_match`` is
            empty).

        Notes
        -----
        True if *any* of ``header_match``'s rules match (OR) -- the single
        predicate used both by :func:`~bandaid.instruments.detect_instrument`
        and by `~bandaid.scripts.check_frame_consistency`'s batch-mixing guard,
        so the two agree on what "matches" means. A profile with an empty
        ``header_match`` (the bare-class default) never matches anything --
        device identity must be opt-in.
        """
        return any(rule.matches(header) for rule in self.header_match)

    @model_validator(mode="before")
    @classmethod
    def _reject_removed_center_offset(cls, data):
        """
        Reject the removed ``header_center_offset`` key with a migration hint.

        Parameters
        ----------
        data : object
            The raw input to validation.

        Returns
        -------
        object
            ``data``, without the ``header_center_offset`` key if it was
            ``None``.

        Raises
        ------
        ValueError
            If ``data`` is a mapping with a ``header_center_offset`` that is
            not ``None``.

        Notes
        -----
        ``None`` used to mean "center on the raw header", which is what the
        default ``header_frame="icrs"`` does, so it is dropped rather than
        rejected.
        """
        if not isinstance(data, Mapping) or "header_center_offset" not in data:
            return data
        if data["header_center_offset"] is not None:
            msg = (
                "header_center_offset has been removed; delete it and declare the "
                "header's coordinate frame with header_frame and header_equinox "
                '(header_frame="fk5", header_equinox="date" for a Seestar)'
            )
            raise ValueError(msg)
        return {k: v for k, v in data.items() if k != "header_center_offset"}

    @field_validator("header_frame", mode="before")
    @classmethod
    def _lowercase_header_frame(cls, value):
        """
        Lower-case ``header_frame`` so it is matched case-insensitively.

        Parameters
        ----------
        value : object
            The candidate frame.

        Returns
        -------
        object
            ``value`` lower-cased if it is a string, else unchanged.
        """
        return value.lower() if isinstance(value, str) else value

    @field_validator("header_equinox", mode="after")
    @classmethod
    def _check_header_equinox(cls, value):
        """
        Check that ``header_equinox`` is ``"date"`` or a J/B epoch string.

        Parameters
        ----------
        value : str
            The candidate equinox, in any case.

        Returns
        -------
        str
            ``"date"``, or the epoch string with an upper-case ``J``/``B``.

        Raises
        ------
        ValueError
            If ``value`` is neither ``"date"`` nor parseable as a Julian
            (``"J2000"``) or Besselian (``"B1950"``) epoch.
        """
        if value.lower() == "date":
            return "date"
        epoch = value.upper()
        for fmt in ("jyear_str", "byear_str"):
            try:
                Time(epoch, format=fmt)
            except ValueError:
                continue
            return epoch
        msg = (
            f'header_equinox {value!r} must be "date" or an epoch string such as '
            '"J2000", "B1950" or "J2025.5"'
        )
        raise ValueError(msg)

    @model_validator(mode="after")
    def _check_gain_setting_is_mapped(self):
        """
        Require a ``header_map`` entry for a non-null ``gain_setting``.

        Returns
        -------
        InstrumentProfile
            The validated profile.

        Raises
        ------
        ValueError
            If ``gain_setting`` is not None and ``header_map`` has no
            ``gain_setting`` key.
        """
        if self.gain_setting is not None and "gain_setting" not in self.header_map:
            msg = (
                f"gain_setting is {self.gain_setting}, so header_map must map "
                'gain_setting to the header keyword that carries it ("@KEY")'
            )
            raise ValueError(msg)
        return self

    @model_validator(mode="after")
    def _check_icrs_has_no_equinox(self):
        """
        Reject a ``header_equinox`` set alongside ``header_frame="icrs"``.

        Returns
        -------
        InstrumentProfile
            The validated profile.

        Raises
        ------
        ValueError
            If ``header_frame`` is ``"icrs"`` and ``header_equinox`` is not the
            default ``"J2000"``.

        Notes
        -----
        ICRS has no equinox, so one set here would be silently ignored and the
        header pointing left unconverted.
        """
        if self.header_frame == "icrs" and self.header_equinox != "J2000":
            msg = (
                f"header_equinox {self.header_equinox!r} is set but header_frame "
                'is "icrs", which has no equinox; set header_frame="fk5" or '
                "remove header_equinox"
            )
            raise ValueError(msg)
        return self

    @field_validator("header_map", mode="after")
    @classmethod
    def _freeze_header_map(cls, value) -> Mapping:
        """
        Make ``header_map`` structurally read-only.

        ``frozen=True`` only blocks rebinding the attribute, not mutating the
        dict it points at. The bundled profiles are cached and shared, so an
        in-place edit would leak globally; wrapping the mapping in a
        :class:`~types.MappingProxyType` makes such mutation raise. The values
        are scalars except for a per-channel ``egain`` mapping, which is
        frozen the same way (it is handed out as frame metadata, so a frame's
        caller must not be able to edit the cached profile through it).

        Parameters
        ----------
        value : Mapping
            The validated ``header_map`` contents.

        Returns
        -------
        Mapping
            A read-only view over a private copy of ``value``.
        """
        return MappingProxyType(
            {
                key: MappingProxyType(dict(item)) if isinstance(item, Mapping) else item
                for key, item in value.items()
            }
        )

    @field_serializer("header_map")
    def _serialize_header_map(self, value) -> dict:
        """
        Serialise ``header_map`` back to a plain ``dict`` for JSON output.

        Parameters
        ----------
        value : Mapping
            The read-only ``header_map`` view.

        Returns
        -------
        dict
            A plain dict so :meth:`to_file`/``model_dump_json`` round-trip.
        """
        return {
            key: dict(item) if isinstance(item, Mapping) else item
            for key, item in value.items()
        }

    @classmethod
    def from_file(cls, path) -> "InstrumentProfile":
        """
        Load a profile from a JSON file written by :meth:`to_file`.

        Parameters
        ----------
        path : str or pathlib.Path
            Path to a JSON file holding a serialised profile.

        Returns
        -------
        InstrumentProfile
            The validated profile.
        """
        return cls.model_validate_json(Path(path).read_text())

    def to_file(self, path) -> None:
        """
        Serialise this profile to a JSON file readable by :meth:`from_file`.

        Parameters
        ----------
        path : str or pathlib.Path
            Destination path for the serialised profile.
        """
        Path(path).write_text(self.model_dump_json(indent=2))


class PhotometryConfig(BaseModel, frozen=True):
    """
    The full, immutable photometry configuration carried once per batch.

    Bundles the four sub-configs so the pipeline threads a single object rather
    than a long tail of keyword arguments. The defaults reproduce the legacy
    module constants exactly.

    Attributes
    ----------
    apertures : ApertureConfig
        Aperture/annulus geometry.
    source_selection : SourceSelectionConfig
        The contaminant depth, SNR floor and Gaia row limit.
    drift : DriftConfig
        Centroid-drift cuts.
    centroid : CentroidConfig
        The measured-versus-modelled position policy of the centroiding step.
    edge_margin_px : float
        Catalog stars whose projected position lies within this many pixels of
        a frame edge, or off the frame, are not measured. Must be positive and
        finite. The rule applies to every input position, including forced
        targets (see `~bandaid.photometry.prepare_image`).
    instrument : InstrumentProfile or None
        The named telescope: detection, FWHM, PSF, and contamination settings
        plus the per-frame FITS-header dialect. ``None`` (the default) means
        "resolve from the frame header": the first place a header is in hand
        (`~bandaid.scripts.prepare_batch` or `~bandaid.photometry.prepare_image`)
        calls `~bandaid.instruments.detect_instrument` and carries the resolved
        profile forward. Pass an explicit `InstrumentProfile` (e.g. via
        `~bandaid.instruments.load_instrument`) to bypass auto-detection.
    instrument_star_flags : bool
        Whether to run the instrument's star flaggers (its
        ``star_flaggers``), which drop stars the camera has spoiled from
        every filter's star list. Default True. False leaves the ``.star``
        output and the photometry tables identical to those of a profile that
        names no flagger.
    """

    apertures: ApertureConfig = Field(default_factory=ApertureConfig)
    source_selection: SourceSelectionConfig = Field(
        default_factory=SourceSelectionConfig
    )
    drift: DriftConfig = Field(default_factory=DriftConfig)
    centroid: CentroidConfig = Field(default_factory=CentroidConfig)
    edge_margin_px: Annotated[float, Field(gt=0, allow_inf_nan=False)] = 10.0
    instrument: InstrumentProfile | None = None
    instrument_star_flags: bool = True

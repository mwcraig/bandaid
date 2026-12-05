"""
Unit tests for the tiered photometry configuration in :mod:`bandaid.config`.

The configuration object groups the user-settable photometry knobs (aperture
geometry, source-selection magnitude limits, centroid-drift cuts, and the
per-telescope detection/PSF settings) into one immutable, validated bundle. These
tests pin two things: the defaults reproduce the legacy module-level constants
exactly (so swapping the constants for the config changes no behaviour), and the
validators reject the values that would silently break the pipeline.
"""

import json

import numpy as np
import pytest
from _helpers import SEESTAR_RULE, make_profile
from pydantic import ValidationError

from bandaid.config import (
    ApertureConfig,
    CentroidConfig,
    DriftConfig,
    HeaderMatchRule,
    InstrumentProfile,
    PhotometryConfig,
    SourceSelectionConfig,
)

# Legacy module-level constants the config defaults must reproduce. Pinned as
# explicit literals (rather than read back off the config-derived photometry.*
# constants) so these tests actually catch an accidental default change.
EXPECTED_CONTAMINANT_OFFSET = 3
EXPECTED_RADII = (1.0,)
EXPECTED_GAP = 4.0
EXPECTED_ANNULUS_WIDTH = 3.0
EXPECTED_ANNULUS = (5.0, 8.0)
EXPECTED_DRIFT_TOLERANCE_FWHM = 1.0
EXPECTED_DRIFT_CAP_PIX = 4.0
EXPECTED_CONTAMINATION_TOLERANCE = 0.01
EXPECTED_MOFFAT_BETA = 3.0
EXPECTED_CONTAMINATION_SEEING_MARGIN = 1.25
EXPECTED_THRESH = 0.5
EXPECTED_DETECTION_OPENING = 5
EXPECTED_FWHM_CUTOUT_HALF = 25
EXPECTED_FWHM_N_STARS = 25
EXPECTED_WCS_SCALE_TOLERANCE = 0.05
# Not a legacy constant: the "SNR >= 2" floor did not previously exist anywhere
# in bandaid (issue #101). 2.0 is a new, deliberate default, pinned here so an
# accidental change to it is caught.
EXPECTED_MIN_SNR = 2.0


EXPECTED_GAIA_ROW_LIMIT = 10000

# Not a legacy constant: the edge-margin cut is new. 10 px covers the
# centroiding CNN's 15x15 fill-padded cutout (half-size 7 px).
EXPECTED_EDGE_MARGIN_PX = 10.0

# Centroid policy settings: a new section, so there is no legacy constant.
EXPECTED_CNN_CLASS_SIZE = 30
EXPECTED_FIT_N_STARS = 30
EXPECTED_MIN_FIT_STARS = 12
EXPECTED_CLIP_SIGMA = 3.0


class TestDefaultsMatchLegacyConstants:
    """A default config reproduces the current module-level constants."""

    def test_apertures(self):
        """Aperture radii/gap/width default to the legacy literal values."""
        cfg = ApertureConfig()
        np.testing.assert_array_equal(cfg.radii, EXPECTED_RADII)
        assert cfg.gap == EXPECTED_GAP
        assert cfg.annulus_width == EXPECTED_ANNULUS_WIDTH
        # The derived annulus reproduces the legacy (inner, outer) pair exactly.
        assert tuple(cfg.annulus) == EXPECTED_ANNULUS

    def test_source_selection(self):
        """The contaminant offset defaults to 3 and the SNR floor to 2."""
        cfg = SourceSelectionConfig()
        assert cfg.contaminant_mag_offset == EXPECTED_CONTAMINANT_OFFSET
        assert cfg.min_snr == EXPECTED_MIN_SNR
        assert cfg.gaia_row_limit == EXPECTED_GAIA_ROW_LIMIT

    def test_drift(self):
        """Centroid-drift cuts default to the legacy literal values."""
        cfg = DriftConfig()
        assert cfg.drift_tolerance_fwhm == EXPECTED_DRIFT_TOLERANCE_FWHM
        assert cfg.drift_cap_pix == EXPECTED_DRIFT_CAP_PIX

    def test_centroid(self):
        """The centroid policy defaults to on, with the validated plane-fit settings."""
        cfg = CentroidConfig()
        assert cfg.model_faint_positions is True
        assert cfg.cnn_class_size == EXPECTED_CNN_CLASS_SIZE
        assert cfg.fit_n_stars == EXPECTED_FIT_N_STARS
        assert cfg.min_fit_stars == EXPECTED_MIN_FIT_STARS
        assert cfg.clip_sigma == EXPECTED_CLIP_SIGMA

    def test_instrument(self):
        """Detection/FWHM/PSF settings default to the legacy literal values."""
        cfg = make_profile()
        assert cfg.thresh == EXPECTED_THRESH
        assert cfg.detection_opening == EXPECTED_DETECTION_OPENING
        assert cfg.fwhm_cutout_half == EXPECTED_FWHM_CUTOUT_HALF
        assert cfg.fwhm_n_stars == EXPECTED_FWHM_N_STARS
        assert cfg.contamination_tolerance == EXPECTED_CONTAMINATION_TOLERANCE
        assert cfg.moffat_beta == EXPECTED_MOFFAT_BETA
        assert cfg.contamination_seeing_margin == EXPECTED_CONTAMINATION_SEEING_MARGIN
        assert cfg.wcs_scale_tolerance == EXPECTED_WCS_SCALE_TOLERANCE
        assert cfg.wcs_pointing_tolerance is None

    def test_instrument_time_is_the_utc_exposure_start(self):
        """By default the header time is the UTC start of the exposure."""
        cfg = make_profile()
        assert (cfg.obs_time_marks, cfg.obs_time_zone) == ("start", "utc")

    def test_instrument_carries_seestar_header_map(self):
        """A bare profile defaults to the Seestar50 name and header dialect."""
        cfg = make_profile()
        assert cfg.name == "Seestar50"
        # The header_map is the per-frame FITS dialect (the old basic.json).
        assert cfg.header_map["obs_time"] == "@DATE-OBS"
        assert "egain" in cfg.header_map

    def test_instrument_header_match_defaults_to_empty(self):
        """
        A bare profile carries no header-match rules.

        Device identity must be opt-in: a bare profile shares the Seestar
        *tuning* defaults, but must not accidentally claim to *be* a Seestar
        for auto-detection purposes. Only the bundled Seestar50 profile (loaded
        from ``profile.json``) carries a rule.
        """
        cfg = make_profile()
        assert cfg.header_match == ()

    def test_matches_header_true_when_any_rule_matches(self):
        """``matches_header`` is True when at least one rule matches (OR)."""
        cfg = make_profile(
            name="TwoRules",
            header_match=(
                SEESTAR_RULE,
                HeaderMatchRule(keyword="TELESCOP", pattern="OtherScope"),
            ),
        )
        assert cfg.matches_header({"TELESCOP": "OtherScope"}) is True

    def test_matches_header_false_when_no_rule_matches(self):
        """``matches_header`` is False when every rule fails to match."""
        cfg = make_profile(
            name="OneRule",
            header_match=(SEESTAR_RULE,),
        )
        assert cfg.matches_header({"INSTRUME": "Some Other Scope"}) is False

    def test_matches_header_false_for_empty_header_match(self):
        """A profile with no rules never matches (device identity is opt-in)."""
        cfg = make_profile()
        assert cfg.matches_header({"INSTRUME": "Seestar S50"}) is False

    def test_photometry_config_composes_defaults(self):
        """PhotometryConfig nests one of each sub-config, instrument unresolved."""
        cfg = PhotometryConfig()
        assert isinstance(cfg.apertures, ApertureConfig)
        assert isinstance(cfg.source_selection, SourceSelectionConfig)
        assert isinstance(cfg.drift, DriftConfig)
        assert isinstance(cfg.centroid, CentroidConfig)
        # None means "resolve from the frame header" -- see detect_instrument.
        assert cfg.instrument is None

    def test_edge_margin(self):
        """The edge margin defaults to 10 px."""
        assert PhotometryConfig().edge_margin_px == EXPECTED_EDGE_MARGIN_PX

    def test_instrument_star_flaggers_default_to_empty(self):
        """
        A bare profile names no star flaggers.

        Instrument-specific star flags are opt-in like ``header_match``: a
        bare or user-built profile runs no instrument code.
        """
        assert make_profile().star_flaggers == ()

    def test_instrument_star_flags_enabled_by_default(self):
        """The instrument star flags are on unless switched off."""
        assert PhotometryConfig().instrument_star_flags is True


class TestImmutability:
    """The config is frozen so a batch cannot mutate its inputs mid-run."""

    def test_cannot_mutate(self):
        """Assigning to a field on a constructed config raises."""
        cfg = PhotometryConfig(instrument=make_profile())
        with pytest.raises(ValidationError):
            cfg.instrument.detection_opening = 7

    def test_cannot_mutate_header_map(self):
        """
        In-place mutation of ``header_map`` raises.

        ``frozen=True`` blocks rebinding the attribute but not mutating the dict
        it points at; a user editing a shared/cached profile's ``header_map``
        would otherwise leak across every later use, so the mapping itself is
        structurally read-only.
        """
        cfg = make_profile()
        with pytest.raises(TypeError):
            cfg.header_map["obs_time"] = "@NOPE"

    def test_cannot_mutate_a_per_channel_egain(self):
        """A per-channel ``egain`` mapping inside ``header_map`` is read-only too."""
        egain = {"TR": 0.046, "TG": 0.075, "TB": 0.075}
        cfg = make_profile(header_map={**make_profile().header_map, "egain": egain})

        with pytest.raises(TypeError):
            cfg.header_map["egain"]["TR"] = 9.0
        # The caller's own dict was copied, not captured.
        assert egain == {"TR": 0.046, "TG": 0.075, "TB": 0.075}

    def test_per_channel_egain_round_trips_through_json(self):
        """A frozen per-channel ``egain`` still serialises to plain JSON and back."""
        egain = {"TR": 0.046, "TG": 0.075, "TB": 0.075}
        cfg = make_profile(header_map={**make_profile().header_map, "egain": egain})

        dumped = cfg.model_dump_json()
        assert json.loads(dumped)["header_map"]["egain"] == egain
        assert InstrumentProfile.model_validate_json(dumped) == cfg


class TestValidators:
    """Validators reject the values that would break the pipeline."""

    @pytest.mark.parametrize("gap", [0, -1])
    def test_non_positive_gap_rejected(self, gap):
        """A zero or negative gap is rejected at construction."""
        with pytest.raises(ValidationError):
            ApertureConfig(gap=gap)

    @pytest.mark.parametrize("annulus_width", [0, -1])
    def test_non_positive_annulus_width_rejected(self, annulus_width):
        """A zero or negative annulus width is rejected at construction."""
        with pytest.raises(ValidationError):
            ApertureConfig(annulus_width=annulus_width)

    def test_annulus_geometry_is_structural(self):
        """The annulus sits strictly outside the largest aperture by construction."""
        # gap and annulus_width are positive *increments*, so for any valid config
        # max(radii) < inner_annulus < outer_annulus holds without a validator.
        cfg = ApertureConfig(radii=(2.0, 4.0), gap=1.5, annulus_width=2.0)
        assert cfg.inner_annulus == max(cfg.radii) + cfg.gap
        assert cfg.outer_annulus == cfg.inner_annulus + cfg.annulus_width
        assert max(cfg.radii) < cfg.inner_annulus < cfg.outer_annulus
        assert tuple(cfg.annulus) == (cfg.inner_annulus, cfg.outer_annulus)

    @pytest.mark.parametrize("radius", [-1.0, 0.0])
    def test_non_positive_radius_rejected(self, radius):
        """A zero or negative aperture radius is rejected at construction."""
        with pytest.raises(ValidationError):
            ApertureConfig(radii=[radius])

    @pytest.mark.parametrize("n_stars", [0, -1])
    def test_non_positive_fwhm_n_stars_rejected(self, n_stars):
        """A zero or negative FWHM star cap is rejected at construction."""
        with pytest.raises(ValidationError):
            make_profile(fwhm_n_stars=n_stars)

    @pytest.mark.parametrize("tolerance", [0.0, -0.05])
    def test_non_positive_wcs_scale_tolerance_rejected(self, tolerance):
        """A zero or negative WCS plate-scale tolerance is rejected."""
        with pytest.raises(ValidationError):
            make_profile(wcs_scale_tolerance=tolerance)

    @pytest.mark.parametrize("tolerance", [0.0, -0.25])
    def test_non_positive_wcs_pointing_tolerance_rejected(self, tolerance):
        """A zero or negative WCS pointing tolerance is rejected."""
        with pytest.raises(ValidationError):
            make_profile(wcs_pointing_tolerance=tolerance)

    @pytest.mark.parametrize("scale", [0.0, -0.9])
    def test_non_positive_solve_pool_radius_scale_rejected(self, scale):
        """A zero or negative solve-pool radius scale is rejected."""
        with pytest.raises(ValidationError):
            make_profile(solve_pool_radius_scale=scale)

    @pytest.mark.parametrize("scale", [0.5, 1.0])
    def test_positive_solve_pool_radius_scale_accepted(self, scale):
        """Positive solve-pool radius scales are accepted."""
        profile = make_profile(solve_pool_radius_scale=scale)
        assert profile.solve_pool_radius_scale == scale

    @pytest.mark.parametrize("limit", [0, -1])
    def test_non_positive_gaia_row_limit_rejected(self, limit):
        """A zero or negative Gaia row limit is rejected."""
        with pytest.raises(ValidationError):
            SourceSelectionConfig(gaia_row_limit=limit)

    def test_minimal_gaia_row_limit_accepted(self):
        """A Gaia row limit of 1 is the smallest accepted value."""
        assert SourceSelectionConfig(gaia_row_limit=1).gaia_row_limit == 1

    @pytest.mark.parametrize("margin", [0.99, 0.0, -1.0])
    def test_sub_unity_seeing_margin_rejected(self, margin):
        """
        A seeing margin below 1 is rejected at construction.

        The margin pads the first frame's FWHM before the once-per-batch
        contamination flagging; a value below 1 would *un*-flag pairs that the
        measured seeing already contaminates, so it is rejected up front.
        """
        with pytest.raises(ValidationError, match="contamination_seeing_margin"):
            make_profile(contamination_seeing_margin=margin)

    @pytest.mark.parametrize("equinox", ["date", "J2000", "B1950", "J2025.5"])
    def test_valid_header_equinox_accepted(self, equinox):
        """``"date"`` and astropy J/B epoch strings are valid header equinoxes."""
        profile = make_profile(header_frame="fk5", header_equinox=equinox)
        assert profile.header_equinox == equinox

    @pytest.mark.parametrize(
        ("equinox", "stored"),
        [
            ("Date", "date"),
            ("DATE", "date"),
            ("j2000", "J2000"),
            ("b1950", "B1950"),
            ("j2025.5", "J2025.5"),
        ],
    )
    def test_header_equinox_is_case_insensitive(self, equinox, stored):
        """Any casing is accepted and stored in one canonical form."""
        profile = make_profile(header_frame="fk5", header_equinox=equinox)
        assert profile.header_equinox == stored

    @pytest.mark.parametrize("equinox", ["now", "2000", "junk", "2025-01-01"])
    def test_invalid_header_equinox_rejected(self, equinox):
        """Anything that is neither ``"date"`` nor a J/B epoch string is rejected."""
        with pytest.raises(ValidationError, match="header_equinox"):
            make_profile(header_frame="fk5", header_equinox=equinox)

    def test_unknown_header_frame_rejected(self):
        """Only ``"icrs"`` and ``"fk5"`` are accepted header frames."""
        with pytest.raises(ValidationError, match="header_frame"):
            make_profile(header_frame="galactic")

    @pytest.mark.parametrize(
        ("frame", "stored"), [("FK5", "fk5"), ("Fk5", "fk5"), ("ICRS", "icrs")]
    )
    def test_header_frame_is_case_insensitive(self, frame, stored):
        """A frame copied from a FITS ``RADESYS`` card (upper case) is accepted."""
        assert make_profile(header_frame=frame).header_frame == stored

    @pytest.mark.parametrize("equinox", ["date", "B1950", "J2025.5", "Date"])
    def test_icrs_header_frame_rejects_an_equinox(self, equinox):
        """
        An equinox on an ICRS header is an error rather than silently ignored.

        ICRS has no equinox, so setting one means the frame was left at its
        default by mistake and the pointing would go unconverted.
        """
        with pytest.raises(ValidationError, match="header_frame"):
            make_profile(header_frame="icrs", header_equinox=equinox)
        with pytest.raises(ValidationError, match="header_frame"):
            make_profile(header_equinox=equinox)

    @pytest.mark.parametrize("equinox", ["J2000", "j2000"])
    def test_icrs_header_frame_accepts_the_default_equinox(self, equinox):
        """The default ``"J2000"`` equinox is accepted alongside ``"icrs"``."""
        profile = make_profile(header_frame="icrs", header_equinox=equinox)
        assert (profile.header_frame, profile.header_equinox) == ("icrs", "J2000")

    def test_removed_header_center_offset_rejected(self):
        """The removed ``header_center_offset`` key is a hard error with a hint."""
        with pytest.raises(ValidationError) as excinfo:
            make_profile(header_center_offset=[-0.32, 0.15])
        assert "header_frame" in str(excinfo.value)
        assert "header_equinox" in str(excinfo.value)
        with pytest.raises(ValidationError, match="header_frame"):
            InstrumentProfile.model_validate({"header_center_offset": [-0.32, 0.15]})

    def test_null_header_center_offset_is_dropped(self):
        """
        A ``null`` ``header_center_offset`` loads as an ICRS header.

        Profiles written for a non-Seestar telescope were told to set the key
        to ``null`` to center on the raw header, which is what ``"icrs"`` means.
        """
        data = {
            "name": "Other",
            "photometry_faint_mag_limit": 15.0,
            "max_plane_rms_pix": 1.0,
            "gain_setting": None,
            "header_center_offset": None,
        }
        original = dict(data)

        profile = InstrumentProfile.model_validate(data)

        assert (profile.header_frame, profile.header_equinox) == ("icrs", "J2000")
        # The caller's mapping is left as it was.
        assert data == original
        assert make_profile(header_center_offset=None).header_frame == "icrs"

    def test_non_positive_contaminant_offset_rejected(self):
        """A zero or negative contaminant offset is rejected."""
        with pytest.raises(ValidationError):
            SourceSelectionConfig(contaminant_mag_offset=0)

    def test_non_finite_contaminant_offset_rejected(self):
        """A non-finite contaminant offset is rejected with a clear message."""
        with pytest.raises(ValidationError, match="contaminant_mag_offset"):
            SourceSelectionConfig(contaminant_mag_offset=float("inf"))

    @pytest.mark.parametrize(
        "field", ["photometry_faint_mag_limit", "max_plane_rms_pix", "gain_setting"]
    )
    def test_profile_field_is_required(self, field):
        """A profile must state its faint limit, plane-rms limit and gain setting."""
        fields = {
            "photometry_faint_mag_limit": 15.0,
            "max_plane_rms_pix": 1.0,
            "gain_setting": None,
        }
        del fields[field]
        with pytest.raises(ValidationError, match=field):
            InstrumentProfile(**fields)

    def test_gain_setting_needs_a_header_map_entry(self):
        """A profile with a gain setting must map the header keyword that carries it."""
        with pytest.raises(ValidationError, match="gain_setting"):
            make_profile(gain_setting=80, header_map={"egain": 1.0})

    @pytest.mark.parametrize(
        ("section", "key", "names"),
        [
            (
                "source_selection",
                "gaia_mag_limit",
                ("photometry_faint_mag_limit", "--photometry-faint-mag-limit"),
            ),
            ("centroid", "max_plane_rms_pix", ("max_plane_rms_pix", "profile")),
        ],
    )
    def test_removed_config_key_names_its_new_home(self, section, key, names):
        """A config file that still sets a moved key fails, naming where it went."""
        with pytest.raises(ValidationError) as excinfo:
            PhotometryConfig.model_validate({section: {key: 15.0}})
        for name in names:
            assert name in str(excinfo.value)

    @pytest.mark.parametrize("edge_margin_px", [0.0, -1.0, float("nan")])
    def test_non_positive_edge_margin_rejected(self, edge_margin_px):
        """An edge margin that is not a positive number of pixels is rejected."""
        with pytest.raises(ValidationError):
            PhotometryConfig(edge_margin_px=edge_margin_px)

    def test_negative_drift_cap_rejected(self):
        """A negative pixel cap on centroid drift is rejected."""
        with pytest.raises(ValidationError):
            DriftConfig(drift_cap_pix=-1.0)

    @pytest.mark.parametrize("min_fit_stars", [0, 1, 2])
    def test_too_few_min_fit_stars_rejected(self, min_fit_stars):
        """A plane has three parameters, so fewer than three fit stars is rejected."""
        with pytest.raises(ValidationError):
            CentroidConfig(min_fit_stars=min_fit_stars)

    def test_fit_set_smaller_than_minimum_rejected(self):
        """A fit set that cannot reach the minimum surviving count is rejected."""
        with pytest.raises(ValidationError, match="fit_n_stars"):
            CentroidConfig(fit_n_stars=10, min_fit_stars=12)

    @pytest.mark.parametrize("cnn_class_size", [0, -1])
    def test_empty_cnn_class_rejected(self, cnn_class_size):
        """A CNN class with no members is rejected."""
        with pytest.raises(ValidationError):
            CentroidConfig(cnn_class_size=cnn_class_size)

    @pytest.mark.parametrize("clip_sigma", [0.0, -3.0, float("nan")])
    def test_non_positive_clip_sigma_rejected(self, clip_sigma):
        """A non-positive or non-finite clipping threshold is rejected."""
        with pytest.raises(ValidationError):
            CentroidConfig(clip_sigma=clip_sigma)

    @pytest.mark.parametrize(
        "max_plane_rms_pix", [0.0, -1.0, float("nan"), float("inf")]
    )
    def test_non_positive_or_non_finite_max_plane_rms_rejected(self, max_plane_rms_pix):
        """A plane-rms limit that is not a positive finite number is rejected."""
        with pytest.raises(ValidationError, match="max_plane_rms_pix"):
            make_profile(max_plane_rms_pix=max_plane_rms_pix)

    def test_non_finite_min_snr_rejected(self):
        """A non-finite minimum SNR floor is rejected with a clear message."""
        with pytest.raises(ValidationError, match="min_snr"):
            SourceSelectionConfig(min_snr=float("inf"))

    def test_negative_min_snr_rejected(self):
        """A negative minimum SNR floor is rejected; 0 is the permissive floor."""
        with pytest.raises(ValidationError, match="min_snr"):
            SourceSelectionConfig(min_snr=-1.0)


class TestOverrides:
    """Non-default values round-trip through construction."""

    def test_instrument_defaults_to_none(self):
        """
        A bare ``PhotometryConfig()`` carries ``instrument=None``.

        ``None`` means "resolve from the frame header" for both the CLI and
        the Python API: there is no code outside this repo to preserve, so a
        bare config no longer hard-defaults to Seestar50.
        """
        assert PhotometryConfig().instrument is None

    def test_instrument_override(self):
        """A custom detection opening is preserved on the nested config."""
        opening = 7
        cfg = PhotometryConfig(instrument=make_profile(detection_opening=opening))
        assert cfg.instrument.detection_opening == opening

    def test_aperture_override(self):
        """Custom aperture geometry is preserved and drives the derived annulus."""
        radii, gap, annulus_width = (1.0,), 5.0, 4.0
        cfg = PhotometryConfig(
            apertures=ApertureConfig(radii=radii, gap=gap, annulus_width=annulus_width)
        )
        assert tuple(cfg.apertures.radii) == radii
        assert cfg.apertures.gap == gap
        assert cfg.apertures.annulus_width == annulus_width
        # inner = max(radii) + gap = 6.0; outer = inner + annulus_width = 10.0.
        assert tuple(cfg.apertures.annulus) == (
            max(radii) + gap,
            max(radii) + gap + annulus_width,
        )

    def test_edge_margin_override(self):
        """A custom edge margin is preserved."""
        margin = 4.5
        assert PhotometryConfig(edge_margin_px=margin).edge_margin_px == margin

    def test_centroid_override(self):
        """A custom class size and the off switch are preserved."""
        class_size = 20
        cfg = PhotometryConfig(
            centroid=CentroidConfig(
                model_faint_positions=False, cnn_class_size=class_size
            )
        )
        assert cfg.centroid.model_faint_positions is False
        assert cfg.centroid.cnn_class_size == class_size

    def test_source_selection_override(self):
        """A custom min_snr is preserved on the nested config."""
        min_snr = 5.0
        cfg = PhotometryConfig(source_selection=SourceSelectionConfig(min_snr=min_snr))
        assert cfg.source_selection.min_snr == min_snr

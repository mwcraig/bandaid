"""Unit tests for header/metadata parsing, airmass, good-star mask, and starlist."""

import logging
import warnings

import astropy.units as u
import numpy as np
import pytest
from _helpers import SEESTAR_EGAIN, _seestar_header, make_profile
from aavso_starlist_schema import StarItem
from astropy.coordinates import AltAz, EarthLocation, SkyCoord
from astropy.io import fits
from astropy.table import Table
from astropy.time import Time
from astropy.utils import iers

from bandaid import _version
from bandaid.config import SourceSelectionConfig
from bandaid.exceptions import (
    ClockChangeError,
    FrameMetadataError,
    InstrumentDetectionError,
    NoUsableStarsError,
    StarListValidationError,
)
from bandaid.instruments import load_instrument
from bandaid.photometry import (
    MIN_SNR,
    _airmass_from_metadata,
    _channel_egain,
    eloy_to_starlist,
    good_star_mask,
    metadata_from_header,
)


class TestAirmassFromMetadata:
    """Airmass comes from the resolved metadata, derived when absent (#29, #59)."""

    @staticmethod
    def _metadata(**overrides: object) -> dict:
        """Resolved-metadata dict carrying the keys airmass derivation needs."""
        metadata = {
            "airmass": None,
            "site_lat": 40.0,
            "site_lon": -105.0,
            "site_elev": None,
            "ra": 10.0,
            "dec": 20.0,
            "obs_time": "2024-06-01T07:00:00",
        }
        metadata.update(overrides)
        return metadata

    def test_uses_resolved_airmass_when_present(self):
        """
        A resolved ``airmass`` value is returned verbatim, pointing ignored.

        Also covers the Seestar-header identity: a header AIRMASS resolves through
        metadata_from_header and still short-circuits the derivation.
        """
        assert _airmass_from_metadata(self._metadata(airmass=1.37)) == pytest.approx(
            1.37
        )
        header = _seestar_header()
        header["AIRMASS"] = 1.37
        assert _airmass_from_metadata(metadata_from_header(header)) == pytest.approx(
            1.37
        )

    @staticmethod
    def _pointing_at_altitude(alt_deg, obstime="2024-06-01T07:00:00") -> tuple:
        """RA/Dec (deg) that put the field at ``alt_deg`` altitude for the site."""
        location = EarthLocation(lat=40.0 * u.deg, lon=-105.0 * u.deg, height=0.0 * u.m)
        target = SkyCoord(
            AltAz(
                alt=alt_deg * u.deg,
                az=0.0 * u.deg,
                obstime=obstime,
                location=location,
            )
        ).icrs
        return target.ra.degree, target.dec.degree

    def _metadata_pointing_at_altitude(self, alt_deg):
        """Build metadata whose ra/dec put the field at ``alt_deg`` altitude."""
        ra, dec = self._pointing_at_altitude(alt_deg)
        return self._metadata(ra=ra, dec=dec)

    @staticmethod
    def _kasten_young(alt_deg) -> float:
        """Kasten & Young (1989) relative optical airmass for a given altitude."""
        return 1.0 / (
            np.sin(np.deg2rad(alt_deg)) + 0.50572 * (alt_deg + 6.07995) ** -1.6364
        )

    def test_derives_from_pointing_when_absent(self):
        """
        With no airmass, derive it from the ra/dec/site/obs_time metadata.

        Also covers the Seestar-header identity: raw-header keys resolve through
        metadata_from_header to the same derived airmass.
        """
        # Point ~1 deg from the zenith: a finite, physical (~1) airmass where
        # Kasten-Young and sec(z) coincide.
        metadata = self._metadata_pointing_at_altitude(89.0)

        airmass = _airmass_from_metadata(metadata)

        assert np.isfinite(airmass)
        assert airmass == pytest.approx(self._kasten_young(89.0), rel=1e-6)

        ra, dec = self._pointing_at_altitude(89.0)
        header = _seestar_header()
        header["RA"] = ra
        header["DEC"] = dec
        header["SITELAT"] = 40.0
        header["SITELONG"] = -105.0
        header["SITEELEV"] = 0.0
        header["DATE-OBS"] = "2024-06-01T07:00:00"
        header_airmass = _airmass_from_metadata(metadata_from_header(header))
        assert header_airmass == pytest.approx(self._kasten_young(89.0), rel=1e-6)

    @pytest.fixture
    def _fresh_iers_table(self, mocker):
        """Drop the cached IERS tables for the test and restore them afterwards."""
        mocker.patch.object(iers.IERS_Auto, "iers_table", None)
        mocker.patch.object(iers.earth_orientation_table, "_value", None)

    @pytest.mark.usefixtures("_fresh_iers_table")
    def test_derivation_makes_no_iers_download(self, mocker):
        """Deriving airmass never attempts an IERS download, whatever the config."""
        # Building the metadata runs its own transform, which loads the tables.
        metadata = self._metadata_pointing_at_altitude(89.0)
        iers.IERS_Auto.close()
        mocker.patch.object(iers.earth_orientation_table, "_value", None)
        download = mocker.patch.object(
            iers.iers, "download_file", side_effect=OSError("no network in tests")
        )

        # The session fixture turns auto_download off; put astropy's default back
        # so only the code under test can keep downloads from being attempted.
        with iers.conf.set_temp("auto_download", value=True), warnings.catch_warnings():
            warnings.simplefilter("ignore", iers.IERSWarning)
            airmass = _airmass_from_metadata(metadata)

        assert np.isfinite(airmass)
        download.assert_not_called()

    @pytest.mark.usefixtures("_fresh_iers_table")
    def test_recent_frame_with_stale_predictions_is_finite(self, mocker):
        """A frame in the bundled predictive region still gets an airmass."""
        obs_time = "2026-10-05T07:00:00"
        # The helper's own transform needs the same allowance the code under test has.
        with iers.conf.set_temp("auto_max_age", value=None):
            ra, dec = self._pointing_at_altitude(89.0, obstime=obs_time)
        # Pretend the bundled predictions are stale, whatever data is installed.
        mocker.patch.object(
            iers.IERS_Auto,
            "time_now",
            new_callable=mocker.PropertyMock,
            return_value=Time("2027-01-01"),
        )

        airmass = _airmass_from_metadata(
            self._metadata(obs_time=obs_time, ra=ra, dec=dec)
        )

        assert np.isfinite(airmass)

    def test_below_horizon_returns_nan_and_warns_about_site(self, caplog):
        """
        A field below the horizon gives NaN and one log message, no numpy warning.

        Swapped or wrong site coordinates put the target far below the horizon,
        where the Kasten-Young term is undefined; the log message names the
        likely cause instead of surfacing numpy's raw "invalid value" warning.
        """
        metadata = self._metadata_pointing_at_altitude(-20.0)

        with caplog.at_level(logging.WARNING, logger="bandaid.photometry"):
            airmass = _airmass_from_metadata(metadata)

        assert np.isnan(airmass)
        messages = [
            r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING
        ]
        assert len(messages) == 1
        assert "site_lat" in messages[0]
        assert "site_lon" in messages[0]

    def test_header_map_renames_resolve(self):
        """A dialect with renamed site/pointing/time keywords derives airmass (#59)."""
        # None of the Seestar keyword names appear in this header; only the
        # header_map knows where the values live.
        custom_map = {
            "obs_time": "@DATE-LOC",
            "site_lat": "@OBSLAT",
            "site_lon": "@OBSLON",
            "site_elev": "@OBSELEV",
            "ra": "@OBJCTRA",
            "dec": "@OBJCTDEC",
            "egain": 1.0,
        }
        profile = make_profile(name="Renamed", header_map=custom_map)
        ra, dec = self._pointing_at_altitude(89.0)
        header = fits.Header()
        header["NAXIS1"] = 50
        header["NAXIS2"] = 50
        header["DATE-LOC"] = "2024-06-01T07:00:00"
        header["OBSLAT"] = 40.0
        header["OBSLON"] = -105.0
        header["OBSELEV"] = 0.0
        header["OBJCTRA"] = ra
        header["OBJCTDEC"] = dec

        metadata = metadata_from_header(header, profile=profile)
        airmass = _airmass_from_metadata(metadata)

        assert airmass == pytest.approx(self._kasten_young(89.0), rel=1e-6)

    def test_high_airmass_uses_kasten_young_not_secz(self):
        """At low altitude the result follows Kasten-Young, not sec(z)."""
        # Altitude 15 deg (zenith angle 75 deg) is in the range these frames
        # reach, where sec(z) overestimates by ~1.3%. The result must match KY1989
        # and be distinguishable from sec(z).
        metadata = self._metadata_pointing_at_altitude(15.0)

        airmass = _airmass_from_metadata(metadata)

        secz = 1.0 / np.cos(np.deg2rad(90.0 - 15.0))
        assert airmass == pytest.approx(self._kasten_young(15.0), rel=1e-4)
        assert airmass < secz
        assert airmass == pytest.approx(secz, rel=2e-2)

    def test_raises_when_inputs_missing(self):
        """No airmass and no pointing/site/time -> skip the frame, not a NaN."""
        with pytest.raises(FrameMetadataError):
            _airmass_from_metadata({"obs_time": "2024-06-01T07:00:00"})

    def test_raises_when_lookups_resolved_to_none(self):
        """Metadata keys present but unresolved (None) skip the frame cleanly."""
        # An "@KEY" directive whose keyword is absent resolves to None; that must
        # map to the same FrameMetadataError as a missing key.
        with pytest.raises(FrameMetadataError):
            _airmass_from_metadata(self._metadata(site_lat=None))

    def test_raises_on_malformed_airmass(self):
        """A present-but-unparsable airmass skips the frame rather than crashing."""
        with pytest.raises(FrameMetadataError):
            _airmass_from_metadata(self._metadata(airmass="not-a-number"))

    def test_raises_on_overflowing_obs_time(self):
        """
        An all-digit garbage obs_time skips the frame rather than crashing.

        dateutil raises OverflowError (not ValueError) for all-digit strings
        too large for a C long (PR #71/#74 review).
        """
        with pytest.raises(FrameMetadataError):
            _airmass_from_metadata(self._metadata(obs_time="999999999999999999"))


class TestMetadataFromHeader:
    """Unit tests for ``metadata_from_header`` against the Seestar template."""

    def test_resolves_template_directives(self):
        """@/!/literal directives and NAXIS sizing all resolve as documented."""
        # These literals live in basic.json (not the header), so they are pinned
        # here rather than read back from the input.
        expected_adc_depth = 12
        expected_max_adu = 50000

        header = _seestar_header()
        metadata = metadata_from_header(header)

        # "@KEY" -> header lookup.
        assert metadata["obs_time"] == "2024-01-01T00:00:00"
        assert metadata["block_filter"] == "L"
        # "!CREATOR index 0" -> first whitespace token of CREATOR.
        assert metadata["tel_manufac"] == "ZWO"
        # Plain literals pass through untouched.
        assert metadata["adc_depth"] == expected_adc_depth
        assert metadata["largest_usable_adu_value"] == expected_max_adu
        assert metadata["egain"] == SEESTAR_EGAIN
        assert metadata["roworder"] == "top-down"
        assert metadata["refframe"] == "ICRS"
        # width/height come straight from NAXIS1/NAXIS2.
        assert metadata["width"] == header["NAXIS1"]
        assert metadata["height"] == header["NAXIS2"]
        # Comment/internal keys are dropped, not surfaced.
        assert "_note" not in metadata
        assert "_filter" not in metadata
        assert "#stack" not in metadata

    def test_present_stackcnt_used(self):
        """When STACKCNT is present its value flows into ``stack``."""
        header = _seestar_header(with_stackcnt=True)
        metadata = metadata_from_header(header)
        assert metadata["stack"] == header["STACKCNT"]

    def test_missing_stackcnt_falls_back_to_default(self):
        """A missing STACKCNT falls back to the ``#stack`` default of 1."""
        default_stack = 1
        metadata = metadata_from_header(_seestar_header(with_stackcnt=False))
        assert metadata["stack"] == default_stack

    def test_explicit_profile_header_map_is_used(self):
        """An explicit ``profile=`` header_map overrides the default dialect."""
        expected_exposure = 42.0
        base = load_instrument("Seestar50")
        # Re-point the exposure binding at a different header keyword.
        custom_map = {**base.header_map, "exposure": "@MYEXP"}
        profile = make_profile(name="Custom", header_map=custom_map)

        header = _seestar_header()
        header["MYEXP"] = expected_exposure
        metadata = metadata_from_header(header, profile=profile)
        assert metadata["exposure"] == expected_exposure

    def test_omitted_profile_auto_detects_from_header(self):
        """
        No ``profile=`` resolves by detecting the header, not a hard Seestar50.

        ``_seestar_header`` carries ``INSTRUME='Seestar S50'``, so this still
        resolves to Seestar50 -- but via detection, not a silent fallback.
        """
        metadata = metadata_from_header(_seestar_header())
        assert metadata["egain"] == SEESTAR_EGAIN

    def test_omitted_profile_auto_detection_is_logged(self, caplog):
        """
        Auto-detecting the profile here logs, the same as ``resolve_config_instrument``.

        Before this, ``metadata_from_header`` re-implemented "``profile=None``
        means detect" inline with no logging, while
        `~bandaid.instruments.resolve_config_instrument` logged the detected
        name -- so a standalone `metadata_from_header` call left no trace of
        which instrument was picked. Both now funnel through the same
        detect-or-resolve helper, so both log identically.
        """
        with caplog.at_level(logging.INFO, logger="bandaid.instruments"):
            metadata_from_header(_seestar_header())

        assert any(
            "auto-detected instrument profile 'Seestar50'" in record.message
            for record in caplog.records
        )

    def test_omitted_profile_with_undetectable_header_raises(self):
        """
        A header matching no instrument raises, instead of silently defaulting.

        Before auto-detection, an omitted ``profile=`` always fell back to the
        bundled Seestar50, even for a header from an unknown instrument. Now
        ``profile=None`` means the same "resolve from the header" as
        ``PhotometryConfig.instrument=None``, so an undetectable header is a
        clear error rather than a wrong silent guess.
        """
        with pytest.raises(InstrumentDetectionError):
            metadata_from_header({})


_START = "2024-01-01T00:00:00"
_LOCAL = {"obs_time_zone": "local"}


class TestMetadataFromHeaderObsTime:
    """``metadata_from_header`` turns the header time into the UTC exposure start."""

    def test_s50_pro_uses_date_obs_as_exposure_start(self):
        """The S50 Pro uses DATE-OBS and EXPTIME despite a conflicting DATE-EXP."""
        header = {
            "CREATOR": "ZWO Seestar S50 Pro",
            "WIDECAM": 0,
            "DATE-OBS": "2024-01-01T00:00:00.123456",
            "DATE-EXP": "2024-01-01T00:00:12.912345",
            "EXPTIME": 10.0,
            "NAXIS1": 2160,
            "NAXIS2": 3840,
        }
        metadata = metadata_from_header(header)
        assert metadata["obs_time"] == header["DATE-OBS"]
        assert metadata["exposure"] == header["EXPTIME"]
        assert metadata["stack"] == 1

    @staticmethod
    def _metadata(
        date_obs, *, time_zone=None, stack=None, **profile_fields: object
    ) -> dict:
        """Resolve a 10 s unstacked Seestar header stamped ``date_obs``."""
        header = _seestar_header(with_stackcnt=stack is not None)
        header["DATE-OBS"] = date_obs
        if stack is not None:
            header["STACKCNT"] = stack
        profile = make_profile(**profile_fields)
        return metadata_from_header(header, profile=profile, time_zone=time_zone)

    @pytest.mark.parametrize(
        ("date_obs", "profile_fields", "time_zone", "expected"),
        [
            # The default profile copies the value as is, without parsing it.
            ("not a date", {}, None, "not a date"),
            ("2024-01-01T00:00:05", {"obs_time_marks": "middle"}, None, _START),
            ("2024-01-01T00:00:10", {"obs_time_marks": "end"}, None, _START),
            ("2023-12-31T18:00:00", _LOCAL, "America/Chicago", _START),
            ("2023-12-31T18:00:00", _LOCAL, -6, _START),
            # A stamp carrying a UTC offset needs no time_zone.
            ("2024-01-01T05:00:00+05:00", _LOCAL, None, _START),
            # The exposure is subtracted in UTC, not on the local wall clock.
            (
                "2024-03-10T03:00:05",
                {"obs_time_marks": "end", **_LOCAL},
                "America/Chicago",
                "2024-03-10T07:59:55",
            ),
        ],
        ids=[
            "passthrough",
            "middle",
            "end",
            "zone-name",
            "offset-hours",
            "own-offset",
            "spans-clock-change",
        ],
    )
    def test_obs_time_is_the_utc_exposure_start(
        self, date_obs, profile_fields, time_zone, expected
    ):
        """The header time is moved to the exposure start and to UTC."""
        metadata = self._metadata(date_obs, time_zone=time_zone, **profile_fields)
        assert metadata["obs_time"] == expected

    @pytest.mark.parametrize(
        ("date_obs", "kwargs", "error", "match"),
        [
            # A stack count above 1 cannot say which exposure the stamp marks.
            (
                "2024-01-01T00:00:10",
                {"stack": 7, "obs_time_marks": "end"},
                FrameMetadataError,
                "stack",
            ),
            # Stacked wins over the clock-change hour, which a batch walks past.
            (
                "2024-11-03T01:30:00",
                {
                    "stack": 7,
                    "obs_time_marks": "end",
                    **_LOCAL,
                    "time_zone": "America/Chicago",
                },
                FrameMetadataError,
                "stack",
            ),
            # dateutil reads this offset; astropy cannot place it.
            (
                "2024-06-01T03:00:00+25:00",
                {"obs_time_marks": "end"},
                FrameMetadataError,
                "could not parse",
            ),
            ("2023-12-31T18:00:00", _LOCAL, FrameMetadataError, "time_zone"),
            (
                "2023-12-31T18:00:00",
                {**_LOCAL, "time_zone": "Not/AZone"},
                FrameMetadataError,
                "time_zone",
            ),
            (
                "2024-11-03T01:30:00",
                {**_LOCAL, "time_zone": "America/Chicago"},
                ClockChangeError,
                "clocks change",
            ),
            (
                "2024-03-10T02:30:00",
                {**_LOCAL, "time_zone": "America/Chicago"},
                ClockChangeError,
                "clocks change",
            ),
        ],
        ids=[
            "stacked",
            "stacked-in-repeated-hour",
            "bad-offset",
            "no-time-zone",
            "bad-zone",
            "repeated-hour",
            "skipped-hour",
        ],
    )
    def test_obs_time_that_cannot_be_placed_raises(
        self, date_obs, kwargs, error, match
    ):
        """A time that names no single exposure start is refused."""
        with pytest.raises(error, match=match):
            self._metadata(date_obs, **kwargs)


class TestGoodStarMask:
    """Bounds/quality cuts of ``good_star_mask``; see its source comment (#57)."""

    def _mask_for_xy(
        self, eloy_table, starlist_metadata, x, y, *, min_snr=None, **overrides: float
    ):
        """Return the good_star_mask for a single otherwise-good star at x, y."""
        row = {
            "x": x,
            "y": y,
            "ra": 10.0,
            "dec": 20.0,
            "tot_count": 100.0,
            "count_err": 5.0,
            "bkgd_count": 1.0,
            "peak_count": 200.0,
            **overrides,
        }
        return good_star_mask(eloy_table([row]), starlist_metadata, min_snr=min_snr)

    @pytest.mark.parametrize(
        ("x", "y"),
        [
            (0.0, 30.0),  # centered on column 0 -- dropped by the old x > 0
            (20.0, 0.0),  # centered on row 0 -- dropped by the old y > 0
            (99.4, 30.0),  # inside the last column (width 100)
        ],
    )
    def test_on_frame_centers_survive(self, eloy_table, starlist_metadata, x, y):
        """Stars whose centers lie on the frame pass the bounds test."""
        assert self._mask_for_xy(eloy_table, starlist_metadata, x, y)[0]

    @pytest.mark.parametrize(
        ("x", "y"),
        [
            (99.5, 30.0),  # at/past the right edge of the last column
            (20.0, 99.6),  # past the bottom edge -- admitted by the old y < height
            (-0.6, 30.0),  # past the left edge of pixel 0
            (20.0, -0.6),
        ],
    )
    def test_off_frame_centers_dropped(self, eloy_table, starlist_metadata, x, y):
        """Stars whose centers fall off the frame fail the bounds test."""
        assert not self._mask_for_xy(eloy_table, starlist_metadata, x, y)[0]

    @pytest.mark.parametrize(
        ("x", "y"),
        [
            (-0.2, 30.0),  # inside pixel 0 geometrically, but negative
            (20.0, -0.5),  # exact lower edge of row 0
        ],
    )
    def test_negative_centers_dropped_for_schema(
        self, eloy_table, starlist_metadata, x, y
    ):
        """Centers in [-0.5, 0) are cut; see the ``good_star_mask`` source comment."""
        assert not self._mask_for_xy(eloy_table, starlist_metadata, x, y)[0]

    @pytest.mark.parametrize("peak", [np.nan, -3.0])
    def test_bad_peak_count_dropped(self, eloy_table, starlist_metadata, peak):
        """A NaN or negative peak_count is cut; ``StarItem.peak_count`` is ge=0."""
        assert not self._mask_for_xy(
            eloy_table, starlist_metadata, 20.0, 30.0, peak_count=peak
        )[0]

    def test_zero_peak_count_survives(self, eloy_table, starlist_metadata):
        """peak_count == 0 is schema-representable, so the mask keeps it."""
        assert self._mask_for_xy(
            eloy_table, starlist_metadata, 20.0, 30.0, peak_count=0.0
        )[0]

    @pytest.mark.parametrize("name", ["x", "y", "peak_count"])
    def test_mask_bound_matches_schema(self, name):
        """
        The mask's hardcoded 0.0 cuts mirror the schema's ``ge`` bounds.

        aavso-starlist-schema is a git-pinned dependency; if a re-pin ever
        changes these constraints, this test flags the silent drift.
        """
        ge_bounds = [
            m.ge for m in StarItem.model_fields[name].metadata if hasattr(m, "ge")
        ]
        assert ge_bounds == [0.0]

    @pytest.mark.parametrize(
        ("snr", "expected_kept"),
        [
            (MIN_SNR - 0.1, False),
            (MIN_SNR, True),
            (MIN_SNR + 3.0, True),
        ],
    )
    def test_snr_floor_defaults_to_module_constant(
        self, eloy_table, starlist_metadata, snr, expected_kept
    ):
        """With no explicit floor, a star's SNR is checked against `MIN_SNR`."""
        assert (
            self._mask_for_xy(eloy_table, starlist_metadata, 20.0, 30.0, snr=snr)[0]
            == expected_kept
        )

    def test_min_snr_constant_matches_config_default(self):
        """`MIN_SNR` tracks `SourceSelectionConfig`'s default, not a stale copy."""
        assert SourceSelectionConfig().min_snr == MIN_SNR

    def test_snr_column_absent_is_not_checked(self, eloy_table, starlist_metadata):
        """No ``snr`` column means the SNR floor is simply not applied."""
        assert self._mask_for_xy(eloy_table, starlist_metadata, 20.0, 30.0)[0]

    def test_custom_min_snr_overrides_default(self, eloy_table, starlist_metadata):
        """An explicit ``min_snr`` replaces the 2.0 default floor."""
        # snr=3.0 clears the 2.0 default but not a custom 5.0 floor.
        assert not self._mask_for_xy(
            eloy_table, starlist_metadata, 20.0, 30.0, snr=3.0, min_snr=5.0
        )[0]

    def test_reject_flag_rows_excluded(self, eloy_table, starlist_metadata):
        """A column named in ``meta["reject_flags"]`` drops its flagged rows."""
        good = {
            "x": 20.0,
            "y": 30.0,
            "ra": 10.0,
            "dec": 20.0,
            "tot_count": 100.0,
            "count_err": 5.0,
            "bkgd_count": 1.0,
            "peak_count": 200.0,
        }
        table = eloy_table([good, {**good, "x": 70.0}])
        table["core_replaced"] = [False, True]
        table.meta["reject_flags"] = ("core_replaced",)

        assert list(good_star_mask(table, starlist_metadata)) == [True, False]

    def test_unlisted_flag_column_ignored(self, eloy_table, starlist_metadata):
        """A flag-like column not named in ``meta["reject_flags"]`` drops nothing."""
        good = {
            "x": 20.0,
            "y": 30.0,
            "ra": 10.0,
            "dec": 20.0,
            "tot_count": 100.0,
            "count_err": 5.0,
            "bkgd_count": 1.0,
            "peak_count": 200.0,
        }
        table = eloy_table([good, {**good, "x": 70.0}])
        table["core_replaced"] = [False, True]

        assert list(good_star_mask(table, starlist_metadata)) == [True, True]


class TestEloyToStarlist:
    """
    Unit tests for the table->StarList conversion ``eloy_to_starlist``.

    The ``starlist_metadata`` and ``eloy_table`` fixtures live in ``conftest.py``
    so they can be shared with ``test_scripts.py``.
    """

    def test_filters_bad_rows(self, eloy_table, starlist_metadata):
        """Only finite, positive, in-bounds rows survive into the StarList."""
        good_a = {
            "x": 20.0,
            "y": 30.0,
            "ra": 10.0,
            "dec": 20.0,
            "tot_count": 100.0,
            "count_err": 5.0,
            "bkgd_count": 1.0,
            "peak_count": 200.0,
        }
        good_b = {
            "x": 70.0,
            "y": 60.0,
            "ra": 11.0,
            "dec": 21.0,
            "tot_count": 300.0,
            "count_err": 7.0,
            "bkgd_count": 1.0,
            "peak_count": 400.0,
        }
        # Each bad row trips exactly one filter condition.
        bad_nan_count = {**good_a, "tot_count": np.nan}
        bad_zero_count = {**good_a, "tot_count": 0.0}
        bad_inf_err = {**good_a, "count_err": np.inf}
        bad_zero_err = {**good_a, "count_err": 0.0}
        bad_x_out = {**good_a, "x": 150.0}
        bad_y_out = {**good_a, "y": -5.0}
        # On-frame geometrically but schema-unrepresentable (StarItem.x is
        # ge=0); passing it through would fail validation for the whole frame.
        bad_x_boundary = {**good_a, "x": -0.2}
        bad_peak_nan = {**good_a, "peak_count": np.nan}
        bad_peak_negative = {**good_a, "peak_count": -3.0}

        table = eloy_table(
            [
                good_a,
                good_b,
                bad_nan_count,
                bad_zero_count,
                bad_inf_err,
                bad_zero_err,
                bad_x_out,
                bad_y_out,
                bad_x_boundary,
                bad_peak_nan,
                bad_peak_negative,
            ],
        )
        starlist = eloy_to_starlist(table, starlist_metadata)

        kept_x = sorted(item.x for item in starlist.staritems)
        assert kept_x == [20.0, 70.0]

    def test_photometry_software_set_by_bandaid(self, by_filter):
        """Metadata without ``photometry_software`` still yields bandaid's entry."""
        table = by_filter(("TG",))["TG"]

        starlist = eloy_to_starlist(table, table.meta["full_image_meta"])

        assert starlist.photometry_software == [f"bandaid {_version.__version__}"]

    def test_seestar_header_metadata_converts(self, by_filter):
        """
        Metadata resolved from a Seestar header makes a valid StarList.

        The header map also yields keys that are not star-list fields (``ra``,
        ``bayerpat``, ``object`` and the like), which the schema refuses, and
        ``DATE-OBS`` is passed through with its fraction of a second.
        """
        header = _seestar_header()
        header["DATE-OBS"] = "2026-10-09T01:21:38.860565"
        metadata = {
            **metadata_from_header(header),
            "observer": "ABC",
            "site_elev": 1600.0,
            "filter": "TG",
            "egain": SEESTAR_EGAIN["TG"],
        }
        table = by_filter(("TG",))["TG"]

        starlist = eloy_to_starlist(table, metadata)

        assert starlist.obs_time == "2026-10-09T01:21:38.860565"
        assert starlist.absolute_focus == header["FOCUSPOS"]

    def test_schema_rejection_raises_frame_error(self, eloy_table, starlist_metadata):
        """
        A schema constraint the mask does not mirror costs the frame, not the batch.

        ``dec`` is unmasked, so a row with dec > 90 reaches ``StarList.from_table``;
        the pydantic ``ValidationError`` must surface as a `FrameError` subclass so
        the batch loop skips the frame instead of aborting the run.
        """
        good = {
            "x": 20.0,
            "y": 30.0,
            "ra": 10.0,
            "dec": 20.0,
            "tot_count": 100.0,
            "count_err": 5.0,
            "bkgd_count": 1.0,
            "peak_count": 200.0,
        }
        bad_dec = {**good, "x": 70.0, "dec": 95.0}
        table = eloy_table([good, bad_dec])

        with pytest.raises(StarListValidationError, match="dec"):
            eloy_to_starlist(table, starlist_metadata)

    def test_unknown_key_reaches_the_schema(self, by_filter):
        """A key that is neither a star-list field nor one bandaid reads is refused."""
        table = by_filter(("TG",))["TG"]
        metadata = {**table.meta["full_image_meta"], "absolut_focus": 1500.0}

        with pytest.raises(StarListValidationError, match="absolut_focus"):
            eloy_to_starlist(table, metadata)

    def test_underscore_key_is_left_out(self, by_filter):
        """A key starting with ``_`` is a comment and does not reach the schema."""
        table = by_filter(("TG",))["TG"]
        metadata = {**table.meta["full_image_meta"], "_note": "my site"}

        eloy_to_starlist(table, metadata)

    def test_contaminated_rows_excluded(self, eloy_table, starlist_metadata):
        """A ``contaminated`` column drops flagged rows even when otherwise good."""
        good = {
            "x": 20.0,
            "y": 30.0,
            "ra": 10.0,
            "dec": 20.0,
            "tot_count": 100.0,
            "count_err": 5.0,
            "bkgd_count": 1.0,
            "peak_count": 200.0,
        }
        contaminated_good = {**good, "x": 70.0}
        table = eloy_table([good, contaminated_good], contaminated=[False, True])

        starlist = eloy_to_starlist(table, starlist_metadata)

        kept_x = [item.x for item in starlist.staritems]
        assert kept_x == [20.0]

    def test_min_snr_forwarded_to_good_star_mask(self, eloy_table, starlist_metadata):
        """``min_snr`` reaches ``good_star_mask`` through ``eloy_to_starlist``."""
        good = {
            "x": 20.0,
            "y": 30.0,
            "ra": 10.0,
            "dec": 20.0,
            "tot_count": 100.0,
            "count_err": 5.0,
            "bkgd_count": 1.0,
            "peak_count": 200.0,
        }
        high_snr = {**good, "snr": 10.0}
        low_snr = {**good, "x": 70.0, "snr": 1.0}
        table = eloy_table([high_snr, low_snr])

        starlist = eloy_to_starlist(table, starlist_metadata, min_snr=5.0)

        kept_x = [item.x for item in starlist.staritems]
        assert kept_x == [20.0]


class TestEloyToStarlistGuard:
    """``eloy_to_starlist`` rejects frames with no usable stars."""

    def test_raises_when_no_good_stars(self):
        """A table whose rows all fail filtering raises NoUsableStarsError."""
        table = Table(
            {
                "tot_count": [-1.0, np.nan],
                "count_err": [1.0, 1.0],
                "x": [10.0, 20.0],
                "y": [10.0, 20.0],
            },
        )
        with pytest.raises(NoUsableStarsError):
            eloy_to_starlist(table, {"width": 100, "height": 100})


class TestMetadataFromHeaderGuard:
    """``metadata_from_header`` turns missing keywords into FrameMetadataError."""

    def test_incomplete_header_raises(self):
        """A header missing required keywords is a frame metadata error."""
        # An explicit profile bypasses auto-detection (an empty header matches
        # no instrument, which is InstrumentDetectionError, not this test's
        # concern): the point here is the *template* keyword resolution.
        with pytest.raises(FrameMetadataError):
            metadata_from_header(fits.Header(), profile=make_profile())

    def test_per_channel_egain_with_a_missing_value_raises(self):
        """A per-channel ``egain`` mapping with a None entry names the channel."""
        header = _seestar_header()
        header_map = {
            **load_instrument("Seestar50").header_map,
            "egain": {"TR": 0.046, "TG": None, "TB": 0.075},
        }
        profile = make_profile(name="Gappy", header_map=header_map)

        with pytest.raises(FrameMetadataError, match="TG"):
            metadata_from_header(header, profile=profile)


class TestChannelEgain:
    """``_channel_egain`` picks one channel's gain out of the metadata value."""

    def test_scalar_applies_to_every_channel(self):
        """A single number is the gain of every channel."""
        assert _channel_egain(0.046, "TG") == pytest.approx(0.046)

    def test_mapping_selects_the_channel(self):
        """A per-channel mapping returns the entry for the requested channel."""
        egain = {"TR": 0.046, "TG": 0.075, "TB": 0.07}
        assert _channel_egain(egain, "TG") == pytest.approx(0.075)
        assert _channel_egain(egain, "TB") == pytest.approx(0.07)

    def test_mapping_without_the_channel_raises(self):
        """A channel absent from the mapping is a frame metadata error naming it."""
        with pytest.raises(FrameMetadataError, match="L4"):
            _channel_egain({"TR": 0.046, "TG": 0.075, "TB": 0.075}, "L4")

    def test_mapping_needs_a_channel_name(self):
        """A mapping cannot be reduced to one gain without saying which channel."""
        with pytest.raises(ValueError, match="filter"):
            _channel_egain({"TR": 0.046, "TG": 0.075, "TB": 0.075}, None)

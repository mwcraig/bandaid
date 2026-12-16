"""Unit tests for once-per-batch preparation and frame-consistency checks."""

import csv
import dataclasses
import gc
import logging
import weakref
from pathlib import Path

import astropy.units as u
import numpy as np
import pytest
import requests
from _helpers import (
    SEESTAR_RULE,
    _batch_metadata,
    _batch_radecs_mags,
    _consistency_header,
    _patch_prep,
    _stub_load_frame,
    make_profile,
)
from astropy.coordinates import SkyCoord
from astropy.table import MaskedColumn
from astropy.time import Time
from dateutil import parser

from bandaid import instruments, scripts
from bandaid.catalog import GAIA_DR3_EPOCH
from bandaid.config import (
    ApertureConfig,
    CentroidConfig,
    HeaderMatchRule,
    PhotometryConfig,
    SourceSelectionConfig,
)
from bandaid.exceptions import (
    BatchPrepError,
    CatalogTruncationError,
    ClockChangeError,
    DegenerateBayerChannelError,
    FrameError,
    FrameMetadataError,
    GaiaQueryError,
    InstrumentDetectionError,
    NoUsableStarsError,
    PSFFitError,
    TooFewStarsError,
)
from bandaid.instruments import (
    StarFlagger,
    load_instrument,
    register_instrument,
    register_star_flagger,
)
from bandaid.photometry import (
    CalibrationResult,
    min_separation_fwhm,
    neighbor_contamination_flag_sky,
)
from bandaid.seestar import STATIC_MAP_FRAMES, static_replacement_map


def _flag_nothing(inputs, _state):
    """A star-flagger ``flag`` callable that flags no star."""
    return {"TG": np.zeros(len(inputs.centroids), dtype=bool)}


# A pixel the Seestar firmware replaces in every frame of the batch, (y, x).
_STATIC_PIXEL = (30, 33)

# The (height, width) of the state-frame tests' frames and of their batch.
_STATE_SHAPE = (64, 64)


def _patch_prep_with_shape(mocker, shape=_STATE_SHAPE):
    """`_patch_prep` with a prep frame of ``shape``, as the state frames need."""
    height, width = shape
    return _patch_prep(
        mocker, metadata={**_batch_metadata(), "height": height, "width": width}
    )


def _static_pixel_frames(n_frames):
    """
    Build ``n_frames`` uint16 frames sharing one statically replaced pixel.

    Each frame has its own textured sky, noisy enough that every other pixel's
    ``S4 - 4c`` scatters across frames by far more than the static threshold.
    `_STATIC_PIXEL` holds the neighbor mean rounded and then nudged by -2..+2
    ADU, frame to frame, so its ``S4 - 4c`` varies only within about +-8: its
    robust scatter stays well inside the threshold although it is not always an
    exact replacement.
    """
    rng = np.random.default_rng(7)
    y, x = _STATIC_PIXEL
    frames = []
    for index in range(n_frames):
        frame = (500 + rng.integers(-80, 81, size=(64, 64))).astype(np.uint16)
        s4 = sum(
            int(frame[y + dy, x + dx]) for dy, dx in ((-2, 0), (2, 0), (0, -2), (0, 2))
        )
        frame[y, x] = round(s4 / 4) + index % 5 - 2
        frames.append(frame)
    return frames


# FK5(J2000) differs from ICRS by well under a tenth of an arcsecond; 25 years of
# precession moves a pointing by about a third of a degree.
FRAME_TIE_ARCSEC = 0.1
PRECESSION_MIN_DEG = 0.3
ROW_LIMIT = 1234
N_POOL_STARS = 20
N_EDGE_STARS = 5


class TestEstimateCenterFromHeader:
    """Unit tests for ``estimate_center_from_header``."""

    # A profile whose header pointing is in the equinox of the observation date,
    # like the bundled Seestar50.
    OF_DATE = make_profile(header_frame="fk5", header_equinox="date")

    def test_icrs_header_is_returned_unchanged(self):
        """An ICRS header pointing passes through unconverted."""
        profile = make_profile(header_frame="icrs")
        metadata = {"ra": 10.0, "dec": 30.0, "obs_time": "2026-04-28T03:03:43"}

        assert scripts.estimate_center_from_header(metadata, profile) == (10.0, 30.0)

    def test_default_profile_is_icrs(self):
        """A bare profile treats the header as ICRS, so nothing is converted."""
        metadata = {"ra": 10.0, "dec": 30.0}

        center = scripts.estimate_center_from_header(metadata, make_profile())

        assert center == (10.0, 30.0)

    def test_icrs_ra_is_wrapped_into_range(self):
        """An out-of-range ICRS header RA is wrapped into [0, 360)."""
        ra, dec = scripts.estimate_center_from_header(
            {"ra": -0.22, "dec": 0.0}, make_profile()
        )

        assert ra == pytest.approx(359.78)
        assert dec == 0.0

    @pytest.mark.parametrize(
        ("ra", "dec", "obs_time", "expected_shift"),
        [
            # (Delta(RA*cos(dec)), Delta(dec)) in degrees from the header pointing
            # to the plate-solved field center, as predicted by precession for
            # fields spread around the sky.
            (26.6833, 13.0547, "2025-09-09T03:00:00", (-0.335, -0.128)),
            (172.45, 30.07, "2026-03-15T05:00:00", (-0.302, 0.145)),
            (157.6, 70.5, "2026-03-15T05:00:00", (-0.164, 0.134)),
        ],
        ids=["LS Psc", "TU UMa", "Qatar-8"],
    )
    def test_of_date_header_is_precessed_to_icrs(
        self, ra, dec, obs_time, expected_shift
    ):
        """A header in the equinox of date is converted back to ICRS."""
        metadata = {"ra": ra, "dec": dec, "obs_time": obs_time}

        center_ra, center_dec = scripts.estimate_center_from_header(
            metadata, self.OF_DATE
        )

        d_ra_cosdec = (center_ra - ra) * np.cos(np.radians(dec))
        assert d_ra_cosdec == pytest.approx(expected_shift[0], abs=0.01)
        assert center_dec - dec == pytest.approx(expected_shift[1], abs=0.01)

    def test_fk5_j2000_header_moves_only_by_the_frame_tie(self):
        """An FK5 J2000 header differs from ICRS by well under an arcsecond."""
        profile = make_profile(header_frame="fk5", header_equinox="J2000")

        ra, dec = scripts.estimate_center_from_header(
            {"ra": 10.0, "dec": 30.0}, profile
        )

        moved = SkyCoord(ra, dec, unit="deg").separation(
            SkyCoord(10.0, 30.0, unit="deg")
        )
        assert moved.arcsec < FRAME_TIE_ARCSEC

    def test_fixed_equinox_ignores_the_observation_time(self):
        """A fixed header equinox gives one answer whatever (or no) obs_time."""
        profile = make_profile(header_frame="fk5", header_equinox="J2025.5")
        pointing = {"ra": 10.0, "dec": 30.0}

        without_time = scripts.estimate_center_from_header(pointing, profile)
        with_time = scripts.estimate_center_from_header(
            {**pointing, "obs_time": "2010-01-01T00:00:00"}, profile
        )

        assert with_time == pytest.approx(without_time)
        # 25.5 years of precession is a third of a degree, so the conversion
        # was applied.
        moved = SkyCoord(*without_time, unit="deg").separation(
            SkyCoord(10.0, 30.0, unit="deg")
        )
        assert moved.deg > PRECESSION_MIN_DEG

    @pytest.mark.parametrize(
        "time_fields",
        [{}, {"obs_time": None}, {"obs_time": "not-a-date"}],
        ids=["obs_time-missing", "obs_time-None", "obs_time-unparsable"],
    )
    def test_of_date_header_needs_an_observation_time(self, time_fields):
        """Without a usable observation time an of-date header cannot be converted."""
        metadata = {"ra": 10.0, "dec": 30.0, **time_fields}

        with pytest.raises(FrameMetadataError, match="obs_time"):
            scripts.estimate_center_from_header(metadata, self.OF_DATE)

    def test_string_pointing_is_coerced_to_float(self):
        """A numeric-string header pointing (the raw @RA/@DEC form) is coerced."""
        # @RA/@DEC pass the header value through untouched, so it often arrives
        # as a numeric string.
        metadata = {"ra": "10.0", "dec": "0.0"}

        center = scripts.estimate_center_from_header(metadata, make_profile())

        assert center == (10.0, 0.0)

    @pytest.mark.parametrize(
        "metadata",
        [
            {"dec": 0.0},  # ra key absent -> KeyError
            {"ra": None, "dec": 0.0},  # @RA absent resolves to None -> TypeError
            {"ra": "not-a-number", "dec": 0.0},  # present but junk -> ValueError
        ],
        ids=["ra-missing", "ra-None", "ra-non-numeric"],
    )
    def test_bad_pointing_raises_metadata_error(self, metadata):
        """
        A missing/non-numeric pointing fails as a metadata error, not a bare one.

        The coercion is the single choke point every center path funnels through
        (``prepare_batch`` and ``check_frame_consistency``), so translating the
        failure here keeps the recoverable/fatal error semantics and per-frame
        labeling consistent (#58/#78) instead of leaking a bare
        ``KeyError``/``TypeError``/``ValueError``.
        """
        with pytest.raises(FrameMetadataError, match="pointing"):
            scripts.estimate_center_from_header(metadata, make_profile())

    @pytest.mark.parametrize(
        "profile",
        [make_profile(), OF_DATE],
        ids=["icrs", "fk5-of-date"],
    )
    def test_out_of_range_dec_raises_metadata_error(self, profile):
        """A declination outside [-90, 90] is a metadata error in either frame."""
        metadata = {"ra": 10.0, "dec": 91.0, "obs_time": "2026-04-28T03:03:43"}

        with pytest.raises(FrameMetadataError, match="pointing"):
            scripts.estimate_center_from_header(metadata, profile)

    def test_precession_across_ra_zero_stays_in_range(self):
        """A field near RA 0h that crosses 0 under precession wraps into [0, 360)."""
        metadata = {"ra": 0.1, "dec": 0.0, "obs_time": "2026-04-28T03:03:43"}

        ra, _dec = scripts.estimate_center_from_header(metadata, self.OF_DATE)

        # 0.1 deg minus ~0.34 deg of precession would be negative unwrapped.
        assert ra == pytest.approx(359.76, abs=0.01)


class TestPrepareBatch:
    """Unit tests for ``prepare_batch``."""

    def test_returns_batchprep_with_expected_fields(self, mocker):
        """The bundle carries the Gaia list, the cnn, and the three CFA masks."""
        prep_data = _patch_prep(mocker)
        cnn = object()

        prep = scripts.prepare_batch("frame1.fits", cnn=cnn)

        assert isinstance(prep, scripts.BatchPrep)
        np.testing.assert_array_equal(prep.radecs, prep_data.radecs)
        assert prep.cnn is cnn
        assert set(prep.bayer_masks) == {"TR", "TB", "TG"}

    @pytest.mark.parametrize("build_l4", [True, False])
    def test_build_l4_is_carried_not_planted_in_the_masks(self, mocker, build_l4):
        """``build_l4`` rides on the bundle; the masks never carry an "L4" entry."""
        _patch_prep(mocker)

        prep = scripts.prepare_batch("frame1.fits", cnn=object(), build_l4=build_l4)

        assert prep.build_l4 is build_l4
        assert set(prep.bayer_masks) == {"TR", "TB", "TG"}

    def test_state_frames_build_each_flaggers_state_by_name(self, mocker):
        """Each stateful flagger's ``prepare`` sees its share of the state frames."""
        _patch_prep_with_shape(mocker)
        seen = []

        def prepare(frames, _metadata):
            seen.append(frames)
            return "prepared"

        register_star_flagger(
            "toy",
            StarFlagger(
                column="core_replaced",
                flag=_flag_nothing,
                prepare=prepare,
                n_state_frames=2,
            ),
        )
        register_star_flagger(
            "stateless", StarFlagger(column="other", flag=_flag_nothing)
        )
        instrument = make_profile(name="ToyScope", star_flaggers=("toy", "stateless"))
        frames = [np.full(_STATE_SHAPE, value, dtype=np.uint16) for value in range(3)]

        prep = scripts.prepare_batch(
            "frame1.fits",
            cnn=object(),
            config=PhotometryConfig(instrument=instrument),
            state_frames=frames,
        )

        assert prep.star_flag_state == {"toy": "prepared"}
        assert len(seen) == 1
        assert isinstance(seen[0], list)
        # The flagger asked for two frames, so it gets the first two.
        assert len(seen[0]) == 2  # noqa: PLR2004
        assert seen[0][0] is frames[0]
        assert seen[0][1] is frames[1]

    def test_incremental_star_flags_store_each_flaggers_builder_by_name(self, mocker):
        """``start`` runs once with the prep metadata; its builder is stored."""
        prep_data = _patch_prep_with_shape(mocker)
        seen = []
        builder = object()

        def start(metadata):
            seen.append(metadata)
            return builder

        register_star_flagger(
            "toy", StarFlagger(column="core_replaced", flag=_flag_nothing, start=start)
        )
        register_star_flagger(
            "stateless", StarFlagger(column="other", flag=_flag_nothing)
        )
        instrument = make_profile(name="ToyScope", star_flaggers=("toy", "stateless"))

        prep = scripts.prepare_batch(
            "frame1.fits",
            cnn=object(),
            config=PhotometryConfig(instrument=instrument),
            incremental_star_flags=True,
        )

        assert prep.star_flag_state == {"toy": builder}
        assert seen == [prep_data.metadata]

    def test_start_is_not_called_by_default(self, mocker):
        """Without ``incremental_star_flags`` no flagger's ``start`` runs."""
        _patch_prep_with_shape(mocker)
        seen = []
        register_star_flagger(
            "toy",
            StarFlagger(
                column="core_replaced",
                flag=_flag_nothing,
                start=seen.append,
            ),
        )
        instrument = make_profile(name="ToyScope", star_flaggers=("toy",))

        prep = scripts.prepare_batch(
            "frame1.fits", cnn=object(), config=PhotometryConfig(instrument=instrument)
        )

        assert seen == []
        assert prep.star_flag_state == {}

    def test_start_is_not_called_with_star_flags_off(self, mocker):
        """With ``instrument_star_flags`` off nothing starts."""
        _patch_prep_with_shape(mocker)
        seen = []
        register_star_flagger(
            "toy",
            StarFlagger(
                column="core_replaced",
                flag=_flag_nothing,
                start=seen.append,
            ),
        )
        instrument = make_profile(name="ToyScope", star_flaggers=("toy",))

        prep = scripts.prepare_batch(
            "frame1.fits",
            cnn=object(),
            config=PhotometryConfig(instrument=instrument, instrument_star_flags=False),
            incremental_star_flags=True,
        )

        assert seen == []
        assert prep.star_flag_state == {}

    def test_failing_start_raises_batch_prep_error(self, mocker):
        """A flagger whose ``start`` raises fails the batch, naming the flagger."""
        _patch_prep_with_shape(mocker)
        cause = KeyError("height")

        def start(_metadata):
            raise cause

        register_star_flagger(
            "toy", StarFlagger(column="core_replaced", flag=_flag_nothing, start=start)
        )
        instrument = make_profile(name="ToyScope", star_flaggers=("toy",))

        with pytest.raises(
            BatchPrepError, match="star flagger 'toy' failed to start"
        ) as excinfo:
            scripts.prepare_batch(
                "frame1.fits",
                cnn=object(),
                config=PhotometryConfig(instrument=instrument),
                incremental_star_flags=True,
            )

        assert excinfo.value.__cause__ is cause

    def test_state_frames_with_incremental_star_flags_raise(self, mocker):
        """Raw state frames and a streaming start cannot be combined, up front."""
        patched = _patch_prep_with_shape(mocker)

        with pytest.raises(ValueError, match="state_frames"):
            scripts.prepare_batch(
                "frame1.fits",
                cnn=object(),
                state_frames=[np.zeros(_STATE_SHAPE, dtype=np.uint16)],
                incremental_star_flags=True,
            )

        patched.calibration_sequence.assert_not_called()

    def test_prepare_gets_the_prep_frames_metadata(self, mocker):
        """``prepare`` gets the metadata of the frame the batch is prepared from."""
        prep_data = _patch_prep_with_shape(mocker)
        seen = []

        def prepare(_frames, metadata):
            seen.append(metadata)
            return "prepared"

        register_star_flagger(
            "toy",
            StarFlagger(
                column="core_replaced",
                flag=_flag_nothing,
                prepare=prepare,
                n_state_frames=1,
            ),
        )
        instrument = make_profile(name="ToyScope", star_flaggers=("toy",))

        prep = scripts.prepare_batch(
            "frame1.fits",
            cnn=object(),
            config=PhotometryConfig(instrument=instrument),
            state_frames=[np.zeros(_STATE_SHAPE, dtype=np.uint16)],
        )

        assert seen == [prep_data.metadata]
        assert prep.prep_metadata == prep_data.metadata

    def test_prepare_gets_the_user_metadata_on_top(self, mocker):
        """``user_specific_metadata`` overrides the prep frame's in ``prepare``'s."""
        _patch_prep_with_shape(mocker)
        seen = []

        def prepare(_frames, metadata):
            seen.append(metadata["largest_usable_adu_value"])
            return "prepared"

        register_star_flagger(
            "toy",
            StarFlagger(
                column="core_replaced",
                flag=_flag_nothing,
                prepare=prepare,
                n_state_frames=1,
            ),
        )
        instrument = make_profile(name="ToyScope", star_flaggers=("toy",))
        override = 12345

        prep = scripts.prepare_batch(
            "frame1.fits",
            cnn=object(),
            config=PhotometryConfig(instrument=instrument),
            user_specific_metadata={"largest_usable_adu_value": override},
            state_frames=[np.zeros(_STATE_SHAPE, dtype=np.uint16)],
        )

        assert seen == [override]
        assert prep.prep_metadata["largest_usable_adu_value"] == override

    def test_no_state_frames_means_no_state(self, mocker):
        """Without state frames no ``prepare`` runs and the state is empty."""
        _patch_prep(mocker)
        calls = []
        register_star_flagger(
            "toy",
            StarFlagger(
                column="core_replaced",
                flag=_flag_nothing,
                prepare=lambda frames, _metadata: calls.append(frames),
                n_state_frames=2,
            ),
        )
        instrument = make_profile(name="ToyScope", star_flaggers=("toy",))

        prep = scripts.prepare_batch(
            "frame1.fits", cnn=object(), config=PhotometryConfig(instrument=instrument)
        )

        assert prep.star_flag_state == {}
        assert calls == []

    def test_flagger_without_prepare_gets_no_state(self, mocker):
        """A flagger with ``n_state_frames`` but no ``prepare`` builds no state."""
        _patch_prep_with_shape(mocker)
        register_star_flagger(
            "toy",
            StarFlagger(column="core_replaced", flag=_flag_nothing, n_state_frames=2),
        )
        instrument = make_profile(name="ToyScope", star_flaggers=("toy",))

        prep = scripts.prepare_batch(
            "frame1.fits",
            cnn=object(),
            config=PhotometryConfig(instrument=instrument),
            state_frames=[np.zeros(_STATE_SHAPE, dtype=np.uint16)] * 2,
        )

        assert prep.star_flag_state == {}

    def test_switch_off_resolves_and_prepares_no_flagger(self, mocker):
        """
        With ``instrument_star_flags`` False no flagger is resolved or prepared.

        An unknown name in the profile does not raise, and a stateful flagger's
        ``prepare`` is not called even when state frames are given.
        """
        _patch_prep_with_shape(mocker)
        calls = []
        register_star_flagger(
            "toy",
            StarFlagger(
                column="core_replaced",
                flag=_flag_nothing,
                prepare=lambda frames, _metadata: calls.append(frames),
                n_state_frames=2,
            ),
        )
        instrument = make_profile(name="ToyScope", star_flaggers=("toy", "typo"))
        frames = [np.zeros(_STATE_SHAPE, dtype=np.uint16)] * 2

        prep = scripts.prepare_batch(
            "frame1.fits",
            cnn=object(),
            config=PhotometryConfig(instrument=instrument, instrument_star_flags=False),
            state_frames=frames,
        )

        assert prep.star_flag_state == {}
        assert calls == []

    def test_switch_off_seestar_logs_no_static_map_line(self, mocker, caplog):
        """With the switch off the Seestar50 static map is never attempted."""
        _patch_prep_with_shape(mocker)

        with caplog.at_level(logging.DEBUG, logger="bandaid.seestar"):
            prep = scripts.prepare_batch(
                "frame1.fits",
                cnn=object(),
                config=PhotometryConfig(
                    instrument=load_instrument("Seestar50"),
                    instrument_star_flags=False,
                ),
                state_frames=_static_pixel_frames(5),
            )

        assert prep.star_flag_state == {}
        assert not [r for r in caplog.records if r.name == "bandaid.seestar"]

    def test_failing_prepare_raises_batch_prep_error(self, mocker):
        """A flagger whose ``prepare`` raises fails the batch, naming the flagger."""
        _patch_prep_with_shape(mocker)
        cause = IndexError("index 9 is out of bounds")

        def prepare(_frames, _metadata):
            raise cause

        register_star_flagger(
            "toy",
            StarFlagger(
                column="core_replaced",
                flag=_flag_nothing,
                prepare=prepare,
                n_state_frames=1,
            ),
        )
        instrument = make_profile(name="ToyScope", star_flaggers=("toy",))

        with pytest.raises(
            BatchPrepError, match="star flagger 'toy' failed to build its state"
        ) as excinfo:
            scripts.prepare_batch(
                "frame1.fits",
                cnn=object(),
                config=PhotometryConfig(instrument=instrument),
                state_frames=[np.zeros(_STATE_SHAPE, dtype=np.uint16)],
            )

        assert excinfo.value.__cause__ is cause
        assert "index 9 is out of bounds" in str(excinfo.value)

    def test_unknown_flagger_fails_at_prep_without_state_frames(self, mocker):
        """A typo in ``star_flaggers`` fails ``prepare_batch``, state frames or not."""
        _patch_prep(mocker)
        instrument = make_profile(name="ToyScope", star_flaggers=("typo",))

        with pytest.raises(ValueError, match="typo"):
            scripts.prepare_batch(
                "frame1.fits",
                cnn=object(),
                config=PhotometryConfig(instrument=instrument),
            )

    def test_logs_the_active_flaggers(self, mocker, caplog):
        """The flaggers that will run are logged once, at INFO."""
        _patch_prep(mocker)
        register_star_flagger(
            "toy", StarFlagger(column="core_replaced", flag=_flag_nothing)
        )
        instrument = make_profile(name="ToyScope", star_flaggers=("toy",))

        with caplog.at_level(logging.INFO, logger="bandaid.scripts"):
            scripts.prepare_batch(
                "frame1.fits",
                cnn=object(),
                config=PhotometryConfig(instrument=instrument),
            )

        records = [
            r
            for r in caplog.records
            if r.getMessage() == "Instrument star flaggers: toy"
        ]
        assert len(records) == 1
        assert records[0].levelno == logging.INFO

    def test_seestar_state_is_the_static_replacement_map(self, mocker):
        """
        The Seestar50 flagger's state marks the pixel replaced in all 20 frames.

        Only the first `STATIC_MAP_FRAMES` state frames are used. As many again
        follow that break the pattern: over all the frames they are half, enough
        to clear the pixel, so the map keeps it only if the cut is applied.
        """
        _patch_prep_with_shape(mocker)
        frames = _static_pixel_frames(2 * STATIC_MAP_FRAMES)
        for frame in frames[STATIC_MAP_FRAMES:]:
            frame[_STATIC_PIXEL] = 0
        saturated_adu = _batch_metadata()["largest_usable_adu_value"]
        assert not static_replacement_map(frames, saturated_adu=saturated_adu)[
            _STATIC_PIXEL
        ]

        prep = scripts.prepare_batch(
            "frame1.fits",
            cnn=object(),
            config=PhotometryConfig(instrument=load_instrument("Seestar50")),
            state_frames=frames,
        )

        static_map = prep.star_flag_state["seestar_core_replaced"]
        expected = np.zeros(_STATE_SHAPE, dtype=bool)
        expected[_STATIC_PIXEL] = True
        np.testing.assert_array_equal(static_map, expected)

    def test_seestar_state_from_too_few_frames_is_empty(self, mocker, caplog):
        """
        Fewer than `STATIC_MAP_MIN_FRAMES` frames give an empty map and one INFO line.

        The line names the frame count and says no static map is used.
        """
        _patch_prep_with_shape(mocker)
        n_frames = 5
        frames = _static_pixel_frames(n_frames)

        with caplog.at_level(logging.INFO, logger="bandaid.seestar"):
            prep = scripts.prepare_batch(
                "frame1.fits",
                cnn=object(),
                config=PhotometryConfig(instrument=load_instrument("Seestar50")),
                state_frames=frames,
            )

        static_map = prep.star_flag_state["seestar_core_replaced"]
        np.testing.assert_array_equal(static_map, np.zeros(_STATE_SHAPE, dtype=bool))
        seestar = [r for r in caplog.records if r.name == "bandaid.seestar"]
        assert [r.levelno for r in seestar] == [logging.INFO]
        message = seestar[0].getMessage()
        assert f"Only {n_frames} frames" in message
        assert "no static map is used" in message

    def test_state_frames_of_another_shape_are_left_out(self, mocker, caplog):
        """
        Only state frames of the prep frame's shape build the state.

        The prep frame may not be the first, so the state frames a caller
        gives can have another frame's shape; those are left out with one
        WARNING that counts them.
        """
        _patch_prep_with_shape(mocker, shape=(80, 80))
        seen = []

        def prepare(frames, _metadata):
            seen.append(frames)
            return "prepared"

        register_star_flagger(
            "toy",
            StarFlagger(
                column="core_replaced",
                flag=_flag_nothing,
                prepare=prepare,
                n_state_frames=3,
            ),
        )
        instrument = make_profile(name="ToyScope", star_flaggers=("toy",))
        small = np.zeros(_STATE_SHAPE, dtype=np.uint16)
        large = [np.full((80, 80), value, dtype=np.uint16) for value in range(2)]

        with caplog.at_level(logging.WARNING, logger="bandaid.scripts"):
            prep = scripts.prepare_batch(
                "frame1.fits",
                cnn=object(),
                config=PhotometryConfig(instrument=instrument),
                state_frames=[small, *large],
            )

        assert prep.star_flag_state == {"toy": "prepared"}
        assert len(seen) == 1
        assert len(seen[0]) == len(large)
        assert all(got is want for got, want in zip(seen[0], large, strict=True))
        warnings = [
            r.getMessage() for r in caplog.records if "state frames" in r.getMessage()
        ]
        assert len(warnings) == 1
        assert "1 of the 3 state frames" in warnings[0]
        assert "(80, 80)" in warnings[0]

    def test_no_state_frame_of_the_prep_shape_means_no_state(self, mocker):
        """When no state frame has the prep frame's shape, no ``prepare`` runs."""
        _patch_prep_with_shape(mocker, shape=(80, 80))
        calls = []
        register_star_flagger(
            "toy",
            StarFlagger(
                column="core_replaced",
                flag=_flag_nothing,
                prepare=lambda frames, _metadata: calls.append(frames),
                n_state_frames=2,
            ),
        )
        instrument = make_profile(name="ToyScope", star_flaggers=("toy",))

        prep = scripts.prepare_batch(
            "frame1.fits",
            cnn=object(),
            config=PhotometryConfig(instrument=instrument),
            state_frames=[np.zeros(_STATE_SHAPE, dtype=np.uint16)] * 2,
        )

        assert prep.star_flag_state == {}
        assert calls == []

    def test_build_l4_true_by_default(self, mocker):
        """Omitting ``build_l4`` requests the L4 channel (issue #61)."""
        _patch_prep(mocker)

        prep = scripts.prepare_batch("frame1.fits", cnn=object())

        assert prep.build_l4 is True

    def test_loads_first_frame_exactly_once(self, mocker):
        """Without a caller-provided frame, the first frame is loaded once (#44)."""
        _patch_prep(mocker)
        # A default config resolves its instrument by detection, so the frame
        # needs a detectable header (not this test's concern -- it only pins
        # that _load_frame is called exactly once).
        frame = scripts.LoadedFrame(np.zeros((4, 4)), {"INSTRUME": "Seestar S50"})
        load_frame = mocker.patch("bandaid.scripts._load_frame", return_value=frame)

        scripts.prepare_batch("frame1.fits", cnn=object())

        load_frame.assert_called_once_with("frame1.fits")

    def test_provided_frame_is_used_without_loading(self, mocker):
        """
        A caller-provided ``frame=`` skips the load entirely (#44).

        ``photometer_frames`` opens the first frame once and hands the load to
        both ``prepare_batch`` and ``process_batch``, so a provided frame must
        reach the calibration step without ``_load_frame`` being called.
        """
        prep_data = _patch_prep(mocker)
        # A default config resolves its instrument by detection, so the frame
        # needs a detectable header (not this test's concern -- it only pins
        # that the provided frame skips _load_frame).
        frame = scripts.LoadedFrame(np.zeros((4, 4)), {"INSTRUME": "Seestar S50"})

        def fail_load_frame(file):
            msg = f"unexpected _load_frame({file!r}) with frame= provided"
            raise AssertionError(msg)

        mocker.patch("bandaid.scripts._load_frame", side_effect=fail_load_frame)

        scripts.prepare_batch("frame1.fits", cnn=object(), frame=frame)

        assert prep_data.calibration_sequence.call_args.kwargs["frame"] is frame

    def test_auto_detects_instrument_from_first_frame_header(self, mocker):
        """
        A default (``instrument=None``) config resolves by detecting the header.

        ``prepare_batch`` is the first place a header is in hand, so it must
        call ``detect_instrument`` and carry the resolved profile forward on
        the config it hands to ``calibration_sequence`` and stores on the
        returned ``BatchPrep``. ``instrument_auto_detected`` records that the
        resolution came from detection, not an explicit choice --
        ``check_frame_consistency``'s batch-mixing guard reads this flag.
        """
        prep_data = _patch_prep(mocker)
        frame = scripts.LoadedFrame(np.zeros((4, 4)), {"INSTRUME": "Seestar S50"})

        prep = scripts.prepare_batch(
            "frame1.fits", cnn=object(), config=PhotometryConfig(), frame=frame
        )

        resolved = prep_data.calibration_sequence.call_args.kwargs["profile"]
        assert resolved.name == "Seestar50"
        assert prep.config.instrument.name == "Seestar50"
        assert prep.instrument_auto_detected is True

    def test_explicit_instrument_is_not_marked_auto_detected(self, mocker):
        """An explicit instrument records ``instrument_auto_detected=False``."""
        _patch_prep(mocker)
        instrument = make_profile(name="MyScope")

        prep = scripts.prepare_batch(
            "frame1.fits",
            cnn=object(),
            config=PhotometryConfig(instrument=instrument),
        )

        assert prep.instrument_auto_detected is False

    def test_unmatched_first_frame_header_raises_batch_prep_error(self, mocker):
        """
        A first frame whose header matches no profile fails the whole batch.

        ``InstrumentDetectionError`` is now a `FrameMetadataError` (recoverable
        per-frame) by declaration, so `prepare_batch` --
        the one caller that actually wants the fatal behavior, since an
        unresolvable first frame leaves no detection/PSF settings to prepare
        the batch with -- wraps it into the batch-fatal `BatchPrepError`
        itself instead of relying on inheritance.
        """
        _patch_prep(mocker)
        frame = scripts.LoadedFrame(np.zeros((4, 4)), {})

        with pytest.raises(BatchPrepError) as exc_info:
            scripts.prepare_batch(
                "frame1.fits", cnn=object(), config=PhotometryConfig(), frame=frame
            )

        assert isinstance(exc_info.value.__cause__, InstrumentDetectionError)

    @pytest.mark.parametrize("margin", [540.0, 600.0])
    def test_edge_margin_reaching_the_frame_center_raises(self, mocker, margin):
        """A margin at or above half the smaller frame side fails the batch up front."""
        prep_data = _patch_prep(mocker)

        with pytest.raises(BatchPrepError, match="edge_margin_px"):
            scripts.prepare_batch(
                "frame1.fits",
                cnn=object(),
                config=PhotometryConfig(edge_margin_px=margin),
            )

        prep_data.query_field_catalog.assert_not_called()

    def test_edge_margin_below_half_the_frame_is_accepted(self, mocker):
        """A margin just under half the smaller side (1080 px wide) is allowed."""
        _patch_prep(mocker)
        margin = 539.0

        prep = scripts.prepare_batch(
            "frame1.fits",
            cnn=object(),
            config=PhotometryConfig(edge_margin_px=margin),
        )

        assert prep.config.edge_margin_px == margin

    def test_first_frame_resolved_with_config_instrument_profile(self, mocker):
        """
        The config's instrument is threaded into the first-frame calibration.

        Without this, ``prepare_batch`` would resolve the first frame's metadata
        with the bundled-Seestar50 fallback rather than ``config.instrument`` --
        wrong for any other telescope.
        """
        prep_data = _patch_prep(mocker)
        instrument = make_profile(name="MyScope")
        scripts.prepare_batch(
            "frame1.fits",
            cnn=object(),
            config=PhotometryConfig(instrument=instrument),
        )
        assert prep_data.calibration_sequence.call_args.kwargs["profile"] is instrument

    @pytest.mark.parametrize(
        "user_metadata", [{}, {"time_zone": "Not/AZone"}], ids=["missing", "unknown"]
    )
    def test_local_time_profile_needs_a_known_time_zone_up_front(
        self, mocker, user_metadata
    ):
        """A local-time run with no usable ``time_zone`` fails before any frame."""
        prep_data = _patch_prep(mocker)
        instrument = make_profile(name="LocalScope", obs_time_zone="local")
        with pytest.raises(BatchPrepError, match="time_zone"):
            scripts.prepare_batch(
                ["frame1.fits", "frame2.fits"],
                cnn=object(),
                config=PhotometryConfig(instrument=instrument),
                user_specific_metadata=user_metadata,
            )
        prep_data.calibration_sequence.assert_not_called()

    def test_observer_time_zone_reaches_the_prep_frame_metadata(self, mocker):
        """The user metadata's ``time_zone`` resolves the prep frame's time."""
        prep_data = _patch_prep(mocker)
        instrument = make_profile(name="LocalScope", obs_time_zone="local")
        scripts.prepare_batch(
            "frame1.fits",
            cnn=object(),
            config=PhotometryConfig(instrument=instrument),
            user_specific_metadata={"time_zone": "America/Chicago"},
        )
        kwargs = prep_data.calibration_sequence.call_args.kwargs
        assert kwargs["time_zone"] == "America/Chicago"

    def test_first_frame_fwhm_uses_the_per_frame_detection_settings(self, mocker):
        """
        The batch-gating FWHM is measured with the per-frame detection settings.

        ``prepare_batch`` must hand ``calibration_sequence`` the same
        ``detect_on_bayer_balanced=True`` and ``fwhm_n_stars`` that every
        per-frame call uses (``photometry.process_one_image``); otherwise the
        FWHM that sizes the contamination radii is measured in a different
        detection regime than the photometry it protects. Fixes
        https://github.com/mwcraig/bandaid/issues/55.
        """
        fwhm_n_stars = 7

        def _stop_after_capturing(_file, **_kwargs: object):
            msg = "stop after capturing the call"
            raise TooFewStarsError(msg)

        calibration_sequence = mocker.patch(
            "bandaid.scripts.calibration_sequence", side_effect=_stop_after_capturing
        )
        _stub_load_frame(mocker)

        config = PhotometryConfig(
            instrument=make_profile(name="Seestar50", fwhm_n_stars=fwhm_n_stars)
        )
        with pytest.raises(BatchPrepError):
            scripts.prepare_batch("first.fits", cnn=object(), config=config)

        captured = calibration_sequence.call_args.kwargs
        assert captured.get("detect_on_bayer_balanced") is True
        # fwhm_n_stars is left unset so calibration_sequence resolves it from
        # the profile, exactly as the per-frame call does.
        assert captured.get("fwhm_n_stars") is None
        assert captured["profile"].fwhm_n_stars == fwhm_n_stars

    def test_gaia_queried_at_resolved_center_with_cone_margin(self, mocker):
        """
        Gaia is queried at the ICRS field center with the instrument's margin.

        The Seestar header pointing is in the equinox of date, so the cone is
        centered on that pointing converted to ICRS (not the raw header). The
        field radius, cone margin, magnitude limits and row limit all come from
        the instrument and config.
        """
        prep_data = _patch_prep(mocker)
        instrument = load_instrument("Seestar50").model_copy(
            update={"cone_radius_margin": 0.25, "photometry_faint_mag_limit": 14.5}
        )
        config = PhotometryConfig(
            instrument=instrument,
            source_selection=SourceSelectionConfig(
                contaminant_mag_offset=2.0,
                gaia_row_limit=ROW_LIMIT,
            ),
        )
        scripts.prepare_batch("frame1.fits", cnn=object(), config=config)

        expected_center = scripts.estimate_center_from_header(
            prep_data.metadata, instrument
        )
        call = prep_data.query_field_catalog.call_args
        center, fov_rad = call.args
        assert center == pytest.approx(expected_center)
        # The precession since J2000 is about a third of a degree, so the raw
        # header pointing would not satisfy the assertion above.
        raw = SkyCoord(prep_data.metadata["ra"], prep_data.metadata["dec"], unit="deg")
        assert SkyCoord(*center, unit="deg").separation(raw).deg > PRECESSION_MIN_DEG
        assert fov_rad == pytest.approx(prep_data.metadata["fov_rad"])
        assert call.kwargs["cone_margin"] == pytest.approx(0.25)
        assert call.kwargs["gaia_mag_limit"] == pytest.approx(14.5)
        assert call.kwargs["contaminant_mag_limit"] == pytest.approx(16.5)
        assert call.kwargs["row_limit"] == ROW_LIMIT
        assert call.kwargs["obs_epoch"] is not None

    def test_batchprep_center_is_resolved_field_center(self, mocker):
        """``BatchPrep.center`` stores the ICRS field center, not the header."""
        prep_data = _patch_prep(mocker)

        prep = scripts.prepare_batch("frame1.fits", cnn=object())

        expected = scripts.estimate_center_from_header(
            prep_data.metadata, load_instrument("Seestar50")
        )
        assert prep.center == pytest.approx(expected)

    def test_icrs_profile_centers_on_raw_header(self, mocker):
        """A profile with an ICRS header queries Gaia at the header pointing."""
        prep_data = _patch_prep(mocker)
        instrument = make_profile(name="IcrsHeader")

        scripts.prepare_batch(
            "frame1.fits",
            cnn=object(),
            config=PhotometryConfig(instrument=instrument),
        )

        center, _fov = prep_data.query_field_catalog.call_args.args
        assert center == pytest.approx(
            (prep_data.metadata["ra"], prep_data.metadata["dec"])
        )

    def test_center_never_resolves_the_object_name(self, mocker):
        """The field center comes from the header; the object name is not looked up."""
        metadata = _batch_metadata()
        metadata["object"] = "SS Leo"
        prep_data = _patch_prep(mocker, metadata=metadata)
        from_name = mocker.patch.object(scripts.SkyCoord, "from_name")

        scripts.prepare_batch("frame1.fits", cnn=object())

        from_name.assert_not_called()
        center, _fov = prep_data.query_field_catalog.call_args.args
        assert center == pytest.approx(
            scripts.estimate_center_from_header(metadata, load_instrument("Seestar50"))
        )

    def test_obs_epoch_forwarded_to_gaia_query(self, mocker):
        """
        The first frame's ``obs_time`` is forwarded to Gaia as ``obs_epoch``.

        Gaia DR3 positions are J2016.0; without the epoch, ``query_field_catalog``
        returns catalog-epoch positions and every high-proper-motion star is
        mis-placed in the forced-photometry target list. Fixes
        https://github.com/mwcraig/bandaid/issues/56.
        """
        prep_data = _patch_prep(mocker)

        scripts.prepare_batch("frame1.fits", cnn=object())

        obs_epoch = prep_data.query_field_catalog.call_args.kwargs["obs_epoch"]
        assert obs_epoch == Time(parser.parse(prep_data.metadata["obs_time"]))

    def test_non_iso_obs_time_parsed_with_dateutil(self, mocker):
        """
        A dateutil-parseable but non-ISO ``obs_time`` still yields the epoch.

        ``Time()`` alone rejects sloppy header dates like ``2026/04/28``;
        mirroring ``build_photometry_table``'s dateutil parsing keeps the Gaia
        epoch exactly as tolerant as the rest of the pipeline.
        """
        metadata = _batch_metadata()
        metadata["obs_time"] = "2026/04/28 03:03:43"
        prep_data = _patch_prep(mocker, metadata=metadata)

        scripts.prepare_batch("frame1.fits", cnn=object())

        obs_epoch = prep_data.query_field_catalog.call_args.kwargs["obs_epoch"]
        assert obs_epoch == Time("2026-04-28T03:03:43")

    @pytest.mark.parametrize(
        "bad_obs_time",
        [
            # None: the Seestar profile has no default for obs_time, so a frame
            # missing DATE-OBS resolves it to None. Feeding that to the Gaia query
            # would fail inside the query's "except Exception" wrapper and surface
            # as a misleading "could not query Gaia" BatchPrepError; the metadata
            # must be validated first instead.
            None,
            "not a date at all",
            # dateutil raises OverflowError (not ValueError) for all-digit
            # strings too large for a C long -- e.g. a corrupted numeric
            # DATE-OBS (PR #71 review).
            "999999999999999999",
        ],
        ids=["missing-None", "not-a-date", "overflowing-digits"],
    )
    def test_unparsable_obs_time_raises_clear_metadata_error(
        self, mocker, bad_obs_time
    ):
        """A missing/unparsable ``obs_time`` fails as a metadata error, not Gaia."""
        metadata = _batch_metadata()
        metadata["obs_time"] = bad_obs_time
        _patch_prep(mocker, metadata=metadata)

        with pytest.raises(FrameMetadataError, match="obs_time"):
            scripts.prepare_batch("frame1.fits", cnn=object())

    @pytest.mark.parametrize("missing", ["observer", "site_elev"])
    def test_required_output_key_missing_fails_early(self, mocker, missing):
        """A required output-schema key absent from the prep metadata is fatal."""
        metadata = _batch_metadata()
        del metadata[missing]
        _patch_prep(mocker, metadata=metadata)

        with pytest.raises(FrameMetadataError, match=missing) as excinfo:
            scripts.prepare_batch("frame1.fits", cnn=object())
        assert "user-metadata" in str(excinfo.value)
        assert excinfo.value.file == "frame1.fits"

    def test_required_output_key_none_fails_early(self, mocker):
        """A required key resolved to None (an absent header keyword) is fatal."""
        metadata = _batch_metadata()
        metadata["observer"] = None
        metadata["site_elev"] = None
        _patch_prep(mocker, metadata=metadata)

        with pytest.raises(FrameMetadataError, match="observer") as excinfo:
            scripts.prepare_batch("frame1.fits", cnn=object())
        assert "site_elev" in str(excinfo.value)
        assert "user-metadata" in str(excinfo.value)

    def test_user_metadata_supplies_missing_required_keys(self, mocker):
        """Keys the user supplies fill the gaps in the prep frame's metadata."""
        metadata = _batch_metadata()
        metadata["observer"] = None
        del metadata["site_elev"]
        _patch_prep(mocker, metadata=metadata)

        prep = scripts.prepare_batch(
            "frame1.fits",
            cnn=object(),
            user_specific_metadata={"observer": "ABC", "site_elev": 1600.0},
        )

        assert prep.prep_file == "frame1.fits"

    def test_optional_stack_may_be_none(self, mocker):
        """``stack`` is optional in the output schema, so None passes."""
        metadata = _batch_metadata()
        metadata["stack"] = None
        _patch_prep(mocker, metadata=metadata)

        scripts.prepare_batch("frame1.fits", cnn=object())

    def test_optional_keys_may_be_absent(self, mocker):
        """Optional schema keys such as ``stack`` may be left out entirely."""
        metadata = _batch_metadata()
        del metadata["stack"]
        _patch_prep(mocker, metadata=metadata)

        scripts.prepare_batch("frame1.fits", cnn=object())

    def test_unknown_metadata_key_fails_early(self, mocker):
        """A key neither the output schema nor bandaid knows stops the run."""
        _patch_prep(mocker, metadata=_batch_metadata())

        with pytest.raises(FrameMetadataError, match="absolut_focus"):
            scripts.prepare_batch(
                "frame1.fits",
                cnn=object(),
                user_specific_metadata={"absolut_focus": 1500.0},
            )

    def test_underscore_metadata_key_is_ignored(self, mocker):
        """A key starting with ``_`` is a comment, as in a profile's header_map."""
        _patch_prep(mocker, metadata=_batch_metadata())

        scripts.prepare_batch(
            "frame1.fits", cnn=object(), user_specific_metadata={"_note": "my site"}
        )

    def test_bad_pointing_labeled_with_prep_file(self, mocker):
        """
        A bad pointing fails as a metadata error naming the prep frame.

        ``estimate_center_from_header`` knows the pointing is bad but not which file
        it came from; ``prepare_batch`` attaches the prep file before re-raising,
        matching the ``metadata_from_header``/``obs_time`` labeling right above
        the call so the failure is actionable.
        """
        metadata = _batch_metadata()
        metadata["ra"] = "not-a-number"
        _patch_prep(mocker, metadata=metadata)

        with pytest.raises(FrameMetadataError, match="pointing") as excinfo:
            scripts.prepare_batch("frame1.fits", cnn=object())
        assert excinfo.value.file == "frame1.fits"

    def test_high_pm_star_propagated_to_obs_epoch(
        self, mocker, gaia_table, fake_vizier
    ):
        """
        End to end, a high-PM star lands at its observation-epoch position.

        Runs the *real* ``query_field_catalog`` with only ``catalog.Vizier``
        patched (network-free). The brightest fixture star is given an extreme
        proper motion (1000 mas/yr, ~10.3 arcsec over 2016.0 -> 2026.3) and the
        faintest a *masked* one. The prep's positions must match an independent
        ``SkyCoord.apply_space_motion`` computation -- so the high-PM star has
        moved well off its raw J2016.0 catalog position and the masked-PM star
        is propagated with zero proper motion. Fixes
        https://github.com/mwcraig/bandaid/issues/56.
        """
        assert fake_vizier is not None  # patching Vizier is the fixture's job
        # An extreme-PM bright star and a masked-PM faint star. Fixture mags
        # (8.8, 13.5, 14.1) are within the faint limit and the stars are ~arcmin
        # apart, so none are dropped by the mag cut or contamination flagging.
        # NaN sits beneath the mask, as in the real astroquery round-trip
        # (https://github.com/mwcraig/bandaid/issues/80).
        gaia_table["pmRA"] = MaskedColumn(
            [1000.0, -0.957, np.nan], unit=u.mas / u.yr, mask=[False, False, True]
        )
        gaia_table["pmDE"] = MaskedColumn(
            [12.364, -1.993, np.nan], unit=u.mas / u.yr, mask=[False, False, True]
        )

        metadata = _batch_metadata()
        # Point the fake frame at the fixture stars.
        metadata["ra"], metadata["dec"] = 239.9, 25.9
        mocker.patch("bandaid.scripts.N_GAIA_STARS_ALIGN_RETRY", 1)
        mocker.patch(
            "bandaid.scripts.calibration_sequence",
            return_value=CalibrationResult(
                calibrated_data=np.zeros((4, 4)),
                metadata=metadata,
                coords=np.zeros((3, 2)),
                fwhm=2.0,
                regions=object(),
                detection_image=np.zeros((4, 4)),
            ),
        )
        _stub_load_frame(mocker)

        prep = scripts.prepare_batch("frame1.fits", cnn=object())

        # Independent cross-check, masked proper motions treated as zero.
        expected = SkyCoord(
            ra=gaia_table["RA_ICRS"],
            dec=gaia_table["DE_ICRS"],
            pm_ra_cosdec=[1000.0, -0.957, 0.0] * (u.mas / u.yr),
            pm_dec=[12.364, -1.993, 0.0] * (u.mas / u.yr),
            obstime=Time(GAIA_DR3_EPOCH, format="jyear"),
        ).apply_space_motion(new_obstime=Time(parser.parse(metadata["obs_time"])))
        np.testing.assert_allclose(
            prep.radecs[:, 0], expected.ra.deg, rtol=0, atol=1e-9
        )
        np.testing.assert_allclose(
            prep.radecs[:, 1], expected.dec.deg, rtol=0, atol=1e-9
        )

        # The regression guard: the high-PM star is NOT at its raw catalog
        # position -- 1000 mas/yr over ~10.8 yr accumulates ~10.9 arcsec.
        raw = SkyCoord(gaia_table["RA_ICRS"][0], gaia_table["DE_ICRS"][0], unit="deg")
        propagated = SkyCoord(prep.radecs[0, 0], prep.radecs[0, 1], unit="deg")
        assert raw.separation(propagated) > 9 * u.arcsec

        # The masked-PM star stays at its catalog position (zero PM applied).
        np.testing.assert_allclose(
            prep.radecs[2],
            [gaia_table["RA_ICRS"][2], gaia_table["DE_ICRS"][2]],
            rtol=0,
            atol=1e-9,
        )

    def test_contaminated_stars_dropped_from_photometry_coords(self, mocker):
        """The contaminated pair is removed from ``photometry_coords``."""
        prep_data = _patch_prep(mocker)

        prep = scripts.prepare_batch("frame1.fits", cnn=object())

        fwhm_arcsec = prep_data.fwhm_pix * prep_data.metadata["pixscale"]
        flagged = neighbor_contamination_flag_sky(
            prep_data.radecs, prep_data.mags, fwhm_arcsec
        )
        expected = SkyCoord(prep_data.radecs[~flagged], unit="deg")

        # The tight equal-mag pair is dropped; the two isolated stars remain.
        assert flagged.tolist() == [True, True, False, False]
        np.testing.assert_allclose(prep.photometry_coords.ra.deg, expected.ra.deg)
        np.testing.assert_allclose(prep.photometry_coords.dec.deg, expected.dec.deg)

    def test_configured_aperture_radius_reaches_contamination_flagging(self, mocker):
        """
        The contamination flag is evaluated at ``max(config.apertures.radii)``.

        An equal-magnitude pair placed between the 1-FWHM and 2-FWHM aperture
        contamination thresholds is kept with the default ``radii=(1.0,)`` but
        dropped when the run is configured with ``radii=(2.0,)``: spillover into
        an aperture scales with its area, so a larger aperture needs a larger
        clean separation. The seeing margin is pinned to 1.0 in both runs to
        isolate the radius effect. Fixes
        https://github.com/mwcraig/bandaid/issues/53.
        """
        fwhm_pix = 2.0
        fwhm_arcsec = fwhm_pix * _batch_metadata()["pixscale"]
        sep_r1 = float(min_separation_fwhm(0.0)) * fwhm_arcsec
        sep_r2 = float(min_separation_fwhm(0.0, aperture_radius_fwhm=2.0)) * fwhm_arcsec
        sep_arcsec = 0.5 * (sep_r1 + sep_r2)
        radecs = np.array([[10.0, 0.0], [10.0 + sep_arcsec / 3600.0, 0.0], [10.2, 0.0]])
        mags = np.array([12.0, 12.0, 10.0])
        _patch_prep(mocker, radecs_mags=(radecs, mags), fwhm_pix=fwhm_pix)
        no_margin = make_profile(contamination_seeing_margin=1.0)

        kept = scripts.prepare_batch(
            "frame1.fits",
            cnn=object(),
            config=PhotometryConfig(instrument=no_margin),
        )
        np.testing.assert_allclose(kept.photometry_coords.ra.deg, radecs[:, 0])

        dropped = scripts.prepare_batch(
            "frame1.fits",
            cnn=object(),
            config=PhotometryConfig(
                apertures=ApertureConfig(radii=(2.0,)), instrument=no_margin
            ),
        )
        np.testing.assert_allclose(dropped.photometry_coords.ra.deg, radecs[[2], 0])

    def test_contamination_seeing_margin_flags_pessimistically(self, mocker):
        """
        The batch flag is evaluated at ``first_frame_fwhm * seeing margin``.

        The flag is computed once, from the first frame's FWHM, and applied all
        night. An equal-magnitude pair placed 15% outside its contamination
        threshold at that FWHM is clean with ``contamination_seeing_margin=1.0``
        but is flagged (and dropped for the whole batch) with a margin of 1.3,
        because seeing only 15% softer than the first frame would contaminate
        it. Fixes https://github.com/mwcraig/bandaid/issues/64.
        """
        fwhm_pix = 2.0
        fwhm_arcsec = fwhm_pix * _batch_metadata()["pixscale"]
        sep_arcsec = 1.15 * float(min_separation_fwhm(0.0)) * fwhm_arcsec
        radecs = np.array([[10.0, 0.0], [10.0 + sep_arcsec / 3600.0, 0.0], [10.2, 0.0]])
        mags = np.array([12.0, 12.0, 10.0])
        _patch_prep(mocker, radecs_mags=(radecs, mags), fwhm_pix=fwhm_pix)

        kept = scripts.prepare_batch(
            "frame1.fits",
            cnn=object(),
            config=PhotometryConfig(
                instrument=make_profile(contamination_seeing_margin=1.0)
            ),
        )
        np.testing.assert_allclose(kept.photometry_coords.ra.deg, radecs[:, 0])

        flagged = scripts.prepare_batch(
            "frame1.fits",
            cnn=object(),
            config=PhotometryConfig(
                instrument=make_profile(contamination_seeing_margin=1.3)
            ),
        )
        np.testing.assert_allclose(flagged.photometry_coords.ra.deg, radecs[[2], 0])

    @pytest.mark.parametrize(
        ("faint_mag_limit", "n_kept"),
        [
            # The Seestar50 profile's limit of 15 cuts 15.1/16.0 but keeps 15.0.
            (None, 2),
            # A per-run override cuts at that magnitude instead.
            (12.0, 1),
        ],
        ids=["profile-limit-15", "override-12"],
    )
    def test_faint_mag_limit_drops_faint_stars(self, mocker, faint_mag_limit, n_kept):
        """Stars fainter than the profile's (or the overriding) limit are cut."""
        radecs = np.array([[10.0, 0.0], [10.1, 0.0], [10.2, 0.0], [10.3, 0.0]])
        mags = np.array([12.0, 15.0, 15.1, 16.0])
        _patch_prep(mocker, radecs_mags=(radecs, mags))

        prep = scripts.prepare_batch(
            "frame1.fits", cnn=object(), photometry_faint_mag_limit=faint_mag_limit
        )

        np.testing.assert_array_equal(prep.radecs, radecs[:n_kept])
        # The kept stars are degrees apart, so none are contamination-flagged.
        np.testing.assert_allclose(prep.photometry_coords.ra.deg, radecs[:n_kept, 0])
        # The limit in force is the one the prep's instrument carries.
        assert prep.config.instrument.photometry_faint_mag_limit == (
            faint_mag_limit or 15.0
        )

    def test_non_finite_faint_mag_limit_override_is_rejected(self, mocker):
        """The per-run limit is validated like the profile's own."""
        _patch_prep(mocker)

        with pytest.raises(ValueError, match="photometry_faint_mag_limit"):
            scripts.prepare_batch(
                "frame1.fits", cnn=object(), photometry_faint_mag_limit=float("nan")
            )

    def test_faint_real_star_contaminates_brighter_target(self, mocker):
        """
        A real star fainter than the photometry limit still flags a brighter target.

        The mag-16 star sits ~1 arcsec from the mag-14 star -- well inside the
        ~7.5 arcsec the contamination model requires for that pair at this FWHM. It
        is fainter than the photometry limit of 15, so it is *not* a photometry
        target, but it is within the default contaminant limit
        (photometry_faint_mag_limit + 3 = 18), so it still contaminates the
        mag-14 target. The mag-14 star is therefore flagged and dropped from
        ``photometry_coords``; only the isolated mag-10 star survives.
        ``radecs`` (the alignment catalog) keeps both targets regardless of
        contamination. Fixes
        https://github.com/mwcraig/bandaid/issues/24.
        """
        radecs = np.array([[10.0, 0.0], [10.0 + 1.0 / 3600.0, 0.0], [10.2, 0.0]])
        mags = np.array([14.0, 16.0, 10.0])
        _patch_prep(mocker, radecs_mags=(radecs, mags))

        prep = scripts.prepare_batch("frame1.fits", cnn=object())

        # Targets (mag <= 15) are the mag-14 and mag-10 stars; both stay in radecs.
        np.testing.assert_array_equal(prep.radecs, radecs[[0, 2]])
        # The mag-14 target is now flagged by the faint mag-16 neighbor, leaving
        # only the far mag-10 star.
        np.testing.assert_allclose(prep.photometry_coords.ra.deg, radecs[[2], 0])

    def test_contaminant_mag_offset_bounds_the_flagging_catalog(self, mocker):
        """
        ``contaminant_mag_offset`` caps which faint stars can flag a target.

        Same close pair as ``test_faint_real_star_contaminates_brighter_target``,
        but a small ``contaminant_mag_offset=0.5`` shrinks the contaminant limit
        to ``photometry_faint_mag_limit + 0.5 = 15.5``, which excludes the
        mag-16 neighbor from the contaminant catalog entirely, so the mag-14
        target is no longer flagged and survives into ``photometry_coords``.
        """
        radecs = np.array([[10.0, 0.0], [10.0 + 1.0 / 3600.0, 0.0], [10.2, 0.0]])
        mags = np.array([14.0, 16.0, 10.0])
        _patch_prep(mocker, radecs_mags=(radecs, mags))

        prep = scripts.prepare_batch(
            "frame1.fits",
            cnn=object(),
            config=PhotometryConfig(
                source_selection=SourceSelectionConfig(contaminant_mag_offset=0.5),
            ),
        )

        np.testing.assert_array_equal(prep.radecs, radecs[[0, 2]])
        np.testing.assert_allclose(prep.photometry_coords.ra.deg, radecs[[0, 2], 0])

    def test_nan_magnitude_dropped_by_mag_limit(self, mocker):
        """A star with no Gaia magnitude fails the cut and is dropped entirely."""
        radecs = np.array([[10.0, 0.0], [10.1, 0.0], [10.2, 0.0]])
        mags = np.array([12.0, np.nan, 10.0])
        _patch_prep(mocker, radecs_mags=(radecs, mags))

        prep = scripts.prepare_batch("frame1.fits", cnn=object())

        np.testing.assert_array_equal(prep.radecs, radecs[[0, 2]])

    def test_raises_when_too_few_stars_detected(self, mocker):
        """A first-frame TooFewStarsError becomes a fatal BatchPrepError."""

        def _too_few(file, **_kwargs: object):
            msg = "only 1 stars detected"
            raise TooFewStarsError(msg, file=file)

        mocker.patch("bandaid.scripts.calibration_sequence", side_effect=_too_few)
        _stub_load_frame(mocker)
        with pytest.raises(BatchPrepError, match="only 1 stars detected"):
            scripts.prepare_batch("frame1.fits", cnn=object())

    def test_raises_when_first_frame_has_no_usable_psf(self, mocker):
        """A first-frame PSFFitError becomes a fatal BatchPrepError."""

        def _no_psf(file, **_kwargs: object):
            msg = (
                "no usable PSF: fitted FWHM 85.8 px exceeds the 25 px cutout half-width"
            )
            raise PSFFitError(msg, file=file)

        mocker.patch("bandaid.scripts.calibration_sequence", side_effect=_no_psf)
        _stub_load_frame(mocker)
        with pytest.raises(BatchPrepError, match="no usable PSF") as excinfo:
            scripts.prepare_batch("frame1.fits", cnn=object())
        assert isinstance(excinfo.value.__cause__, PSFFitError)

    @staticmethod
    def _walk_setup(mocker, failures, headers=None) -> tuple:
        """
        Patch a prep whose calibration fails for the files named in ``failures``.

        ``failures`` maps a file to the exception class it raises; any other
        file calibrates normally. Returns the `_patch_prep` namespace with its
        ``calibration_sequence`` re-keyed on the ``file`` argument, and the
        ``_load_frame`` mock. ``headers`` optionally maps a file to the header
        its loaded frame carries (default: a Seestar S50 header).
        """
        headers = headers or {}
        prep_data = _patch_prep(mocker)
        good = prep_data.calibration_sequence.return_value

        def _calibrate(file, **_kwargs: object):
            if file in failures:
                msg = f"no FWHM on {file}"
                raise failures[file](msg, file=file)
            return good

        prep_data.calibration_sequence.side_effect = _calibrate
        load_frame = mocker.patch(
            "bandaid.scripts._load_frame",
            side_effect=lambda f: scripts.LoadedFrame(
                np.zeros((4, 4)), headers.get(f, {"INSTRUME": "Seestar S50"})
            ),
        )
        return prep_data, load_frame

    @pytest.mark.parametrize(
        ("error", "said"),
        [
            (PSFFitError, "no FWHM from"),
            (TooFewStarsError, "no FWHM from"),
            # A clock-change hour says nothing about the frames after it.
            (ClockChangeError, "cannot prepare the batch from"),
        ],
    )
    def test_walks_to_next_frame_when_first_has_no_fwhm(
        self, mocker, caplog, error, said
    ):
        """A first frame with no FWHM is passed over; the next one preps the batch."""
        _, load_frame = self._walk_setup(mocker, {"frame1.fits": error})

        with caplog.at_level("INFO", logger="bandaid.scripts"):
            prep = scripts.prepare_batch(["frame1.fits", "frame2.fits"], cnn=object())

        assert prep.prep_file == "frame2.fits"
        assert [c.args[0] for c in load_frame.call_args_list] == [
            "frame1.fits",
            "frame2.fits",
        ]
        walk_warnings = [
            r.getMessage()
            for r in caplog.records
            if r.levelname == "WARNING" and "prepar" in r.getMessage()
        ]
        assert walk_warnings == [
            f"{said} frame1.fits (no FWHM on frame1.fits); "
            "trying the next frame to prepare the batch",
            "preparing the batch from frame2.fits after passing over 1 frame(s) "
            "that could not prepare it; they are still processed and skipped per frame",
        ]

    def test_no_walk_logs_a_single_info_line(self, mocker, caplog):
        """With nothing passed over the batch start is one INFO line, no warning."""
        self._walk_setup(mocker, {})

        with caplog.at_level("INFO", logger="bandaid.scripts"):
            scripts.prepare_batch(["frame1.fits", "frame2.fits"], cnn=object())

        assert not [r for r in caplog.records if "passed over" in r.getMessage()]
        assert "preparing the batch from frame1.fits" in [
            r.getMessage() for r in caplog.records
        ]

    def test_every_frame_failing_raises_with_last_error_as_cause(self, mocker, caplog):
        """When no frame yields an FWHM the batch fails, naming the count and last."""
        self._walk_setup(
            mocker, {"frame1.fits": PSFFitError, "frame2.fits": TooFewStarsError}
        )

        with (
            caplog.at_level("WARNING", logger="bandaid.scripts"),
            pytest.raises(BatchPrepError) as excinfo,
        ):
            scripts.prepare_batch(["frame1.fits", "frame2.fits"], cnn=object())

        assert str(excinfo.value) == (
            "tried all 2 frames; the last, frame2.fits, failed with: "
            "no FWHM on frame2.fits"
        )
        trying = [
            r.getMessage()
            for r in caplog.records
            if "trying the next" in r.getMessage()
        ]
        assert len(trying) == 1
        assert "frame1.fits" in trying[0]
        assert isinstance(excinfo.value.__cause__, TooFewStarsError)
        assert excinfo.value.__cause__.file == "frame2.fits"

    def test_single_frame_failure_keeps_the_one_frame_message(self, mocker):
        """A one-frame batch with no FWHM reports the plain reason."""
        self._walk_setup(mocker, {"frame1.fits": PSFFitError})

        with pytest.raises(BatchPrepError) as excinfo:
            scripts.prepare_batch("frame1.fits", cnn=object())

        assert str(excinfo.value) == (
            "cannot measure an FWHM on frame1.fits: no FWHM on frame1.fits"
        )

    def test_later_candidate_of_another_instrument_is_passed_over(self, mocker, caplog):
        """An auto-detected batch skips a later candidate from another instrument."""
        prep_data, _ = self._walk_setup(
            mocker,
            {"frame1.fits": TooFewStarsError},
            headers={"frame2.fits": {"INSTRUME": "Some Other Scope"}},
        )

        with caplog.at_level("WARNING", logger="bandaid.scripts"):
            prep = scripts.prepare_batch(
                ["frame1.fits", "frame2.fits", "frame3.fits"], cnn=object()
            )

        assert prep.prep_file == "frame3.fits"
        called = [c.args[0] for c in prep_data.calibration_sequence.call_args_list]
        assert called == ["frame1.fits", "frame3.fits"]
        messages = [r.getMessage() for r in caplog.records]
        assert any(
            "frame2.fits does not resolve to the batch instrument" in m
            for m in messages
        )

    def test_explicit_instrument_passes_over_a_later_registered_other_instrument(
        self, mocker, caplog, isolate_registry
    ):
        """An explicit selection still skips a later frame naming another profile."""
        with isolate_registry(instruments, "_REGISTERED"):
            register_instrument(
                make_profile(
                    name="OtherScope",
                    header_match=(
                        HeaderMatchRule(keyword="INSTRUME", pattern="Other Scope"),
                    ),
                )
            )
            prep_data, _ = self._walk_setup(
                mocker,
                {"frame1.fits": TooFewStarsError},
                headers={"frame2.fits": {"INSTRUME": "Other Scope"}},
            )

            with caplog.at_level("WARNING", logger="bandaid.scripts"):
                prep = scripts.prepare_batch(
                    ["frame1.fits", "frame2.fits", "frame3.fits"],
                    cnn=object(),
                    config=PhotometryConfig(instrument=load_instrument("Seestar50")),
                )

        assert prep.prep_file == "frame3.fits"
        called = [c.args[0] for c in prep_data.calibration_sequence.call_args_list]
        assert called == ["frame1.fits", "frame3.fits"]
        messages = [r.getMessage() for r in caplog.records]
        assert any(
            "frame2.fits does not resolve to the batch instrument" in m
            for m in messages
        )

    def test_explicit_instrument_accepts_a_later_frame_matching_no_profile(
        self, mocker
    ):
        """An explicit selection trusts a later frame matching no registered profile."""
        prep_data, _ = self._walk_setup(
            mocker,
            {"frame1.fits": TooFewStarsError},
            headers={"frame2.fits": {"INSTRUME": "Some Other Scope"}},
        )

        prep = scripts.prepare_batch(
            ["frame1.fits", "frame2.fits", "frame3.fits"],
            cnn=object(),
            config=PhotometryConfig(instrument=load_instrument("Seestar50")),
        )

        assert prep.prep_file == "frame2.fits"
        called = [c.args[0] for c in prep_data.calibration_sequence.call_args_list]
        assert called == ["frame1.fits", "frame2.fits"]

    def test_instrument_mismatch_on_last_candidate_is_the_chained_cause(self, mocker):
        """A last candidate failing the mixing guard ends the walk neutrally."""
        self._walk_setup(
            mocker,
            {"frame1.fits": TooFewStarsError},
            headers={"frame2.fits": {"INSTRUME": "Some Other Scope"}},
        )

        with pytest.raises(BatchPrepError) as excinfo:
            scripts.prepare_batch(["frame1.fits", "frame2.fits"], cnn=object())

        assert str(excinfo.value).startswith(
            "tried all 2 frames; the last, frame2.fits, failed with: "
            "frame header does not match"
        )
        cause = excinfo.value.__cause__
        assert type(cause) is FrameError
        assert cause.file == "frame2.fits"
        assert "header_match" in cause.reason

    @pytest.mark.parametrize(
        "error", [FrameMetadataError, DegenerateBayerChannelError, NoUsableStarsError]
    )
    def test_frame_error_from_later_candidate_advances_the_walk(
        self, mocker, caplog, error
    ):
        """Any per-frame error from a frame after the first is passed over."""
        prep_data, _ = self._walk_setup(
            mocker, {"frame1.fits": TooFewStarsError, "frame2.fits": error}
        )

        with caplog.at_level("WARNING", logger="bandaid.scripts"):
            prep = scripts.prepare_batch(
                ["frame1.fits", "frame2.fits", "frame3.fits"], cnn=object()
            )

        assert prep.prep_file == "frame3.fits"
        called = [c.args[0] for c in prep_data.calibration_sequence.call_args_list]
        assert called == ["frame1.fits", "frame2.fits", "frame3.fits"]
        messages = [r.getMessage() for r in caplog.records]
        assert (
            "cannot prepare the batch from frame2.fits (no FWHM on frame2.fits); "
            "trying the next frame to prepare the batch"
        ) in messages
        assert (
            "preparing the batch from frame3.fits after passing over 2 frame(s) "
            "that could not prepare it; they are still processed and skipped per frame"
        ) in messages

    def test_frame_error_from_last_candidate_is_the_chained_cause(self, mocker):
        """A later candidate's per-frame error ends the walk like an FWHM failure."""
        self._walk_setup(
            mocker,
            {"frame1.fits": PSFFitError, "frame2.fits": FrameMetadataError},
        )

        with pytest.raises(BatchPrepError) as excinfo:
            scripts.prepare_batch(["frame1.fits", "frame2.fits"], cnn=object())

        assert isinstance(excinfo.value.__cause__, FrameMetadataError)
        assert excinfo.value.__cause__.file == "frame2.fits"
        assert excinfo.value.__cause__.__traceback__ is not None

    def test_passed_over_candidate_does_not_keep_its_pixels_alive(self, mocker):
        """A passed-over frame's pixels are released before the next one is loaded."""
        prep_data, load_frame = self._walk_setup(mocker, {})
        data = np.zeros((4, 4))
        pixels = weakref.ref(data)
        frames = {
            "frame1.fits": scripts.LoadedFrame(data, {"INSTRUME": "Seestar S50"}),
            "frame2.fits": scripts.LoadedFrame(
                np.zeros((4, 4)), {"INSTRUME": "Seestar S50"}
            ),
        }
        load_frame.side_effect = frames.pop
        good = prep_data.calibration_sequence.return_value

        def _calibrate(file, *_args: object, frame, **_kwargs: object):
            # A local holding the pixels, as the real pipeline's frames do; an
            # uncleared traceback would keep it, and the array, alive.
            held = frame.data
            assert held.shape == (4, 4)
            if file == "frame1.fits":
                msg = "no FWHM"
                raise PSFFitError(msg, file=file)
            return good

        # A plain function, not a Mock: a Mock's call record would hold the
        # frame too.
        mocker.patch("bandaid.scripts.calibration_sequence", new=_calibrate)

        # Only reference counting may release the array, not a collection
        # that happens to run.
        gc.disable()
        try:
            prep = scripts.prepare_batch(["frame1.fits", "frame2.fits"], cnn=object())
            del data
            assert prep.prep_file == "frame2.fits"
            assert pixels() is None
        finally:
            gc.enable()

    def test_non_fwhm_frame_error_from_first_candidate_stops_the_walk(self, mocker):
        """On the first frame only FWHM failures advance the walk."""
        prep_data, load_frame = self._walk_setup(
            mocker, {"frame1.fits": FrameMetadataError}
        )

        with pytest.raises(FrameMetadataError) as excinfo:
            scripts.prepare_batch(["frame1.fits", "frame2.fits"], cnn=object())

        assert excinfo.value.file == "frame1.fits"
        called = [c.args[0] for c in prep_data.calibration_sequence.call_args_list]
        assert called == ["frame1.fits"]
        assert [c.args[0] for c in load_frame.call_args_list] == ["frame1.fits"]

    def test_unreadable_later_candidate_stops_the_walk(self, mocker):
        """A non-per-frame error (a truncated file, say) from a later frame is fatal."""
        prep_data, load_frame = self._walk_setup(mocker, {"frame1.fits": PSFFitError})

        def _load(file):
            if file == "frame2.fits":
                msg = "truncated file"
                raise OSError(msg)
            return scripts.LoadedFrame(np.zeros((4, 4)), {"INSTRUME": "Seestar S50"})

        load_frame.side_effect = _load

        with pytest.raises(OSError, match="truncated file"):
            scripts.prepare_batch(
                ["frame1.fits", "frame2.fits", "frame3.fits"], cnn=object()
            )

        called = [c.args[0] for c in prep_data.calibration_sequence.call_args_list]
        assert called == ["frame1.fits"]

    def test_bad_pointing_after_a_walk_is_labeled_with_the_prep_frame(self, mocker):
        """A bad pointing on the frame the walk settled on names that frame."""
        metadata = _batch_metadata()
        metadata["ra"] = "not-a-number"
        prep_data = _patch_prep(mocker, metadata=metadata)
        good = prep_data.calibration_sequence.return_value

        def _calibrate(file, **_kwargs: object):
            if file == "frame1.fits":
                msg = "no FWHM"
                raise TooFewStarsError(msg, file=file)
            return good

        prep_data.calibration_sequence.side_effect = _calibrate

        with pytest.raises(FrameMetadataError, match="pointing") as excinfo:
            scripts.prepare_batch(["frame1.fits", "frame2.fits"], cnn=object())
        assert excinfo.value.file == "frame2.fits"

    def test_path_object_input_sets_prep_file(self, mocker):
        """A single `pathlib.Path` is accepted and recorded as given."""
        _patch_prep(mocker)
        path = Path("frame1.fits")

        prep = scripts.prepare_batch(path, cnn=object())

        assert prep.prep_file == path

    def test_provided_frame_is_used_for_the_first_candidate_only(self, mocker):
        """``frame=`` stands in for the first file; later candidates are loaded."""
        _, load_frame = self._walk_setup(mocker, {"frame1.fits": PSFFitError})
        frame = scripts.LoadedFrame(np.zeros((4, 4)), {"INSTRUME": "Seestar S50"})

        prep = scripts.prepare_batch(
            ["frame1.fits", "frame2.fits"], cnn=object(), frame=frame
        )

        load_frame.assert_called_once_with("frame2.fits")
        assert prep.prep_file == "frame2.fits"

    def test_single_path_sets_prep_file(self, mocker):
        """A bare path is a one-frame batch and is recorded as the prep file."""
        _patch_prep(mocker)

        prep = scripts.prepare_batch("frame1.fits", cnn=object())

        assert prep.prep_file == "frame1.fits"

    def test_unmatched_header_does_not_walk(self, mocker):
        """A header matching no instrument is fatal; later frames are not tried."""
        prep_data = _patch_prep(mocker)
        frame = scripts.LoadedFrame(np.zeros((4, 4)), {})

        with pytest.raises(BatchPrepError, match=r"frame1\.fits"):
            scripts.prepare_batch(
                ["frame1.fits", "frame2.fits"],
                cnn=object(),
                config=PhotometryConfig(),
                frame=frame,
            )

        prep_data.calibration_sequence.assert_not_called()

    def test_empty_gaia_field_raises_batchpreperror(self, mocker):
        """An empty Gaia cone is fatal -- no reference stars to solve any WCS."""
        _patch_prep(mocker, radecs_mags=(np.empty((0, 2)), np.empty(0)))
        # Use the real floor, not _patch_prep's relaxed one, for the guard.
        mocker.patch("bandaid.scripts.N_GAIA_STARS_ALIGN_RETRY", 20)
        with pytest.raises(BatchPrepError, match="Gaia returned only 0"):
            scripts.prepare_batch("frame1.fits", cnn=object())

    def test_sparse_gaia_field_raises_batchpreperror(self, mocker):
        """Fewer than N_GAIA_STARS_ALIGN_RETRY references is fatal for the batch."""
        radecs = np.column_stack([np.linspace(9.0, 11.0, 5), np.zeros(5)])
        _patch_prep(mocker, radecs_mags=(radecs, np.full(5, 12.0)))
        mocker.patch("bandaid.scripts.N_GAIA_STARS_ALIGN_RETRY", 20)
        with pytest.raises(BatchPrepError, match="Gaia returned only 2"):
            scripts.prepare_batch("frame1.fits", cnn=object())

    @staticmethod
    def _stars_in_and_out_of_pool(mocker, n_in, n_out) -> None:
        """
        Patch a prep whose catalog has ``n_in`` stars in the pool, ``n_out`` outside.

        The stars sit due north of the field center, inside or just beyond
        ``solve_pool_radius_scale`` times the field radius, all inside the
        field radius itself (as with a cone widened by the margin).
        """
        metadata = _batch_metadata()
        instrument = load_instrument("Seestar50")
        ra0, dec0 = scripts.estimate_center_from_header(metadata, instrument)
        pool = metadata["fov_rad"] * instrument.solve_pool_radius_scale
        offsets = np.concatenate(
            [np.linspace(0.0, 0.8 * pool, n_in), np.full(n_out, 1.05 * pool)]
        )
        radecs = np.column_stack([np.full(n_in + n_out, ra0), dec0 + offsets])
        _patch_prep(
            mocker,
            metadata=metadata,
            radecs_mags=(radecs, np.full(n_in + n_out, 12.0)),
        )
        # Use the real floor, not _patch_prep's relaxed one, for the guard.
        mocker.patch("bandaid.scripts.N_GAIA_STARS_ALIGN_RETRY", 20)

    def test_floor_counts_only_stars_inside_solve_pool(self, mocker):
        """Stars in the widened cone but outside the solve pool do not count."""
        self._stars_in_and_out_of_pool(mocker, n_in=12, n_out=13)
        with pytest.raises(BatchPrepError, match=r"solve pool radius of frame1\.fits"):
            scripts.prepare_batch("frame1.fits", cnn=object())

    def test_floor_met_when_stars_inside_solve_pool(self, mocker):
        """Enough stars inside the solve pool passes; the full list is kept."""
        self._stars_in_and_out_of_pool(mocker, n_in=N_POOL_STARS, n_out=N_EDGE_STARS)
        prep = scripts.prepare_batch("frame1.fits", cnn=object())
        assert len(prep.radecs) == N_POOL_STARS + N_EDGE_STARS

    def test_catalog_truncation_error_propagates_unwrapped(self, mocker):
        """A CatalogTruncationError is not re-wrapped as a failed Gaia query."""
        _patch_prep(mocker)
        mocker.patch(
            "bandaid.scripts.query_field_catalog",
            side_effect=CatalogTruncationError("row limit hit"),
        )
        with pytest.raises(CatalogTruncationError, match="row limit hit"):
            scripts.prepare_batch("frame1.fits", cnn=object())

    def test_gaia_network_error_raises_batchpreperror(self, mocker):
        """
        A Gaia query failure is surfaced as a one-line, fatal BatchPrepError.

        The message carries the catalog's own text, which ends with the last
        server's failure, and names the field center on the same line, since a
        command-line user or a browser front end sees only ``str(exc)``.
        """
        mocker.patch(
            "bandaid.scripts.calibration_sequence",
            return_value=CalibrationResult(
                calibrated_data=np.zeros((4, 4)),
                metadata=_batch_metadata(),
                coords=None,
                fwhm=2.0,
                regions=object(),
                detection_image=np.zeros((4, 4)),
            ),
        )
        _stub_load_frame(mocker)

        centers = []

        def _boom(center, *_args: object, **_kwargs: object):
            centers.append(center)
            timeout = requests.exceptions.ReadTimeout(
                "Read timed out. (read timeout=60)"
            )
            msg = (
                "no Gaia server answered the query; tried vizier.cds.unistra.fr, "
                "vizier.idia.ac.za, vizier.cfa.harvard.edu, dc.g-vo.org; "
                f"last error: ReadTimeout: {timeout}"
            )
            raise GaiaQueryError(msg) from timeout

        mocker.patch("bandaid.scripts.query_field_catalog", side_effect=_boom)
        with pytest.raises(BatchPrepError, match="could not query Gaia") as excinfo:
            scripts.prepare_batch("frame1.fits", cnn=object())
        message = str(excinfo.value)
        assert "ReadTimeout: Read timed out" in message
        assert "\n" not in message
        ((ra, dec),) = centers
        assert f"({ra:.4f}, {dec:.4f})" in message
        assert isinstance(excinfo.value.__cause__, GaiaQueryError)

    def test_forced_targets_appended_to_photometry_coords_only(self, mocker):
        """A forced target lands in ``photometry_coords`` but not ``radecs``."""
        radecs, mags = _batch_radecs_mags()
        _patch_prep(mocker, radecs_mags=(radecs, mags))
        forced = SkyCoord([20.0] * u.deg, [5.0] * u.deg)

        prep = scripts.prepare_batch("frame1.fits", cnn=object(), forced_targets=forced)

        # radecs is the Gaia-only alignment catalog -- the forced target never
        # appears there.
        np.testing.assert_array_equal(prep.radecs, radecs)
        # photometry_coords is the contamination-filtered Gaia targets plus the
        # forced target appended at the end.
        expected_ra = np.concatenate([radecs[[2, 3], 0], [20.0]])
        expected_dec = np.concatenate([radecs[[2, 3], 1], [5.0]])
        np.testing.assert_allclose(prep.photometry_coords.ra.deg, expected_ra)
        np.testing.assert_allclose(prep.photometry_coords.dec.deg, expected_dec)

    def test_gaia_g_is_row_aligned_with_photometry_coords(self, mocker):
        """``gaia_g`` holds the G of exactly the contamination-filtered targets."""
        prep_data = _patch_prep(mocker)

        prep = scripts.prepare_batch("frame1.fits", cnn=object())

        # The tight equal-mag pair (rows 0 and 1) is dropped from the targets.
        assert len(prep.gaia_g) == len(prep.photometry_coords)
        np.testing.assert_array_equal(prep.gaia_g, prep_data.mags[[2, 3]])

    def test_forced_targets_have_nan_gaia_g(self, mocker):
        """A forced target has no Gaia magnitude: its ``gaia_g`` row is NaN."""
        radecs, mags = _batch_radecs_mags()
        _patch_prep(mocker, radecs_mags=(radecs, mags))
        forced = SkyCoord([20.0, 21.0] * u.deg, [5.0, 5.0] * u.deg)

        prep = scripts.prepare_batch("frame1.fits", cnn=object(), forced_targets=forced)

        assert len(prep.gaia_g) == len(prep.photometry_coords)
        np.testing.assert_array_equal(prep.gaia_g[:2], mags[[2, 3]])
        assert np.isnan(prep.gaia_g[2:]).all()

    @pytest.mark.parametrize(
        ("class_size", "expected_cut"),
        [(1, 10.0), (2, 11.0), (3, np.inf)],
        ids=["first", "second", "more-than-available"],
    )
    def test_g_cut_is_the_g_of_the_nth_brightest_target_in_the_circle(
        self, mocker, class_size, expected_cut
    ):
        """
        ``g_cut`` is the G of the ``cnn_class_size``-th brightest target.

        A bright star well outside the circle of the frame's area does not
        count, and a class larger than the stars available leaves no cut.
        """
        # The header pointing is shifted by precession to about RA 9.66, Dec -0.14. The
        # mag-6 star is ~1 deg from it, beyond the ~0.54 deg radius of a circle
        # with the area of a 1080 x 1920 frame at 2.4"/pix.
        radecs = np.array([[9.66, 0.0], [9.66, 0.2], [9.66, 0.9]])
        mags = np.array([10.0, 11.0, 6.0])
        _patch_prep(mocker, radecs_mags=(radecs, mags))
        config = PhotometryConfig(centroid=CentroidConfig(cnn_class_size=class_size))

        prep = scripts.prepare_batch("frame1.fits", cnn=object(), config=config)

        assert prep.g_cut == expected_cut

    def test_g_cut_is_logged(self, mocker, caplog):
        """The batch's magnitude cut is reported once."""
        _patch_prep(mocker)
        config = PhotometryConfig(centroid=CentroidConfig(cnn_class_size=1))

        with caplog.at_level("INFO", logger="bandaid.scripts"):
            scripts.prepare_batch("frame1.fits", cnn=object(), config=config)

        assert any("G <= 10.00" in record.getMessage() for record in caplog.records)

    def test_no_g_cut_when_the_policy_is_off(self, mocker):
        """With the policy off no cut is computed."""
        _patch_prep(mocker)
        config = PhotometryConfig(centroid=CentroidConfig(model_faint_positions=False))

        prep = scripts.prepare_batch("frame1.fits", cnn=object(), config=config)

        assert prep.g_cut is None

    def test_forced_targets_bypass_contamination_flagging(self, mocker):
        """A forced target near a bright star still reaches ``photometry_coords``."""
        # A mag-8 star and a forced target ~1 arcsec away -- well inside the
        # contamination model's separation for a bright star -- but the forced
        # target has no Gaia magnitude to size that model against, so it is
        # never evaluated for contamination and always survives.
        radecs = np.array([[10.0, 0.0], [10.2, 0.0]])
        mags = np.array([8.0, 10.0])
        _patch_prep(mocker, radecs_mags=(radecs, mags))
        forced = SkyCoord(
            [10.0 + 1.0 / 3600.0] * u.deg,
            [0.0] * u.deg,
        )

        prep = scripts.prepare_batch("frame1.fits", cnn=object(), forced_targets=forced)

        assert forced.ra.deg[0] in prep.photometry_coords.ra.deg
        assert forced.dec.deg[0] in prep.photometry_coords.dec.deg

    def test_forced_targets_scalar_skycoord_appended_as_one_target(self, mocker):
        """A scalar ``forced_targets`` SkyCoord (e.g. ``from_name``) is accepted."""
        # A scalar SkyCoord (no list/array) has no len(); prepare_batch must
        # reshape it to a 1-element array before concatenating, not crash.
        radecs, mags = _batch_radecs_mags()
        _patch_prep(mocker, radecs_mags=(radecs, mags))
        forced = SkyCoord(20.0 * u.deg, 5.0 * u.deg)
        assert forced.isscalar

        prep = scripts.prepare_batch("frame1.fits", cnn=object(), forced_targets=forced)

        expected_ra = np.concatenate([radecs[[2, 3], 0], [20.0]])
        expected_dec = np.concatenate([radecs[[2, 3], 1], [5.0]])
        np.testing.assert_allclose(prep.photometry_coords.ra.deg, expected_ra)
        np.testing.assert_allclose(prep.photometry_coords.dec.deg, expected_dec)

    def test_forced_targets_non_icrs_frame_lands_as_icrs(self, mocker):
        """An FK5 ``forced_targets`` is transformed to ICRS before concatenating."""
        # photometry_coords is built as plain ICRS; concatenating a differently
        # framed SkyCoord without transforming first raises a confusing
        # TypeError, so prepare_batch must convert to ICRS itself.
        radecs, mags = _batch_radecs_mags()
        _patch_prep(mocker, radecs_mags=(radecs, mags))
        forced_icrs = SkyCoord([20.0] * u.deg, [5.0] * u.deg)
        forced_fk5 = forced_icrs.transform_to("fk5")

        prep = scripts.prepare_batch(
            "frame1.fits", cnn=object(), forced_targets=forced_fk5
        )

        assert prep.photometry_coords.frame.name == "icrs"
        # Same sky position, round-tripped through FK5; arcsec-level agreement
        # confirms the frame conversion, not just that concatenation ran.
        max_separation_arcsec = 1e-3
        appended = prep.photometry_coords[-1]
        assert appended.separation(forced_icrs).arcsec[0] < max_separation_arcsec

    def test_forced_targets_stored_on_batchprep(self, mocker):
        """``BatchPrep.forced_targets`` carries the (reshaped, ICRS) forced targets."""
        radecs, mags = _batch_radecs_mags()
        _patch_prep(mocker, radecs_mags=(radecs, mags))
        forced = SkyCoord([20.0] * u.deg, [5.0] * u.deg)

        prep = scripts.prepare_batch("frame1.fits", cnn=object(), forced_targets=forced)

        assert prep.forced_targets is not None
        np.testing.assert_allclose(prep.forced_targets.ra.deg, [20.0])
        np.testing.assert_allclose(prep.forced_targets.dec.deg, [5.0])

    def test_forced_targets_none_by_default_on_batchprep(self, mocker):
        """``BatchPrep.forced_targets`` is None when no forced targets are given."""
        _patch_prep(mocker)

        prep = scripts.prepare_batch("frame1.fits", cnn=object())

        assert prep.forced_targets is None


class TestBatchPrep:
    """Unit tests for the ``BatchPrep`` dataclass's own construction invariant."""

    @staticmethod
    def _kwargs(**overrides: object) -> dict:
        """Minimal BatchPrep constructor kwargs, overridable per test."""
        fields = {
            "radecs": np.zeros((1, 2)),
            "photometry_coords": SkyCoord([0.0], [0.0], unit="deg"),
            "cnn": object(),
            "bayer_masks": {},
            "center": (10.0, 0.0),
            "fov_rad": 0.74,
            "shape": (1920, 1080),
            "config": PhotometryConfig(instrument=make_profile()),
        }
        fields.update(overrides)
        return fields

    def test_unresolved_instrument_raises_valueerror(self):
        """
        A ``config`` whose ``instrument`` is still None (unresolved) is rejected.

        `check_frame_consistency` and `process_batch` both trust
        ``config.instrument`` to already be resolved by the time a ``BatchPrep``
        reaches them -- `prepare_batch` is the only place that is supposed to
        build one, and it always resolves the instrument first. Constructing
        one directly with a bare, unresolved
        ``PhotometryConfig()`` must fail loudly instead of silently letting
        per-frame detection paper over it.
        """
        with pytest.raises(ValueError, match="instrument"):
            scripts.BatchPrep(**self._kwargs(config=PhotometryConfig()))

    def test_resolved_instrument_constructs_fine(self):
        """A ``config`` with an explicit, resolved instrument constructs fine."""
        prep = scripts.BatchPrep(
            **self._kwargs(config=PhotometryConfig(instrument=make_profile()))
        )
        assert prep.config.instrument is not None

    def test_star_flag_state_defaults_to_empty(self):
        """A bundle built without flagger state carries an empty mapping."""
        assert scripts.BatchPrep(**self._kwargs()).star_flag_state == {}

    def test_gaia_g_of_the_wrong_length_raises(self):
        """``gaia_g`` must have one entry per photometry coordinate."""
        prep = scripts.BatchPrep(**self._kwargs(gaia_g=np.array([9.0])))

        with pytest.raises(ValueError, match="gaia_g"):
            dataclasses.replace(prep, gaia_g=np.array([9.0, 10.0]))

    def test_gaia_g_of_the_right_length_constructs_fine(self):
        """A row-aligned ``gaia_g``, or none, is accepted."""
        prep = scripts.BatchPrep(**self._kwargs(gaia_g=np.array([9.0])))

        assert dataclasses.replace(prep, gaia_g=None).gaia_g is None


class TestCheckFrameConsistency:
    """Unit tests for the per-frame pointing/shape guard."""

    # The field center for a frame pointing at RA=10/DEC=0 under the bare
    # (ICRS-header) profile these tests use: the header pointing itself.
    # prep.center holds this, so a stable frame reads ~0 offset against it.
    STABLE_CENTER = (10.0, 0.0)

    @pytest.fixture(autouse=True)
    def _isolate_registry(self, isolate_registry):
        """
        Restore the in-process profile registry after each test in this class.

        A couple of tests below register an extra profile to exercise the
        batch-mixing guard's ambiguity handling; without this, that
        registration would leak into later tests.
        """
        with isolate_registry(instruments, "_REGISTERED"):
            yield

    @staticmethod
    def _prep(**overrides: object) -> scripts.BatchPrep:
        """A BatchPrep carrying consistency fields, overridable per test."""
        fields = {
            "center": TestCheckFrameConsistency.STABLE_CENTER,
            "fov_rad": 0.74,
            "shape": (1920, 1080),
            # A resolved (non-None) instrument, matching what prepare_batch
            # would have already resolved by the time check_frame_consistency
            # runs; a bare make_profile() carries no header_match, so the
            # batch-mixing guard (only enforced when header_match is
            # non-empty) is a no-op here unless a test overrides this.
            "config": PhotometryConfig(instrument=make_profile()),
        }
        fields.update(overrides)
        return scripts.BatchPrep(
            radecs=np.zeros((1, 2)),
            photometry_coords=SkyCoord([0.0], [0.0], unit="deg"),
            cnn=object(),
            bayer_masks={},
            **fields,
        )

    def test_consistent_frame_passes(self):
        """A frame matching the prep's shape and pointing is accepted."""
        header = _consistency_header()
        scripts.check_frame_consistency("ok.fits", header, self._prep())

    def test_local_time_frame_uses_the_observers_time_zone(self, mocker):
        """The ``time_zone`` merged into the prep metadata resolves each frame."""
        prep = self._prep(
            config=PhotometryConfig(instrument=make_profile(obs_time_zone="local")),
            prep_metadata={"time_zone": "America/Chicago"},
        )
        resolve = mocker.spy(scripts, "metadata_from_header")
        scripts.check_frame_consistency("ok.fits", _consistency_header(), prep)
        assert resolve.call_args.kwargs["time_zone"] == "America/Chicago"

    def test_shape_mismatch_raises_frameerror(self):
        """A different image shape is rejected."""
        header = _consistency_header(NAXIS1=1000)
        with pytest.raises(FrameError, match="shape"):
            scripts.check_frame_consistency("bad.fits", header, self._prep())

    def test_offfield_pointing_raises_frameerror(self):
        """A frame pointing beyond the field radius is rejected, carrying its offset."""
        header = _consistency_header(RA=12.0)
        with pytest.raises(FrameError, match="pointing") as exc_info:
            scripts.check_frame_consistency("bad.fits", header, self._prep())
        assert exc_info.value.pointing_offset == pytest.approx(2.0)

    def test_drifted_frame_within_radius_accepted(self):
        """
        A frame drifted <1 field radius from the batch center is accepted.

        A frame whose header moved 0.5 deg (well inside the 0.74 deg radius) is
        kept; only drift beyond the field radius is rejected.
        """
        # RA=10.5 is 0.5 deg from STABLE_CENTER under the ICRS-header profile.
        header = _consistency_header(RA=10.5)
        scripts.check_frame_consistency("ok.fits", header, self._prep())

    @staticmethod
    def _margin_prep(margin) -> scripts.BatchPrep:
        """A prep whose instrument carries the given cone margin."""
        return TestCheckFrameConsistency._prep(
            config=PhotometryConfig(instrument=make_profile(cone_radius_margin=margin))
        )

    def test_returns_offset_from_batch_center(self):
        """The offset (degrees) of the frame's center is returned."""
        header = _consistency_header(RA=10.0)
        offset = scripts.check_frame_consistency("ok.fits", header, self._prep())
        assert offset == pytest.approx(0.0, abs=1e-9)

    def test_offset_within_margin_is_silent(self, caplog):
        """A drift fully covered by the cone margin logs nothing."""
        header = _consistency_header(RA=10.2)
        with caplog.at_level("WARNING", logger="bandaid.scripts"):
            offset = scripts.check_frame_consistency(
                "ok.fits", header, self._margin_prep(0.4)
            )
        assert offset == pytest.approx(0.2)
        assert not caplog.records

    def test_offset_between_margin_and_field_radius_warns(self, caplog):
        """A partly covered drift warns with offset, margin and file; no raise."""
        header = _consistency_header(RA=10.5)
        with caplog.at_level("WARNING", logger="bandaid.scripts"):
            offset = scripts.check_frame_consistency(
                "drift.fits", header, self._margin_prep(0.4)
            )
        assert offset == pytest.approx(0.5)
        message = " ".join(r.getMessage() for r in caplog.records)
        assert "0.500" in message
        assert "0.400" in message
        assert "drift.fits" in message

    def test_zero_margin_offset_warns_instead_of_raising(self, caplog):
        """With a zero margin any drift inside the radius warns."""
        header = _consistency_header(RA=10.3)
        with caplog.at_level("WARNING", logger="bandaid.scripts"):
            offset = scripts.check_frame_consistency(
                "d.fits", header, self._margin_prep(0.0)
            )
        assert offset == pytest.approx(0.3)
        assert len(caplog.records) == 1

    def test_default_margin_covers_pointing_jitter(self, caplog):
        """The class-default margin keeps a small frame-to-frame offset silent."""
        header = _consistency_header(RA=10.06)
        with caplog.at_level("WARNING", logger="bandaid.scripts"):
            offset = scripts.check_frame_consistency("d.fits", header, self._prep())
        assert offset == pytest.approx(0.06)
        assert not caplog.records

    def test_offset_beyond_field_radius_still_raises_with_margin(self):
        """The margin does not extend the hard rejection radius."""
        header = _consistency_header(RA=12.0)
        with pytest.raises(FrameError, match="pointing"):
            scripts.check_frame_consistency("bad.fits", header, self._margin_prep(0.4))

    def test_fk5_of_date_frame_compared_in_icrs(self):
        """With an fk5/"date" profile the frame's converted center is compared."""
        profile = make_profile(header_frame="fk5", header_equinox="date")
        obs_time = "2026-04-28T03:03:43"
        header = _consistency_header(**{"DATE-OBS": obs_time})
        center = scripts.estimate_center_from_header(
            {"ra": 10.0, "dec": 0.0, "obs_time": obs_time}, profile
        )
        # The precession shift (~0.3 deg) is real: the raw header would not match.
        assert center != (10.0, 0.0)
        prep = self._prep(center=center, config=PhotometryConfig(instrument=profile))
        scripts.check_frame_consistency("ok.fits", header, prep)

    def test_fk5_of_date_frame_without_obs_time_labeled_with_file(self):
        """An fk5/"date" frame lacking DATE-OBS is a metadata error naming the file."""
        profile = make_profile(header_frame="fk5", header_equinox="date")
        prep = self._prep(config=PhotometryConfig(instrument=profile))
        header = _consistency_header()
        del header["DATE-OBS"]
        with pytest.raises(FrameMetadataError, match="obs_time") as excinfo:
            scripts.check_frame_consistency("bad.fits", header, prep)
        assert excinfo.value.file == "bad.fits"

    def test_missing_keyword_raises_metadata_error(self):
        """A header missing a needed keyword is a metadata error."""
        header = _consistency_header()
        del header["NAXIS2"]
        with pytest.raises(FrameMetadataError):
            scripts.check_frame_consistency("bad.fits", header, self._prep())

    def test_missing_pointing_raises_metadata_error(self):
        """A header whose dialect resolves no pointing is a metadata error."""
        # "@RA"/"@DEC" lookups on a header without those keywords resolve to
        # None rather than raising, so the guard must catch the None itself.
        header = _consistency_header()
        del header["RA"]
        del header["DEC"]
        with pytest.raises(FrameMetadataError, match="pointing"):
            scripts.check_frame_consistency("bad.fits", header, self._prep())

    def test_non_numeric_pointing_labeled_with_file(self):
        """
        A present-but-non-numeric pointing fails as a metadata error naming the file.

        The ``None`` case is caught by the explicit guard above; the residual is
        a pointing that resolves to a non-numeric value, which surfaces from
        ``estimate_center_from_header``. That call sits outside the
        ``metadata_from_header`` try/except, so its error must be labeled with
        the frame path here to stay consistent with the other rejections.
        """
        header = _consistency_header(RA="garbage")
        with pytest.raises(FrameMetadataError, match="pointing") as excinfo:
            scripts.check_frame_consistency("bad.fits", header, self._prep())
        assert excinfo.value.file == "bad.fits"

    def test_header_map_routes_pointing_keys(self):
        """Pointing under renamed keywords resolves through the profile (#59)."""
        # A dialect whose pointing lives under OBJCTRA/OBJCTDEC, with no
        # RA/DEC in the header at all: the check must consult the header_map,
        # not the raw Seestar keywords.
        custom_map = {
            **dict(make_profile().header_map),
            "ra": "@OBJCTRA",
            "dec": "@OBJCTDEC",
        }
        profile = make_profile(name="Renamed", header_map=custom_map)
        prep = self._prep(config=PhotometryConfig(instrument=profile))
        header = _consistency_header(OBJCTRA=10.0, OBJCTDEC=0.0)
        del header["RA"]
        del header["DEC"]

        # In-field frame passes...
        scripts.check_frame_consistency("ok.fits", header, prep)

        # ...and the off-field rejection still fires on the mapped keywords.
        header["OBJCTRA"] = 50.0
        with pytest.raises(FrameError, match="pointing"):
            scripts.check_frame_consistency("bad.fits", header, prep)

    def test_different_instrument_header_rejected_when_auto_detected(self):
        """
        An AUTO-DETECTED frame whose header matches none of the rules is rejected.

        The bundled Seestar50 profile (unlike the bare-class default) carries a
        non-empty ``header_match``, so a batch prepared against it *by
        auto-detection* must reject a later frame whose header identifies a
        different instrument -- a batch-mixing guard against e.g. an
        accidentally interleaved night from a different telescope riding along
        on the auto-detected profile.
        """
        prep = self._prep(
            config=PhotometryConfig(instrument=load_instrument("Seestar50")),
            instrument_auto_detected=True,
        )
        header = _consistency_header(INSTRUME="Some Other Scope")

        with pytest.raises(FrameError, match="instrument"):
            scripts.check_frame_consistency("bad.fits", header, prep)

    def test_matching_instrument_header_passes(self):
        """A frame whose header matches the batch instrument's rule is accepted."""
        prep = self._prep(
            config=PhotometryConfig(instrument=load_instrument("Seestar50")),
            instrument_auto_detected=True,
        )
        header = _consistency_header(INSTRUME="Seestar S50")

        scripts.check_frame_consistency("ok.fits", header, prep)

    def test_explicitly_chosen_instrument_unmatched_header_not_rejected(self):
        """
        An EXPLICITLY-chosen instrument tolerates a header that matches nothing.

        ``--instrument``/``--profile``/``--config`` (or
        ``config=PhotometryConfig(instrument=...)``) is an explicit,
        deliberate choice, so a header that resolves to no registered
        instrument at all (missing/malformed, matching neither the batch
        instrument nor any other) is trusted and photometered rather than
        rejected -- the escape hatch this guard grants an explicit selection
        (``instrument_auto_detected=False`` is the ``_prep()`` default, as it
        would be for an explicit selection reaching `prepare_batch``). This is
        narrower than "the guard is skipped entirely": see
        `test_explicitly_chosen_instrument_different_registered_instrument_rejected`
        for the case that is still policed.
        """
        prep = self._prep(
            config=PhotometryConfig(instrument=load_instrument("Seestar50"))
        )
        header = _consistency_header(INSTRUME="Some Other Scope")

        scripts.check_frame_consistency("ok.fits", header, prep)

    def test_explicitly_chosen_instrument_different_registered_instrument_rejected(
        self,
    ):
        """
        An EXPLICITLY-chosen instrument still rejects a header naming another one.

        Before this, ``instrument_auto_detected=False`` disabled the guard
        entirely, so a scripted workflow that always passes
        ``--instrument Seestar50`` got zero mixing protection: frames from a
        second registered telescope riding along on the same batch were
        photometered under the wrong profile's tuning -- exactly the
        silently-wrong-results class this guard exists to prevent. The guard
        is narrowed, not disabled, for an explicit
        selection: it still fires when the header positively identifies a
        *different, registered* instrument; only a header matching nothing at
        all is exempt (see the sibling test above).
        """
        other = make_profile(
            name="OtherScope",
            header_match=(HeaderMatchRule(keyword="INSTRUME", pattern="Other Scope"),),
        )
        register_instrument(other)
        prep = self._prep(
            config=PhotometryConfig(instrument=load_instrument("Seestar50"))
        )
        header = _consistency_header(INSTRUME="Other Scope")

        with pytest.raises(FrameError, match="instrument"):
            scripts.check_frame_consistency("bad.fits", header, prep)

    def test_mixing_guard_fires_before_metadata_error(self):
        """
        The batch-mixing guard is checked before ``metadata_from_header`` runs.

        A frame from a genuinely different instrument is likely to also be
        missing a keyword the *batch* instrument's ``header_map`` needs (here,
        ``egain``, resolved via ``@EGAIN`` rather than the Seestar's literal
        default). Before this fix, ``metadata_from_header`` ran first and
        raised the less diagnostic ``FrameMetadataError`` before the guard ever
        got a chance to name the more likely cause; the guard now only needs
        ``header`` and the batch instrument, so it runs first.
        """
        custom_header_map = {
            **dict(make_profile().header_map),
            "egain": "@EGAIN",
        }
        custom = make_profile(
            name="CustomScope",
            header_match=(HeaderMatchRule(keyword="INSTRUME", pattern="CustomScope"),),
            header_map=custom_header_map,
        )
        register_instrument(custom)
        prep = self._prep(
            config=PhotometryConfig(instrument=custom),
            instrument_auto_detected=True,
        )
        # No INSTRUME (fails the batch-mixing guard) and no EGAIN (would also
        # fail metadata_from_header's egain check, if it ran).
        header = _consistency_header()

        with pytest.raises(FrameError) as excinfo:
            scripts.check_frame_consistency("bad.fits", header, prep)

        assert type(excinfo.value) is FrameError
        assert excinfo.value.file == "bad.fits"

    def test_missing_keyword_guard_message(self):
        """
        The guard names the missing keyword when it's absent from the header.

        Distinguishes "the header never carried the identifying keyword at
        all" from "it carried the keyword with a different value": the former
        is worded as a missing-keyword problem rather than the generic
        "different instrument mixed in" phrasing.
        """
        prep = self._prep(
            config=PhotometryConfig(instrument=load_instrument("Seestar50")),
            instrument_auto_detected=True,
        )
        # _consistency_header() carries no INSTRUME key at all.
        header = _consistency_header()

        with pytest.raises(FrameError, match="missing") as excinfo:
            scripts.check_frame_consistency("bad.fits", header, prep)
        assert "INSTRUME" in str(excinfo.value)

    def test_different_value_guard_message(self):
        """The guard keeps the "different instrument" wording for a present value."""
        prep = self._prep(
            config=PhotometryConfig(instrument=load_instrument("Seestar50")),
            instrument_auto_detected=True,
        )
        header = _consistency_header(INSTRUME="Some Other Scope")

        with pytest.raises(FrameError, match="does not match") as excinfo:
            scripts.check_frame_consistency("bad.fits", header, prep)
        assert (
            "possibly a frame from a different instrument mixed into this batch"
            in str(excinfo.value)
        )

    def test_multi_rule_present_wrong_value_is_not_reported_as_missing(self):
        """
        One absent OR-rule keyword does not mean that keyword is required.

        ``header_match`` is OR semantics: a profile matches if *any* rule
        matches. For a profile with ``INSTRUME=Foo OR TELESCOP=Bar``, a header
        carrying ``INSTRUME=Other`` (present, wrong value) and no ``TELESCOP``
        at all used to report only that ``TELESCOP`` is missing -- because the
        old check fired the "missing" branch whenever *any* rule's keyword was
        absent, not only when *all* of them were (a Copilot-flagged bug). The
        more accurate "does not match" diagnostic is
        correct here: the header did carry an identifying keyword, just with
        the wrong value.
        """
        custom = make_profile(
            name="MultiRuleScope",
            header_match=(
                HeaderMatchRule(keyword="INSTRUME", pattern="Foo"),
                HeaderMatchRule(keyword="TELESCOP", pattern="Bar"),
            ),
        )
        register_instrument(custom)
        prep = self._prep(
            config=PhotometryConfig(instrument=custom),
            instrument_auto_detected=True,
        )
        # _consistency_header() carries no TELESCOP key at all.
        header = _consistency_header(INSTRUME="Other")

        with pytest.raises(FrameError, match="does not match") as excinfo:
            scripts.check_frame_consistency("bad.fits", header, prep)
        assert "missing" not in str(excinfo.value)

    def test_ambiguous_instrument_rejected_by_guard(self):
        """
        An auto-detected batch rejects a frame whose header is ambiguous.

        ``check_frame_consistency`` now uses the same predicate as first-frame
        detection: a later frame whose header matches more than
        one registered profile is rejected even though it matches the batch
        instrument's own rule, because detection itself could not have picked
        the batch instrument unambiguously from this header.
        """
        clone = make_profile(
            name="Clone",
            header_match=(SEESTAR_RULE,),
        )
        # register_instrument now eagerly rejects a colliding rule, so this
        # deliberately-ambiguous fixture is inserted directly into the
        # isolated registry, bypassing that check, to exercise the
        # detection-time ambiguity error the guard must still catch.
        instruments._REGISTERED["Clone"] = clone  # noqa: SLF001
        prep = self._prep(
            config=PhotometryConfig(instrument=load_instrument("Seestar50")),
            instrument_auto_detected=True,
        )
        header = _consistency_header(INSTRUME="Seestar S50")

        with pytest.raises(FrameError, match="Clone"):
            scripts.check_frame_consistency("bad.fits", header, prep)

        # With the duplicate registration gone, a plain matching frame passes.
        del instruments._REGISTERED["Clone"]  # noqa: SLF001
        scripts.check_frame_consistency("ok.fits", header, prep)

    def test_explicit_selection_rejects_ambiguous_header(self):
        """
        An explicit selection does not exempt an ambiguous header.

        A header matching two registered profiles is rejected under
        ``instrument_auto_detected=False`` just as under auto-detection: the
        escape hatch is for a header that identifies nothing, not one that
        positively identifies more than one instrument.
        """
        clone = make_profile(
            name="Clone",
            header_match=(SEESTAR_RULE,),
        )
        # Inserted directly: register_instrument would reject the colliding rule.
        instruments._REGISTERED["Clone"] = clone  # noqa: SLF001
        prep = self._prep(
            config=PhotometryConfig(instrument=load_instrument("Seestar50")),
            instrument_auto_detected=False,
        )
        header = _consistency_header(INSTRUME="Seestar S50")

        with pytest.raises(FrameError, match="Clone"):
            scripts.check_frame_consistency("bad.fits", header, prep)

    @pytest.mark.parametrize(
        ("auto_detected", "header_kwargs", "expected"),
        [
            (True, {}, "auto-detected batch instrument Seestar50's header_match"),
            (
                True,
                {"INSTRUME": "Other Scope"},
                "auto-detected batch instrument Seestar50's header_match",
            ),
            (False, {"INSTRUME": "Other Scope"}, "batch instrument Seestar50's"),
        ],
    )
    def test_guard_message_wording(self, auto_detected, header_kwargs, expected):
        """
        Guard messages read cleanly and say auto-detected only when true.

        Covers the missing-keyword and the different-value messages, and the
        explicit-selection path (a different registered instrument), which
        must not send the user hunting for a detection problem.
        """
        register_instrument(
            make_profile(
                name="OtherScope",
                header_match=(
                    HeaderMatchRule(keyword="INSTRUME", pattern="Other Scope"),
                ),
            )
        )
        prep = self._prep(
            config=PhotometryConfig(instrument=load_instrument("Seestar50")),
            instrument_auto_detected=auto_detected,
        )
        header = _consistency_header(**header_kwargs)

        with pytest.raises(FrameError) as excinfo:
            scripts.check_frame_consistency("bad.fits", header, prep)

        message = str(excinfo.value)
        assert expected in message
        assert "''s" not in message
        assert ("auto-detected" in message) is auto_detected

    def test_inconsistent_frame_is_skipped_by_batch(self, mocker, by_filter):
        """process_batch skips an off-field frame and keeps the good one."""
        prep = self._prep()

        def _fake_load_frame(file):
            ra = 10.0 if file == "good.fits" else 50.0
            return scripts.LoadedFrame(np.zeros((2, 2)), _consistency_header(RA=ra))

        mocker.patch("bandaid.scripts._load_frame", side_effect=_fake_load_frame)
        mocker.patch(
            "bandaid.scripts.process_one_image",
            return_value=by_filter(),
        )
        results = scripts.process_batch(
            ["good.fits", "bad.fits"],
            prep,
            user_specific_metadata={},
        )
        assert list(results) == ["good.fits"]

    def test_mixing_guard_skip_is_recorded_and_batch_continues(
        self, mocker, tmp_path, by_filter
    ):
        """
        process_batch skips a guard-rejected frame and records it in the manifest.

        Exercises the whole path for an auto-detected batch: the guard's
        `FrameError` is caught by the per-frame loop, the frame is absent from
        the results, its QA manifest row reads ``skipped: FrameError``, and
        the good frame after it is still processed.
        """
        prep = self._prep(
            config=PhotometryConfig(instrument=load_instrument("Seestar50")),
            instrument_auto_detected=True,
        )

        def _fake_load_frame(file):
            instrume = "Some Other Scope" if file == "bad.fits" else "Seestar S50"
            return scripts.LoadedFrame(
                np.zeros((2, 2)), _consistency_header(INSTRUME=instrume)
            )

        mocker.patch("bandaid.scripts._load_frame", side_effect=_fake_load_frame)
        mocker.patch(
            "bandaid.scripts.process_one_image",
            return_value=by_filter(),
        )
        results = scripts.process_batch(
            ["bad.fits", "good.fits"],
            prep,
            user_specific_metadata={},
            output_dir=tmp_path,
            write_frame=lambda _result, path: path,
        )

        assert list(results) == ["good.fits"]
        with (tmp_path / scripts.QA_MANIFEST_FILENAME).open(newline="") as f:
            rows = {row["file"]: row for row in csv.DictReader(f)}
        assert rows["bad.fits"]["status"] == "skipped: FrameError"
        assert rows["good.fits"]["status"] == "ok"


class TestQaRecordOkForcedTargets:
    """Unit tests for ``qa_record_ok``'s ``n_forced_measured`` QA column."""

    def test_blank_without_forced_targets(self, by_filter):
        """``n_forced_measured`` is None when the batch has no forced targets."""
        record = scripts.qa_record_ok("a.fits", by_filter(), forced_targets=None)

        assert record["n_forced_measured"] is None

    def test_counts_forced_targets_matching_good_rows(self, by_filter):
        """A forced target at a good row's exact position is counted."""
        # by_filter's two rows are both good (finite/positive/in-bounds) and
        # sit at ra/dec (10.0, 20.0) and (11.0, 21.0); photometry runs at the
        # catalog positions, so a real match lands there essentially exactly.
        forced = SkyCoord([10.0, 11.0], [20.0, 21.0], unit="deg")
        expected_matches = 2

        record = scripts.qa_record_ok("a.fits", by_filter(), forced_targets=forced)

        assert record["n_forced_measured"] == expected_matches

    def test_zero_when_forced_target_has_no_good_row_match(self, by_filter):
        """A forced target far from every good row counts as 0, not None."""
        forced = SkyCoord([200.0], [-50.0], unit="deg")

        record = scripts.qa_record_ok("a.fits", by_filter(), forced_targets=forced)

        assert record["n_forced_measured"] == 0

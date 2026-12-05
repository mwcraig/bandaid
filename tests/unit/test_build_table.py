"""Unit tests for ``build_photometry_table`` and ``calculate_l4_quantities``."""

import warnings

import astropy.units as u
import numpy as np
import pytest
from _helpers import (
    _bright_neighbor_image,
    _fake_phot_factory,
    _make_image_data,
    _make_tan_wcs,
    _peak_image_photometry,
    _single_source_photometry_inputs,
    filter_table,
    make_profile,
)
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.table import Table
from astropy.time import Time

import bandaid.photometry as photometry_module
from bandaid.config import PhotometryConfig, SourceSelectionConfig
from bandaid.photometry import (
    ANNULUS,
    RELATIVE_RADII,
    _MASK_INDEPENDENT_COLUMNS,
    ImageData,
    _aperture_annulus_geometry,
    _peak_box_cutouts,
    build_photometry_table,
    calculate_l4_quantities,
    good_star_mask,
    l4_effective_egain,
    metadata_from_header,
)


class TestBuildPhotometryTable:
    def test_uses_photometry_coords_when_provided(self, mocker):
        """RA/Dec come straight from photometry_coords, not the WCS round-trip."""
        n_stars = 3
        mocker.patch(
            "bandaid.photometry.measure_photometry",
            side_effect=_fake_phot_factory(n_stars),
        )
        wcs = _make_tan_wcs()
        # Centroids near the image center; their WCS sky positions are close to
        # the WCS crval (10, 20) -- deliberately NOT the photometry_coords below.
        centroid_coords = np.array([[245.0, 250.0], [255.0, 260.0], [250.0, 240.0]])
        photometry_coords = SkyCoord(
            ra=[100.0, 150.0, 200.0] * u.deg,
            dec=[-30.0, -10.0, 5.0] * u.deg,
        )
        img = _make_image_data(wcs, centroid_coords, photometry_coords)

        table = build_photometry_table(img, mask=None)

        # ra/dec equal the supplied sky coordinates exactly...
        np.testing.assert_allclose(table["ra"], photometry_coords.ra.degree)
        np.testing.assert_allclose(table["dec"], photometry_coords.dec.degree)

        # ...and are NOT what the WCS round-trip would have produced.
        wcs_radec = wcs.pixel_to_world(centroid_coords[..., 0], centroid_coords[..., 1])
        assert not np.allclose(table["ra"], wcs_radec.ra.degree)
        assert not np.allclose(table["dec"], wcs_radec.dec.degree)

        # Rows line up with the per-star x/y (centroid) columns.
        assert len(table) == n_stars
        assert len(table["ra"]) == len(table["x"])

    def test_airmass_comes_from_resolved_metadata(self, mocker):
        """The airmass column uses img.metadata, not a raw header re-read (#59)."""
        n_stars = 3
        mocker.patch(
            "bandaid.photometry.measure_photometry",
            side_effect=_fake_phot_factory(n_stars),
        )
        wcs = _make_tan_wcs()
        centroid_coords = np.array([[245.0, 250.0], [255.0, 260.0], [250.0, 240.0]])
        img = _make_image_data(wcs, centroid_coords, input_photometry_coords=None)

        table = build_photometry_table(img, mask=None)

        # _make_image_data plants conflicting values: metadata airmass 1.2 vs a
        # raw-header AIRMASS of 9.9. Only the resolved metadata may win.
        np.testing.assert_allclose(table["airmass"], 1.2)

    def test_falls_back_to_wcs_when_no_photometry_coords(self, mocker):
        """With no photometry_coords, RA/Dec are derived from the image WCS."""
        n_stars = 3
        mocker.patch(
            "bandaid.photometry.measure_photometry",
            side_effect=_fake_phot_factory(n_stars),
        )
        wcs = _make_tan_wcs()
        centroid_coords = np.array([[245.0, 250.0], [255.0, 260.0], [250.0, 240.0]])
        img = _make_image_data(wcs, centroid_coords, input_photometry_coords=None)

        table = build_photometry_table(img, mask=None)

        wcs_radec = wcs.pixel_to_world(centroid_coords[..., 0], centroid_coords[..., 1])
        np.testing.assert_allclose(table["ra"], wcs_radec.ra.degree)
        np.testing.assert_allclose(table["dec"], wcs_radec.dec.degree)

    def test_overrides_reach_photometry_and_show_in_output(self, make_test_image):
        """Custom radii/annulus flow through to the real photometry output."""
        # Drive build_photometry_table end-to-end on a real single-source image
        # (no monkeypatching): the overrides only reach the output table meta if
        # build_photometry_table actually forwarded them to measure_photometry.
        radii = [1.0, 2.0]
        annulus = (6, 10)
        image, coords, fwhm, _ = _single_source_photometry_inputs(
            make_test_image,
            annulus=annulus,
        )
        img = _make_image_data(_make_tan_wcs(image.shape), coords, None)
        img.calibrated_data = image

        table = build_photometry_table(
            img,
            mask=None,
            radii=radii,
            annulus=annulus,
        )

        # One flux column per requested radius, and the meta echoes the overrides.
        assert table["fluxes"].shape == (len(coords), len(radii))
        assert table.meta["aperture_radii"] == pytest.approx(radii[0] * fwhm)
        max_aper = max(radii) * fwhm
        expected_annulus = (max(max_aper, annulus[0] * fwhm), annulus[1] * fwhm)
        assert table.meta["annulus_radii"] == pytest.approx(expected_annulus)

    def test_defaults_show_module_constants_in_output(self, make_test_image):
        """With no overrides, the output reflects the module-level constants."""
        image, coords, fwhm, _ = _single_source_photometry_inputs(make_test_image)
        img = _make_image_data(_make_tan_wcs(image.shape), coords, None)
        img.calibrated_data = image

        table = build_photometry_table(img, mask=None)

        assert table.meta["aperture_radii"] == pytest.approx(RELATIVE_RADII[0] * fwhm)
        max_aper = np.max(RELATIVE_RADII) * fwhm
        expected_annulus = (max(max_aper, ANNULUS[0] * fwhm), ANNULUS[1] * fwhm)
        assert table.meta["annulus_radii"] == pytest.approx(expected_annulus)

    def test_min_snr_stamped_on_table_meta(self, make_test_image):
        """The table meta carries the config's min_snr for downstream writers."""
        image, coords, _fwhm, _ = _single_source_photometry_inputs(make_test_image)
        img = _make_image_data(_make_tan_wcs(image.shape), coords, None)
        img.calibrated_data = image

        default_table = build_photometry_table(img, mask=None)
        assert default_table.meta["min_snr"] == SourceSelectionConfig().min_snr

        custom_min_snr = 4.5
        custom_config = PhotometryConfig(
            source_selection=SourceSelectionConfig(min_snr=custom_min_snr)
        )
        custom_table = build_photometry_table(img, mask=None, config=custom_config)
        assert custom_table.meta["min_snr"] == custom_min_snr

    def test_centroid_drift_column(self, mocker):
        """Output has a bool ``centroid_drift`` column reflecting per-star drift."""
        n_stars = 3
        mocker.patch(
            "bandaid.photometry.measure_photometry",
            side_effect=_fake_phot_factory(n_stars),
        )
        wcs = _make_tan_wcs()
        # fwhm in _make_image_data is 2.3, so max_allowed = min(1.0 * 2.3, 4.0)
        # = 2.3 px. Build aligned vs centroid pairs straddling that threshold.
        aligned_coords = np.array([[250.0, 250.0], [250.0, 250.0], [250.0, 250.0]])
        centroid_coords = np.array(
            [
                [250.0, 250.0],  # zero drift -> not flagged
                [250.0 + 1.0, 250.0],  # 1 px drift -> not flagged
                [250.0 + 5.0, 250.0],  # 5 px drift (> 2.3 and > cap) -> flagged
            ],
        )
        img = _make_image_data(
            wcs,
            centroid_coords,
            input_photometry_coords=None,
            aligned_coords=aligned_coords,
        )

        table = build_photometry_table(img, mask=None)

        assert "centroid_drift" in table.colnames
        assert table["centroid_drift"].dtype == bool
        assert len(table["centroid_drift"]) == n_stars
        np.testing.assert_array_equal(
            table["centroid_drift"],
            [False, False, True],
        )

    def test_centroid_method_column_records_how_each_star_was_placed(self, mocker):
        """The table carries the per-row ``centroid_method`` the image recorded."""
        n_stars = 3
        mocker.patch(
            "bandaid.photometry.measure_photometry",
            side_effect=_fake_phot_factory(n_stars),
        )
        centroid_coords = np.array([[245.0, 250.0], [255.0, 260.0], [250.0, 240.0]])
        img = _make_image_data(_make_tan_wcs(), centroid_coords, None)
        img.centroid_method = np.array(["cnn", "plane", "fallback_cnn"])

        table = build_photometry_table(img, mask=None)

        assert list(table["centroid_method"]) == ["cnn", "plane", "fallback_cnn"]

    def test_centroid_method_defaults_to_cnn(self, mocker):
        """An image built without a recorded method was centroided by the CNN."""
        n_stars = 3
        mocker.patch(
            "bandaid.photometry.measure_photometry",
            side_effect=_fake_phot_factory(n_stars),
        )
        centroid_coords = np.array([[245.0, 250.0], [255.0, 260.0], [250.0, 240.0]])
        img = _make_image_data(_make_tan_wcs(), centroid_coords, None)

        table = build_photometry_table(img, mask=None)

        assert list(table["centroid_method"]) == ["cnn"] * n_stars

    def test_centroid_drift_is_measured_from_the_expected_position(self, mocker):
        """With a plane, drift is relative to projected plus plane, not projected."""
        n_stars = 3
        mocker.patch(
            "bandaid.photometry.measure_photometry",
            side_effect=_fake_phot_factory(n_stars),
        )
        aligned_coords = np.full((n_stars, 2), 250.0)
        # A plane offset of 5 px puts the expected position beyond the 2.3 px
        # threshold from the projected one.
        expected = aligned_coords + np.array([5.0, 0.0])
        centroid_coords = expected + np.array([[0.5, 0.0], [5.0, 0.0], [0.0, 0.0]])
        img = _make_image_data(
            _make_tan_wcs(),
            centroid_coords,
            input_photometry_coords=None,
            aligned_coords=aligned_coords,
        )
        img.centroid_expected = expected
        img.centroid_method = np.array(["cnn", "cnn", "plane"])

        table = build_photometry_table(img, mask=None)

        np.testing.assert_array_equal(table["centroid_drift"], [False, True, False])

    # --- Regression tests for issue #57: ``time`` is the mid-exposure JD. ---

    def _time_column(self, mocker, metadata):
        """Build a one-star table overlaying the given metadata; return ``time``."""
        mocker.patch(
            "bandaid.photometry.measure_photometry",
            side_effect=_fake_phot_factory(1),
        )
        img = _make_image_data(_make_tan_wcs(), np.array([[250.0, 250.0]]), None)
        # Overlay rather than replace, keeping _make_image_data's baseline
        # obs_time/airmass so the table can always be built.
        img.metadata = {**img.metadata, **metadata}
        table = build_photometry_table(img, mask=None)
        return float(table["time"][0])

    def test_time_is_mid_exposure_for_stacked_frames(self, mocker):
        """``time`` is the obs_time start plus half the effective stack exposure."""
        # 60 subs of 10 s: mid-exposure is 300 s after the obs_time start
        # ("2020-01-01T00:00:00" in _make_image_data's metadata). Recording the
        # start would be wrong by 5 minutes for this stack (issue #57).
        exposure = 10.0
        stack = 60
        start_jd = Time("2020-01-01T00:00:00").jd

        time = self._time_column(
            mocker,
            {"egain": 1.0, "exposure": exposure, "stack": stack},
        )

        expected = start_jd + exposure * stack / 2.0 / 86400.0
        assert time == pytest.approx(expected, abs=1e-9)
        # And it is distinguishable from the old start-time convention.
        assert time != pytest.approx(start_jd, abs=1.0 / 86400.0)

    def test_time_mid_exposure_defaults_to_single_sub(self, mocker):
        """Without a ``stack`` count, ``time`` shifts by half one exposure."""
        exposure = 10.0
        start_jd = Time("2020-01-01T00:00:00").jd

        time = self._time_column(mocker, {"egain": 1.0, "exposure": exposure})

        assert time == pytest.approx(start_jd + exposure / 2.0 / 86400.0, abs=1e-9)

    def test_time_falls_back_to_start_when_exposure_unknown(self, mocker):
        """With no exposure metadata the obs_time start is recorded."""
        start_jd = Time("2020-01-01T00:00:00").jd

        time = self._time_column(mocker, {"egain": 1.0})

        assert time == pytest.approx(start_jd, abs=1e-9)

    def _egain_passed_to_measure(self, mocker, egain, filter_name=None):
        """Build a one-star table and return the egain handed to measure_photometry."""
        stub = mocker.patch(
            "bandaid.photometry.measure_photometry",
            side_effect=_fake_phot_factory(1),
        )
        img = _make_image_data(_make_tan_wcs(), np.array([[250.0, 250.0]]), None)
        img.metadata = {**img.metadata, "egain": egain}
        build_photometry_table(img, mask=None, filter_name=filter_name)
        return stub.call_args.args[3]

    def test_filter_name_picks_the_channel_egain(self, mocker):
        """With a per-channel egain mapping, the named channel's gain is used."""
        egain = {"TR": 0.046, "TG": 0.075, "TB": 0.07}

        used = self._egain_passed_to_measure(mocker, egain, filter_name="TB")

        assert used == pytest.approx(0.07)

    def test_time_comes_from_resolved_obs_time(self, mocker):
        """``time`` uses the header_map-resolved obs_time, not raw DATE-OBS (#59)."""
        # A dialect whose observation time lives under DATE-LOC; the raw header
        # in _make_image_data still carries a (different) DATE-OBS, which must
        # not be consulted.
        custom_map = {"obs_time": "@DATE-LOC", "egain": 1.0, "airmass": 1.5}
        profile = make_profile(name="Renamed", header_map=custom_map, gain_setting=None)
        header = fits.Header()
        header["NAXIS1"] = 50
        header["NAXIS2"] = 50
        header["DATE-LOC"] = "2021-05-05T05:00:00"
        metadata = metadata_from_header(header, profile=profile)

        time = self._time_column(mocker, metadata)

        assert time == pytest.approx(Time("2021-05-05T05:00:00").jd, abs=1e-9)

    # --- Regression tests for issue #52: the broken ``sky`` column is gone; ---
    # --- ``bkgd_count`` is the correct per-star per-pixel background.       ---

    @staticmethod
    def _uniform_frame_image(data, coords) -> ImageData:
        """Wrap a plain background frame + pixel coords in an ImageData."""
        img = _make_image_data(_make_tan_wcs(data.shape), coords, None)
        img.calibrated_data = data
        return img

    @pytest.mark.parametrize("channel", ["TR", "TG", "TB", "L4"])
    def test_bkgd_count_is_true_per_pixel_sky_on_every_channel(
        self, channel, bayer_masks_rggb
    ):
        """
        A uniform frame reports the true per-pixel sky on TR/TG/TB/L4 (#52).

        The removed ``sky`` column under-reported the per-pixel sky by the Bayer
        fill factor (~2.7x/5.0x/2.3x low on TR/TG/TB); ``bkgd_count`` -- the
        per-star sigma-clipped annulus background -- is the correct value on
        every channel, and there must be no ``sky`` column left to mislead.
        """
        true_sky = 10.0
        shape = (256, 256)
        # A mask of None measures the whole frame, which is what L4 reports.
        masks = {**bayer_masks_rggb(shape), "L4": None}
        coords = np.array([[100.0, 100.0], [150.0, 120.0], [90.0, 160.0]])
        img = self._uniform_frame_image(np.full(shape, true_sky), coords)

        table = build_photometry_table(img, masks[channel])

        assert "sky" not in table.colnames
        np.testing.assert_allclose(
            np.asarray(table["bkgd_count"]),
            true_sky,
            rtol=0.05,
        )

    def test_bkgd_count_is_per_star_not_a_frame_wide_scalar(self):
        """
        Stars on either side of a sky step report their own local background.

        The removed ``sky`` column collapsed the whole frame to one scalar; the
        surviving ``bkgd_count`` must track each star's local annulus (#52).
        """
        true_sky = 10.0
        shape = (256, 256)
        # Left half sky=10, right half sky=40; one star centered in each half.
        data = np.full(shape, true_sky)
        data[:, 128:] = 4 * true_sky
        coords = np.array([[60.0, 128.0], [200.0, 128.0]])  # (x, y)
        img = self._uniform_frame_image(data, coords)

        table = build_photometry_table(img, mask=None)

        assert "sky" not in table.colnames
        bkgd = np.asarray(table["bkgd_count"])
        assert bkgd[0] != bkgd[1]
        np.testing.assert_allclose(bkgd, [true_sky, 4 * true_sky], rtol=0.05)

    def test_l4_columns_are_the_built_columns_minus_the_unrecombinable(self):
        """
        L4 has every built column except those not recombined across TR/TG/TB.

        A column added to ``build_photometry_table`` that
        ``calculate_l4_quantities`` neither copies nor recombines would
        silently be missing from L4, so compare the real tables.
        """
        coords = np.array([[40.0, 40.0], [90.0, 80.0]])
        table = build_photometry_table(
            self._uniform_frame_image(np.full((128, 128), 10.0), coords), mask=None
        )

        l4 = calculate_l4_quantities({"TR": table, "TG": table, "TB": table}, egain=0.5)

        assert set(table.colnames) - set(l4.colnames) == {
            "fluxes",
            "total_bkg",
            "bkgd_std",
        }
        assert set(l4.colnames) <= set(table.colnames)

    # --- Per-frame peak cutouts and aperture geometry cached on ImageData ---

    @pytest.mark.parametrize("kwarg", ["peak_cutouts", "geometry"])
    def test_precomputed_kwargs_no_longer_accepted(self, make_test_image, kwarg):
        """``build_photometry_table`` takes no ``peak_cutouts``/``geometry`` kwargs."""
        image, coords, _fwhm, mask = _single_source_photometry_inputs(make_test_image)
        img = _make_image_data(_make_tan_wcs(image.shape), coords, None)
        img.calibrated_data = image

        with pytest.raises(TypeError, match=kwarg):
            build_photometry_table(img, mask=mask, **{kwarg: None})

    def test_cutouts_and_geometry_computed_once_across_channels(
        self, make_test_image, mocker
    ):
        """Repeated calls on one frame reuse the cached cutouts and geometry."""
        image, coords, fwhm, mask = _single_source_photometry_inputs(make_test_image)
        img = _make_image_data(_make_tan_wcs(image.shape), coords, None)
        img.calibrated_data = image
        img.fwhm = fwhm
        cutouts = mocker.spy(photometry_module, "_peak_box_cutouts")
        geometry = mocker.spy(photometry_module, "_aperture_annulus_geometry")

        build_photometry_table(img, mask=mask)
        build_photometry_table(img, mask=None)

        assert cutouts.call_count == 1
        assert geometry.call_count == 1

    def test_peak_cutouts_cached_per_frame(self, make_test_image):
        """``ImageData.peak_cutouts`` computes once and returns the same object."""
        image, coords, fwhm, _ = _single_source_photometry_inputs(make_test_image)
        img = _make_image_data(_make_tan_wcs(image.shape), coords, None)
        img.calibrated_data = image
        img.fwhm = fwhm

        first = img.peak_cutouts()

        assert img.peak_cutouts() is first
        np.testing.assert_array_equal(first, _peak_box_cutouts(image, coords, fwhm))

    def test_aperture_geometry_cached_for_same_key(self, make_test_image):
        """The same resolved ``(radii, annulus)`` returns the cached geometry."""
        image, coords, fwhm, _ = _single_source_photometry_inputs(make_test_image)
        img = _make_image_data(_make_tan_wcs(image.shape), coords, None)
        img.fwhm = fwhm

        first = img.aperture_geometry(RELATIVE_RADII, ANNULUS)

        # The key is the values, not the container identity.
        assert img.aperture_geometry(list(RELATIVE_RADII), tuple(ANNULUS)) is first
        expected = _aperture_annulus_geometry(fwhm, RELATIVE_RADII, ANNULUS)
        np.testing.assert_array_equal(first.apertures_radii_px, expected[0])
        assert first.annulus_radii_px == expected[1]

    def test_aperture_geometry_recomputed_on_key_mismatch(self, make_test_image):
        """An override after the cache is warm gets its own geometry back."""
        image, coords, fwhm, _ = _single_source_photometry_inputs(make_test_image)
        img = _make_image_data(_make_tan_wcs(image.shape), coords, None)
        img.fwhm = fwhm
        default = img.aperture_geometry(RELATIVE_RADII, ANNULUS)

        override = img.aperture_geometry([1.0, 2.0], (6, 10))

        assert override is not default
        np.testing.assert_allclose(
            override.apertures_radii_px, np.array([1.0, 2.0]) * fwhm
        )
        assert override.annulus_radii_px[1] == pytest.approx(10 * fwhm)
        # The one-slot cache now holds the override; asking for the defaults
        # again recomputes them correctly rather than returning stale values.
        again = img.aperture_geometry(RELATIVE_RADII, ANNULUS)
        np.testing.assert_array_equal(
            again.apertures_radii_px, default.apertures_radii_px
        )

    def test_override_through_warm_cache_reaches_output(self, make_test_image):
        """Overrides reach the table even when the geometry cache is warm."""
        radii = [1.0, 2.0]
        annulus = (6, 10)
        image, coords, fwhm, _ = _single_source_photometry_inputs(
            make_test_image, annulus=annulus
        )
        img = _make_image_data(_make_tan_wcs(image.shape), coords, None)
        img.calibrated_data = image
        build_photometry_table(img, mask=None)  # warm the cache with defaults

        table = build_photometry_table(img, mask=None, radii=radii, annulus=annulus)

        assert table["fluxes"].shape == (len(coords), len(radii))
        assert table.meta["aperture_radii"] == pytest.approx(radii[0] * fwhm)


class TestCalculateL4Quantities:
    """Unit tests for the RGB->L4 combination ``calculate_l4_quantities``."""

    def test_missing_channel_raises(self):
        """A missing TR/TG/TB channel raises an actionable ValueError."""
        by_filter = {"TR": Table(), "TG": Table()}
        with pytest.raises(ValueError, match=r"\['TB'\]"):
            calculate_l4_quantities(by_filter, 0.5)

    def test_combines_rgb_filters(self):
        """L4 columns are the documented combinations of the TR/TG/TB tables."""
        egain = 0.5

        by_filter = {
            "TR": filter_table([100, 200], [10, 12], [5, 6], [2, 3], [50, 90]),
            "TG": filter_table([110, 210], [11, 13], [4, 7], [1, 2], [70, 80]),
            "TB": filter_table([120, 220], [9, 14], [6, 5], [3, 1], [60, 95]),
        }
        final_data = calculate_l4_quantities(by_filter, egain)

        tr, tg, tb = by_filter["TR"], by_filter["TG"], by_filter["TB"]
        expected_tot = tr["tot_count"] + tg["tot_count"] + tb["tot_count"]
        expected_area = tr["aperture_area"] + tg["aperture_area"] + tb["aperture_area"]
        expected_bkgd = (
            tr["bkgd_count"] * tr["aperture_area"]
            + tg["bkgd_count"] * tg["aperture_area"]
            + tb["bkgd_count"] * tb["aperture_area"]
        ) / expected_area
        expected_peak = np.max(
            [tr["peak_count"], tg["peak_count"], tb["peak_count"]],
            axis=0,
        )
        expected_err = np.sqrt(
            (
                tr["bkgd_std"] ** 2 * tr["aperture_area"]
                + tg["bkgd_std"] ** 2 * tg["aperture_area"]
                + tb["bkgd_std"] ** 2 * tb["aperture_area"]
            )
            + expected_tot / egain
        )
        expected_snr = expected_tot / expected_err

        np.testing.assert_allclose(final_data["tot_count"], expected_tot)
        np.testing.assert_allclose(final_data["aperture_area"], expected_area)
        np.testing.assert_allclose(final_data["bkgd_count"], expected_bkgd)
        np.testing.assert_allclose(final_data["peak_count"], expected_peak)
        np.testing.assert_allclose(final_data["count_err"], expected_err)
        np.testing.assert_allclose(final_data["snr"], expected_snr)

    def test_reject_flag_columns_carry_onto_l4(self):
        """A flag column listed in ``reject_flags`` reaches L4 and drops the star."""
        by_filter = {
            "TR": filter_table([100, 200], [10, 12], [5, 6], [2, 3], [50, 90]),
            "TG": filter_table([110, 210], [11, 13], [4, 7], [1, 2], [70, 80]),
            "TB": filter_table([120, 220], [9, 14], [6, 5], [3, 1], [60, 95]),
        }
        for table in by_filter.values():
            table["core_replaced"] = np.array([False, True])
            table.meta["reject_flags"] = ("core_replaced",)

        l4 = calculate_l4_quantities(by_filter, 0.5)

        assert list(l4["core_replaced"]) == [False, True]
        assert l4.meta["reject_flags"] == ("core_replaced",)
        good = good_star_mask(l4, {"width": 100, "height": 100})
        assert list(good) == [True, False]

    def test_per_channel_egain_sums_the_channel_poisson_terms(self):
        """With one gain per channel the Poisson variance is summed per channel."""
        egain = {"TR": 0.046, "TG": 0.075, "TB": 0.07}
        by_filter = {
            "TR": filter_table([100, 200], [10, 12], [5, 6], [2, 3], [50, 90]),
            "TG": filter_table([110, 210], [11, 13], [4, 7], [1, 2], [70, 80]),
            "TB": filter_table([120, 220], [9, 14], [6, 5], [3, 1], [60, 95]),
        }
        final_data = calculate_l4_quantities(by_filter, egain)

        tr, tg, tb = by_filter["TR"], by_filter["TG"], by_filter["TB"]
        expected_tot = tr["tot_count"] + tg["tot_count"] + tb["tot_count"]
        poisson = (
            tr["tot_count"] / egain["TR"]
            + tg["tot_count"] / egain["TG"]
            + tb["tot_count"] / egain["TB"]
        )
        expected_err = np.sqrt(
            tr["bkgd_std"] ** 2 * tr["aperture_area"]
            + tg["bkgd_std"] ** 2 * tg["aperture_area"]
            + tb["bkgd_std"] ** 2 * tb["aperture_area"]
            + poisson
        )

        np.testing.assert_allclose(final_data["count_err"], expected_err)
        np.testing.assert_allclose(final_data["snr"], expected_tot / expected_err)

    def test_peak_count_is_a_real_cross_channel_max(
        self, make_test_image, bayer_masks_rggb
    ):
        """
        The L4 peak max varies with genuinely different channel peaks (#54).

        Before issue #54 the channel mask was never applied to the peak
        cutout, so the TR/TG/TB ``peak_count`` inputs were bit-identical and
        the "max across channels" was a no-op. Measured end-to-end through
        ``measure_photometry`` per channel, the inputs must now differ for
        every star and the L4 value must be their elementwise maximum.
        """
        image, coords = _bright_neighbor_image(make_test_image)
        masks = bayer_masks_rggb(image.shape)

        by_filter = {}
        for name, mask in masks.items():
            phot = _peak_image_photometry(image, coords, mask)
            by_filter[name] = filter_table(
                phot["tot_count"],
                phot["aperture_area"],
                phot["bkgd_count"],
                phot["bkgd_std"],
                phot["peak_count"],
            )

        final_data = calculate_l4_quantities(by_filter, egain=1.0)

        channel_peaks = np.array(
            [by_filter[c]["peak_count"] for c in ("TR", "TG", "TB")],
        )
        # The per-channel inputs genuinely differ for every star ...
        assert np.all(np.ptp(channel_peaks, axis=0) > 0)
        # ... so the cross-channel max is a real max, not a no-op.
        np.testing.assert_array_equal(
            np.asarray(final_data["peak_count"]),
            channel_peaks.max(axis=0),
        )

    def test_peak_count_ignores_a_single_channel_nan(self):
        """
        One channel's NaN peak does not make the L4 peak NaN.

        ``measure_photometry`` returns a NaN ``peak_count`` for a channel whose
        edge-clipped peak box holds no unmasked pixel while that channel's
        ``tot_count`` stays finite. The L4 peak must be the max of the finite
        channel peaks, or ``good_star_mask`` drops a star two channels measured
        fine. Only a star with no finite channel peak at all is NaN, and that
        without a ``RuntimeWarning``.
        """
        by_filter = {
            "TR": filter_table([100, 200], [10, 12], [5, 6], [2, 3], [50, np.nan]),
            "TG": filter_table([110, 210], [11, 13], [4, 7], [1, 2], [np.nan, np.nan]),
            "TB": filter_table([120, 220], [9, 14], [6, 5], [3, 1], [np.nan, np.nan]),
        }

        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            final_data = calculate_l4_quantities(by_filter, egain=0.5)

        np.testing.assert_array_equal(final_data["peak_count"], [50.0, np.nan])

    def test_l4_table_meta_and_copied_columns_come_from_tr(self):
        """
        The mask-independent columns and meta come across from TR unchanged.

        fluxes/total_bkg/bkgd_std are not recombined across TR/TG/TB and have
        no L4-consistent meaning, so they never appear (issue #21).
        """
        by_filter = {
            "TR": filter_table([100, 200], [10, 12], [5, 6], [2, 3], [50, 90]),
            "TG": filter_table([110, 210], [11, 13], [4, 7], [1, 2], [70, 80]),
            "TB": filter_table([120, 220], [9, 14], [6, 5], [3, 1], [60, 95]),
        }

        final_data = calculate_l4_quantities(by_filter, egain=0.5)

        for col in _MASK_INDEPENDENT_COLUMNS:
            np.testing.assert_array_equal(final_data[col], by_filter["TR"][col])
        assert final_data.meta == by_filter["TR"].meta

    def test_zero_denominators_do_not_warn(self):
        """
        Zero aperture area / error make the L4 divisions NaN without warning.

        Dropped or blocked stars can sum to zero aperture area and zero error,
        so the ``bkgd_count`` (``.../aperture_area``) and ``snr``
        (``tot_count/count_err``) divisions legitimately hit ``0/0``. The NaN is
        an expected intermediate filtered downstream, so the function must not
        spray ``RuntimeWarning: invalid value encountered in divide``.
        """
        egain = 0.5

        # Every channel of the single star has zero aperture area and zero
        # error: aperture_area sums to 0 (bkgd_count = 0/0) and count_err is
        # sqrt(0) = 0 (snr = 0/0).
        by_filter = {
            "TR": filter_table([0.0], [0.0], [5.0], [0.0], [0.0]),
            "TG": filter_table([0.0], [0.0], [4.0], [0.0], [0.0]),
            "TB": filter_table([0.0], [0.0], [6.0], [0.0], [0.0]),
        }
        with warnings.catch_warnings():
            # Promote RuntimeWarning specifically to an error so the test fails
            # if the function emits it; other warning categories are left untouched.
            warnings.simplefilter("error", RuntimeWarning)
            final_data = calculate_l4_quantities(by_filter, egain)

        assert np.isnan(final_data["bkgd_count"][0])
        assert np.isnan(final_data["snr"][0])


class TestL4EffectiveEgain:
    """``l4_effective_egain`` summarises the L4 channel's gain in one number."""

    @staticmethod
    def _rgb(tr, tg, tb) -> dict:
        ones = [1.0] * len(tr)
        return {
            "TR": filter_table(tr, ones, ones, ones, ones),
            "TG": filter_table(tg, ones, ones, ones, ones),
            "TB": filter_table(tb, ones, ones, ones, ones),
        }

    def test_scalar_egain_is_returned_unchanged(self):
        """With one gain for every channel, L4 has that gain too."""
        by_filter = self._rgb([300, 100], [100, 100], [50, 100])

        assert l4_effective_egain(by_filter, 0.5) == pytest.approx(0.5)

    def test_median_of_the_per_star_effective_gain(self):
        """L4 takes the median of the per-star gains that reproduce the variance."""
        egain = {"TR": 0.046, "TG": 0.075, "TB": 0.075}
        tr, tg, tb = [300.0, 100.0, 50.0], [100.0, 100.0, 100.0], [50.0, 100.0, 300.0]
        by_filter = self._rgb(tr, tg, tb)

        tr, tg, tb = np.array(tr), np.array(tg), np.array(tb)
        per_star = (tr + tg + tb) / (tr / 0.046 + tg / 0.075 + tb / 0.075)
        expected = np.median(per_star)
        # The median is the balanced star, and differs from the mean.
        assert expected == pytest.approx(per_star[1])
        assert expected != pytest.approx(per_star.mean())

        assert l4_effective_egain(by_filter, egain) == pytest.approx(expected)

    def test_stars_without_a_positive_count_in_every_channel_are_left_out(self):
        """A star with a non-positive channel count has no gain and is skipped."""
        egain = {"TR": 0.046, "TG": 0.075, "TB": 0.075}
        tr, tg, tb = [300.0, -5.0, 50.0], [100.0, 100.0, 100.0], [50.0, 100.0, 300.0]
        by_filter = self._rgb(tr, tg, tb)

        tr, tg, tb = np.array(tr), np.array(tg), np.array(tb)
        per_star = (tr + tg + tb) / (tr / 0.046 + tg / 0.075 + tb / 0.075)
        expected = np.median(per_star[[0, 2]])

        assert l4_effective_egain(by_filter, egain) == pytest.approx(expected)

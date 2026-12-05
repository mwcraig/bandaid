"""
Shared pure helpers for the split ``bandaid.photometry`` / ``bandaid.scripts`` tests.

These are plain importable functions (not fixtures) because they take arguments
and build objects; the split ``test_*`` files import from here rather than each
carrying its own copy. Fixtures that need pytest wiring live in ``conftest.py``.
"""

from types import SimpleNamespace

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.stats import gaussian_fwhm_to_sigma
from astropy.table import Table
from astropy.wcs import WCS

from bandaid import measure_photometry, scripts
from bandaid.config import InstrumentProfile, PhotometryConfig
from bandaid.instruments import load_instrument
from bandaid.photometry import (
    ANNULUS,
    RELATIVE_RADII,
    CalibrationResult,
    ImageData,
    LoadedFrame,
)

# The bundled Seestar50 auto-detection rule, so tests that mean "the Seestar
# rule" follow profile.json instead of restating its literal.
SEESTAR_RULE = load_instrument("Seestar50").header_match[0]

# The bundled Seestar50 plate scale (arcsec/px), read from profile.json so the
# test WCSs cannot drift from the profile when it is re-measured.
SEESTAR_PIXSCALE = load_instrument("Seestar50").header_map["pixscale"]


def make_profile(**fields: object) -> InstrumentProfile:
    """
    Build an `InstrumentProfile` from ``fields``.

    The three fields without a default take the bundled Seestar50 profile's
    values unless given; every other field not given takes its class default.
    """
    seestar = load_instrument("Seestar50")
    required = {
        "photometry_faint_mag_limit": seestar.photometry_faint_mag_limit,
        "max_plane_rms_pix": seestar.max_plane_rms_pix,
        "gain_setting": seestar.gain_setting,
    }
    return InstrumentProfile(**{**required, **fields})


# The per-channel gains the bundled Seestar50 profile is expected to carry.
SEESTAR_EGAIN = {"TR": 0.046, "TG": 0.076, "TB": 0.078}

# Fixed random seed for reproducible noise in generated test images.
SEED = 843032

# FWHM of the peak_count test image; the bright neighbor in ``_bright_neighbor_image``
# sits well outside the ~2*FWHM peak box at this width.
_PEAK_IMAGE_FWHM = 3.0


def _single_source_photometry_inputs(make_test_image, fwhm=2.3, annulus=ANNULUS):
    """
    Build a noiseless single-source image and the ``measure_photometry`` inputs.

    Parameters
    ----------
    make_test_image : callable
        The ``make_test_image`` fixture factory.
    fwhm : float, optional
        FWHM (pixels) of the Gaussian source.
    annulus : tuple, optional
        Annulus (in FWHM) the image must be large enough to contain.

    Returns
    -------
    tuple
        ``(image, coords, fwhm, mask)`` ready to pass to ``measure_photometry``.
    """
    image_side = max(max(annulus) * fwhm * 2, 100)
    image_size = (image_side, image_side)
    source_x = image_size[1] / 2
    source_y = image_size[0] / 2
    source_properties = Table(
        {
            "amplitude": [100],
            "x_mean": [source_x],
            "y_mean": [source_y],
            "x_stddev": [fwhm * gaussian_fwhm_to_sigma],
            "y_stddev": [fwhm * gaussian_fwhm_to_sigma],
        },
    )
    image = make_test_image(
        image_size=image_size,
        source_properties=source_properties,
        include_noise=False,
        noise_mean=0,
        noise_stddev=0,
        seed=SEED,
    )
    coords = np.array([[source_x, source_y]])
    mask = np.zeros(image_size, dtype=bool)
    return image, coords, fwhm, mask


def _bright_neighbor_image(make_test_image, fwhm=_PEAK_IMAGE_FWHM, sky=10.0):
    """
    Build a test image with a faint target, a bright close neighbor, and a control.

    The target (peak ~110 with sky) has a 5000-count neighbor 10 px away --
    outside the 1-FWHM aperture and the ~2*FWHM peak box, but inside the old
    fixed 25x25 peak box. An identical isolated control star sits far from
    both. Both measured stars are centered on even (x, y) pixels, i.e. on R
    pixels of a top-down RGGB mosaic.

    Parameters
    ----------
    make_test_image : callable
        The ``make_test_image`` fixture factory.
    fwhm : float, optional
        FWHM (pixels) of the Gaussian sources.
    sky : float, optional
        Constant sky pedestal added to the image.

    Returns
    -------
    tuple
        ``(image, coords)`` where ``coords`` holds the target and the isolated
        control star (the bright neighbor is deliberately not measured).
    """
    shape = (200, 200)
    sigma = fwhm * gaussian_fwhm_to_sigma
    source_properties = Table(
        {
            "amplitude": [100.0, 5000.0, 100.0],
            "x_mean": [100.0, 110.0, 40.0],
            "y_mean": [100.0, 100.0, 40.0],
            "x_stddev": [sigma] * 3,
            "y_stddev": [sigma] * 3,
        },
    )
    image = make_test_image(shape, source_properties, include_noise=False) + sky
    coords = np.array([[100.0, 100.0], [40.0, 40.0]])
    return image, coords


def _peak_image_photometry(image, centroid_coords, mask, peak_cutouts=None):
    """
    Run ``measure_photometry`` on the bright-neighbor test image.

    Parameters
    ----------
    image : numpy.ndarray
        Image from `_bright_neighbor_image`.
    centroid_coords : numpy.ndarray
        Measured centroid coordinates.
    mask : numpy.ndarray or None
        Bayer channel mask (True = excluded), or None for the full frame.
    peak_cutouts : numpy.ndarray or None, optional
        Precomputed peak-count box cutouts forwarded to
        ``measure_photometry``. By default None.

    Returns
    -------
    dict
        The ``measure_photometry`` output.
    """
    return measure_photometry(
        image,
        centroid_coords,
        _PEAK_IMAGE_FWHM,
        1.0,
        mask,
        radii=(1.0,),
        annulus=(5.0, 8.0),
        peak_cutouts=peak_cutouts,
    )


def _make_tan_wcs(image_size=(500, 500), crval=(10.0, 20.0), pixscale=SEESTAR_PIXSCALE):
    """
    Build a simple TAN WCS centered at ``crval`` for the given image size.

    ``pixscale`` (arcsec/pixel) sets the plate scale and defaults to the bundled
    Seestar50 value. Pass a different value to build a wrong-scale WCS for the
    plate-scale check tests.
    """
    wcs = WCS(naxis=2)
    wcs.wcs.crpix = [image_size[1] / 2, image_size[0] / 2]
    wcs.wcs.crval = list(crval)
    wcs.wcs.cdelt = [-pixscale / 3600, pixscale / 3600]
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    return wcs


def _seestar_header(*, with_stackcnt=True):
    """Build a FITS header carrying the keys referenced by ``basic.json``."""
    header = fits.Header()
    header["DATE-OBS"] = "2024-01-01T00:00:00"
    header["SITELAT"] = 40.0
    header["SITELONG"] = -105.0
    header["SITEELEV"] = 1600.0
    header["obscode"] = "ABC"
    header["FILTER"] = "L"
    header["EXPTIME"] = 10.0
    header["CREATOR"] = "ZWO Seestar S50"
    header["INSTRUME"] = "Seestar S50"
    header["PROGRAM"] = "SeestarApp"
    header["BAYERPAT"] = "RGGB"
    header["GAIN"] = 80
    header["DEC"] = 20.0
    header["RA"] = 10.0
    header["OBJECT"] = "WASP-12"
    header["TELESCOP"] = "Seestar"
    header["NAXIS1"] = 1080
    header["NAXIS2"] = 1920
    if with_stackcnt:
        header["STACKCNT"] = 7
    return header


def _fake_phot_factory(n_stars):
    """
    Return a stub for ``measure_photometry`` sized for ``n_stars`` sources.

    The stub bypasses the real aperture photometry (which needs realistic image
    data) so the tests can exercise only the RA/Dec column logic in
    ``build_photometry_table``. Shapes mirror the real return value: scalar-per-
    star arrays plus ``(n_stars, len(RELATIVE_RADII))`` arrays for the
    aperture-resolved quantities.
    """
    n_radii = len(RELATIVE_RADII)

    def _fake_measure_photometry(*_args: object, **_kwargs: object) -> dict:
        return {
            "tot_count": np.arange(n_stars, dtype=float),
            "count_err": np.ones(n_stars),
            "bkgd_count": np.ones(n_stars),
            "bkgd_std": np.ones(n_stars),
            "peak_count": np.ones(n_stars),
            "snr": np.ones(n_stars),
            "total_bkg": np.ones((n_stars, n_radii)),
            "fluxes": np.ones((n_stars, n_radii)),
            "aperture_radii": 1.0,
            "annulus_radii": (5.0, 8.0),
            "aperture_area": np.ones(n_stars),
        }

    return _fake_measure_photometry


def _make_image_data(
    wcs, centroid_coords, input_photometry_coords, aligned_coords=None
):
    """
    Build an ImageData with just enough fields for build_photometry_table.

    ``aligned_coords`` defaults to ``centroid_coords`` (zero drift) but can be
    supplied to exercise the centroid-drift flag.
    """
    if aligned_coords is None:
        aligned_coords = centroid_coords
    header = fits.Header()
    # Deliberately different from the resolved metadata's obs_time/airmass
    # below: the table must come from the resolved metadata, not a raw header
    # re-read (issue #59).
    header["DATE-OBS"] = "1999-12-31T00:00:00"
    header["AIRMASS"] = 9.9
    return ImageData(
        calibrated_data=np.zeros((50, 50)),
        coords=centroid_coords,
        fwhm=2.3,
        centroid_coords=centroid_coords,
        aligned_coords=aligned_coords,
        wcs=wcs,
        header=header,
        input_photometry_coords=input_photometry_coords,
        metadata={"egain": 1.0, "airmass": 1.2, "obs_time": "2020-01-01T00:00:00"},
    )


def align_coords(n):
    """Build an ``(n, 2)`` float coordinate array of ``0, 1, ... 2n-1``."""
    return np.arange(n * 2, dtype=float).reshape(n, 2)


def filter_table(tot, area, bkgd, bkgd_std, peak):
    """
    Build a per-channel photometry table for ``calculate_l4_quantities`` tests.

    Carries the phot columns L4 recombines plus stand-ins for the
    mask-independent columns and meta ``calculate_l4_quantities`` copies from
    TR, so the table satisfies its input contract.
    """
    t = Table()
    t["tot_count"] = np.array(tot, dtype=float)
    t["aperture_area"] = np.array(area, dtype=float)
    t["bkgd_count"] = np.array(bkgd, dtype=float)
    t["bkgd_std"] = np.array(bkgd_std, dtype=float)
    t["peak_count"] = np.array(peak, dtype=float)
    n = len(t)
    for col in ("time", "airmass", "ra", "dec", "x", "y"):
        t[col] = np.arange(n, dtype=float)
    t["stars_in_exp"] = n
    t["centroid_drift"] = np.zeros(n, dtype=bool)
    t["centroid_method"] = np.full(n, "cnn")
    t.meta.update(
        {
            "fwhm": 3.0,
            "aperture_radii": [3.0],
            "annulus_radii": [6.0, 9.0],
            "min_snr": 5.0,
        }
    )
    return t


class _Region:
    """Minimal stand-in for an eloy detection region exposing ``.centroid``."""

    def __init__(self, y, x) -> None:
        self.centroid = (y, x)


def five_diagonal_regions(data, threshold=5, opening=5):  # noqa: ARG001
    """Detection stub returning five regions at ``(10i, 10i)`` for ``i`` in 1..5."""
    return [_Region(10 * i, 10 * i) for i in range(1, 6)]


def _consistency_header(**overrides: object) -> dict:
    """
    A Seestar-dialect header satisfying ``check_frame_consistency``'s resolution.

    CREATOR is required because the Seestar ``header_map`` resolves
    ``tel_manufac`` with a ``!CREATOR`` directive; every other key the template
    references falls back to None when absent.
    """
    header = {
        "NAXIS1": 1080,
        "NAXIS2": 1920,
        "RA": 10.0,
        "DEC": 0.0,
        "CREATOR": "ZWO Seestar S50",
        "GAIN": 80,
        # Needed per frame by an fk5/"date" profile (the bundled Seestar50).
        "DATE-OBS": "2026-04-28T03:03:43",
    }
    header.update(overrides)
    return header


def _batch_metadata():
    """Return a metadata dict like the one ``calibration_sequence`` produces."""
    return {
        "site_lat": 40.0,
        "site_lon": -105.0,
        "site_elev": 1600.0,
        "observer": "ABC",
        "block_filter": "L",
        "exposure": 10.0,
        "tel_manufac": "ZWO",
        "tel_model": "Seestar S50",
        "tel_firmware": "SeestarApp",
        "adc_depth": 12,
        "largest_usable_adu_value": 50000,
        "refframe": "ICRS",
        "stack": None,
        "ra": 10.0,
        "dec": 0.0,
        "obs_time": "2026-04-28T03:03:43.270038",
        "fov_rad": 0.74,
        "pixscale": 2.4,
        "width": 1080,
        "height": 1920,
        "bayerpat": "GRBG",
        "roworder": "top-down",
        "ybayroff": 0,
        "egain": 0.3116,
    }


def _batch_radecs_mags():
    """
    Sky positions + mags with one tight equal-brightness pair to be dropped.

    The first two stars sit ~1 arcsec apart at equal magnitude, so both are
    contaminated; the remaining two are degrees away and survive.
    """
    radecs = np.array(
        [
            [10.0, 0.0],
            [10.0 + 1.0 / 3600.0, 0.0],
            [10.1, 0.0],
            [10.2, 0.0],
        ],
    )
    mags = np.array([12.0, 12.0, 10.0, 11.0])
    return radecs, mags


def _stub_load_frame(mocker, shape=(4, 4)):
    """
    Stub ``scripts._load_frame`` with a zero-filled frame and a detectable header.

    The single place the ``prepare_batch`` tests neutralize the frame loader,
    so a change to ``LoadedFrame``'s constructor or ``_load_frame``'s signature
    is one edit here rather than a copy-pasted lambda per test. The header
    carries just enough (``INSTRUME``) for a default (``instrument=None``)
    ``PhotometryConfig`` to auto-detect Seestar50, matching what these tests
    exercised before auto-detection existed -- a test that needs to exercise
    detection itself builds its own ``LoadedFrame``.

    Parameters
    ----------
    mocker : pytest_mock.MockerFixture
        The pytest-mock fixture used to install the stub.
    shape : tuple of int, optional
        Shape of the zero-filled data array. Default ``(4, 4)``.
    """
    mocker.patch(
        "bandaid.scripts._load_frame",
        side_effect=lambda _f: LoadedFrame(
            np.zeros(shape), {"INSTRUME": "Seestar S50"}
        ),
    )


def _patch_prep(mocker, *, metadata=None, radecs_mags=None, fwhm_pix=2.0):
    """
    Patch the heavy ``prepare_batch`` externals; return the mocks plus the data.

    Patches ``scripts.calibration_sequence`` (to return the given/default
    metadata, radecs/mags and fwhm), ``scripts.query_field_catalog`` (to return
    the given/default radecs/mags) and ``scripts._load_frame`` (via
    `_stub_load_frame`). Also relaxes ``N_GAIA_STARS_ALIGN_RETRY`` to 1, since
    these tests exercise the mag-cut/contamination plumbing with deliberately
    tiny synthetic catalogs; the real floor is covered by
    ``TestPrepareBatch``'s guard tests.

    Parameters
    ----------
    mocker : pytest_mock.MockerFixture
        The pytest-mock fixture used to install the patches.
    metadata : dict, optional
        Metadata dict for the stubbed ``calibration_sequence`` to return.
        Defaults to `_batch_metadata`.
    radecs_mags : tuple, optional
        ``(radecs, mags)`` for the stubbed ``query_field_catalog`` to return.
        Defaults to `_batch_radecs_mags`.
    fwhm_pix : float, optional
        FWHM (pixels) for the stubbed ``calibration_sequence`` to return.

    Returns
    -------
    types.SimpleNamespace
        ``metadata``, ``radecs``, ``mags``, ``fwhm_pix`` (the resolved data),
        plus the ``calibration_sequence`` and ``query_field_catalog`` mocks so
        callers can inspect ``.call_args`` for the ``cnn``/``profile``/
        ``frame`` and ``center``/``fov``/``obs_epoch`` arguments passed
        through.
    """
    metadata = metadata if metadata is not None else _batch_metadata()
    radecs, mags = radecs_mags if radecs_mags is not None else _batch_radecs_mags()

    # These tests exercise the mag-cut/contamination plumbing with deliberately
    # tiny synthetic catalogs, so relax the "enough Gaia stars to solve a WCS"
    # floor; the floor itself is covered by TestPrepareBatch's guard tests.
    mocker.patch("bandaid.scripts.N_GAIA_STARS_ALIGN_RETRY", 1)

    calibration_sequence = mocker.patch(
        "bandaid.scripts.calibration_sequence",
        return_value=CalibrationResult(
            calibrated_data=np.zeros((4, 4)),
            metadata=metadata,
            coords=np.zeros((3, 2)),
            fwhm=fwhm_pix,
            regions=object(),
            detection_image=np.zeros((4, 4)),
        ),
    )
    query_field_catalog = mocker.patch(
        "bandaid.scripts.query_field_catalog", return_value=(radecs, mags)
    )
    _stub_load_frame(mocker)
    return SimpleNamespace(
        metadata=metadata,
        radecs=radecs,
        mags=mags,
        fwhm_pix=fwhm_pix,
        calibration_sequence=calibration_sequence,
        query_field_catalog=query_field_catalog,
    )


def _dummy_prep():
    """Return a BatchPrep with recognizable sentinel fields for identity checks."""
    return scripts.BatchPrep(
        radecs=np.array([[10.0, 0.0], [10.1, 0.0]]),
        photometry_coords=SkyCoord([10.0, 10.1], [0.0, 0.0], unit="deg"),
        cnn=object(),
        bayer_masks={"TR": np.zeros((2, 2), dtype=bool)},
        # The field center prepare_batch stores for a header pointing at
        # RA=10/DEC=0 under the bare (ICRS-header) profile below.
        center=(10.0, 0.0),
        fov_rad=0.74,
        shape=(1920, 1080),
        # A resolved (non-None) instrument, matching what prepare_batch would
        # have already resolved by the time this prep reaches process_batch; a
        # bare profile carries no header_match, so the
        # check_frame_consistency batch-mixing guard is a no-op here.
        config=PhotometryConfig(instrument=make_profile()),
    )


# Header matching _dummy_prep's center/shape, so check_frame_consistency passes.
_CONSISTENT_HEADER = _consistency_header()

# MIT License
#
# Copyright (c) 2026 AAVSO
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice (including the next
# paragraph) shall be included in all copies or substantial portions of the
# Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""
bandaid: forced-aperture AAVSO photometry for Smart Telescope frames.

Turns a folder of Smart Telescope (e.g. Seestar) FITS frames into AAVSO-style
photometry -- `.star` files -- by doing forced photometry at the positions of a
magnitude-limited Gaia catalog, rather than detecting sources in the image.
`photometer_frames` is the top-level entry point; it wraps a one-time
`prepare_batch` (Gaia catalog, plate scale, Bayer masks, centroiding model) and
a fast per-frame `process_batch` loop over `process_frame`, which photometers
one frame and reports a `FrameResult`. See the project documentation
(https://mwcraig.github.io/bandaid/) for the full guide.
"""

import logging

from .catalog import cached_gaia_radecs
from .config import (
    ApertureConfig,
    CentroidConfig,
    DriftConfig,
    HeaderMatchRule,
    InstrumentProfile,
    PhotometryConfig,
    SourceSelectionConfig,
)
from .exceptions import (
    BandaidError,
    BatchPrepError,
    CatalogTruncationError,
    CentroidPlaneError,
    ClockChangeError,
    DegenerateBayerChannelError,
    FrameError,
    FrameMetadataError,
    GaiaQueryError,
    GainSettingError,
    InstrumentDetectionError,
    NoUsableStarsError,
    PSFFitError,
    StarListValidationError,
    TooFewStarsError,
    WCSPointingError,
    WCSScaleError,
    WCSSolveError,
)
from .image2sl_qt import bayer_balance_image, generate_bayer_masks
from .instruments import (
    StarFlagger,
    StarFlagInputs,
    available_instruments,
    detect_instrument,
    load_instrument,
    register_instrument,
    register_star_flagger,
)
from .logging_setup import configure_logging
from .photometry import (
    CalibrationResult,
    ImageData,
    align,
    build_photometry_table,
    calibration_sequence,
    centroid_drift_flag,
    centroid_stars,
    eloy_to_starlist,
    good_star_mask,
    l4_effective_egain,
    measure_photometry,
    metadata_from_header,
    neighbor_contamination_flag,
    prepare_image,
)
from .scripts import (
    QA_MANIFEST_COLUMNS,
    FrameOutcome,
    FrameResult,
    expand_frame_paths,
    finish_star_flags,
    photometer_frames,
    prepare_batch,
    process_batch,
    process_frame,
    qa_record_error,
    qa_record_ok,
    qa_record_skipped,
    reflag_stars,
    write_qa_manifest,
)
from .writers import (
    available_writers,
    get_writer,
    register_writer,
    usable_filters,
    write_starlist_set,
)

# Libraries should not configure logging; attach a NullHandler so the package
# can emit records without forcing handler configuration on the host
# application (and without "No handlers could be found" warnings). Callers route
# records explicitly via configure_logging().
logging.getLogger(__name__).addHandler(logging.NullHandler())

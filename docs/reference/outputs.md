# Output files

```text
out/
├── frame_0001.star   # one StarListSet per input frame; all filters inside
└── qa_manifest.csv   # one row per input frame
```

When every frame comes from one directory, files are written flat as
`<stem><suffix>` (suffix `.star` by default). Frames from a mix of directories
mirror the source tree as `<dirname>/<stem><suffix>`; source directories sharing
a name get a numeric suffix. `qa_manifest.csv` is written once per run unless
`--no-qa-manifest` is given.

## `.star` files

Each file is a
[`StarListSet`](https://github.com/AAVSO/public-utils/tree/main/schemas/starlist)
JSON document, AAVSO starlist schema version 1.0.0 (recorded in the file's
`schema_version`), with one `StarList` per filter: `TR`, `TG`, `TB`, and `L4`
(omitted with `--no-build-l4`).

```python
from aavso_starlist_schema import StarListSet

star_set = StarListSet.model_validate_json(open("out/frame_0001.star").read())
for star_list in star_set.star_lists:
    print(star_list.filter, len(star_list.staritems), "stars")
```

Per-list fields: `obs_time`, `site_lat`, `site_lon`, `site_elev`, `observer`,
`filter`, `block_filter`, `exposure`, `tel_manufac`, `tel_model`, `tel_firmware`,
`width`, `height`, `stack`, `adc_depth`, `largest_usable_adu_value`, `egain`,
`bias` (null unless the profile maps it), `fwhm` (measured per frame
and filter), `refframe`, `photometry_software` (`["bandaid <version>"]`),
`absolute_focus` (the focuser position from the header when the profile maps
it, otherwise null), `staritems`. Each list's
`egain` is the gain its channel was measured with; the `L4` list records a
median effective gain (see [Instrument profiles](instrument_profiles.md)).

The version in `photometry_software` is that of the installed package. In a
development checkout it names the commit the environment was last built at,
which can be older than the commit checked out.

`obs_time` is the UTC start of the exposure; see
[Observation time](instrument_profiles.md#observation-time).

Per-star fields (`staritems` rows):

| Field        | Meaning                                                                                                                                               |
| ------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------- |
| `x`, `y`     | Centroid in pixels: a CNN centroid or a modeled position (see [How star positions are chosen](../explanation/star_positions.md)).                     |
| `ra`, `dec`  | Catalog position in degrees, as given in the target list (not the measured centroid).                                                                 |
| `tot_count`  | Background-subtracted counts in the aperture.                                                                                                         |
| `count_err`  | Uncertainty on `tot_count` from the noise model.                                                                                                      |
| `bkgd_count` | Background counts per pixel: the sigma-clipped mean of the annulus.                                                                                   |
| `peak_count` | Peak pixel value in the star's own channel within a box about 2 FWHM on a side centered on the centroid; for `L4`, the maximum of the three channels. |
| `fwhm`       | Null: bandaid does not measure a per-star FWHM. The frame's value is the list's `fwhm`.                                                               |

A star has a row only when `tot_count` and `count_err` are finite and positive,
its `peak_count` is finite and non-negative, its centroid is in bounds, its SNR
is at least `source_selection.min_snr`, and it is not within `edge_margin_px` of a frame edge (see
[Configuration](configuration.md)). The cuts apply per filter, so a filter can
hold fewer stars than its siblings. A filter with no surviving star is omitted
from the file and listed in `dropped_filters`, and so is an `L4` list whose gain
could not be computed because no star is positive in all three color channels;
a frame with no surviving star in any filter whose gain is finite is skipped.

Contaminated targets are dropped once at batch preparation, so they have no row
in any frame and no column records them. `centroid_drift`, `snr`, `airmass` and
`centroid_method` are not `.star` fields; they are columns of the in-memory
tables `photometer_frames(..., output_dir=None)` returns instead of writing
files (`centroid_method` exists only there). Writing other formats:
[Write a custom output format](../howto/custom_writer.md).

`--output-format` selects a writer registered at import; `starlist` is the only
bundled one.

### Seestar core-replaced stars

The Seestar S50's hot-pixel correction sometimes overwrites a bright star's
brightest pixel with the mean of its four same-color neighbors 2 px away,
costing the star about 0.3 mag in that channel on that frame. The
bundled `Seestar50` profile flags such a star (`core_replaced`), and the star is
absent from every filter's list in that frame's `.star` file, not only from the
channel that was hit. A star is flagged when

- a pixel within 1.5 px of its centroid, and not in the outer 2 px of the frame,
    equals `floor` of the mean of its four axis neighbors at ±2 px exactly, on
    the camera's raw integers, or is on the batch's static list (below); and
- in that pixel's channel the star's `peak_count` is at least 2000 ADU above its
    sky and below the profile's `largest_usable_adu_value` (50000 ADU for the
    Seestar S50; a saturated core is flat and would match by chance).

Some units replace a fixed list of pixels in every frame, with a value that
differs from the neighbor mean by a fixed amount for each pixel (a constant on
some units, a fraction of the sky on others). Whichever of the first 20 files of
a batch load and belong to the batch (one that cannot be read, is from another
instrument, or has a shape other than the batch's is skipped, not replaced by a
later file) are scanned for pixels whose difference from the
neighbor mean is constant across those frames: its robust scatter (1.4826 ×
the median absolute deviation), as read or after scaling each pixel's frame to
the batch's median sky of that pixel's Bayer phase, whichever is smaller, is at
most 5 ADU or 0.25 % of the sky, whichever is larger. How large the difference
is does not matter. Pixels next to a pixel at or above
`largest_usable_adu_value` in at least half of those frames (a saturated star
that stays put) are left out. The same scan with diagonal neighbors, which the
camera never uses, counts chance matches: if it finds more than 10 pixels, or
more than 1 % of the static list, whichever is larger, the batch is too dark or
flat for the test and the static list is switched off with a WARNING. Otherwise
the log reports both counts at INFO. Fewer than 15 such frames give no static
list, with an INFO log line. A caller who runs `prepare_batch` and then
`process_batch` or `process_frame` without passing `state_frames` gets no static
list (see [API reference](api.md#running-a-batch)). A frame that is not integer (a
calibrated frame, say) gets no flags. `n_core_replaced` in the QA manifest
counts the flagged stars per frame, and `--no-instrument-flags` switches the
flag off. `core_replaced` is not a `.star` field; it is a column of the
in-memory tables.

A caller that photometers frames as they arrive can have bandaid build the
static list one frame at a time instead, without holding 20 frames (see
[API reference](api.md#running-a-batch)). The list then comes from the first 20
frames that reach the flagger, not the first 20 files: a file skipped before
photometry does not count. Each pixel's difference from the neighbor mean is
compared with its value in the first of those frames, and the pixel is on the
list if at most a quarter of the frames (5 of 20, 3 of 15) differ from it by
more than 7.5 ADU or 0.375 % of the sky, whichever is larger (taking the smaller
of the first and current frame's sky of the pixel's Bayer phase, or, after
scaling the frame to the first frame's sky, the first frame's). A pixel at or
next to one at `largest_usable_adu_value` in more than a quarter of the frames
is left out. The list is built at the 20th frame; the frames before it are
flagged without it until the caller rewrites them. If the batch ends with 15 to
19 frames, finishing the batch builds the list from them; with fewer than 15
there is no list, and a WARNING says so (the desktop run's line stays INFO). The
same diagonal-neighbor check applies. The list can differ from the desktop's
by up to about 3 %: on six real batches it had 2544 pixels where the desktop's
has 2551, 2534 where 2531, 3087 where 3087, 3550 where 3647 and 8661 where
8660, and the batch whose desktop list is switched off was switched off here
too.

A first frame several times darker than the frames after it can make this list
switch itself off. A unit that leaves no pedestal in its data, with a first
frame of 100 ADU sky, is affected, in simulation, from a fivefold rise in sky over the first frame: chance pixels
then pass the sky-scaled test in both the axis and the diagonal-neighbor
counts, the diagonal check fails, and the whole list is discarded with the
WARNING. No star is flagged wrongly; the stars the list would have caught keep
the flags they had. A first frame of 25 ADU sky fails in the same
simulation from a 1.25-fold rise, while with a 450 ADU pedestal in the data it
never fails up to a 25-fold rise. The largest rise over 20 consecutive
frames in five real runs was 1.43 times (T CrB, whose sky never falls below 325
ADU), so under a very dark sky an ordinary change in sky can be enough, while a
first frame that is not unusually dark is not affected; the desktop's list is
kept in the same case.

## `qa_manifest.csv`

One row per input frame, including skipped and failed frames. Most diagnostics
are blank for a frame skipped or failed before it was measured; a frame skipped
after that keeps them.
Columns are `QA_MANIFEST_COLUMNS`, in this order.

| Column                | Meaning                                                                                                                                                                                                                                                                                        |
| --------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `file`                | Input frame.                                                                                                                                                                                                                                                                                   |
| `status`              | `ok`, `skipped: <FrameError subclass>`, or `error: <exception type>`.                                                                                                                                                                                                                          |
| `n_detected`          | Stars detected in the frame.                                                                                                                                                                                                                                                                   |
| `sky_median`          | Median sky background.                                                                                                                                                                                                                                                                         |
| `fwhm`                | Measured FWHM.                                                                                                                                                                                                                                                                                 |
| `wcs_solved`          | `True` if a WCS solved, `False` on a plate-solve failure, blank if the frame failed earlier.                                                                                                                                                                                                   |
| `pointing_offset_deg` | Degrees between the frame's header center and the batch center; blank if no header pointing could be compared.                                                                                                                                                                                 |
| `wcs_pixscale`        | Solved plate scale in arcsec/pixel, including the scale of a solve rejected for its scale; blank if no WCS solved.                                                                                                                                                                             |
| `solve_offset_deg`    | Degrees between the solved center and the frame's own header center; blank if no WCS solved.                                                                                                                                                                                                   |
| `n_good_stars`        | Stars surviving the quality cuts in the representative channel (`L4` if present, else the first filter). Not the row count of every filter.                                                                                                                                                    |
| `n_snr20`             | Subset of `n_good_stars` with `snr >= 20`; blank without an `snr` column.                                                                                                                                                                                                                      |
| `dropped_filters`     | Semicolon-joined filters omitted from the `.star` file because no star survived or the gain was not finite (for example `TR;TB`); empty if none.                                                                                                                                               |
| `n_centroid_drift`    | Stars with the `centroid_drift` flag set. Diagnostic only; no row is dropped.                                                                                                                                                                                                                  |
| `n_drift_rejected`    | Subset of `n_centroid_drift` that also passes `good_star_mask`.                                                                                                                                                                                                                                |
| `n_forced_measured`   | Forced targets with a surviving measurement in the representative channel, matched by sky position; blank without forced targets.                                                                                                                                                              |
| `n_edge_dropped`      | Catalog stars dropped for lying within `edge_margin_px` of a frame edge, inside or outside the frame; blank if the frame failed before photometry.                                                                                                                                             |
| `g_cut`               | Batch Gaia G cut of the CNN class (same on every frame); blank when `model_faint_positions` is off.                                                                                                                                                                                            |
| `n_cnn_class`         | Stars keeping a CNN centroid (at or brighter than `g_cut`, plus usable forced targets); blank when the policy is off.                                                                                                                                                                          |
| `plane_fallback`      | `True` when fewer than `min_fit_stars` stars were usable, so no plane was fitted and every star used its CNN centroid; blank when the policy is off.                                                                                                                                           |
| `plane_n_used`        | Stars defining the offset plane after clipping; `0` on a fallback frame.                                                                                                                                                                                                                       |
| `plane_n_clipped`     | Stars removed by the clip; `0` on a fallback frame.                                                                                                                                                                                                                                            |
| `plane_rms`           | Radial rms of the plane-fit residuals over the stars used, in pixels; blank without a plane.                                                                                                                                                                                                   |
| `plane_dx_center`     | Plane x offset (CNN minus projected) at the frame center, in pixels.                                                                                                                                                                                                                           |
| `plane_dy_center`     | Plane y offset at the frame center, in pixels.                                                                                                                                                                                                                                                 |
| `plane_dx_slope_x`    | Change in the plane's x offset from the center to the right edge, in pixels.                                                                                                                                                                                                                   |
| `plane_dx_slope_y`    | Change in the plane's x offset from the center to the top edge, in pixels.                                                                                                                                                                                                                     |
| `plane_dy_slope_x`    | Change in the plane's y offset from the center to the right edge, in pixels.                                                                                                                                                                                                                   |
| `plane_dy_slope_y`    | Change in the plane's y offset from the center to the top edge, in pixels.                                                                                                                                                                                                                     |
| `n_core_replaced`     | Rows of the frame flagged `core_replaced` by the instrument's star flagger and dropped from every filter (not a subset of `n_good_stars`); blank for a frame with no measured row: the flagger switched off or absent from the profile, or the frame failed or was skipped before measurement. |

The `plane_*` columns are blank for a frame the centroid policy did not run on,
except that `plane_rms` is filled for a frame skipped for its offset plane. A
row can have `status` `ok` with `n_good_stars` of `0` when only a sibling filter
survived; check `dropped_filters`.

| Status | Meaning |
| ------ | ------- |

## Forced-target bypass

`--forced-targets` rows are not checked against the Gaia magnitude and
contamination model, since a nova or supernova has no Gaia magnitude. The bypass
runs both ways: a forced target is never dropped for a neighbor, and a bright
forced target near a Gaia comparison star does not flag that star. Every other
cut applies: a forced target too faint or too near an edge is absent from that
frame's output. Forced rows carry no name in the `.star` file and are identified
by `ra`/`dec`. A user forcing a target is expected to account for the
contamination it causes, by excluding the affected comparison star.

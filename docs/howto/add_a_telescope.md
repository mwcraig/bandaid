# Add a telescope

A telescope is an instrument profile: detection and PSF tuning, plate scale, gain,
and a `header_map` that translates your FITS keywords into the metadata bandaid
needs. The profile format is specified in the
[instrument profile reference](../reference/instrument_profiles.md).

## Before you start

Check these on real frames. A new telescope can differ from the Seestar on any of
them, and nothing in the output will tell you.

- **What the timestamp marks.** Find out whether `DATE-OBS` is the start, middle
    or end of the exposure, and whether it is UTC or local time. bandaid works
    from the UTC start. If the header stamps the middle or the end, set
    `obs_time_marks` to `"middle"` or `"end"`; such a profile accepts only
    unstacked frames. If it stamps local time with no UTC offset in the string,
    set `obs_time_zone` to `"local"`, and every observer then gives their zone
    as `time_zone` in the user metadata. A time that carries its own
    offset needs neither. See
    [Observation time](../reference/instrument_profiles.md#observation-time).
- **One gain setting and exposure.** A profile describes the telescope at one
    camera gain setting. Choose the setting and exposure observers should use,
    measure `egain` at that setting (the gain in e-/ADU changes with it), and
    tell observers to use it.
- **How faint to go.** At that gain and exposure, estimate the faintest Gaia G
    magnitude at which photometry is still useful. bandaid measures stars down to
    the profile's `photometry_faint_mag_limit` (15.0 for the Seestar50).
- **Raw or calibrated frames.** bandaid does not subtract darks or divide by
    flats, and will not. The Seestar does both in the camera. If your telescope
    saves raw frames, calibrate them before running bandaid.
- **Pedestal.** Check whether the frames carry a constant offset and which
    header keyword records it. Background subtraction removes it from the
    photometry, but `largest_usable_adu_value` is compared with the pixel values
    as stored, so it includes the pedestal.
- **A wide field.** Two values were chosen on the Seestar's 0.74° field and may
    stop a wider telescope. `source_selection.gaia_row_limit` can raise a
    `CatalogTruncationError` in a dense field; it is not a profile field, so
    for your own runs set it in a file passed with `--config` (see
    [Configuration](../reference/configuration.md)) and report the value you
    needed. The profile's `max_plane_rms_pix` (1.0 for the Seestar50) skips
    frames whose position plane fits badly; see
    [step 2](#2-write-a-profile).

## 1. Measure plate scale and gain

- `pixscale` (arcsec/px): run a night with your best guess, then take the median of
    the `wcs_pixscale` column of `qa_manifest.csv`. Frames rejected for their scale
    still record the scale they measured, so the column is filled even when the
    guess is wrong. Use the median, not the mean: a rejected solve can be a
    wrong-scale false solve.
- `wcs_scale_tolerance`: once `pixscale` is measured, tighten the default `0.05` to
    the spread of the good solves.
- `egain` (e-/ADU in the file's own units): measure it by photon transfer, at
    the camera gain setting observers will use. A missing gain fails every frame. Give one number for every channel or, where
    the Bayer channels differ, a mapping of filter name to gain; the Seestar50
    profile ships `{"TR": 0.046, "TG": 0.076, "TB": 0.078}`, measured from flat
    pairs. How the gain is recorded per channel, including the `L4` list, is
    explained under `egain` in the
    [instrument profile reference](../reference/instrument_profiles.md#header_map-directives).
- `fov_rad` (degrees): half the frame diagonal (0.74 for the Seestar S50). It sets
    the Gaia query cone, the plate-solve star pool and the default pointing
    tolerance.

## 2. Write a profile

Start from the bundled one and edit it:

```bash
bandaid instrument show Seestar50 > my_scope.json
```

Then, in `my_scope.json`:

1. Change `name` to your telescope's name.
1. Change `header_match` to a rule your camera's header satisfies.
1. Delete the `star_flaggers` entry unless your camera is a Seestar S50: it runs
    Seestar-specific checks (see [Instrument star flags](#instrument-star-flags)).

A minimal profile for a telescope whose header is already ICRS:

```json
{
    "name": "MyScope",
    "photometry_faint_mag_limit": 15.0,
    "max_plane_rms_pix": 1.0,
    "wcs_scale_tolerance": 0.05,
    "header_match": [{"keyword": "INSTRUME", "pattern": "MyScope Model 1"}],
    "header_map": {
        "obs_time": "@DATE-OBS",
        "exposure": "@EXPTIME",
        "block_filter": "@FILTER",
        "tel_manufac": "MyScope Inc",
        "tel_model": "@INSTRUME",
        "tel_firmware": "@FIRMWARE",
        "adc_depth": 12,
        "refframe": "ICRS",
        "ra": "@RA",
        "dec": "@DEC",
        "bayerpat": "@BAYERPAT",
        "roworder": "top-down",
        "xbayroff": 0,
        "ybayroff": 0,
        "pixscale": 2.813,
        "fov_rad": 1.7,
        "egain": 0.046,
        "largest_usable_adu_value": 60000,
        "#stack": 1,
        "stack": "@STACKCNT"
    }
}
```

Replace `photometry_faint_mag_limit`, `max_plane_rms_pix`, `pixscale`,
`fov_rad` and `egain` with your measured values, and the keyword names with the
ones your headers use. The `header_map` directives and
`header_match` are in the [reference](../reference/instrument_profiles.md).
Omitted keys take their defaults, so leave the detection and PSF knobs out until
you have a reason to tune them.

If the keyword that identifies your telescope carries a per-unit part -- N.I.N.A.,
for instance, writes the camera name with the unit's own id in it -- a literal
`pattern` cannot match every unit. Set `"regex": true` and give a regular
expression that matches the *whole* value (case-insensitively), pinning the model
and letting the variable part float:

```json
"header_match": [{"keyword": "INSTRUME", "pattern": "MyCam Pro_[0-9a-f]+", "regex": true}]
```

Keep it specific enough that no other telescope's header matches it: two profiles
that match the same frame raise an ambiguous-instrument error at detection time,
not at registration. See
[`header_match` and detection](../reference/instrument_profiles.md#header_match-and-detection).

The output format also requires the observer and site. Those belong to the
person running the telescope, so put them in a JSON file and pass it
with `--user-metadata` in steps 3 and 4:

```json
{"observer": "ABCD", "site_lat": 44.5, "site_lon": -92.1, "site_elev": 300.0}
```

A telescope whose header carries the site can map `site_lat`, `site_lon` and
`site_elev` with `@KEY` directives instead. The bundled Seestar50 profile maps
`site_lat` and `site_lon` (the Seestar writes latitude and longitude) but not
`site_elev` or `observer`, which its headers lack
(`src/bandaid/meta_json_files/Seestar50/profile.json`); supply those two with
`--user-metadata`. The observer code usually comes from user metadata; a header
that carries it can map it instead.

A required key that is missing or null on the first frame the batch is prepared
from stops the run at once with a `FrameMetadataError` that lists the keys.

`max_plane_rms_pix` is the largest rms, in pixels, of the plane that places the
faint stars on each frame (see
[Star positions](../explanation/star_positions.md)); a frame whose plane fits
worse is skipped. The plane is first order, so on a wide field with optical
distortion it may fit worse than on the Seestar. Raising the limit keeps those
frames, at a cost: their faint stars are placed by a plane that misfits by about
that much.

If the header pointing is not ICRS, set `header_frame` and `header_equinox` to
match the header's `RADESYS` and `EQUINOX` keywords. The Seestar writes FK5 in the
equinox of date, hence `"header_frame": "fk5"` with `"header_equinox": "date"`; an
ICRS header omits both. A fixed epoch such as `"J2025.5"` is also accepted.

## 3. Use it

For one run, load the file by path (from Python, pass
`PhotometryConfig(instrument=InstrumentProfile.from_file(path))`):

```bash
bandaid process frames/ --profile my_scope.json --user-metadata site.json
```

To refer to it by name for the rest of a Python session, register it:

```python
from bandaid import InstrumentProfile, load_instrument, register_instrument

register_instrument(InstrumentProfile.from_file("my_scope.json"))
load_instrument("MyScope")
```

Registration lasts only for the session; a separate `bandaid process --instrument MyScope` cannot see it. Use `--profile`, or bundle the profile (below).

## 4. Validate

Confirm the `header_map` resolves on your files with one frame before a long run:

```bash
bandaid process one_frame.fit --profile my_scope.json \
    --user-metadata site.json -o /tmp/check -vv
```

Success is a written `.star` file. A `FrameMetadataError` or
`StarListValidationError` usually means a directive points at a keyword your
headers do not carry (an absent `@KEY` resolves to null); see
[troubleshooting](troubleshooting.md).

## Instrument star flags

If your camera spoils some stars in a way the image shows (the Seestar overwrites
a bright star's core pixel on some frames), you can reject them with a star
flagger. Write a module with a `flag(inputs, state)` function that takes a
`StarFlagInputs` (the raw frame, the star positions, each channel's Bayer mask,
peak and sky, and the frame metadata) and returns one boolean array per channel,
True for a spoiled star. Register it, and name it in the profile:

```python
import numpy as np

from bandaid import InstrumentProfile, StarFlagger, register_star_flagger


def flag(inputs, state):
    # Stars centred on a known bad column, x = 812.
    on_bad_column = np.abs(inputs.centroids[:, 0] - 812) < 2
    return {"TR": on_bad_column}


register_star_flagger("my_scope_cores", StarFlagger(column="bad_core", flag=flag))
profile = InstrumentProfile(
    name="MyScope",
    photometry_faint_mag_limit=15.0,
    max_plane_rms_pix=1.0,
    star_flaggers=("my_scope_cores",),
)
```

A star flagged in any channel is dropped from every filter of that frame. A
flagger that needs per-batch state sets `prepare` (called once with a list of
raw frames and the batch's metadata, the same mapping `inputs.metadata`
carries) and `n_state_frames` (how many leading frames of the batch it
wants). The list holds the leading frames that could be read, belong to the
batch's instrument and have its shape, so it may be shorter than
`n_state_frames`; `prepare` must not modify them, since the first is the frame
photometry runs on next. `prepare` is called only when `n_state_frames` is
positive and at least one usable frame exists; `flag` then receives the state
it built, and otherwise None, as it does when a caller prepared the batch
without state frames. An exception from `prepare` stops the batch with
`BatchPrepError`, while one from `flag` fails only that frame (an `error`
result, re-raised under `--fail-fast`). As with writers, registration lasts for
the process, so a profile naming your flagger works from Python. To ship a
flagger in the package, as the Seestar's `seestar_core_replaced` is, add its
name and `"module:attribute"` to the built-in table in `bandaid/instruments.py`;
its module is then imported only when a profile naming it is used.

A flagger can also build its state one frame at a time, for a caller that
cannot hold the leading frames. Set `start`, a function of the batch's metadata
that returns a builder, called once when a batch is prepared with
`incremental_star_flags=True`. The builder is what `flag` receives as its
state: `flag` hands it each frame, and uses what it has built once it has an
answer. The builder needs two methods. `reflag(inputs)` is called by
`reflag_stars` on a frame already flagged, with `inputs.raw` set to None; it
returns one boolean array per channel, or None while the builder has no answer
yet. `finish()` is called by `finish_star_flags` when the frames run out, and
should answer from the frames seen, or log why it cannot. An exception from
`start` stops the batch with `BatchPrepError`. See the
[API reference](../reference/api.md#running-a-batch).

## Bundling it in the package

Bundling makes the profile resolve by name for everyone. Work in a checkout of the
repository.

1. Save the profile as `src/bandaid/meta_json_files/<Name>/profile.json`. Declare
    a `header_match` rule on a keyword that identifies the telescope model, such as
    `INSTRUME`. If that keyword's value carries a per-unit part such as a serial
    number, match the stable model portion with a `"regex": true` rule instead of
    the whole literal value.
1. Add the name to `test_lists_exactly_the_bundled_profiles` in
    `tests/unit/test_instruments.py`. That test pins the full set of bundled
    profiles.
1. Run `test_bundled_profiles_have_pairwise_disjoint_header_match_rules` in the
    same file. It fails if your `header_match` collides with another profile's.
    It compares rules exactly, so it catches a duplicated rule but not a greedy
    regex that happens to cover another profile's value; that overlap surfaces
    only at detection time, so check your pattern against the other bundled
    profiles' values yourself.
1. Open a pull request. Say how each value in the profile was measured and on
    what data. No registry code changes are needed: `available_instruments()`
    scans `meta_json_files/` for every `<name>/profile.json`.

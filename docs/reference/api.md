# API reference

Generated from the source; every name imports from `bandaid`.

## Running a batch

`photometer_frames` does what `bandaid process` does; the other three are the
steps it is built from. See [Getting started](../getting_started.md).

`photometer_frames` also reads the first frames of the batch to build the
instrument's star-flag state (for the Seestar50 core-replaced flag, the static
list; see [Output files](outputs.md#seestar-core-replaced-stars)). A caller that
runs `prepare_batch` and then `process_batch` or `process_frame` gets no such
state unless it passes the raw frames to `prepare_batch` as `state_frames`:

```python
from astropy.io import fits

from bandaid import prepare_batch
from bandaid.seestar import STATIC_MAP_FRAMES

prep = prepare_batch(
    frames,
    cnn=cnn,
    user_specific_metadata={"observer": "ABCD", "site_elev": 300.0},
    state_frames=[fits.getdata(f) for f in frames[:STATIC_MAP_FRAMES]],
)
```

`user_specific_metadata` is the same dict `photometer_frames` is given
(`--user-metadata` on the command line); Seestar headers carry neither
`observer` nor `site_elev`, so without it `prepare_batch` raises
`FrameMetadataError`. For a profile other than Seestar50, the number of frames
to pass as `state_frames` is the largest `n_state_frames` among its flaggers,
`max(f.n_state_frames for _, f in star_flaggers_for(profile))`, with
`star_flaggers_for` imported from `bandaid.instruments`.

This matches what `photometer_frames` does on a clean batch. `prepare_batch`
leaves out a frame whose shape differs from the batch's, but unlike
`photometer_frames` the one-liner raises on a frame it cannot read, does not
leave out a frame from another instrument, and reads the frames even when
`instrument_star_flags` is off.

A caller that photometers frames as they arrive, and cannot keep the first
frames in memory, can have the flagger build its state one frame at a time
instead. Pass `incremental_star_flags=True` to `prepare_batch` (not together
with `state_frames`, which raises `ValueError`). Each flagger that has a
`start` then keeps a builder in `prep.star_flag_state`, and every frame
`process_frame` handles that reaches the flagger is counted by it (a frame that
fails its WCS solve is not). Each call counts, so a frame passed to
`process_frame` a second time with the same `prep`, as a retry would, is counted
twice and the list is built from fewer independent frames; once `process_frame`
has returned for a frame, do not call it on that frame again. A builder belongs
to one run, so make a new `prep` for the next. The Seestar's builder needs about
16.5 MB, not 20 frames; how many frames build its list is in
[Output files](outputs.md#seestar-core-replaced-stars).

Until the list is built, the early frames are flagged without it. Keep the
`FrameResult` and path of each of those frames that was photometered (a skipped
frame has no tables to re-flag), and rewrite each one once `reflag_stars` returns
True for it: the question is settled for that frame, and its tables now carry
the flags. A False means a builder is still waiting for frames and nothing was
changed. The QA record recomputed for a rewritten frame replaces its first one.
A rewrite that leaves every star list empty raises `NoUsableStarsError`. `process_batch` does none of this: it neither holds nor
rewrites frames, so it flags the early frames without the list.

```python
held = []  # (path, FrameResult) of frames written before the list was settled


def rewrite_if_settled(path, result):
    """Rewrite one held frame; return True when it need not be held any more."""
    if not reflag_stars(result.by_filter, prep):
        return False
    try:
        write_starlist_set(result.by_filter, path)
    except NoUsableStarsError:
        ...  # every list is now empty: remove the file, record a skip
    else:
        result.qa.update(
            qa_record_ok(
                result.file,
                result.by_filter,
                forced_targets=prep.forced_targets,
                pointing_offset=result.pointing_offset,
            )
        )
    return True


settled = False
for frame in frames:
    result = process_frame(frame, prep, user_specific_metadata=metadata)
    if not result.ok:
        continue  # skipped: no tables to write, hold or re-flag
    # ... write the frame's .star file to `path`, as without this path ...
    if not settled:
        held.append((path, result))
        # The frame that builds the list already carries it, and is rewritten
        # here once, unchanged.
        held = [h for h in held if not rewrite_if_settled(*h)]
        settled = not held

finish_star_flags(prep)  # the frames ran out: let a builder answer from what it saw
held = [h for h in held if not rewrite_if_settled(*h)]
# Anything left in `held`: no list was built, and those frames stay as written.
```

::: bandaid.photometer_frames

::: bandaid.prepare_batch

::: bandaid.process_batch

::: bandaid.reflag_stars

::: bandaid.finish_star_flags

::: bandaid.expand_frame_paths

## Processing one frame

`process_frame` is the per-frame step `process_batch` loops over. Its
`FrameResult.qa` record is the frame's QA-manifest row, keyed by
`QA_MANIFEST_COLUMNS`; columns are listed in [Output files](outputs.md). As
with `process_batch`, a `BatchPrep` built without `state_frames` gives no
instrument star-flag state (see [Running a batch](#running-a-batch)).

::: bandaid.process_frame

::: bandaid.FrameResult

::: bandaid.FrameOutcome

::: bandaid.QA_MANIFEST_COLUMNS

::: bandaid.write_qa_manifest

::: bandaid.qa_record_ok

::: bandaid.qa_record_skipped

::: bandaid.qa_record_error

::: bandaid.usable_filters

::: bandaid.good_star_mask

`l4_effective_egain` is the single gain the `L4` star list records; see
[Instrument profiles](instrument_profiles.md).

::: bandaid.l4_effective_egain

## Configuration

Fields and defaults are in [Configuration](configuration.md).

::: bandaid.PhotometryConfig

::: bandaid.ApertureConfig

::: bandaid.SourceSelectionConfig

::: bandaid.DriftConfig

::: bandaid.CentroidConfig

::: bandaid.InstrumentProfile

::: bandaid.HeaderMatchRule

## Instrument registry

The profile format and selection rules are in
[Instrument profiles](instrument_profiles.md).

::: bandaid.load_instrument

::: bandaid.register_instrument

::: bandaid.available_instruments

::: bandaid.detect_instrument

Star flaggers are named by a profile's `star_flaggers`; see
[Instrument profiles](instrument_profiles.md#star_flaggers).

::: bandaid.register_star_flagger

::: bandaid.StarFlagger

::: bandaid.StarFlagInputs

## Exceptions

`FrameError` and its subclasses are per-frame failures: the batch skips the frame
and continues, except during `prepare_batch`, where a `FrameError` from the first
usable frame stops the run. `BatchPrepError` and its subclasses are fatal: the once-per-batch
preparation failed and the run stops. `InstrumentDetectionError` is a
`FrameMetadataError` and so a `FrameError`; `prepare_batch` raises it wrapped in
`BatchPrepError`. `GaiaQueryError` is neither: the catalog query raises it when
every Gaia server has failed, and `prepare_batch` wraps it in `BatchPrepError`.
`GainSettingError` is not a `FrameError` either: a frame taken at a gain setting other than
the profile's stops the run.
Causes and fixes are in [Troubleshooting](../howto/troubleshooting.md).

::: bandaid.BandaidError

::: bandaid.FrameError

::: bandaid.TooFewStarsError

::: bandaid.PSFFitError

::: bandaid.WCSSolveError

::: bandaid.WCSScaleError

::: bandaid.WCSPointingError

::: bandaid.FrameMetadataError

::: bandaid.NoUsableStarsError

::: bandaid.CentroidPlaneError

::: bandaid.StarListValidationError

::: bandaid.DegenerateBayerChannelError

::: bandaid.InstrumentDetectionError

::: bandaid.ClockChangeError

::: bandaid.BatchPrepError

::: bandaid.CatalogTruncationError

::: bandaid.GainSettingError

::: bandaid.GaiaQueryError

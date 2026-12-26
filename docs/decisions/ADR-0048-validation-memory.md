# ADR-0048: A training start reuses a passed validation of unchanged files

## Status
**Accepted (2026-12-26).** Implemented and tested.

## Context
Every training start validates all its datasets: it hashes and decodes each image. For `rec-v20-wide` (16 datasets,
2,159,356 images) that took 24.5 minutes on the busy Mac, again after every interruption, although no file had changed.
(The second slow part of a start, sending the records to the loader workers, is ADR-0046, decision 9.)

## Decision
1. **A passed full validation is remembered** (`strataocr/data/validation_memory.py`) in one small file per dataset and
   option set under `<artifact_root>/validation-memory/`, written atomically, never inside the dataset. Only trainings
   use it, all five trainers through `StartChecks`.
2. **A start reuses it only if all of this is identical**:
   - purpose, `verify_images` and the size limits, including Pillow's;
   - the validator: a hash of the 13 source files a verdict depends on (a test finds a missing one), and the versions of
     Python, Pillow, NumPy, OpenCV, pydantic, PyYAML and regex;
   - the SHA-256 of the manifest, and the resolved data folder;
   - the SHA-256 of every annotation file, read again and compared with the *manifest*, not with the memory;
   - name, type, size, mtime, ctime and inode of every file in every folder that holds images. The annotations are
     unchanged, so they name the same images. Hidden files (`.DS_Store`) are left out; an image with a hidden name is
     never remembered. No folder below the data folder, annotation file or image may be a symbolic link.

   Anything else, unreadable or in another format means a full validation. No memory file can make a start fail.
3. **The licence is judged again from the manifest at every start.** If it is refused, the start ends when it comes to
   that dataset, without reading its images.
4. **Only a full validation that passed with `verify_images` is remembered**, with its warnings and statistics. Everything
   is looked at before and after it and must be the same. The manifest, the annotation files and the images must have been
   left alone since 2 s before it began, because a change within the resolution of a time stamp would not show. The
   validator's source must still be the code that was loaded. A full validation that fails or breaks off with an error
   (a bad sector changes no time stamp), in a training or in `strataocr dataset validate`, deletes what was remembered.
5. **Everything else always checks in full**: `dataset validate`, evaluations, dataset builders and release builds.
   `strataocr train --full-validation` forces it, also if the config says `verify_images: false`, and
   `release/candidate.py` passes that for every stage, new or resumed.
   It is an argument, not a config field: a new field would change the config hash, and older runs could not resume.
6. **The run says what happened.** Each entry of `dataset_validation.json` has a `check`: `mode` (`full`, `reused` or
   `without images`), `last_full_check` (when that check began), and why a full one was needed or was not remembered.
   The start prints one line per dataset.

## What it protects against, and what not
The memory saves time. It is not a security boundary.
- Found: every ordinary change of a file, also with the same size and a restored mtime (the ctime cannot be set back by
  ordinary programs); replaced, renamed, missing and linked files; an edited manifest, annotation file or validator; a
  damaged, truncated or carelessly edited memory file (it has a checksum).
- Not found: a memory file forged with a new checksum by somebody who can write to the artifacts and knows this code. That
  can hide changed images and unchecked labels, but not a refused licence, and not annotations that differ from the
  manifest. The same person could change the data or the code.
- Not found: bytes that go bad on the disk without a write, and changes made by writing to the disk device or with the
  clock set to repeat a ctime to the nanosecond. Only a full validation reads the bytes.

## Evidence
Measured 2026-12-26 on the shared M4 at load averages of 140 to 260, reading only. Times vary with the load.
- **Reuse check, 16 real datasets, 2,159,356 images**: 25.2 to 39.8 s in six runs, median 27.9 s, instead of 24.5
  minutes; 30 to 36 s of CPU time, nearly all in the kernel. The memory files (4 to 10 KB) were made from a listing and
  the recorded reports, not from a new full validation.
- **How the files are listed** (759,027 crops in one folder): `lstat` for each took 57 s with four threads and 62 s with
  one, besides 28 s to parse the names. The macOS call `getattrlistbulk` took 9 s and needs no names; its values equalled
  `lstat` on a sample of 4,000 files. Four threads against one, over all datasets: 24 to 28 s against 48 s; eight gained
  nothing. Other systems use `os.scandir` and `lstat` (`strataocr/core/dirstat.py`).
- **Added to a full validation**: about 2.5 minutes before it and 1 minute after it, summed over the 16 datasets (measured
  on their own; no full validation of the real sets was run for this).
- Tests: `tests/unit/test_validation_memory.py` has 20 kinds of change and 21 kinds of damaged memory file. Removing the
  guards one at a time makes the tests fail, except the check that a file is a regular one: a pipe or a folder in its
  place cannot be read anyway, so that check only gives a clearer reason.

## Consequences
- The first start after this change, after an edit of the validator and after a library update validates in full.
- Copying, restoring or touching a dataset costs one full validation: inodes and ctimes change. So does a new file in an
  image folder.
- A full validation takes longer by the two listings and one reading of the annotations.

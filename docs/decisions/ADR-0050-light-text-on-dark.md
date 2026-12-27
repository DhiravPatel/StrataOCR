# ADR-0050: Read light text on a dark ground

## Status
**Proposed (2026-12-26).** Built and tested, off by default. The numbers below are CPU readings of single pages.
**Official run (2026-12-27, real validation):** page CER 0.0612 -> 0.0606 (references 0.2.0), difference -0.0006 [-0.0017, +0.0002],
within noise. English gains (0.071 -> 0.063), Telugu loses (0.137 -> 0.139), neither significant. It stays off until real modern pages are measured.

## Context
The detector and the recognizers learned dark print on light paper. Light text on a dark ground is hardly found. In modern
documents it is part of the page: headers, table heads, buttons, sidebars. On six generated pages none of the 117 words on dark
ground were read. Real validation has three posters of this kind.

## Decision
1. **One setting.** `dark_ground_area` is the smallest dark area to look at, as a share of the page. `None` (default) is off, and the
   setting then does not count in the calibration fingerprint. It was measured with 0.001.
2. **Find** (`strataocr/pipeline/dark_ground.py`). Rules only, on a small copy of the gray image. An area counts when its ground is dark
   and even, its text is lighter than the area's usual level, and it holds a row of letter-like marks that lies wholly inside it.
3. **Not found on purpose.** Dark text on gray or coloured ground, black scan frames, noisy scanner beds, most photographs.
4. **Invert once, then read as usual.** One detector pass; every word is read once, so nothing has to be merged. A second detector
   pass on the inverted scan found fewer words in the dark areas (136 against 153 on six pages) and costs 1 to 2.4 s of CPU more.
5. **Order of the steps.** The step runs before the page-edge rule (ADR-0045), which would drop a dark header or sidebar as scanner
   background.
6. **Side columns.** An upright dark area narrower than half the page is read as one block. Its lines are never joined with the lines
   or tables beside it.
7. **Fields.** A light box with dark text inside a dark area, such as a search box, stays as printed.
8. **Tell the user.** The page gets the warning `dark_areas_inverted` with the number of areas.

## Results (CPU, 2026-12-26)
RC11 recognizer, RC11 partner, word counts `old-books-v2`, version 0.2.0 of the real set.

| Pages | Errors off | Errors on |
|---|---|---|
| 3 posters (477 characters) | 403 | 226 |
| 1 Telugu report page | 1,418 | 1,462 |
| 6 generated modern pages, English, Hindi, Tamil (2,762 characters) | 862 | 1 |

- On real validation this is 133 errors fewer, about 0.055 points of page error. The Telugu page gets worse because newly read table
  heads disturb its reading order, and its reference leaves the table out.
- The step fires on 4 of 220 validation pages, all rightly. On 1,000 pages no rule was chosen on it fires once: on the right area,
  but two dark words beside it were inverted too.
- Other pages are handed on as the same image and cost about 32 ms of CPU (median).

## Consequences
- The case for the step is modern documents, and that case rests on six clean generated pages. No receipt, slide, web page or phone
  photo has been read with it.
- An earlier version broke dark print on gray paper on 6 of 1,000 pages. Validation did not show it. Any change of the rules must be
  checked on fresh pages, not only on validation.
- Still missed: very large Indic letters (above about 120 px at 150 dpi), light text on uneven ground, boxes under 0.1 % of the page.
  On gray scans inside a white PDF page an area can spill over the paper. Photographs can still fire (2 of 1,000 pages).
- The confidence calibration must be fitted again before the setting is switched on.

## Before it is switched on
`evaluate-pages` on real validation with and without `--set dark_ground_area=0.001` on the same code (`artifacts/logs/run-judge.sh`):
better, no language clearly worse, every page that fires looked at. Then real modern pages.

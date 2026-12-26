"""A second evaluation set from pages that are already in the training import cache (ADR-0026, ADR-0042).

The held-out books of the training imports have page images and wiki markup in the cache, but their stored text is made
for training: running headers are left out and doubtful words are ``*``. Here the text of such a page is made again by
the rules of the official evaluation set (``wikisource.page_lines``): header and footer stay, and a page is taken only
when the printed form of its whole text is certain. The set is for evaluation only.

Nothing is downloaded and no model is run. A page is left out, with the reason counted, when
- its book has a page in any ``train`` split, or its running text is in one;
- a person who compared it with the scan left it out (review file);
- a stored reading (``evaluate-pages`` report) disagrees with half of its text or more, as with the text of another page
  or of a part of the page. The reason names the page, so that a person looks at it: a page with the right text gets the
  verdict ``text_matches_scan`` in the review file and stays, however badly it was read (ADR-0026);
- the official import would refuse it (script, length, label rules).
"""

from __future__ import annotations

import html
import json
import re
import shutil
from collections import Counter, defaultdict
from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from strataocr.core.errors import IntegrityError, ValidationFailed
from strataocr.core.hashing import sha256_bytes, sha256_file
from strataocr.core.io import atomic_write_text, safe_join
from strataocr.core.unicode import LANGUAGE_SCRIPTS, normalize, script_histogram, validate_label
from strataocr.data.manifest import DatasetManifest, dump_manifest, load_manifest, manifest_data_root
from strataocr.data.page_alignment import MAX_SHARED_TEXT, word_grams
from strataocr.data.wikisource import (
    INVISIBLE,
    MIN_PIXELS_PER_CHAR,
    WIKIS,
    ImportReport,
    _stable,
    book_key,
    load_review,
    write_dataset,
)

MIN_CHARS = 80  # as in the official import
MAX_READING_ERROR = 0.5  # errors per character of a stored reading
# Review verdicts that keep a page: the text is right though the reading is bad; only running headers are missing in it.
KEPT = {"text_matches_scan", "header_missing"}
# Templates by what they print. Any other template makes the page doubtful.
NO_TEXT = {"gap", "gap2", "ফাঁক", "જગ્યા", "nop", "nopt", "rule", "dhr", "clear", "ts", "pbr", "p", "hii", "div col",
           "div col end", "div end", "poem begin", "poem end", "multicol", "multicol-break", "multicol-end",
           "paragraph break", "toc begin", "toc end", "border-radius", "reflist", "smallrefs", "left margin"}
FIRST = {"sic", "hwe"}  # {{SIC|as printed|corrected}}, {{hwe|end of a word|whole word}}
ONE_TEXT = {"c", "center", "কেন্দ্র", "sc", "asc", "sp", "hi", "nowrap", "right", "left", "float right", "block center",
            "block right", "fine block", "smaller block", "larger", "x-larger", "xx-larger", "xxx-larger",
            "xxxx-larger", "smaller", "xx-smaller", "fine", "sm", "મોટો અક્ષર", "પડતો અક્ષર", "મધ્ય ખંડ", "di", "bold",
            "justify", "border", "quote", "plainlist", "bc", "overfloat left"}
ROW = {"rh", "runningheader", "સ-મ", "toc row 1-1-1", "toc row 1-c-1"}  # cells from left to right
_NAMED = re.compile(r"\s*([\w -]+?)\s*=(.*)", re.DOTALL)
_SIZE = re.compile(r"\s*-?[\d.]*\s*(?:em|px|pt|ex|rem|%)?\s*")
_INNER = re.compile(r"\{\{([^{}]*)\}\}")
_CELL = re.compile(r"\|\|(?:[^|\[\]]*=[^|\[\]]*\|(?!\|))?")  # a cell border with its optional attributes
_TAGS = "b|i|u|s|big|small|span|font|em|strong|td|th|includeonly|onlyinclude|nowiki|section|templatestyles"
_BLOCKS = "noinclude|br|hr|p|div|poem|center|tr|li|ul|ol|table|blockquote"


def printed_lines(markup: str) -> tuple[list[str], set[str]]:
    """(text lines as the official import has them, reasons why the printed form is not certain).

    Footnotes and raised text are reasons too: the official import leaves out raised text and, up to version 0.2.0 of
    the evaluation set, it left out footnotes."""
    doubts: set[str] = set()

    def expand(m: re.Match[str]) -> str:
        raw, *rest = m[1].split("|")
        name = " ".join(raw.replace("_", " ").split()).lower()
        named = {n[1].lower(): n[2] for a in rest if (n := _NAMED.fullmatch(a))}
        args = [a for a in rest if not _NAMED.fullmatch(a)] or ([named["1"]] if "1" in named else [])
        if name.endswith(("/s", "/e")):
            return "\n"
        if name in ROW:
            cells = args or [named.get(side, "") for side in ("left", "center", "right")]
            if [c.strip() for c in cells] == ["Left", "Center", "Right"]:
                doubts.add("unfilled header")
            return "\n" + " ".join(cells) + "\n"
        if name == "rvh" and len(args) == 2 and args[0].strip().isdecimal():  # the number is on the outer side
            return "\n" + " ".join(args if int(args[0]) % 2 == 0 else args[::-1]) + "\n"
        if name == "telugu poem" and not any(v.strip() for k, v in named.items() if k != "lines"):
            return "\n" + named.get("lines", "") + "\n"
        if name == "left margin" and len(args) == 2:
            return args[1]
        if name in NO_TEXT and all(_SIZE.fullmatch(a) or name in ("ts", "p", "rule") for a in args):
            return " "
        if args and (name in FIRST or (name in ONE_TEXT and all(_SIZE.fullmatch(a) for a in args[1:]))):
            return args[0]
        doubts.add(f"template {name}"[:60])
        return " "

    def doubt(why: str) -> Any:
        def mark(m: re.Match[str]) -> str:
            doubts.add(why)
            return " "
        return mark

    if re.search(r"</noinclude>\ufeff?_{16}\n", markup):  # left by the site's OCR button above its raw text
        doubts.add("raw OCR text")
    t = re.sub(r"<!--.*?-->|<pagequality\b[^>]*>", "", markup, flags=re.DOTALL | re.IGNORECASE)
    t = re.sub(r"<references\b[^>]*/>", "", t, flags=re.IGNORECASE)
    t = re.sub(r"<ref\b.*?(?:/>|</ref\s*>)", doubt("footnote"), t, flags=re.DOTALL | re.IGNORECASE)
    t = re.sub(r"<(math|score|gallery|timeline)\b.*?</\1\s*>", doubt("formula or music"), t,
               flags=re.DOTALL | re.IGNORECASE)
    t = re.sub(r"<(su[bp])\b.*?</\1\s*>", doubt("raised or lowered text"), t, flags=re.DOTALL | re.IGNORECASE)
    t = re.sub(r"\[\[[^\[\]|]*\.(?:jpe?g|png|svg|gif|tiff?|webp|pdf|djvu)\b[^\[\]]*\]\]", doubt("picture"), t,
               flags=re.IGNORECASE)
    t = re.sub(r"\[\[(?:[^\[\]|]*\|)?([^\[\]|]*)\]\]", r"\1", t)
    t = re.sub(r"\[(?:https?:)?//\S+\s+([^\]]*)\]", r"\1", t)
    for _ in range(12):
        new = _INNER.sub(expand, t)
        if new == t:
            break
        t = new
    if "{|" in t:  # a table; elsewhere "|" is a printed stroke
        t = re.sub(r"^\s*(?:\{\||\|\}|\|-|\|\+).*$", "", t, flags=re.MULTILINE)
        t = re.sub(r"^\s*[|!].*$", lambda m: _CELL.sub(" ", "||" + m[0].lstrip()[1:]), t, flags=re.MULTILINE)
        if "|" in t:
            doubts.add("broken markup")
    t = re.sub(rf"</?(?:{_BLOCKS})\b[^>]*>", "\n", t, flags=re.IGNORECASE)
    t = re.sub(rf"</?(?:{_TAGS})\b[^>]*>", "", t, flags=re.IGNORECASE)
    t = re.sub(r"</?[a-zA-Z][^<>\n]{0,200}>", doubt("unknown tag"), t)
    t = re.sub(r"__[A-Z]+__|'{2,}", "", t)
    if re.search(r"\{\{|\}\}|\[\[|\]\]|</?[a-zA-Z]|[a-zA-Z]/?>", t):
        doubts.add("broken markup")
    t = html.unescape(t).translate(INVISIBLE)
    lines = (re.sub(r"^(?:(=+)(.+?)\1\s*|[:;*#]+(.*)|-{4,}(.*))$", lambda m: m[2] or m[3] or m[4] or "", x)
             for x in t.splitlines())
    out = [" ".join(normalize(line).split()) for line in lines]
    return [x for x in out if x.strip("_")], doubts  # a line of underscores is a printed rule, not text


def cached_markup(cache_host: Path, wanted: Mapping[str, int]) -> dict[str, str]:
    """{page title: wiki markup} from the API answers in one site's import cache, for ``{page title: revision id}``."""
    out: dict[str, str] = {}
    for path in sorted(cache_host.glob("*/*")):
        with path.open("rb") as f:
            head = f.read(1)
            if head != b"{" or path.suffix:  # page images, unfinished downloads
                continue
            query = json.loads(head + f.read()).get("query") or {}
        for page in query.get("pages") or []:
            for rev in page.get("revisions") or []:
                if wanted.get(page.get("title")) == rev.get("revid"):
                    out[page["title"]] = str(rev["slots"]["main"]["content"])
    return out


def evaluation_lines(row: Mapping[str, Any], markup: str) -> tuple[list[str], str | None]:
    """(reference lines, why the page cannot be used or None), with the content rules of the official import."""
    lines, doubts = printed_lines(markup)
    text = " ".join(lines)
    own = LANGUAGE_SCRIPTS[row["language"]]
    hist = script_histogram(text)
    if doubts:
        return lines, "doubtful: " + min(doubts)
    if len(text) < MIN_CHARS:
        return lines, "too_little_text"
    if not hist or max(hist, key=lambda k: hist[k]) != own or set(hist) - {own, "Latin"}:
        return lines, "unexpected_script"
    if any(validate_label(x, allowed_scripts={own, "Latin"}) for x in lines):
        return lines, "label_invalid"
    if row["width"] * row["height"] / len(text) < MIN_PIXELS_PER_CHAR:
        return lines, "text_too_dense_for_resolution"
    return lines, None


def _rows(manifest_path: Path, split: str) -> Iterator[dict[str, Any]]:
    """The records of one split, with the path of their image."""
    manifest = load_manifest(manifest_path)
    if split in manifest.splits:
        root, entry = manifest_data_root(manifest_path, manifest), manifest.splits[split]
        data = safe_join(root, entry.annotations).read_bytes()
        if sha256_bytes(data) != entry.sha256:
            raise IntegrityError(f"{manifest_path}: the {split} annotations do not match the manifest")
        for line in data.decode("utf-8").split("\n"):  # not splitlines(): JSON may hold U+2028
            if line.strip():
                row = json.loads(line)
                yield row | {"source": safe_join(root, row["image"])}


def pick(rows: Iterable[dict[str, Any]], wanted: int) -> list[dict[str, Any]]:
    """Up to ``wanted`` pages, one from each book in turn. Books that share a title with a training book only fill what
    the others leave open. Books and pages that were not used for tuning come first, then pages never read before."""
    books: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        books[r["meta"]["cluster"]].append(r)
    turns = []
    for book, pages in books.items():
        pages.sort(key=lambda r: (r["meta"]["page_tuned"], r["meta"]["page_read"],
                                  -(r["meta"]["proofread_quality"] or 0), _stable(r["id"])))
        turns += [((m["title_in_training"], n, m["book_tuned"], _stable(book)), r)
                  for n, r in enumerate(pages) for m in (r["meta"],)]
    return [r for _, r in sorted(turns, key=lambda t: t[0])[:wanted]]


def build_check_set(sources: Sequence[Path], cache: Path, out: Path, dataset_id: str, version: str, *,
                    per_language: int = 20, tuned: Collection[str] = (), readings: Sequence[Path] = (),
                    review: Path | None = None) -> Path:
    """Write the set and return its manifest. ``sources``: every training import made so far; their ``validation`` pages
    are the candidates, their ``train`` pages say what a model may have seen. ``cache``: the cache of those imports.
    ``tuned``: ids of the pages that settings were chosen on. ``review``: as for the official import, with page ids or
    scan files. Each record says in ``meta`` whether its page or book was used for tuning (``page_tuned``,
    ``book_tuned``), whether it was read before (``page_read``), whether a training book has the same title
    (``title_in_training``) and whether the review found its running header missing (``header_missing``)."""
    if out.exists() and any(out.iterdir()):
        raise ValidationFailed(f"{out} is not empty; choose a new directory")
    if not tuned:
        raise ValidationFailed("the pages used for tuning must be named: the set reports them apart")
    trained: set[str] = set()
    titles: set[tuple[str, str]] = set()
    for row in (r for m in sources for r in _rows(m, "train")):
        trained.add(row["meta"]["cluster"])
        titles.add((row["language"], book_key(row["meta"]["scan_file"])))
    pages = {r["id"]: r for m in sources for r in _rows(m, "validation")}
    tuned_books = {pages[i]["meta"]["cluster"] for i in tuned if i in pages}
    error = {p["id"]: p["char_err"] / max(1, p["chars"]) for path in readings
             for p in json.loads(path.read_text("utf-8"))["per_page"]}
    excluded, review_sha = load_review(review)

    reports = {lang: ImportReport(lang) for lang in sorted({r["language"] for r in pages.values()})}
    usable: dict[str, dict[str, Any]] = {}
    for lang, rep in reports.items():
        rows = [r for r in pages.values() if r["language"] == lang]
        rep.files_seen = len({r["meta"]["cluster"] for r in rows})
        markup = cached_markup(cache / WIKIS[lang], {r["meta"]["page_title"]: r["meta"]["revision_id"] for r in rows})
        left_out = excluded.get(lang, {})
        for r in rows:
            meta, why = r["meta"], None
            verdict = left_out.get(r["id"]) or left_out.get(meta["scan_file"])
            if meta["cluster"] in trained:
                why = "book_in_training"
            elif verdict and verdict not in KEPT:
                why = f"excluded_by_review:{verdict}"
            elif verdict is None and error.get(r["id"], 0.0) >= MAX_READING_ERROR:
                why = f"text_differs_from_reading:{r['id']}"
            elif meta["page_title"] not in markup:
                why = "markup_not_cached"
            else:
                r["lines"], why = evaluation_lines(r, markup[meta["page_title"]])
            if why:
                rep.rejected[why] += 1
                continue
            meta |= {"title_in_training": (lang, book_key(meta["scan_file"])) in titles,
                     "book_tuned": meta["cluster"] in tuned_books, "page_tuned": r["id"] in tuned,
                     "page_read": r["id"] in error, "header_missing": verdict == "header_missing"}
            usable[r["id"]] = r

    by_gram: dict[tuple[str, ...], list[str]] = defaultdict(list)
    grams = {i: word_grams(r["lines"]) for i, r in usable.items()}
    for i, own in grams.items():
        for g in own:
            by_gram[g].append(i)
    shared = Counter(i for g in {g for m in sources for r in _rows(m, "train") for g in word_grams(r["lines"])
                                 if g in by_gram} for i in by_gram[g])
    for i, n in shared.items():
        if n > MAX_SHARED_TEXT * len(grams[i]):
            reports[usable.pop(i)["language"]].rejected["text_in_training"] += 1

    records = []
    for lang, rep in reports.items():
        chosen = pick((r for r in usable.values() if r["language"] == lang), per_language)
        rep.pages = {"validation": len(chosen)}
        rep.rejected["not_needed"] += sum(r["language"] == lang for r in usable.values()) - len(chosen)
        for r in chosen:
            source = r.pop("source")
            if sha256_file(source) != r["sha256"]:
                raise IntegrityError(f"{source} does not match its record")
            target = safe_join(out, r["image"])
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            records.append(r)
    path = write_dataset(out, {"validation": records}, list(reports.values()), dataset_id, version, review_sha)
    doc = load_manifest(path).model_dump(mode="json")
    doc["dataset"] |= {
        "name": "Wikisource check pages (real scans, page-level text)",
        "description": "Public-domain book pages held out of the training imports, with text made by the rules of the "
                       "official evaluation set. A second check for page-level evaluation only, never for training."}
    doc["origin"]["source_description"] = ("Wikisource Page: namespace, proofread quality 3 (proofread) or 4 "
                                           "(validated), scans from Wikimedia Commons or the local wiki")
    doc["known_limitations"] += [
        "Held-out books of the training imports: their words were used to watch the training of recognizers.",
        "meta.book_tuned marks books whose pages pipeline settings were chosen on; meta.title_in_training marks books "
        "with the same title (without digits) as a training book. Give results without them too.",
        "meta.header_missing marks books and pages whose text lacks the printed running header or footer.",
        "Pages with footnotes, raised text or markup of uncertain printed form are missing."]
    atomic_write_text(path, dump_manifest(DatasetManifest.model_validate(doc)))
    return path


def group_scores(manifest_path: Path, report: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Page CER with 95 % intervals over books of an ``evaluate-pages`` report on a check set: all pages, only books not
    used for tuning, only books without a namesake in training, both, only pages with their header, every language."""
    from strataocr.evaluation.metrics import clustered_breakdown

    meta = {r["id"]: r["meta"] for r in _rows(manifest_path, "validation")}
    if {p["id"] for p in report["per_page"]} != set(meta):
        raise ValidationFailed("the report does not cover the pages of this set")
    rows = []
    for p in report["per_page"]:
        m = meta[p["id"]]
        new, alone = not m["book_tuned"], not m["title_in_training"]
        groups = {"all": True, p["language"]: True, "new books": new, "title not in training": alone,
                  "new books, title not in training": new and alone, "header in text": not m["header_missing"]}
        rows += [{"group": n, **{k: p[k] for k in ("cluster", "char_err", "chars", "graph_err", "graphs")}}
                 for n, member in groups.items() if member]
    pages = Counter(r["group"] for r in rows)
    return {n: {"pages": pages[n], **r} for n, r in clustered_breakdown(rows).items()}

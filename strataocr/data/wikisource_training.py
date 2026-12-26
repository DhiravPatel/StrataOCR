"""Real training pages from Wikisource: public-domain scans with their human transcription (T-090, ADR-0042).

Owner decision 2026-12-20: only scans marked public domain, never a book of the evaluation set. Pages proofread once
(quality 3) or validated (quality 4) are used.

The site allows about ten API requests a minute, so everything is asked for in batches of up to 50 titles: the text
comes as wiki markup (``prop=revisions``), not as one rendered page per request, and the address of each page image is
built from the one the API gives for its book. Markup is read strictly on the safe side: a word touched by a template or
tag whose printed form is not certain becomes ``*``, so it can never become a label.
"""

from __future__ import annotations

import hashlib
import html
import re
import urllib.parse
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from strataocr.core.errors import StrataError, ValidationFailed
from strataocr.core.unicode import LANGUAGE_SCRIPTS, normalize, script_histogram, validate_label
from strataocr.data.wikisource import (
    ACCEPTED_LICENSES,
    INVISIBLE,
    MIN_PIXELS_PER_CHAR,
    THUMB_WIDTHS,
    WIKIS,
    ImportReport,
    WikiClient,
    _file_license,
    _stable,
    book_key,
    parse_page_number,
)

UNSURE = "\ue000"  # private-use mark: the word it touches is dropped
MAX_TITLES = 50
MAX_QUERY_CHARS = 6000  # percent-encoded titles per request; longer addresses are refused by servers
HELD_OUT_SHARE = 20  # one title in 20 is held out to watch the training; results are judged on the evaluation set
MIN_BOOKS = 11  # a language with fewer books may have no validation book
MIN_TITLE = 5  # shorter title keys ("a", from file names made of digits) do not identify a title
_QUALITY = re.compile(r'<pagequality\s+level="(\d)"')
_SPACE_TEMPLATES = {"gap", "nop", "rule", "dhr", "clear", "brk", "em", "custom rule", "reflist", "smallrefs", "-"}
_JOIN_TEMPLATES = {"rh", "runningheader"}
_LAYOUT_ARG = re.compile(r"^\s*(?:[\w-]+\s*=.*|-?[\d.]+\s*(?:em|px|pt|ex|rem|%)?|left|right|center|)\s*$", re.DOTALL)
_TEMPLATE = re.compile(r"\{\{([^{}]*)\}\}")
_PAGE_THUMB = re.compile(r"/page\d+-\d+px-")


def _template(m: re.Match) -> str:
    name, *args = m[1].split("|")
    name = name.strip().lower().replace("_", " ")
    if name in _SPACE_TEMPLATES:
        return " "
    if name in _JOIN_TEMPLATES:
        return "\n" + " ".join(args) + "\n"
    texts = [a for a in args if not _LAYOUT_ARG.match(a)]
    return texts[0] if len(texts) == 1 else UNSURE


def wikitext_lines(source: str) -> list[str]:
    """Printed text of a Page: wiki page, one entry per source line; doubtful words are replaced by ``*``."""
    t = re.sub(r"<!--.*?-->", "", source, flags=re.DOTALL)
    t = re.sub(r"<noinclude>.*?</noinclude>", "\n", t, flags=re.DOTALL | re.IGNORECASE)
    t = re.sub(r"<(math|score|gallery|timeline|templatestyles|section)\b[^>]*/>", "", t, flags=re.IGNORECASE)
    t = re.sub(r"<(math|score|gallery|timeline)\b.*?</\1\s*>", UNSURE, t, flags=re.DOTALL | re.IGNORECASE)
    notes: list[str] = []

    def note(m: re.Match) -> str:
        notes.append(m[1])
        return " "

    t = re.sub(r"<ref\b[^>]*/>", " ", t, flags=re.IGNORECASE)
    t = re.sub(r"<ref\b[^>]*>(.*?)</ref\s*>", note, t, flags=re.DOTALL | re.IGNORECASE)
    t = "\n".join([t, *notes])  # footnotes are printed below the text
    for _ in range(12):
        new = _TEMPLATE.sub(_template, t)
        if new == t:
            break
        t = new
    t = re.sub(r"^\s*(?:\{\||\|\}|\|-|\|\+).*$", "", t, flags=re.MULTILINE)  # table frame
    t = re.sub(r"^\s*[|!]", "||", t, flags=re.MULTILINE)
    t = re.sub(r"\|\|(?:[^|\n\[\]]*=[^|\n\[\]]*\|(?!\|))?", " ", t)  # cell borders with optional attributes
    t = re.sub(r"\[\[[^\[\]|]*:[^\[\]]*\]\]", UNSURE, t)  # files, categories, other wikis
    t = re.sub(r"\[\[(?:[^\[\]|]*\|)?([^\[\]|]*)\]\]", r"\1", t)
    t = re.sub(r"\[(?:https?:)?//\S+\s+([^\]]*)\]", r"\1", t)
    t = re.sub(r"<br\s*/?>|</?(?:p|div|poem|center|tr|li|table|blockquote)\b[^>]*>", "\n", t, flags=re.IGNORECASE)
    t = re.sub(r"</?(?:b|i|u|s|big|small|span|font|em|strong|td|th|includeonly|onlyinclude)\b[^>]*>", "", t,
               flags=re.IGNORECASE)
    t = re.sub(r"<[^<>\n]{0,200}>", UNSURE, t)  # raised and lowered text, unknown tags
    t = re.sub(r"__[A-Z]+__|'{2,}", "", t)
    t = html.unescape(t).translate(INVISIBLE)
    out = []
    for line in t.splitlines():
        line = re.sub(r"^\s*(?:[:;*#]+|=+|-{4,})\s*|\s*=+\s*$", "", line)
        words = ["*" if UNSURE in w or re.search(r"\{\{|\}\}|\[\[|\]\]|\|", w) else w for w in normalize(line).split()]
        if any(w != "*" for w in words):
            out.append(" ".join(words))
    return out


def title_batches(titles: Sequence[str]) -> Iterator[list[str]]:
    batch: list[str] = []
    size = 0
    for t in titles:
        n = len(urllib.parse.quote(t)) + 3
        if batch and (len(batch) == MAX_TITLES or size + n > MAX_QUERY_CHARS):
            yield batch
            batch, size = [], 0
        batch.append(t)
        size += n
    if batch:
        yield batch


def page_image_url(thumb: str, number: int, width: int) -> str | None:
    """Address of another page of the same scan, from the thumbnail address of its first page."""
    head = thumb.split("?")[0]
    return _PAGE_THUMB.sub(f"/page{number}-{width}px-", head) if len(_PAGE_THUMB.findall(head)) == 1 else None


def _listed_pages(client: WikiClient, levels: dict[int, str], page_ns: int, max_members: int
                  ) -> dict[str, list[tuple[int, str]]]:
    by_file: dict[str, list[tuple[int, str]]] = {}
    for level in (4, 3):
        cont: dict[str, Any] = {}
        seen = 0
        while seen < max_members:
            doc = client.api(action="query", list="categorymembers", cmtitle=f"Category:{levels[level]}",
                             cmnamespace=str(page_ns), cmlimit="500", cmtype="page", **cont)
            members = doc.get("query", {}).get("categorymembers", [])
            for m in members:
                title = str(m.get("title", ""))
                fname, _, suffix = title.partition(":")[2].rpartition("/")
                number = parse_page_number(suffix)
                if fname and number:
                    by_file.setdefault(fname, []).append((number, title))
            seen += len(members)
            if "continue" not in doc or not members:
                break
            cont = {k: v for k, v in doc["continue"].items() if k != "continue"}
    return {k: sorted(set(v)) for k, v in by_file.items()}


def _public_domain_books(client: WikiClient, files: Sequence[str], wanted: int, rep: ImportReport
                         ) -> dict[str, dict[str, Any]]:
    """The first ``wanted`` multi-page public-domain scans, with what is needed for credit and page images."""
    books: dict[str, dict[str, Any]] = {}
    for batch in title_batches([f"File:{f}" for f in files]):
        if len(books) >= wanted:
            break
        q = client.api(action="query", titles="|".join(batch), prop="imageinfo", iiprop="url|extmetadata|size|mime",
                       iiurlparam=f"page1-{THUMB_WIDTHS[0]}px", iiurlwidth=str(THUMB_WIDTHS[0]))["query"]
        renamed = {n["from"]: n["to"] for n in q.get("normalized", [])}
        found = {p["title"]: p for p in q.get("pages", [])}
        for title in batch:
            page = found.get(renamed.get(title, title))
            info = (page or {}).get("imageinfo") or [{}]
            ii = info[0]
            spdx, short = _file_license(ii.get("extmetadata") or {})
            if not ii:
                rep.rejected["file_metadata_missing"] += 1
            elif spdx != ACCEPTED_LICENSES["pd"]:
                rep.rejected["not_public_domain"] += 1
            elif ii.get("mime") not in ("application/pdf", "image/vnd.djvu"):
                rep.rejected["not_a_multipage_scan"] += 1
            elif page_image_url(str(ii.get("thumburl")), 1, THUMB_WIDTHS[0]) is None:
                rep.rejected["no_page_images"] += 1
            elif len(books) < wanted:
                artist = str((ii["extmetadata"].get("Artist") or {}).get("value", ""))
                books[title.partition(":")[2]] = {
                    "thumb": str(ii["thumburl"]), "native": int(ii.get("width") or 0), "license_name": short,
                    "url": str(ii.get("descriptionurl") or ""), "author": re.sub(r"<[^>]+>", "", artist)[:200]}
    return books


def _page_texts(client: WikiClient, titles: Sequence[str]) -> dict[str, tuple[int, str]]:
    """{page title: (revision id, wiki markup)} for pages whose current revision is proofread."""
    out = {}
    for batch in title_batches(titles):
        q = client.api(action="query", prop="revisions", rvprop="content|ids", rvslots="main",
                       titles="|".join(batch))["query"]
        for p in q.get("pages", []):
            rev = (p.get("revisions") or [{}])[0]
            text = str(rev.get("slots", {}).get("main", {}).get("content", ""))
            quality = _QUALITY.search(text)
            if quality and int(quality[1]) in (3, 4):
                out[str(p["title"])] = (int(rev["revid"]), text)
    return out


def kept_splits(manifests: Sequence[Path]) -> dict[str, str]:
    """{book (``meta.cluster``): split} of earlier training sets. Where they disagree the book stays in training: a
    model has already learned from it."""
    from strataocr.data.manifest import annotation_rows, load_manifest

    out: dict[str, str] = {}
    for path in manifests:
        splits = load_manifest(path).splits
        if "test" in splits:
            raise ValidationFailed(f"{path} has a test split: only training sets can say where a book belongs")
        for split in splits:
            for row in annotation_rows(path, split):
                book = (row.get("meta") or {}).get("cluster")
                if not book:
                    raise ValidationFailed(f"{path} does not name the book of every record (meta.cluster)")
                if split == "train" or book not in out:
                    out[book] = split
    return out


def assign_splits(lang: str, files: Sequence[str], earlier: Mapping[str, str]) -> tuple[dict[str, str], str | None]:
    """({scan file: "train" or "validation"}, why there is no validation book or None).

    A book in ``earlier`` (``kept_splits``) keeps its side. A few new volumes of a title follow the known ones.
    Other titles are held out by a hash of their name, never by their position: that changes with every new book."""
    def title(name: str) -> str:
        key = book_key(name)
        return key if len(key) >= MIN_TITLE else name

    def rank(name: str) -> int:
        return int(_stable(lang, name), 16)

    known: dict[str, str] = {}
    for book, split in earlier.items():
        book_lang, _, name = book.partition(":")
        if book_lang == lang and (split == "train" or title(name) not in known):
            known[title(name)] = split
    sides = {f: earlier[f"{lang}:{f}"] for f in files if f"{lang}:{f}" in earlier}
    volumes: dict[str, list[str]] = defaultdict(list)
    for f in files:
        if f not in sides:
            volumes[title(f)].append(f)
    # a title with many new volumes stays in training: held out, it would take most of a language away
    small = [t for t, v in volumes.items() if len(v) == 1 or 10 * len(v) <= len(files)]
    free = [t for t in small if t not in known]
    held = {t for t in small if (known[t] == "validation" if t in known else rank(t) % HELD_OUT_SHARE == 10)}
    for t, v in volumes.items():
        sides |= dict.fromkeys(v, "validation" if t in held else "train")
    if "validation" in sides.values():
        return sides, None
    if len(files) < MIN_BOOKS:
        return sides, f"no validation book: only {len(files)} books, {MIN_BOOKS} are needed"
    if not free:
        return sides, "no validation book: every title is already in training or has too many volumes"
    return sides | dict.fromkeys(volumes[min(free, key=rank)], "validation"), None


def import_training_language(lang: str, out_root: Path, cache_dir: Path, books: int, pages_per_book: int,
                             blocked: set[str], *, min_chars: int = 80, max_members: int = 20000,
                             offline: bool = False, exclude: dict[str, str] | None = None,
                             earlier: Mapping[str, str] | None = None) -> tuple[dict[str, list[dict]], ImportReport]:
    """Pages of up to ``books`` public-domain books. ``blocked``: ``blocked_books`` of the evaluation set.
    ``earlier``: ``kept_splits`` of the training sets made before."""
    from strataocr.preprocessing.input import InputLimits, decode_image

    if not blocked:
        raise ValidationFailed("a training import needs the books of the evaluation set to leave out")
    if lang not in WIKIS:
        raise ValidationFailed(f"no Wikisource configured for {lang}")
    client = WikiClient(WIKIS[lang], cache_dir / WIKIS[lang], offline=offline)
    rep = ImportReport(lang)
    info = client.api(action="query", meta="siteinfo|proofreadinfo", siprop="namespaces")["query"]
    levels = {int(q["id"]): str(q["category"]) for q in info["proofreadqualitylevels"]}
    listed = _listed_pages(client, levels, int(info["proofreadnamespaces"]["page"]["id"]), max_members)
    rep.files_seen = len(listed)
    files = []
    for f in sorted(listed, key=lambda f: _stable(lang, f)):  # deterministic, unbiased by title order
        if book_key(f) in blocked:
            rep.rejected["evaluation_book"] += 1
        elif exclude and f in exclude:
            rep.rejected["excluded_by_review"] += 1
        else:
            files.append(f)
    scans = _public_domain_books(client, files, books, rep)
    # two spare pages per book for blank, tiny or undecodable ones
    chosen = {f: sorted(listed[f], key=lambda p: _stable(lang, p[1]))[:pages_per_book + 2] for f in scans}
    texts = _page_texts(client, [t for pages in chosen.values() for _, t in pages])

    allowed = {LANGUAGE_SCRIPTS[lang], "Latin"}
    limits = InputLimits(max_bytes=30_000_000, max_pixels=40_000_000, max_side=12_000)
    accepted: dict[str, list[dict]] = {}
    for fname, pages in chosen.items():
        scan = scans[fname]
        width = max([w for w in THUMB_WIDTHS if w <= scan["native"]] or [THUMB_WIDTHS[0]])
        book: list[dict] = []
        for number, title in pages:
            if len(book) >= pages_per_book:
                break
            if title not in texts:
                rep.rejected["not_proofread_now"] += 1
                continue
            revid, markup = texts[title]
            lines = [x for x in wikitext_lines(markup) if not validate_label(x, allowed_scripts=allowed)]
            text = " ".join(lines)
            hist = script_histogram(text)
            if len(text) < min_chars:
                rep.rejected["too_little_text"] += 1
                continue
            if max(hist, key=lambda k: hist[k]) != LANGUAGE_SCRIPTS[lang]:
                rep.rejected["unexpected_script"] += 1
                continue
            try:
                data = client.download(str(page_image_url(scan["thumb"], number, width)))
                gray = decode_image(data, limits)  # the same hardened decoder the server uses
            except StrataError:
                rep.rejected["image_unavailable"] += 1
                continue
            if gray.shape[0] * gray.shape[1] / len(text) < MIN_PIXELS_PER_CHAR:
                rep.rejected["text_too_dense_for_resolution"] += 1
                continue
            key = _stable(lang, title)
            ext = ".png" if data.startswith(b"\x89PNG") else ".jpg"
            rel = f"images/{lang}/{key[:20]}{ext}"
            (out_root / rel).parent.mkdir(parents=True, exist_ok=True)
            (out_root / rel).write_bytes(data)
            quoted = urllib.parse.quote(title.replace(" ", "_"))
            quality = _QUALITY.search(markup)
            book.append({
                "id": f"ws-{lang}-{key[:16]}", "image": rel, "sha256": hashlib.sha256(data).hexdigest(),
                "width": int(gray.shape[1]), "height": int(gray.shape[0]), "language": lang, "lines": lines,
                "meta": {
                    "cluster": f"{lang}:{fname}", "source": "wikisource", "page_title": title, "page_number": number,
                    "page_url": f"https://{WIKIS[lang]}/wiki/{quoted}",
                    "history_url": f"https://{WIKIS[lang]}/w/index.php?title={quoted}&action=history",
                    "revision_id": revid, "proofread_quality": int(quality[1]) if quality else None,
                    "text_license": "CC-BY-SA-4.0 (Wikisource contributors; see history_url)",
                    "scan_file": fname, "scan_license": ACCEPTED_LICENSES["pd"],
                    "scan_license_name": scan["license_name"], "scan_file_url": scan["url"],
                    "scan_author": scan["author"], "retrieved_at": datetime.now(UTC).date().isoformat(),
                },
            })
        if not book:
            rep.rejected["book_without_usable_pages"] += 1
            continue
        accepted[fname] = book
    splits: dict[str, list[dict]] = {"train": [], "validation": []}
    sides, rep.note = assign_splits(lang, list(accepted), earlier or {})
    for fname, book in accepted.items():
        splits[sides[fname]].extend(book)
    rep.pages = {k: len(v) for k, v in splits.items()}
    return splits, rep

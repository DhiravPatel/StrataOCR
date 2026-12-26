"""Import validated Wikisource pages as a REAL held-out evaluation dataset (T-016, ADR-0026).

Wikisource "Page:" entries pair a page of a scanned book with a human transcription. Quality level 4 ("validated")
means two different users proofread it. This importer builds a ``strata-pagetext-jsonl`` dataset (page image + text
lines, no geometry) for page-level end-to-end evaluation only. It is never used for training; the manifest leaves
``model_weights_redistribution`` unknown, so the license policy blocks training use.

The separate training set (ADR-0042) is made by ``wikisource_training``; it never contains a book of this one.

Fail-closed rules:
- the scan's license comes from the file's Commons/local ``extmetadata`` and must be public domain
  (``License == pd`` and ``Copyrighted == False``), CC0, CC BY 4.0 or CC BY-SA 4.0; anything else is skipped;
- transcription text is CC BY-SA (Wikimedia Terms of Use); each record keeps its page URL, history URL (authors)
  and revision id for attribution;
- pages whose text uses a script other than the language's own script or Latin are skipped, as are pages with
  too little text;
- every rejection is counted by reason in the import report.

Network access happens only in this explicit import command (never at runtime). Responses are cached under
``cache_dir`` so a rerun is reproducible and does not hit the servers again. Requests are rate limited and send
a generic User-Agent without personal data.
"""

from __future__ import annotations

import hashlib
import html
import http.client
import json
import re
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from html.parser import HTMLParser
from pathlib import Path

from strataocr.core.errors import StrataError, ValidationFailed
from strataocr.core.unicode import LANGUAGE_SCRIPTS, normalize, script_histogram, validate_label

WIKIS = {lang: f"{lang}.wikisource.org" for lang in ("hi", "mr", "bn", "ta", "te", "kn", "ml", "gu", "pa", "en")}
USER_AGENT = "StrataOCR-eval-importer/0.1 (offline OCR evaluation research; one-time import, cached)"
ACCEPTED_LICENSES = {"pd": "public domain", "cc0": "CC0-1.0", "cc-by-4.0": "CC-BY-4.0",
                     "cc-by-sa-4.0": "CC-BY-SA-4.0"}
# Wikimedia serves only standard thumbnail widths (other widths return HTTP 400 or a small fallback rendition).
THUMB_WIDTHS = (960, 1280, 1920)
# Below ~14x14 px per transcribed character (spacing included) a page is illegible to any reader: a 391 px wide scan
# of 3000 characters was the only page under this floor in the first import (median 1429).
MIN_PIXELS_PER_CHAR = 200
_THUMB_RE = re.compile(r"^((?:page\d+-)?)\d+px-")
INVISIBLE = dict.fromkeys(map(ord, "­​‎‏﻿⁠"))  # soft hyphen, ZWSP, LRM/RLM, BOM, WJ
FONT_SIZE_CODE = re.compile(r"^fs\d{2,3}(?!\d)\s*")  # "fs125" before a heading: a Telugu template used wrongly
# Whole class names: "reference" is a note mark in the text; "references" is the printed list of footnotes and stays.
SKIP_CLASSES = {"prp-page-qualityheader", "mw-editsection", "reference", "noprint", "mw-cite-backlink", "error",
                "ws-noexport", "pagenum"}
TRAINING_EVIDENCE = (
    "Scans: each record's meta.scan_license was read from the file's extmetadata at import; only scans marked public "
    "domain (License=pd, Copyrighted=False) were accepted. Transcriptions: Wikimedia Terms of Use (CC BY-SA 4.0; older "
    "revisions CC BY-SA 3.0), contributors credited per record. Training use and redistribution of model weights: "
    "approved by the repository owner on 2026-12-20 for public-domain books only (ADR-0042); not legal advice.")
BLOCK_TAGS = {"p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "dd", "dt", "table", "center",
              "blockquote", "pre"}
VOID_TAGS = {"br", "img", "hr", "meta", "link", "input", "wbr", "col", "area", "source"}
# Transcribed text never links to user or project pages; editorial boxes (contest banners naming the typist, score
# tables) do. Namespaces 2-5 (User, User talk, Project, Project talk): canonical names plus each wiki's local names.
EDITORIAL_NAMESPACES = ("User", "User talk", "Project", "Project talk", "Wikisource", "Wikisource talk")


class _TextExtractor(HTMLParser):
    """Visible text of the ``pagetext`` div, one output line per block element."""

    def __init__(self, editorial_prefixes: tuple[str, ...] = ()) -> None:
        super().__init__(convert_charrefs=True)
        self.lines: list[tuple[str, int | None]] = []  # (text, outermost enclosing table id)
        self.cur: list[str] = []
        self.stack: list[tuple[str, bool]] = []  # (tag, skipping)
        self.prefixes = tuple(p.replace("_", " ").casefold() + ":" for p in editorial_prefixes)
        self.tables: list[int] = []  # open <table> ids
        self.n_tables = 0
        self.editorial: set[int] = set()

    def _links_editorial(self, a: dict) -> bool:
        if not self.prefixes:
            return False
        title = (a.get("title") or "").casefold()
        href = urllib.parse.unquote(a.get("href") or "").replace("_", " ").casefold()
        targets = [title, href.split("/wiki/", 1)[-1] if "/wiki/" in href else ""]
        if "title=" in href:
            targets.append(href.split("title=", 1)[1].split("&", 1)[0])
        return any(t.startswith(self.prefixes) for t in targets if t)

    def _skipping(self) -> bool:
        return any(skip for _, skip in self.stack)

    def _flush(self) -> None:
        text = "".join(self.cur)
        self.cur = []
        if text.strip():
            self.lines.append((text, self.tables[0] if self.tables else None))

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        classes = (a.get("class") or "").split()
        style = (a.get("style") or "").replace(" ", "").lower()
        skip = (tag in ("style", "script", "sup", "math", "annotation") or not SKIP_CLASSES.isdisjoint(classes)
                or "display:none" in style)
        if tag in BLOCK_TAGS:
            self._flush()
        if tag == "table":
            self.n_tables += 1
            self.tables.append(self.n_tables)
        if tag == "a" and self.tables and self._links_editorial(a):
            self.editorial.add(self.tables[0])
        if tag not in VOID_TAGS:
            self.stack.append((tag, skip))

    def handle_endtag(self, tag):
        if tag in BLOCK_TAGS:
            self._flush()
        if tag == "table" and self.tables:
            self.tables.pop()
        for i in range(len(self.stack) - 1, -1, -1):  # tolerate unbalanced HTML
            if self.stack[i][0] == tag:
                del self.stack[i:]
                break

    def handle_data(self, data):
        if not self._skipping():
            self.cur.append(data)

    def close(self):
        super().close()
        self._flush()


def page_lines(rendered_html: str, editorial_prefixes: tuple[str, ...] = EDITORIAL_NAMESPACES) -> list[str]:
    """Clean, NFC, single-spaced transcription lines from a rendered Page (header/footer included).

    Tables that link to user/project pages are editorial boxes, not transcription, and are dropped whole."""
    m = re.search(r'<div class="pagetext">(.*)</div>\s*$', rendered_html, re.S)
    body = m.group(1) if m else rendered_html
    ex = _TextExtractor(editorial_prefixes)
    ex.feed(body)
    ex.close()
    out = []
    for line, table in ex.lines:
        if table is not None and table in ex.editorial:
            continue
        t = normalize(html.unescape(line).translate(INVISIBLE).replace(" ", " "))
        t = FONT_SIZE_CODE.sub("", re.sub(r"\s+", " ", t).strip())
        if t:
            out.append(t)
    return out


def site_info(client: WikiClient) -> dict:
    return client.api(action="query", meta="siteinfo|proofreadinfo", siprop="namespaces")["query"]


def editorial_names(namespaces: dict) -> tuple[str, ...]:
    """``EDITORIAL_NAMESPACES`` and the names the wiki itself uses for them."""
    return EDITORIAL_NAMESPACES + tuple(str(namespaces[k]["name"]) for k in ("2", "3", "4", "5") if k in namespaces)


def rendered_page(client: WikiClient, title: str, editorial: tuple[str, ...]) -> tuple[list[str], int]:
    """(``page_lines``, revision id) of one Page."""
    parsed = client.api(action="parse", page=title, prop="text|revid", disablelimitreport="1")["parse"]
    return page_lines(str(parsed["text"]), editorial), int(parsed.get("revid") or 0)


def parse_page_number(suffix: str) -> int | None:
    """'१२' / '12' / '১২' -> 12 (any Unicode decimal digits)."""
    if not suffix or not all(unicodedata.decimal(c, None) is not None for c in suffix):
        return None
    return int("".join(str(unicodedata.decimal(c)) for c in suffix))


@dataclass
class ImportReport:
    language: str
    rejected: Counter = field(default_factory=Counter)
    files_seen: int = 0
    pages: dict[str, int] = field(default_factory=dict)
    note: str | None = None

    def to_dict(self) -> dict:
        return {"language": self.language, "files_seen": self.files_seen, "pages": self.pages,
                "rejected": dict(sorted(self.rejected.items())), **({"note": self.note} if self.note else {})}


class WikiClient:
    def __init__(self, host: str, cache_dir: Path, min_interval_s: float = 0.4, offline: bool = False):
        self.host, self.cache, self.min_interval, self.offline = host, cache_dir, min_interval_s, offline
        self.cache.mkdir(parents=True, exist_ok=True)
        self._last = 0.0

    def _get(self, url: str, binary: bool = False) -> bytes:
        key = hashlib.sha256(url.encode()).hexdigest()
        path = self.cache / key[:2] / key
        if path.is_file():
            return path.read_bytes()
        if self.offline:
            raise ValidationFailed(f"not in the import cache (offline mode): {url[:120]}")
        for attempt in range(5):
            wait = self.min_interval - (time.monotonic() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})  # noqa: S310 - https only
            try:
                with urllib.request.urlopen(req, timeout=60) as r:  # noqa: S310
                    data = r.read(30_000_000 if binary else 10_000_000)
                break
            except urllib.error.HTTPError as exc:
                if exc.code not in (429, 500, 502, 503, 504) or attempt == 4:
                    raise ValidationFailed(f"HTTP {exc.code} for {url[:120]}") from exc
                time.sleep(float(exc.headers.get("Retry-After") or 2 ** attempt))
            except (OSError, http.client.HTTPException) as exc:  # URLError, resets, timeouts, truncated bodies
                if attempt == 4:
                    raise ValidationFailed(f"network error for {url[:120]}: {exc}") from exc
                time.sleep(2 ** attempt)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        tmp.write_bytes(data)
        tmp.replace(path)  # atomic: an interrupted import never leaves a truncated cache entry
        return data

    def api(self, **params) -> dict:
        q = {"format": "json", "formatversion": "2", "maxlag": "5", **params}
        url = f"https://{self.host}/w/api.php?" + urllib.parse.urlencode(q)
        try:
            doc = json.loads(self._get(url))
        except ValueError as exc:
            raise ValidationFailed(f"invalid JSON from {self.host}") from exc
        if not isinstance(doc, dict) or "error" in doc:
            detail = doc.get("error") if isinstance(doc, dict) else doc
            raise ValidationFailed(f"API error from {self.host}: {str(detail)[:200]}")
        return doc

    def download(self, url: str) -> bytes:
        if not url.startswith("https://upload.wikimedia.org/") and not url.startswith("https://thumb.wikimedia.org/"):
            raise ValidationFailed(f"unexpected media host: {url[:80]}")
        return self._get(url, binary=True)


def _stable(*parts: str) -> str:
    return hashlib.sha256("\x1f".join(parts).encode()).hexdigest()


def _file_license(meta: dict) -> tuple[str | None, str]:
    """(accepted SPDX-ish id or None, short name) from Commons extmetadata."""
    def val(k: str) -> str:
        v = meta.get(k)
        return str(v.get("value", "")).strip() if isinstance(v, dict) else ""

    lic, short, copyrighted = val("License").lower(), val("LicenseShortName"), val("Copyrighted").lower()
    if lic == "pd" and copyrighted == "false":
        return ACCEPTED_LICENSES["pd"], short or "Public domain"
    if lic in ACCEPTED_LICENSES and lic != "pd":
        return ACCEPTED_LICENSES[lic], short
    return None, short or lic or "missing"


def book_key(scan_file: str) -> str:
    """A scan file name without extension, digits and punctuation: volumes, editions and re-uploads of one title share
    it. Used to keep the books of the evaluation set out of training data, on the safe side."""
    stem = scan_file.rsplit(".", 1)[0] if "." in scan_file else scan_file
    return "".join(c for c in normalize(stem).casefold() if unicodedata.category(c)[0] in "LM")


def blocked_books(evaluation_manifest: Path) -> set[str]:
    """``book_key`` of every book in any split of the evaluation set. Fails when there is none, and when a
    file of the set is damaged: some of its books would be missing here."""
    from strataocr.data.manifest import annotation_rows

    keys = {book_key(row["meta"]["scan_file"]) for row in annotation_rows(evaluation_manifest)}
    if not keys:
        raise ValidationFailed("the evaluation set names no books: training data cannot be kept apart from it")
    return keys


def load_review(path: Path | None) -> tuple[dict[str, dict[str, str]], str | None]:
    """Human-review exclusions ``{lang: {scan file: reason}}`` and the review file's SHA-256 (for the manifest)."""
    if path is None or not Path(path).is_file():
        return {}, None
    import yaml

    raw = Path(path).read_bytes()
    doc = yaml.safe_load(raw) or {}
    excl = doc.get("exclude") or {}
    if not isinstance(excl, dict) or not all(isinstance(v, dict) for v in excl.values()):
        raise ValidationFailed(f"{path}: 'exclude' must map language -> {{scan file: reason}}")
    return ({str(k): {str(f): str(r) for f, r in v.items()} for k, v in excl.items()},
            hashlib.sha256(raw).hexdigest())


def import_language(lang: str, out_root: Path, cache_dir: Path, books_per_split: int, pages_per_book: int,
                    min_chars: int = 80, max_members: int = 6000, offline: bool = False,
                    exclude: dict[str, str] | None = None) -> tuple[dict[str, list[dict]], ImportReport]:
    from strataocr.preprocessing.input import InputLimits, decode_image

    if lang not in WIKIS:
        raise ValidationFailed(f"no Wikisource configured for {lang}")
    client = WikiClient(WIKIS[lang], cache_dir / WIKIS[lang], offline=offline)
    rep = ImportReport(lang)
    info = site_info(client)
    page_ns = int(info["proofreadnamespaces"]["page"]["id"])
    validated = next(q["category"] for q in info["proofreadqualitylevels"] if int(q["id"]) == 4)
    ns_name = info["namespaces"][str(page_ns)]["name"]
    editorial = editorial_names(info["namespaces"])

    # 1. validated Page titles grouped by their scan file
    by_file: dict[str, list[tuple[int | None, str]]] = {}
    cont: dict = {}
    seen = 0
    while seen < max_members:
        doc = client.api(action="query", list="categorymembers", cmtitle=f"Category:{validated}",
                         cmnamespace=str(page_ns), cmlimit="500", cmtype="page", **cont)
        members = doc.get("query", {}).get("categorymembers", [])
        for m in members:
            title = str(m.get("title", ""))
            rest = title.split(":", 1)[1] if ":" in title else title
            fname, _, suffix = rest.rpartition("/") if "/" in rest else (rest, "", "")
            by_file.setdefault(fname, []).append((parse_page_number(suffix) if suffix else None, title))
        seen += len(members)
        if "continue" not in doc or not members:
            break
        cont = {k: v for k, v in doc["continue"].items() if k != "continue"}
    files = sorted(by_file, key=lambda f: _stable(lang, f))  # deterministic, unbiased by title order
    rep.files_seen = len(files)

    allowed = {LANGUAGE_SCRIPTS[lang], "Latin"}
    limits = InputLimits(max_bytes=30_000_000, max_pixels=40_000_000, max_side=12_000)
    books: list[list[dict]] = []
    for fname in files:
        if len(books) >= 2 * books_per_split:
            break
        if exclude and fname in exclude:
            rep.rejected[f"excluded_by_review:{exclude[fname]}"[:80]] += 1
            continue
        try:
            fdoc = client.api(action="query", titles=f"File:{fname}", prop="imageinfo",
                              iiprop="url|extmetadata|size|mime")
            fpage = fdoc["query"]["pages"][0]
            ii = fpage["imageinfo"][0]
        except (KeyError, IndexError, TypeError):
            rep.rejected["file_metadata_missing"] += 1
            continue
        spdx, short = _file_license(ii.get("extmetadata") or {})
        if spdx is None:
            rep.rejected[f"scan_license:{short}"[:80]] += 1
            continue
        artist = re.sub(r"<[^>]+>", "", str((ii.get("extmetadata") or {}).get("Artist", {}).get("value", "")))[:200]
        multipage = ii.get("mime") in ("application/pdf", "image/vnd.djvu")
        candidates = sorted(by_file[fname], key=lambda p: _stable(lang, p[1]))
        book: list[dict] = []
        for pnum, title in candidates:
            if len(book) >= pages_per_book:
                break
            if multipage and pnum is None:
                rep.rejected["page_number_unparsable"] += 1
                continue
            try:
                lines, revid = rendered_page(client, title, editorial)
            except (KeyError, TypeError, ValueError, ValidationFailed):
                rep.rejected["page_text_unavailable"] += 1
                continue
            text = " ".join(lines)
            if len(text) < min_chars:
                rep.rejected["too_little_text"] += 1
                continue
            hist = script_histogram(text)
            if not hist or max(hist, key=lambda k: hist[k]) != LANGUAGE_SCRIPTS[lang] or set(hist) - allowed:
                rep.rejected["unexpected_script"] += 1
                continue
            if any(validate_label(ln, allowed_scripts=allowed) for ln in lines):
                rep.rejected["label_invalid"] += 1
                continue
            # largest standard thumbnail width not above the scan's native width (no upscaling), at least 960
            native = int(ii.get("width") or 0)
            width = max([w for w in THUMB_WIDTHS if w <= native] or [THUMB_WIDTHS[0]])
            try:
                params = ({"iiurlparam": f"page{pnum}-{width}px"} if multipage else {"iiurlwidth": str(width)})
                tdoc = client.api(action="query", titles=f"File:{fname}", prop="imageinfo", iiprop="url", **params)
                tinfo = tdoc["query"]["pages"][0]["imageinfo"][0]
                url = str(tinfo.get("thumburl") or tinfo.get("url"))
                if "thumb" in url:  # the API may hand back a smaller fallback rendition: request the chosen width
                    head, _, last = url.split("?")[0].rpartition("/")
                    url = head + "/" + _THUMB_RE.sub(r"\g<1>" + str(width) + "px-", last)
                data = client.download(url)
                gray = decode_image(data, limits)  # the same hardened decoder the server uses
            except (KeyError, IndexError, TypeError, StrataError):
                rep.rejected["image_unavailable"] += 1
                continue
            if gray.shape[1] < min(width, native or width) - 2:
                rep.rejected["image_resolution_too_low"] += 1
                continue
            if gray.shape[0] * gray.shape[1] / max(1, len(text)) < MIN_PIXELS_PER_CHAR:
                rep.rejected["text_too_dense_for_resolution"] += 1
                continue
            ext = ".png" if data.startswith(b"\x89PNG") else ".jpg"
            rel = f"images/{lang}/{_stable(lang, title)[:20]}{ext}"
            dst = out_root / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(data)
            book.append({
                "id": f"ws-{lang}-{_stable(lang, title)[:16]}",
                "image": rel, "sha256": hashlib.sha256(data).hexdigest(),
                "width": int(gray.shape[1]), "height": int(gray.shape[0]), "language": lang, "lines": lines,
                "meta": {
                    "cluster": f"{lang}:{fname}", "source": "wikisource", "page_title": title, "page_number": pnum,
                    "page_url": f"https://{WIKIS[lang]}/wiki/{urllib.parse.quote(title.replace(' ', '_'))}",
                    "history_url": f"https://{WIKIS[lang]}/w/index.php?title="
                                   f"{urllib.parse.quote(title.replace(' ', '_'))}&action=history",
                    "revision_id": revid, "proofread_quality": 4, "page_namespace": ns_name,
                    "text_license": "CC-BY-SA-4.0 (Wikisource contributors; see history_url)",
                    "scan_file": fname, "scan_license": spdx, "scan_license_name": short,
                    "scan_file_url": str(ii.get("descriptionurl") or ""), "scan_author": artist,
                    "retrieved_at": datetime.now(UTC).date().isoformat(),
                },
            })
        if book:
            books.append(book)
        else:
            rep.rejected["book_without_usable_pages"] += 1

    splits: dict[str, list[dict]] = {"validation": [], "test": []}
    for i, book in enumerate(books):  # book-disjoint, alternating in the stable order
        splits["validation" if i % 2 == 0 else "test"].extend(book)
    rep.pages = {k: len(v) for k, v in splits.items()}
    return splits, rep


def write_dataset(out_root: Path, records: dict[str, list[dict]], reports: list[ImportReport], dataset_id: str,
                  version: str, review_sha256: str | None = None, training: bool = False,
                  splits_kept_from: Sequence[str] = ()) -> Path:
    """``splits_kept_from``: SHA-256 of the earlier manifests that decided the split of known books, for the notes."""
    from strataocr.data.manifest import DatasetManifest, dump_manifest

    langs = sorted({r["language"] for recs in records.values() for r in recs})
    if not langs:
        raise ValidationFailed("no usable pages were imported")
    splits = {}
    for split, recs in records.items():
        if not recs:
            continue
        ann = out_root / f"{split}.jsonl"
        ann.write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in recs),
                       encoding="utf-8")
        splits[split] = {"annotations": ann.name, "sha256": hashlib.sha256(ann.read_bytes()).hexdigest(),
                         "count": len(recs)}
    scan_licenses = sorted({r["meta"]["scan_license"] for recs in records.values() for r in recs})
    doc: dict = {
        "dataset": {"id": dataset_id, "name": "Wikisource validated pages (real scans, page-level text)",
                    "version": version, "maintainer": "StrataOCR",
                    "description": "Real scanned book pages with twice-proofread (validated) Wikisource "
                                   "transcriptions. Page-level end-to-end evaluation only; no geometry.",
                    "collection_date": date.today().isoformat()},
        "origin": {"type": "public", "source_description": "Wikisource Page: namespace, proofread quality 4 "
                   "(validated), scans from Wikimedia Commons or the local wiki",
                   "source_url": "https://wikisource.org"},
        "license": {
            "spdx": "CC-BY-SA-4.0", "license_url": "https://creativecommons.org/licenses/by-sa/4.0/",
            "evidence": "Transcriptions: Wikimedia Terms of Use (text under CC BY-SA 4.0; older revisions may be "
                        "CC BY-SA 3.0, which permits the same use). Scans: each record's meta.scan_license was read "
                        "from the file's extmetadata at import and only public domain (License=pd, "
                        "Copyrighted=False), CC0, CC BY 4.0 or CC BY-SA 4.0 were accepted "
                        f"({', '.join(scan_licenses)}).",
            "verified": True, "verified_by": "strataocr dataset import-wikisource (automated per-page check)",
            "verified_on": date.today().isoformat(),
            "commercial_use": "allowed", "redistribution": "allowed", "derivatives": "allowed",
            "model_weights_redistribution": "unknown",
            "attribution_required": True,
            "attribution_text": "Transcriptions by Wikisource contributors (CC BY-SA 4.0), see each record's "
                                "meta.history_url; scans as recorded in meta.scan_file_url.",
            "components": [f"scan:{s}" for s in scan_licenses] + ["text:CC-BY-SA-4.0"],
        },
        "privacy": {"contains_personal_data": False, "consent_status": "not_applicable",
                    "notes": "Published books whose scans are public domain or freely licensed."},
        "tasks": ["recognition"],
        "languages": langs,
        "scripts": sorted({LANGUAGE_SCRIPTS[x] for x in langs} | {"Latin"}),
        "annotation": {"format": "strata-pagetext-jsonl", "version": 1},
        "split_policy": {"description": "Book-disjoint (meta.cluster = scan file): a book's pages are all in one "
                                        "split. At most a few pages per book. Evaluation only: never train on it.",
                         "isolate_by": ["source_document"]},
        "splits": splits,
        "notes": json.dumps({"import": [r.to_dict() for r in reports], "review_sha256": review_sha256,
                             **({"splits_kept_from": list(splits_kept_from)} if splits_kept_from else {})},
                            ensure_ascii=False),
        "known_limitations": [
            "Ground truth is page text without geometry: only page-level end-to-end metrics are possible.",
            "Wikisource transcriptions may omit running headers, page numbers or marginalia, and join hyphenated "
            "words; those count as insertions/substitutions in strict page CER (see the word-recall metric).",
            "Scans are rendered by Wikimedia thumbnails at about 1600 px width.",
            "Older typography and book scans; not representative of modern forms, receipts or invoices.",
        ],
    }
    if training:
        if scan_licenses != [ACCEPTED_LICENSES["pd"]]:
            raise ValidationFailed("training pages must be public-domain scans only")
        doc["dataset"] |= {
            "name": "Wikisource proofread pages for training (public-domain scans, page-level text)",
            "description": "Public-domain book scans with proofread or validated Wikisource transcriptions, for "
                           "recognizer training. No book of the evaluation set strata-real-wikisource."}
        doc["license"] |= {"evidence": TRAINING_EVIDENCE, "model_weights_redistribution": "allowed"}
        doc["privacy"]["notes"] = "Published books whose scans are public domain."
        doc["origin"]["source_description"] = ("Wikisource Page: namespace, proofread quality 3 (proofread) or 4 "
                                               "(validated), scans from Wikimedia Commons or the local wiki")
        doc["split_policy"]["description"] = ("Book-disjoint (meta.cluster = scan file), and disjoint from every book "
                                              "of the evaluation set by scan file title.")
    manifest = DatasetManifest.model_validate(doc)
    (out_root / "manifest.yaml").write_text(dump_manifest(manifest), encoding="utf-8")
    return out_root / "manifest.yaml"

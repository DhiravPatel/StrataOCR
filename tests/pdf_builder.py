"""Hand-written one-font PDFs for text-layer tests (no PDF library writes exactly the structures that matter here)."""

from __future__ import annotations


def make_pdf(contents: list[bytes], *, rotate: int = 0, size: tuple[int, int] = (400, 200), form: bytes | None = None,
             form_matrix: str = "1 0 0 1 0 0", font: str = "Helvetica") -> bytes:
    """One page per content stream. Font is /F1; ``form`` is available as the XObject /X1."""
    objs: list[bytes] = [b"<< /Type /Catalog /Pages 2 0 R >>", b"",
                         b"<< /Type /Font /Subtype /Type1 /BaseFont /" + font.encode() + b" >>"]
    res = b"/Font << /F1 3 0 R >>"
    if form is not None:
        objs.append(b"<< /Type /XObject /Subtype /Form /BBox [0 0 %d %d] /Matrix [%s] "
                    b"/Resources << %s >> /Length %d >>\n"
                    b"stream\n%s\nendstream" % (*size, form_matrix.encode(), res, len(form), form))
        res += b" /XObject << /X1 %d 0 R >>" % len(objs)
    kids = []
    for c in contents:
        objs.append(b"<< /Length %d >>\nstream\n%s\nendstream" % (len(c), c))
        objs.append(b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 %d %d] /Rotate %d /Contents %d 0 R "
                    b"/Resources << %s >> >>"
                    % (*size, rotate, len(objs), res))
        kids.append(b"%d 0 R" % len(objs))
    objs[1] = b"<< /Type /Pages /Kids [%s] /Count %d >>" % (b" ".join(kids), len(kids))
    out, offsets = b"%PDF-1.7\n", []
    for i, o in enumerate(objs, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n%s\nendobj\n" % (i, o)
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1) + b"".join(b"%010d 00000 n \n" % o for o in offsets)
    return out + b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, xref)


def text(s: str, x: float = 40, y: float = 120, size: int = 18, matrix: str | None = None, pre: str = "") -> bytes:
    tm = matrix or f"1 0 0 1 {x} {y}"
    return f"BT {pre} /F1 {size} Tf {tm} Tm {s if s.endswith(('TJ', 'Tj')) else f'({s}) Tj'} ET\n".encode()

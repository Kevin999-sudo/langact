"""Build HTML/PDF report artifacts from Markdown and the demo GIF."""

from __future__ import annotations

import argparse
import base64
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import imageio.v2 as imageio
import markdown
import pymupdf
from PIL import Image

CSS = """
@page { size: A4; margin: 16mm 15mm; }
body { font-family: "Segoe UI", Arial, sans-serif; font-size: 10pt; line-height: 1.45; color: #111; }
h1 { font-size: 20pt; margin: 0 0 8pt 0; }
h2 { font-size: 14pt; border-bottom: 1px solid #ddd; padding-bottom: 2pt; margin-top: 16pt; }
h3 { font-size: 11.5pt; margin-top: 12pt; }
table { border-collapse: collapse; width: 100%; margin: 8pt 0; font-size: 9.5pt; }
th, td { border: 1px solid #ccc; padding: 4pt 6pt; text-align: left; vertical-align: top; }
th { background: #f2f2f2; }
code, pre { font-family: Consolas, monospace; background: #f6f6f6; }
pre { padding: 6pt; white-space: pre-wrap; }
a { color: #0b57d0; text-decoration: none; }
img { max-width: 100%; }
.small { font-size: 9pt; color: #555; }
"""

COMPACT_CSS = """
@page { size: A4; margin: 12mm 13mm; }
body { font-family: "Segoe UI", Arial, sans-serif; font-size: 9pt; line-height: 1.35; color: #111; }
h1 { font-size: 17pt; margin: 0 0 5pt 0; }
h2 { font-size: 11.5pt; border-bottom: 1px solid #ddd; padding-bottom: 1pt; margin-top: 10pt; }
h3 { font-size: 10pt; margin-top: 8pt; }
table { border-collapse: collapse; width: 100%; margin: 5pt 0; font-size: 8.5pt; }
th, td { border: 1px solid #ccc; padding: 3pt 4pt; text-align: left; vertical-align: top; }
th { background: #f2f2f2; }
code, pre { font-family: Consolas, monospace; background: #f6f6f6; }
pre { padding: 4pt; white-space: pre-wrap; }
a { color: #0b57d0; text-decoration: none; }
img { max-width: 100%; }
"""


def make_preview(gif_path: Path, out_path: Path) -> None:
    frames = imageio.mimread(gif_path)
    indices = [1, 35, 71, 105]
    chosen = [Image.fromarray(frames[i]) for i in indices if i < len(frames)]
    while len(chosen) < 4:
        chosen.append(Image.fromarray(frames[-1]))
    width, height = chosen[0].size
    sheet = Image.new("RGB", (width * 2, height * 2), (20, 20, 20))
    for i, frame in enumerate(chosen[:4]):
        sheet.paste(frame, ((i % 2) * width, (i // 2) * height))
    sheet.save(out_path)
    print(f"wrote {out_path}")


def build_html(md_path: Path, html_path: Path, *, compact: bool, preview: Path | None) -> None:
    text = md_path.read_text(encoding="utf-8")
    body = markdown.markdown(
        text,
        extensions=["tables", "fenced_code", "toc", "sane_lists"],
    )
    if preview is not None and preview.exists():
        encoded = base64.b64encode(preview.read_bytes()).decode("ascii")
        image_html = (
            f'<p><img src="data:image/png;base64,{encoded}" '
            'width="440" alt="Language-conditioned policy demo"></p>'
        )
        body = body.replace('<p><a href="demo.gif">demo.gif</a>.</p>', image_html)
        body = body.replace('<a href="demo.gif">Demo</a>', image_html)
    css = COMPACT_CSS if compact else CSS
    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>{md_path.stem}</title><style>{css}</style></head>
<body>{body}</body></html>"""
    html_path.write_text(html, encoding="utf-8")
    print(f"wrote {html_path}")


def print_pdf(html_path: Path, pdf_path: Path) -> bool:
    """Render HTML to PDF with PyMuPDF Story (pure Python, no browser)."""
    html = html_path.read_text(encoding="utf-8")
    story = pymupdf.Story(html=html)
    writer = pymupdf.DocumentWriter(str(pdf_path))
    page = pymupdf.paper_rect("a4")
    where = page + (42, 42, -42, -42)
    more = 1
    pages = 0
    while more:
        device = writer.begin_page(page)
        more, _ = story.place(where)
        story.draw(device)
        writer.end_page()
        pages += 1
    writer.close()
    print(f"wrote {pdf_path} ({pages} pages)")
    return True


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", type=Path, default=ROOT / "report" / "REPORT.md")
    parser.add_argument("--one-pager", type=Path, default=ROOT / "report" / "ONE_PAGER.md")
    parser.add_argument("--gif", type=Path, default=ROOT / "report" / "demo.gif")
    args = parser.parse_args()

    preview = args.report.parent / "demo_preview.png"
    if args.gif.exists():
        make_preview(args.gif, preview)

    report_html = args.report.with_suffix(".html")
    one_html = args.one_pager.with_suffix(".html")
    build_html(args.report, report_html, compact=False, preview=preview)
    build_html(args.one_pager, one_html, compact=True, preview=None)
    print_pdf(report_html, args.report.with_suffix(".pdf"))
    print_pdf(one_html, args.one_pager.with_suffix(".pdf"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

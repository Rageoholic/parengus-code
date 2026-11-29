#!/usr/bin/env python3
"""
md_to_pdf.py — Convert a Markdown file to a styled PDF.

Usage:
    uv run --with markdown --with weasyprint tools/md_to_pdf.py INPUT.md
    uv run --with markdown --with weasyprint tools/md_to_pdf.py INPUT.md OUT.pdf

Styling lives in tools/pdf.css (override with --css). Document shape:

    # Title                      <- title page
    **Subtitle**                 <- title page
    *Notes, e.g. AI disclosure*  <- title page
    ---                          <- (optional) ends the title block
    ## 1. Section                <- each h2 starts a page and is listed
    ### 1.1 Subsection          <-   in the generated contents (h2/h3)
"""

import argparse
import datetime
import html
import os
import re
import sys
from pathlib import Path

# On Windows, WeasyPrint needs GTK DLLs on PATH / in the DLL search path.
# Probe common install locations and add the first one found.
if sys.platform == "win32":
    _GTK_CANDIDATES = [
        r"C:\Program Files\GTK3-Runtime Win64\bin",
        r"C:\Program Files\GTK4-Runtime Win64\bin",
        r"C:\gtk\bin",
        r"C:\gtk3\bin",
        r"C:\msys64\mingw64\bin",
        r"C:\msys64\ucrt64\bin",
    ]
    for _gtk_bin in _GTK_CANDIDATES:
        if Path(_gtk_bin).is_dir():
            os.add_dll_directory(_gtk_bin)
            os.environ.setdefault(
                "PATH", os.environ.get("PATH", "") + os.pathsep + _gtk_bin
            )
            os.environ["PATH"] = (
                os.environ["PATH"] + os.pathsep + _gtk_bin
            )
            break

import markdown
from weasyprint import CSS, HTML

DEFAULT_CSS = Path(__file__).with_name("pdf.css")

MD_EXTENSIONS = [
    "extra",
    "sane_lists",
    "smarty",
    "toc",
]

# The title block ends at the first rule or heading after the h1.
TITLE_END = re.compile(r"<hr\s*/?>|<h[2-6][\s>]")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def md_to_html_fragment(md_str: str) -> tuple[str, list[dict]]:
    md = markdown.Markdown(extensions=MD_EXTENSIONS)
    fragment = md.convert(md_str)
    return fragment, md.toc_tokens


def split_title(fragment: str) -> tuple[str, str]:
    """Split the fragment into (title block, body).

    The title block is a leading h1 plus whatever follows it up to the
    first <hr> (which is dropped) or heading. Without a leading h1 there
    is no title block."""
    stripped = fragment.lstrip()
    if not stripped.startswith("<h1"):
        return "", fragment
    h1_end = stripped.index("</h1>") + len("</h1>")
    m = TITLE_END.search(stripped, h1_end)
    if m is None:
        return stripped, ""
    title = stripped[: m.start()]
    rest = stripped[m.start():]
    if m.group(0).startswith("<hr"):
        rest = rest[m.end() - m.start():]
    return title, rest


def flatten_toc(tokens: list[dict], max_level: int) -> list[dict]:
    out = []
    for tok in tokens:
        if 2 <= tok["level"] <= max_level:
            out.append(tok)
        out.extend(flatten_toc(tok["children"], max_level))
    return out


def build_toc(tokens: list[dict], max_level: int = 3) -> str:
    entries = flatten_toc(tokens, max_level)
    if not entries:
        return ""
    items = "\n".join(
        f'  <li class="toc-h{t["level"]}">'
        f'<a href="#{html.escape(t["id"])}">{t["name"]}</a></li>'
        for t in entries
    )
    return (
        '<nav class="toc">\n<h2>Contents</h2>\n'
        f"<ul>\n{items}\n</ul>\n</nav>\n"
    )


def h1_text(title_html: str, fallback: str) -> str:
    m = re.search(r"<h1[^>]*>(.*?)</h1>", title_html, re.S)
    if not m:
        return fallback
    return html.unescape(re.sub(r"<[^>]+>", "", m.group(1))).strip()


def build_full_html(
    fragment: str, toc_tokens: list[dict], fallback_title: str, toc: bool
) -> tuple[str, str]:
    title, body = split_title(fragment)
    doc_title = h1_text(title, fallback_title)
    parts = []
    if title:
        rendered = datetime.date.today().isoformat()
        parts.append(
            '<section class="title-page">\n'
            f"{title}\n"
            f'<div class="rendered">Rendered {rendered}</div>\n'
            "</section>"
        )
    if toc:
        parts.append(build_toc(toc_tokens))
    parts.append(f"<main>\n{body}\n</main>")
    page = (
        "<!DOCTYPE html>\n"
        '<html lang="en">\n'
        "<head>\n"
        '  <meta charset="utf-8">\n'
        f"  <title>{html.escape(doc_title)}</title>\n"
        "</head>\n"
        "<body>\n"
        + "\n".join(parts)
        + "\n</body>\n"
        "</html>"
    )
    return page, doc_title


def render_pdf(html_str: str, css_path: Path, out_path: Path) -> None:
    HTML(string=html_str).write_pdf(
        str(out_path), stylesheets=[CSS(filename=str(css_path))]
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Convert a Markdown file to a styled PDF."
    )
    p.add_argument("input", type=Path, help="Input .md file")
    p.add_argument(
        "output",
        type=Path,
        nargs="?",
        help=(
            "Output .pdf file "
            "(default: same name as input, .pdf extension)"
        ),
    )
    p.add_argument(
        "--css",
        type=Path,
        default=DEFAULT_CSS,
        help=f"Style sheet (default: {DEFAULT_CSS.name} next to this script)",
    )
    p.add_argument(
        "--no-toc",
        action="store_true",
        help="Skip the generated table of contents",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()

    if not args.input.exists():
        sys.exit(f"Error: {args.input} does not exist")
    if not args.css.exists():
        sys.exit(f"Error: {args.css} does not exist")

    out = args.output or args.input.with_suffix(".pdf")
    out.parent.mkdir(parents=True, exist_ok=True)

    md_str = args.input.read_text(encoding="utf-8")
    fragment, toc_tokens = md_to_html_fragment(md_str)
    page, _ = build_full_html(
        fragment, toc_tokens, args.input.stem, toc=not args.no_toc
    )
    render_pdf(page, args.css, out)

    print(f"Written: {out}")


if __name__ == "__main__":
    main()

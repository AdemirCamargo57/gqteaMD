"""Build the HTML user manual of the project website, docs/manual.html, from USER_MANUAL.md.

Usage, in WSL from the repository root (after every change of USER_MANUAL.md):

    python tools/site/make_manual.py            # writes docs/manual.html and docs/USER_MANUAL.md
    python tools/site/make_manual.py --check    # exit 1 if either is out of date

docs/USER_MANUAL.md is a byte-for-byte copy of the Markdown, for the website's download link (a
file on the site's own address can be saved with the ``download`` attribute; one on GitHub
cannot).

The page uses the look of the rest of the site (style.css). The Markdown is converted with
markdown-it-py (CommonMark, tables, strikethrough); raw HTML in it is shown as text. Headings get
GitHub's anchors, so a link to USER_MANUAL.md#<anchor> on GitHub and to manual.html#<anchor> lead
to the same section. Relative links point to the file on GitHub. The output depends only on the
Markdown text, so it is reproducible.
"""

from __future__ import annotations

import argparse
import html
import re
import sys
from pathlib import Path

from markdown_it import MarkdownIt
from markdown_it.token import Token

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "USER_MANUAL.md"
TARGET = ROOT / "docs" / "manual.html"
MARKDOWN_COPY = ROOT / "docs" / "USER_MANUAL.md"
REPO_BLOB = "https://github.com/AdemirCamargo57/gqteaMD/blob/main/"
MANUAL_ON_GITHUB = REPO_BLOB + "USER_MANUAL.md"


def github_slug(text: str, seen: dict[str, int]) -> str:
    """GitHub's heading anchor: lower case, punctuation dropped, spaces to hyphens, -n repeats."""
    slug = re.sub(r"[^\w\- ]", "", text.strip().lower()).replace(" ", "-")
    n = seen.get(slug, 0)
    seen[slug] = n + 1
    return slug if n == 0 else f"{slug}-{n}"


def _plain_text(inline: Token) -> str:
    """The rendered text of a heading's inline token (what GitHub slugs)."""
    parts: list[str] = []
    for child in inline.children or []:
        if child.type in ("text", "code_inline", "html_inline"):
            parts.append(child.content)
        elif child.type in ("softbreak", "hardbreak"):
            parts.append(" ")
    return "".join(parts)


def _set_heading_anchors(tokens: list[Token]) -> None:
    """Give every heading its GitHub id."""
    seen: dict[str, int] = {}
    for i, token in enumerate(tokens):
        if token.type == "heading_open":
            token.attrSet("id", github_slug(_plain_text(tokens[i + 1]), seen))


def _link_target(href: str) -> str:
    """Keep absolute and in-page links; send USER_MANUAL.md to this page, other files to GitHub."""
    if href.startswith(("http://", "https://", "mailto:", "#")):
        return href
    path, _, fragment = href.partition("#")
    if path == "USER_MANUAL.md":
        return "#" + fragment if fragment else "#top"
    return REPO_BLOB + path + ("#" + fragment if fragment else "")


def _rewrite_links(tokens: list[Token]) -> None:
    for block in tokens:
        for child in block.children or []:
            if child.type == "link_open":
                child.attrSet("href", _link_target(str(child.attrGet("href") or "")))


def _renderer() -> MarkdownIt:
    md = MarkdownIt("commonmark", {"html": False, "typographer": False})
    md.enable(["table", "strikethrough"])

    def table_open(self, tokens, idx, options, env):
        return '<div class="table-scroll">\n<table>\n'

    def table_close(self, tokens, idx, options, env):
        return "</table>\n</div>\n"

    md.add_render_rule("table_open", table_open)
    md.add_render_rule("table_close", table_close)
    return md


def body_html(markdown: str) -> tuple[str, str]:
    """The manual's title and its body as HTML."""
    md = _renderer()
    env: dict = {}
    tokens = md.parse(markdown, env)
    _set_heading_anchors(tokens)
    _rewrite_links(tokens)
    title = next(
        (
            _plain_text(tokens[i + 1])
            for i, t in enumerate(tokens)
            if t.type == "heading_open" and t.tag == "h1"
        ),
        "gqteaMD user manual",
    )
    return title, md.renderer.render(tokens, md.options, env)


PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<meta name="description" content="The gqteaMD user manual: installation on Linux with conda, the input file, every force provider, the thermostat, the output and restart files, and troubleshooting.">
<link rel="icon" type="image/svg+xml" href="icon.svg">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=STIX+Two+Text:ital,wght@0,400;0,600;0,700;1,400&family=Public+Sans:wght@400;500;600;700&family=JetBrains+Mono:wght@400&display=swap" rel="stylesheet">
<link rel="stylesheet" href="style.css">
</head>
<body>
<!-- Generated from USER_MANUAL.md by tools/site/make_manual.py: edit the Markdown, then rerun it. -->

<header class="site-header">
  <div class="wrap header-row">
    <a class="brand" href="index.html" aria-label="gqteaMD home">
      <img src="icon.svg" alt="" width="36" height="36">
      <span>gqteaMD</span>
    </a>
    <nav aria-label="Main">
      <a href="index.html">Home</a>
      <a href="student-guide.html">Student guide</a>
      <a href="#index">Contents</a>
      <a href="USER_MANUAL.md" download>Download as Markdown</a>
    </nav>
  </div>
</header>

<main id="top" class="guide manual">
  <div class="wrap">
{body}
  </div>
</main>

<footer class="site-footer">
  <div class="wrap">
    <p>This page is generated from <a href="{source}">USER_MANUAL.md</a>, with the same text; <a href="USER_MANUAL.md" download>download the Markdown</a>. gqteaMD is free software released under the <a href="{blob}LICENSE">MIT License</a>. © 2026 the gqteaMD developers, State University of Goiás. <a href="#top">Back to the top</a>.</p>
  </div>
</footer>

</body>
</html>
"""


def build_html(markdown: str) -> str:
    title, body = body_html(markdown)
    return PAGE.format(
        title=html.escape(title),
        body=body.rstrip("\n"),
        source=MANUAL_ON_GITHUB,
        blob=REPO_BLOB,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--check", action="store_true", help="exit 1 if docs/manual.html or its copy is stale"
    )
    args = parser.parse_args(argv)
    source = SOURCE.read_bytes()
    outputs = {TARGET: build_html(source.decode("utf-8")).encode("utf-8"), MARKDOWN_COPY: source}
    if args.check:
        stale = [p for p, data in outputs.items() if not p.is_file() or p.read_bytes() != data]
        for path in stale:
            print(f"{path} is out of date: run python tools/site/make_manual.py", file=sys.stderr)
        if not stale:
            print(f"{TARGET} and {MARKDOWN_COPY} are up to date")
        return 1 if stale else 0
    for path, data in outputs.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        print(f"wrote {path} ({len(data)} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

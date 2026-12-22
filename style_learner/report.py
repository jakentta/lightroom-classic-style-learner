"""Writes tables to a web page that opens from this PC, with nothing online in it."""

from __future__ import annotations

from datetime import datetime
from html import escape
from pathlib import Path

from .survey import Table

STYLE = """
:root { --page: #f6f6f3; --card: #ffffff; --text: #22231f; --soft: #63655d; --line: #e0e0d9; }
@media (prefers-color-scheme: dark) {
  :root { --page: #1b1c1a; --card: #252623; --text: #ecece6; --soft: #a5a79d; --line: #3a3b37; }
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--page); color: var(--text);
       font: 16px/1.5 "Segoe UI", system-ui, sans-serif; }
main { max-width: 1000px; margin: 0 auto; padding: 32px 16px 64px; }
h1 { font-size: 28px; line-height: 1.2; margin: 0 0 4px; }
h2 { font-size: 19px; margin: 40px 0 8px; }
p, ol { margin: 0 0 12px; color: var(--soft); max-width: 70ch; }
ol { padding-left: 24px; }
.wide { overflow-x: auto; background: var(--card); border: 1px solid var(--line);
        border-radius: 8px; }
table { border-collapse: collapse; width: 100%; font-size: 15px; }
th, td { padding: 7px 12px; text-align: left; vertical-align: top;
         border-top: 1px solid var(--line); }
thead th { border-top: 0; font-weight: 600; color: var(--soft); }
.n { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
th.n { white-space: normal; }
"""


def is_number(value) -> bool:
    if isinstance(value, (int, float)):
        return True
    text = str(value).strip()
    return text in ("", "-") or (text[:1] in "+-0123456789" and len(text) < 24)


def shown(value) -> str:
    return f"{value:,}" if isinstance(value, int) else escape(str(value))


def table_html(table: Table) -> str:
    # A column is lined up to the right only if everything in it is a number.
    columns = range(len(table.headers))
    right = [c > 0 and all(is_number(row[c]) for row in table.rows) for c in columns]

    def cells(values, tag: str) -> str:
        return "".join(
            f'<{tag} class="n">{shown(v)}</{tag}>' if right[c] else f"<{tag}>{shown(v)}</{tag}>"
            for c, v in enumerate(values)
        )

    body = "".join(f"<tr>{cells(row, 'td')}</tr>" for row in table.rows)
    note = f"<p>{escape(table.note)}</p>" if table.note else ""
    if table.steps:
        note += "<ol>" + "".join(f"<li>{escape(step)}</li>" for step in table.steps) + "</ol>"
    return (
        f"<h2>{escape(table.title)}</h2>{note}"
        f'<div class="wide"><table><thead><tr>{cells(table.headers, "th")}</tr></thead>'
        f"<tbody>{body}</tbody></table></div>"
    )


def write_report(path: Path, title: str, intro: str, tables: list[Table],
                 extra: str = "") -> None:
    """extra: ready-made page content that follows the tables."""
    now = datetime.now()
    page = (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>{escape(title)}</title><style>{STYLE}</style></head><body><main>"
        f"<h1>{escape(title)}</h1><p>{escape(intro)} "
        f"Made {now.day} {now:%B %Y, %H:%M}.</p>"
        + "".join(table_html(table) for table in tables)
        + extra
        + "</main></body></html>"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(page, encoding="utf-8")

#!/usr/bin/env python3
"""Robust Markdown -> Japanese LuaLaTeX converter for ChatGPT-style Markdown (v2).

Requirements:
  - Python 3.9+
  - pandoc 3.x
  - LuaLaTeX + LuaTeX-ja (TeX Live recommended)

Typical usage:
  python md2tex_ja.py input.md
  python md2tex_ja.py input.md --pdf
  python md2tex_ja.py input.md -o output.tex --pdf
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Iterable

CHATGPT_ARTIFACT_PATTERNS = [
    re.compile(r":chatgpt-content-reference\{[^{}]*\}"),
    re.compile(r":contentReference\[[^\]]*\]\{[^{}]*\}"),
    re.compile(r"\ue200[^\ue201]*\ue201"),  # exported UI citation/reference token, if present
]

BEGIN_ENV_RE = re.compile(r"\\begin\{([A-Za-z*]+)\}")
END_ENV_RE = re.compile(r"\\end\{([A-Za-z*]+)\}")
HEADING_RE = re.compile(r"^#{1,6}\s+")
TABLE_ROW_RE = re.compile(r"^\s*\|.*\|\s*$")
TABLE_SEP_RE = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)+\|?\s*$")


def warn(msg: str) -> None:
    print(f"[md2tex-ja] WARNING: {msg}", file=sys.stderr)


def info(msg: str) -> None:
    print(f"[md2tex-ja] {msg}", file=sys.stderr)


def strip_chatgpt_artifacts(text: str) -> tuple[str, list[str]]:
    notes: list[str] = []
    for pat in CHATGPT_ARTIFACT_PATTERNS:
        text, n = pat.subn("", text)
        if n:
            notes.append(f"removed {n} ChatGPT UI reference artifact(s)")
    return text, notes


def unescaped_brace_balance(s: str) -> int:
    bal = 0
    i = 0
    while i < len(s):
        ch = s[i]
        if ch == "\\":
            i += 2
            continue
        if ch == "{":
            bal += 1
        elif ch == "}":
            bal -= 1
        i += 1
    return bal


def env_stack(s: str) -> tuple[list[str], list[str]]:
    # Process begin/end tokens in textual order, conservatively.
    tokens = []
    for m in BEGIN_ENV_RE.finditer(s):
        tokens.append((m.start(), "begin", m.group(1)))
    for m in END_ENV_RE.finditer(s):
        tokens.append((m.start(), "end", m.group(1)))
    tokens.sort()

    stack: list[str] = []
    errors: list[str] = []
    for _, kind, env in tokens:
        if kind == "begin":
            stack.append(env)
        else:
            if stack and stack[-1] == env:
                stack.pop()
            elif env in stack:
                errors.append(f"mis-nested environment: \\end{{{env}}}")
                # Drop through the matching item so later repair does not duplicate it.
                while stack:
                    x = stack.pop()
                    if x == env:
                        break
            else:
                errors.append(f"orphan \\end{{{env}}}")
    return stack, errors


TEXT_COMMANDS = ("text", "textrm", "textsf", "texttt", "textbf", "textit", "textnormal")
TEXT_COMMAND_RE = re.compile(r"\\(?:" + "|".join(TEXT_COMMANDS) + r")\{")


def _escape_plain_tex_text(content: str) -> tuple[str, int]:
    """Escape TeX-special chars in text-mode content embedded in math.

    ChatGPT often emits constructs such as ``\\text{L16_zaf ...}``.  The
    underscore is harmless-looking Markdown but illegal in TeX text mode and
    produces a misleading ``Missing $ inserted`` error.  We escape only
    unescaped _ % # & characters, and leave explicit nested math alone.
    """
    out: list[str] = []
    changed = 0
    i = 0
    dollar_math = False
    paren_math = 0
    while i < len(content):
        if content.startswith(r"\(", i):
            paren_math += 1
            out.append(r"\(")
            i += 2
            continue
        if content.startswith(r"\)", i) and paren_math:
            paren_math -= 1
            out.append(r"\)")
            i += 2
            continue
        ch = content[i]
        if ch == "\\":
            # Preserve escaped characters and commands verbatim.  Command
            # arguments are handled by the outer brace scanner if needed.
            out.append(ch)
            if i + 1 < len(content):
                out.append(content[i + 1])
                i += 2
            else:
                i += 1
            continue
        if ch == "$" and paren_math == 0:
            dollar_math = not dollar_math
            out.append(ch)
            i += 1
            continue
        if not dollar_math and paren_math == 0 and ch in "_%#&":
            out.append("\\" + ch)
            changed += 1
        else:
            out.append(ch)
        i += 1
    return "".join(out), changed


def escape_specials_in_math_text_commands(body: str) -> tuple[str, int]:
    """Repair special chars in \\text{...}-like commands inside math.

    A small brace-aware scanner is used rather than a regular expression so
    nested constructs such as ``\\text{foo \\textbf{bar_baz}}`` survive.
    """
    pieces: list[str] = []
    pos = 0
    total_changed = 0
    while True:
        m = TEXT_COMMAND_RE.search(body, pos)
        if not m:
            pieces.append(body[pos:])
            break
        pieces.append(body[pos:m.end()])  # includes opening brace
        depth = 1
        i = m.end()
        content_start = i
        while i < len(body) and depth:
            ch = body[i]
            if ch == "\\":
                i += 2
                continue
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    break
            i += 1
        if depth != 0:
            # Existing brace-repair code will handle this later.
            pieces.append(body[content_start:])
            pos = len(body)
            break
        content = body[content_start:i]
        fixed, n = _escape_plain_tex_text(content)
        total_changed += n
        pieces.append(fixed)
        pieces.append("}")
        pos = i + 1
    return "".join(pieces), total_changed


def repair_math_body(body_lines: list[str], start_line: int, notes: list[str]) -> list[str]:
    body = "\n".join(body_lines)

    body, n_text_specials = escape_specials_in_math_text_commands(body)
    if n_text_specials:
        body_lines = body.split("\n")
        notes.append(
            f"line {start_line}: escaped {n_text_specials} TeX-special character(s) "
            "inside \\text{...}-like math text"
        )

    stack, env_errors = env_stack(body)
    for e in env_errors:
        notes.append(f"line {start_line}: {e}; not auto-repaired")
    if stack:
        for env in reversed(stack):
            body_lines.append(f"\\end{{{env}}}")
        notes.append(
            f"line {start_line}: auto-closed environment(s): "
            + ", ".join(reversed(stack))
        )
        body = "\n".join(body_lines)

    bal = unescaped_brace_balance(body)
    if bal > 0:
        body_lines[-1] = body_lines[-1] + ("}" * bal) if body_lines else ("}" * bal)
        notes.append(f"line {start_line}: appended {bal} missing closing brace(s) in display math")
    elif bal < 0:
        notes.append(
            f"line {start_line}: display math has {-bal} extra closing brace(s); not auto-repaired"
        )

    body = "\n".join(body_lines)
    left_n = len(re.findall(r"\\left(?:\s|\\|\.|\(|\[|\{|<)", body))
    right_n = len(re.findall(r"\\right(?:\s|\\|\.|\)|\]|\}|>)", body))
    if left_n > right_n:
        body_lines[-1] = body_lines[-1] + (r"\right." * (left_n - right_n))
        notes.append(
            f"line {start_line}: appended {left_n - right_n} invisible \\right. delimiter(s)"
        )
    elif right_n > left_n:
        notes.append(
            f"line {start_line}: display math has {right_n-left_n} unmatched \\right delimiter(s); not auto-repaired"
        )

    return body_lines


def looks_like_markdown_structure(line: str) -> bool:
    s = line.strip()
    return bool(HEADING_RE.match(s) or TABLE_SEP_RE.match(s))


def repair_display_math(text: str) -> tuple[str, list[str]]:
    """Repair only obvious structural damage in display math.

    Standalone \\[ / \\] are normalized to $$ so Pandoc owns the math block.
    Missing closing delimiters are inserted at clear Markdown boundaries or EOF.
    """
    lines = text.splitlines()
    out: list[str] = []
    notes: list[str] = []
    in_math = False
    delimiter = ""
    body: list[str] = []
    start_line = 0

    def close_math(reason: str | None = None) -> None:
        nonlocal in_math, delimiter, body, start_line
        fixed = repair_math_body(body, start_line, notes)
        out.extend(fixed)
        out.append("$$")
        if reason:
            notes.append(f"line {start_line}: inserted missing display-math closer {reason}")
        in_math = False
        delimiter = ""
        body = []
        start_line = 0

    for lineno, line in enumerate(lines, 1):
        s = line.strip()
        is_open = s in (r"\[", "$$")
        is_close = s in (r"\]", "$$")

        if not in_math:
            if is_open:
                in_math = True
                delimiter = s
                start_line = lineno
                body = []
                out.append("$$")
            else:
                out.append(line)
            continue

        # Within math: a matching explicit closer ends the block.
        if (delimiter == r"\[" and s == r"\]") or (delimiter == "$$" and s == "$$"):
            close_math()
            continue

        # If a second opener appears, the previous block was almost certainly unclosed.
        if is_open:
            close_math(f"before a new math opener at line {lineno}")
            in_math = True
            delimiter = s
            start_line = lineno
            body = []
            out.append("$$")
            continue

        # A heading or Markdown table separator after a blank line is a safe recovery boundary.
        if body and body[-1].strip() == "" and looks_like_markdown_structure(line):
            close_math(f"before Markdown structure at line {lineno}")
            out.append(line)
            continue

        body.append(line)

    if in_math:
        close_math("at end of file")

    return "\n".join(out) + ("\n" if text.endswith("\n") else ""), notes


def repair_inline_math(text: str) -> tuple[str, list[str]]:
    """Conservatively fix a lone \\( on a line when there is no \\) on that line.

    Multi-line inline math is unusual in ChatGPT Markdown. We do not touch lines inside
    $$ blocks. Dollar-math is left to Pandoc because currency/text dollars are ambiguous.
    """
    lines = text.splitlines()
    out: list[str] = []
    notes: list[str] = []
    in_display = False
    for lineno, line in enumerate(lines, 1):
        if line.strip() == "$$":
            in_display = not in_display
            out.append(line)
            continue
        if not in_display:
            # Repair text-mode specials inside complete inline-math spans.
            def _fix_inline_span(m: re.Match[str]) -> str:
                inner, n = escape_specials_in_math_text_commands(m.group(1))
                if n:
                    notes.append(
                        f"line {lineno}: escaped {n} TeX-special character(s) "
                        "inside inline-math \\text{...}-like text"
                    )
                return r"\(" + inner + r"\)"

            line = re.sub(r"\\\((.*?)\\\)", _fix_inline_span, line)
            opens = line.count(r"\(")
            closes = line.count(r"\)")
            if opens == closes + 1:
                line += r"\)"
                notes.append(f"line {lineno}: appended missing inline-math \\) delimiter")
            elif closes > opens:
                notes.append(f"line {lineno}: extra inline-math \\) delimiter; not auto-repaired")
            elif opens > closes + 1:
                notes.append(f"line {lineno}: multiple unmatched inline-math openers; not auto-repaired")
        out.append(line)
    return "\n".join(out) + ("\n" if text.endswith("\n") else ""), notes


def sanitize_markdown(text: str) -> tuple[str, list[str]]:
    notes: list[str] = []
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text, n = strip_chatgpt_artifacts(text)
    notes.extend(n)
    text, n = repair_display_math(text)
    notes.extend(n)
    text, n = repair_inline_math(text)
    notes.extend(n)
    return text, notes


def make_header() -> str:
    return r"""
% Added by md2tex_ja.py
% Japanese support comes from the ltjsarticle class (LuaTeX-ja).
\usepackage{amsmath,amssymb,mathtools}
% Do not load the bm package together with Pandoc's unicode-math: that
% combination can break \\boldsymbol on Greek letters under LuaLaTeX.
% Keep a lightweight \\bm compatibility command for Markdown that uses it.
\providecommand{\bm}[1]{\boldsymbol{#1}}
\usepackage{array,longtable,booktabs}
\usepackage{xurl}
\usepackage{pdflscape}
\usepackage{ragged2e}
\setlength{\emergencystretch}{3em}
\setlength{\LTleft}{0pt}
\setlength{\LTright}{0pt}
\setlength{\LTpre}{0.5\baselineskip}
\setlength{\LTpost}{0.5\baselineskip}
\Urlmuskip=0mu plus 1mu
\sloppy
""".lstrip()


def make_table_filter(landscape_cols: int) -> str:
    # Pandoc Lua filter: assign explicit column widths, then reduce font/padding.
    return f'''-- Generated by md2tex_ja.py
local stringify = pandoc.utils.stringify
local LANDSCAPE_COLS = {landscape_cols}

local function ulen(s)
  local ok, n = pcall(utf8.len, s)
  if ok and n then return n end
  return #s
end

local function scan_row(row, score)
  if not row or not row.cells then return end
  for i, cell in ipairs(row.cells) do
    local s = stringify(cell.contents or cell)
    local n = ulen(s)
    if n > score[i] then score[i] = n end
  end
end

function Table(t)
  local ncol = #t.colspecs
  if ncol == 0 then return nil end

  local score = {{}}
  for i = 1, ncol do score[i] = 6 end

  if t.head and t.head.rows then
    for _, row in ipairs(t.head.rows) do scan_row(row, score) end
  end
  for _, body in ipairs(t.bodies or {{}}) do
    for _, row in ipairs(body.body or {{}}) do scan_row(row, score) end
    for _, row in ipairs(body.head or {{}}) do scan_row(row, score) end
  end
  if t.foot and t.foot.rows then
    for _, row in ipairs(t.foot.rows) do scan_row(row, score) end
  end

  -- Cap extreme text lengths (URLs / long citations) so one column cannot steal the page.
  local total = 0
  for i = 1, ncol do
    if score[i] < 7 then score[i] = 7 end
    if score[i] > 36 then score[i] = 36 end
    -- Baseline prevents short columns such as year / method from becoming unusably narrow.
    score[i] = score[i] + 12
    total = total + score[i]
  end
  for i = 1, ncol do
    t.colspecs[i][2] = 0.96 * score[i] / total
  end

  local before = "\\\\begingroup\\n"
  local after = "\\\\endgroup"
  if ncol >= 4 then
    before = before .. "\\\\small\\n\\\\setlength{{\\\\tabcolsep}}{{3pt}}\\n"
  end
  if ncol >= LANDSCAPE_COLS then
    before = before .. "\\\\begin{{landscape}}\\n"
    after = "\\\\end{{landscape}}\\n" .. after
  end

  return {{ pandoc.RawBlock('latex', before), t, pandoc.RawBlock('latex', after) }}
end
'''



def postprocess_latex(tex: str) -> str:
    """Make common long identifiers breakable without changing hyperlink targets."""
    protected: list[str] = []

    def protect(m: re.Match[str]) -> str:
        protected.append(m.group(0))
        return f"@@MD2TEXPROTECT{len(protected)-1}@@"

    # Protect URL arguments of \href and already-created \nolinkurl blocks.
    tex = re.sub(r"\\href\{[^{}]*\}", protect, tex)
    tex = re.sub(r"\\nolinkurl\{[^{}]*\}", protect, tex)

    # DOI strings in ChatGPT tables are frequently plain text and therefore unbreakable.
    doi = re.compile(r"(?<![A-Za-z0-9])10\.\d{4,9}/[A-Za-z0-9._;()/:+\-]+")
    tex = doi.sub(lambda m: r"\nolinkurl{" + m.group(0) + "}", tex)

    # Allow line breaks after TeX en-dashes inside tables (author chains, year ranges).
    def break_table_dashes(m: re.Match[str]) -> str:
        block = m.group(0)
        return block.replace("--", r"--\allowbreak{}")

    tex = re.sub(r"\\begin\{longtable\}.*?\\end\{longtable\}", break_table_dashes, tex, flags=re.S)

    # Restore protected commands verbatim.
    for i, original in enumerate(protected):
        tex = tex.replace(f"@@MD2TEXPROTECT{i}@@", original)
    return tex


def run(cmd: list[str], cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )


def ensure_program(name: str) -> str:
    p = shutil.which(name)
    if not p:
        raise RuntimeError(f"required program not found: {name}")
    return p


def compile_lualatex(tex_path: Path, runs: int = 2) -> tuple[bool, str]:
    lualatex = ensure_program("lualatex")
    transcript = []
    for i in range(runs):
        cp = run(
            [
                lualatex,
                "-interaction=nonstopmode",
                "-halt-on-error",
                "-file-line-error",
                tex_path.name,
            ],
            cwd=tex_path.parent,
        )
        transcript.append(cp.stdout)
        if cp.returncode != 0:
            return False, "\n".join(transcript)
    return True, "\n".join(transcript)


def last_error_excerpt(log: str, max_lines: int = 35) -> str:
    lines = log.splitlines()
    # Prefer the last explicit TeX error and surrounding lines.
    idx = None
    for i, line in enumerate(lines):
        if line.startswith("!") or "LaTeX Error:" in line or "Undefined control sequence" in line:
            idx = i
    if idx is None:
        return "\n".join(lines[-max_lines:])
    lo = max(0, idx - 5)
    hi = min(len(lines), idx + max_lines)
    return "\n".join(lines[lo:hi])


def convert(args: argparse.Namespace) -> int:
    src = Path(args.input).expanduser().resolve()
    if not src.exists():
        raise FileNotFoundError(src)

    out_tex = Path(args.output).expanduser().resolve() if args.output else src.with_suffix(".tex")
    out_tex.parent.mkdir(parents=True, exist_ok=True)

    pandoc = ensure_program("pandoc")
    raw = src.read_text(encoding=args.encoding)
    clean, notes = sanitize_markdown(raw)

    report_path = out_tex.with_suffix(".repair.log")
    if notes:
        report_path.write_text("\n".join(notes) + "\n", encoding="utf-8")
        for n in notes:
            warn(n)
    else:
        report_path.write_text("No automatic repairs were needed.\n", encoding="utf-8")

    with tempfile.TemporaryDirectory(prefix="md2tex-ja-") as td:
        td = Path(td)
        clean_md = td / "clean.md"
        header = td / "header.tex"
        lua_filter = td / "table_filter.lua"
        clean_md.write_text(clean, encoding="utf-8")
        header.write_text(make_header(), encoding="utf-8")
        lua_filter.write_text(make_table_filter(args.landscape_cols), encoding="utf-8")

        from_fmt = "markdown+pipe_tables+tex_math_dollars+tex_math_single_backslash+raw_tex"
        cmd = [
            pandoc,
            str(clean_md),
            "--from", from_fmt,
            "--to", "latex",
            "--standalone",
            "--lua-filter", str(lua_filter),
            "--include-in-header", str(header),
            "--metadata", "lang=ja-JP",
            "--variable", "documentclass=ltjsarticle",
            "--variable", f"papersize={args.paper}",
            "--variable", f"geometry:margin={args.margin}",
            "--wrap=preserve",
            "-o", str(td / "pandoc.tex"),
        ]
        if args.title:
            cmd += ["--metadata", f"title={args.title}"]

        cp = run(cmd)
        if cp.returncode != 0:
            print(cp.stdout, file=sys.stderr)
            raise RuntimeError("pandoc conversion failed")

        generated_tex = (td / "pandoc.tex").read_text(encoding="utf-8")
        out_tex.write_text(postprocess_latex(generated_tex), encoding="utf-8")

        if args.keep_clean_md:
            clean_out = out_tex.with_suffix(".clean.md")
            clean_out.write_text(clean, encoding="utf-8")
            info(f"cleaned Markdown: {clean_out}")

    info(f"LaTeX written: {out_tex}")
    info(f"repair report: {report_path}")

    if args.pdf:
        ok, log = compile_lualatex(out_tex, runs=args.tex_runs)
        compile_log = out_tex.with_suffix(".compile.log")
        compile_log.write_text(log, encoding="utf-8", errors="replace")
        if not ok:
            warn(f"LuaLaTeX failed. Full log: {compile_log}")
            print(last_error_excerpt(log), file=sys.stderr)
            return 2
        pdf = out_tex.with_suffix(".pdf")
        info(f"PDF written: {pdf}")
        info(f"compile log: {compile_log}")

    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Convert ChatGPT-style Japanese Markdown to robust LuaLaTeX."
    )
    p.add_argument("input", help="input Markdown/text file (UTF-8 by default)")
    p.add_argument("-o", "--output", help="output .tex path (default: input basename .tex)")
    p.add_argument("--pdf", action="store_true", help="also compile the generated .tex with LuaLaTeX")
    p.add_argument("--tex-runs", type=int, default=2, help="LuaLaTeX passes when --pdf is used (default: 2)")
    p.add_argument("--landscape-cols", type=int, default=7, help="rotate tables with at least this many columns (default: 7)")
    p.add_argument("--paper", default="a4", help="Pandoc papersize value (default: a4)")
    p.add_argument("--margin", default="20mm", help="page margin (default: 20mm)")
    p.add_argument("--title", help="optional document title")
    p.add_argument("--encoding", default="utf-8", help="input encoding (default: utf-8)")
    p.add_argument("--keep-clean-md", action="store_true", help="save sanitized Markdown next to the .tex")
    return p


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    try:
        return convert(args)
    except Exception as e:
        print(f"[md2tex-ja] ERROR: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

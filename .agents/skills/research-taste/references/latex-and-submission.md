# LaTeX Layout, Citations, Appendix & Submission

> Adapted from Zhuang Liu Lab @ Princeton's [writing-guide](https://github.com/zlab-princeton-internal/writing-guide) (CC BY 4.0).

## 1. Layout Checks (Final Pass Only)

- Do **not** squeeze prose to fit page limits while drafting; adjust spacing only in the final pass.
- Eliminate **widow lines** (1–3 orphan words ending a paragraph) and **widow paragraphs** (single line spilling across columns/pages); `\usepackage{microtype}` helps.
- Place floats within **half a page** of first mention (early framing Figs. 1–2 may sit ahead). Inspect vertical whitespace around floats and re-proofread captions after final edits.

## 2. Citations & `.bib` Hygiene

- **Verify every entry:** real paper, exact title, authors, year, and intended work (watch colliding method names). Never trust unverified LLM-generated BibTeX.
- **Usage:** leave a space before `\cite`; order multi-citations chronologically. Apply the removal test: if removing the citation leaves grammar intact, use `\citep`; if it breaks the sentence, use `\citet`.
- **Clean `.bib`:** prefer published `@inproceedings` over arXiv `@article` when available; use 4-letter venue abbreviations (`CVPR`, `ICML`, `ICLR`, `NeurIPS`); strip clutter (`pages`, `volume`, `number`, extraneous URLs/notes); deduplicate thoroughly.

## 3. Appendix Standards

- Maintain the **same** prose, figure, and formatting quality as the main body. Avoid sparse pages with one tiny float and empty space; every section/subsection needs real prose (not all 1–3 line stubs).
- Start with `\section*{\Large Appendix}` and call it *"Appendix"* rather than *"supplementary materials"*.
- Add `\newpage` at section boundaries to isolate float cascades—skip it if the preceding page would stay more than half empty. Add a TOC (`\minitoc` or `\hyperref` list) if >5 pages.
- Verify every cross-reference (`Appendix B`) exists and numbers/names match the main text.

## 4. Pre-Submission Hygiene

- Prefer one `main.tex` for clean global search; remove stale `.tex`, `.bib`, and unused figure files before sharing.
- Sync OpenReview/arXiv abstracts with the final PDF and **strip LaTeX macros** (`\citet`, `\emph`, `\method`).
- Disable author comments (`\commentsfalse`) and strip private comments before publishing arXiv source. Add venue info to arXiv comments upon acceptance.
- Disclose LLM assistance per venue policy; cross-check the compiled PDF in a fresh session when feasible.

## 5. Useful LaTeX Preamble Snippet

```latex
\usepackage{microtype}   % Finer justification (helps remove widow lines)
\usepackage{xspace}
\newcommand{\method}{MethodName\xspace}

% MAE-style soft citation and link colors
\usepackage{xcolor}
\usepackage[pagebackref=false, breaklinks=true, colorlinks,
            citecolor=citecolor, linkcolor=linkcolor, bookmarks=false]{hyperref}
\definecolor{citecolor}{HTML}{0071BC}
\definecolor{linkcolor}{HTML}{ED1C24}

\usepackage{url}
\def\UrlBreaks{\do\/\do-}

\renewcommand{\paragraph}[1]{\vspace{1.25mm}\noindent\textbf{#1}}

% Toggle author comments off cleanly before submission (\commentsfalse)
\newif\ifcomments \commentstrue
\newcommand{\note}[1]{\ifcomments{\color{orange}[TODO: #1]}\fi}
```

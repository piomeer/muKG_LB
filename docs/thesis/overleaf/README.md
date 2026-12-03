# Overleaf Project Guide (Abstract + Chapter 1)

This folder (`docs/thesis/overleaf/`) is a self-contained Overleaf project ready to upload directly to `https://www.overleaf.com/project`.

## Project Structure

```text
overleaf/
├── latexmkrc                                # Enables fast upLaTeX + dvipdfmx (~1-2s compile on Overleaf free plan)
├── main_ja.tex                              # Japanese thesis main file (Title + 要旨 + Abstract + TOC + Ch.1 + Refs)
├── main_en.tex                              # English thesis main file (Title + Abstract + TOC + Ch.1 + Refs)
├── references.bib                           # BibTeX references for Ch.1 citations
├── chapters/
│   ├── ch01_ja.tex                          # Japanese Chapter 1
│   └── ch01_en.tex                          # English Chapter 1
└── figures/
    └── abc-test-mrr-by-direction.png        # Figure 1.1
```

## How to Open & Compile on Overleaf

1. Compress this `overleaf/` folder as a `.zip` archive and upload via **New Project -> Upload Project**.
2. **To compile the Japanese thesis (`main_ja.tex`, fast upLaTeX)**:
   - Open **File -> Settings** (or Menu)
   - Set **Compiler** to **`LaTeX`** (uses `latexmkrc` -> `uplatex` + `dvipdfmx`, avoiding Overleaf free-plan LuaLaTeX timeouts)
   - Set **Main document** to **`main_ja.tex`**
   - Click **Recompile**.
3. **To compile the English thesis (`main_en.tex`)**:
   - Temporarily rename or remove `latexmkrc`, set **Compiler** to **`pdfLaTeX`** and **Main document** to **`main_en.tex`**, then click **Recompile**.

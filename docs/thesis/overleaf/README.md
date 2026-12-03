# Overleaf Project Guide (Abstract + Chapter 1)

This folder (`docs/thesis/overleaf/`) is a self-contained Overleaf project ready to upload or sync directly to `https://www.overleaf.com/project`.

## Project Structure

```text
overleaf/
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

1. Compress this `overleaf/` folder as a `.zip` archive (or upload the files directly into a new Overleaf project).
2. **To compile the Japanese thesis (`main_ja.tex`)**:
   - Click **Menu** (top-left in Overleaf)
   - Set **Compiler** to **LuaLaTeX**
   - Set **Main document** to **`main_ja.tex`**
   - Click **Recompile**.
3. **To compile the English thesis (`main_en.tex`)**:
   - Click **Menu**
   - Set **Compiler** to **pdfLaTeX** (default)
   - Set **Main document** to **`main_en.tex`**
   - Click **Recompile**.

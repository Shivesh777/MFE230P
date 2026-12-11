# Paper source: arXiv / SSRN version

*What Can Machine Learning Learn About Bitcoin's Next-Day Direction?*
Wirachapong Suwanphibun, Shivesh Prakash and Xin Yang Soo, University of California, Berkeley, December 2026.
Corresponding author: Shivesh Prakash (shivesh_prakash@berkeley.edu).

This folder is the public version of the paper (26 pages, 107 references). `../paper/` holds the shorter course
version with the same results and no literature review.

## Build

    latexmk -pdf main.tex          # or: pdflatex main; bibtex main; pdflatex main; pdflatex main

## Where the inputs come from

- `numbers.tex`, `tables/main_results.tex`, `tables/tuning.tex` and `figures/*.pdf` are written by
  `python scripts/make_figures.py` (into `../paper_out/`) from the saved predictions in `../results/`.
- `references.bib` is written by `python tools/make_bib.py` from the Crossref records in `tools/doi_meta_all.json`
  (every DOI checked against the paper it should point to) plus hand-written entries for JMLR, NeurIPS and arXiv
  papers.

## Submitting

- **arXiv:** `bash make_arxiv_zip.sh` compiles the paper and writes `arxiv_submission.zip` (sources, figures and
  `main.bbl`; arXiv does not run BibTeX, so the `.bbl` must be included). `abstract_arxiv.txt` is the abstract as plain
  text for the form (1,868 characters; the limit is 1,920).
- **SSRN:** upload `main.pdf`.
- `submission_metadata.md` lists the title, authors, abstract, keywords, JEL codes and suggested arXiv categories.

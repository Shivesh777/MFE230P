#!/bin/bash
# Build the arXiv upload: LaTeX sources, figures and main.bbl (arXiv does not run BibTeX).
set -e
cd "$(dirname "$0")"
latexmk -pdf -interaction=nonstopmode main.tex > /dev/null
rm -f arxiv_submission.zip
zip -q -X arxiv_submission.zip main.tex main.bbl numbers.tex sec_abstract.tex sec_intro.tex sec_related.tex \
  sec_data_method.tex sec_results.tex sec_discussion.tex sec_appendix.tex tab_understanding.tex \
  tables/main_results.tex tables/tuning.tex figures/*.pdf
echo "wrote arxiv_submission.zip"

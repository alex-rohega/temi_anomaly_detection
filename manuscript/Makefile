# Build standalone preprint PDF from shared sections/body.tex and references.bib

.PHONY: all preprint clean

all: preprint

preprint:
	pdflatex -interaction=nonstopmode main.tex
	bibtex main
	pdflatex -interaction=nonstopmode main.tex
	pdflatex -interaction=nonstopmode main.tex

clean:
	rm -f *.aux *.bbl *.blg *.log *.out *.toc

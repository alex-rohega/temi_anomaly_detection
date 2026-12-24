# Build all publisher-ready manuscript PDFs from shared sections/body.tex and references.bib

.PHONY: all preprint springer elsevier ieee mdpi acm tmlr clean

all: preprint springer elsevier ieee mdpi acm tmlr

preprint:
	pdflatex -interaction=nonstopmode main.tex
	bibtex main
	pdflatex -interaction=nonstopmode main.tex
	pdflatex -interaction=nonstopmode main.tex

springer:
	cd springer && pdflatex -interaction=nonstopmode main_springer.tex && bibtex main_springer && pdflatex -interaction=nonstopmode main_springer.tex && pdflatex -interaction=nonstopmode main_springer.tex

elsevier:
	cd elsevier && pdflatex -interaction=nonstopmode main_elsevier.tex && bibtex main_elsevier && pdflatex -interaction=nonstopmode main_elsevier.tex && pdflatex -interaction=nonstopmode main_elsevier.tex

ieee:
	cd ieee && pdflatex -interaction=nonstopmode main_ieee.tex && bibtex main_ieee && pdflatex -interaction=nonstopmode main_ieee.tex && pdflatex -interaction=nonstopmode main_ieee.tex

mdpi:
	cd mdpi && pdflatex -interaction=nonstopmode main_mdpi.tex && bibtex main_mdpi && pdflatex -interaction=nonstopmode main_mdpi.tex && pdflatex -interaction=nonstopmode main_mdpi.tex

acm:
	cd acm && pdflatex -interaction=nonstopmode main_acm.tex && bibtex main_acm && pdflatex -interaction=nonstopmode main_acm.tex && pdflatex -interaction=nonstopmode main_acm.tex

tmlr:
	cd tmlr && pdflatex -interaction=nonstopmode main_tmlr.tex && bibtex main_tmlr && pdflatex -interaction=nonstopmode main_tmlr.tex && pdflatex -interaction=nonstopmode main_tmlr.tex

clean:
	rm -f *.aux *.bbl *.blg *.log *.out *.toc
	rm -f springer/*.aux springer/*.bbl springer/*.blg springer/*.log springer/*.out springer/*.spl
	rm -f elsevier/*.aux elsevier/*.bbl elsevier/*.blg elsevier/*.log elsevier/*.out elsevier/*.spl
	rm -f ieee/*.aux ieee/*.bbl ieee/*.blg ieee/*.log ieee/*.out
	rm -f mdpi/*.aux mdpi/*.bbl mdpi/*.blg mdpi/*.log mdpi/*.out mdpi/*.fff mdpi/*.ttt mdpi/*.end
	rm -f acm/*.aux acm/*.bbl acm/*.blg acm/*.log acm/*.out acm/*.cut
	rm -f tmlr/*.aux tmlr/*.bbl tmlr/*.blg tmlr/*.log tmlr/*.out

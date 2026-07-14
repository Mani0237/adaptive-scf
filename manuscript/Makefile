LATEXMK := /Library/TeX/texbin/latexmk

.PHONY: all clean

all: main.pdf supplement.pdf
	mkdir -p ../output/pdf
	cp main.pdf ../output/pdf/adaptive_scf_manuscript.pdf
	cp supplement.pdf ../output/pdf/adaptive_scf_supplement.pdf

main.pdf: main.tex references.bib
	$(LATEXMK) -pdf -interaction=nonstopmode -halt-on-error main.tex

supplement.pdf: supplement.tex
	$(LATEXMK) -pdf -interaction=nonstopmode -halt-on-error supplement.tex

clean:
	$(LATEXMK) -C main.tex
	$(LATEXMK) -C supplement.tex

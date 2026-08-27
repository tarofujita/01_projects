.PHONY: pdf pdf-nobib clean

# Engine flags and the build/ output directory come from latexmkrc.

pdf:
	@latexmk -pdf main.tex

# Skip bibliography processing for a faster draft build.
pdf-nobib:
	@LATEXMK_USE_BIBER=0 latexmk -pdf main.tex

clean:
	@rm -rf build

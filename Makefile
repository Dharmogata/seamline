S = data/source
all: fetch build evaluate nextpitch board figures
fetch: ; python scripts/fetch.py --to $(S)
build: ; python scripts/build.py --source $(S)/pitches
evaluate: ; python scripts/evaluate.py --lahman $(S)/baseballdatabank-master
nextpitch: ; python scripts/next_pitch.py
board: ; python scripts/board_data.py
figures: ; python scripts/figures.py
test: ; python -m pytest -q

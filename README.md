# Simple map generator

This program is the beginning of a tool for displaying a particular type of map, along a strip between two points on the earth, as suggested by a friend long ago.

The Oblique Mercator projection is a little finicky, though, so it doesn't work that well.

## Getting started

### Setup

Needs Python 3.10 or later. From the repo root, with [uv](https://docs.astral.sh/uv/):

```bash
uv venv --python 3.14 && uv pip install -r requirements.txt
```

or without it:

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

### Run

```bash
.venv/bin/python map.py
.venv/bin/python map.py --border 0.10
```

This opens a window with a map of the strip between Seattle and Tokyo, with the
great circle between them as a straight red line and its northernmost point in
green. The two cities are set in `map.py`. `--border` is the margin around the
line, as a fraction of its length (default 0.20). Nothing is saved unless you
save it from the window.

`map.py` imports `cartopy_patch.py`, which works around a cartopy bug
([SciTools/cartopy#2650](https://github.com/SciTools/cartopy/issues/2650)) that
draws the ocean as land when the border is small. `cartopy_bug_reproducer.py`
shows the bug without the patch; it writes `cartopy_bug_reproducer.png` to the
current directory.

### Not in this repo

The coastlines, land and borders are [Natural Earth](https://www.naturalearthdata.com/)
data. Cartopy downloads it the first time it is needed (a few MB) and keeps it
in `~/.local/share/cartopy`, so the first run needs the network, as does the
first with a border small enough to need the finer data. There are no keys or
other data to get, and no tests.

# Backlog — mapmaking

Prefix: MAPS · Next ID: 4 · Schema: v1

## [MAPS-1] Declare the dependencies

- **Status:** idea
- **Priority:** unknown
- **Size:** quick
- **Depends on:** none
- **Tags:** config

No `requirements.txt` or equivalent. The code imports `cartopy`, `geopy`,
`numpy`, `matplotlib` and `shapely` (plus the standard library). Found by
`project-init` (META-1), 2026-10-18.

## [MAPS-2] Add a `## Getting started` section to the README

- **Status:** idea
- **Priority:** unknown
- **Size:** quick
- **Depends on:** none
- **Tags:** docs

The README describes the idea but not how to install or run `map.py`. It
needs setup, run, and what is not in the repo, for a reader coming to it cold.
Run META-6's `repo-docs` skill once it exists. Found by `project-init`
(META-1), 2026-10-18.

## [MAPS-3] Follow up on the upstream cartopy fix for inside-out ObliqueMercator land

- **Status:** idea
- **Priority:** unknown
- **Size:** quick
- **Depends on:** none
- **Tags:** rendering
- **Blocked by:** cartopy accepting and releasing the fix

When a land polygon crosses the projection's cut line (the antipodal great
circle), cartopy's `CRS._rings_to_multi_polygon()` returns its complement, so
ocean renders as land at small extents. The README's "doesn't work that well"
is this. Already reported upstream; the link is not recorded here yet.

As of 2026-10-18 the workaround is uncommitted work in progress: `map.py`
imports `cartopy_patch.py`, a monkey-patch that replaces any projected
geometry larger than half the boundary with its complement, and
`cartopy_bug_reproducer.py` shows the bug. Follow the upstream report; once
a fixed cartopy is released, pin to it and drop the patch, or commit the
patch with `map.py` until then.

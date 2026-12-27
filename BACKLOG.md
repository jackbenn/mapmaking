# Backlog — mapmaking

Prefix: MAPS · Next ID: 5 · Schema: v1

## [MAPS-1] Declare the dependencies

- **Status:** done
- **Priority:** unknown
- **Size:** quick
- **Depends on:** none
- **Tags:** config
- **Commits:** 87c6cfb

No `requirements.txt` or equivalent. The code imports `cartopy`, `geopy`,
`numpy`, `matplotlib` and `shapely` (plus the standard library). Found by
`project-init` (META-1), 2026-10-18.

### Notes
- 2026-12-27: added `requirements.txt`. cartopy is capped below 0.27 because
  `cartopy_patch.py` overrides its internals; both 0.25.0 and 0.26.0 work.

## [MAPS-2] Add a `## Getting started` section to the README

- **Status:** done
- **Priority:** unknown
- **Size:** quick
- **Depends on:** none
- **Tags:** docs
- **Commits:** 87c6cfb

The README describes the idea but not how to install or run `map.py`. It
needs setup, run, and what is not in the repo, for a reader coming to it cold.
Run META-6's `repo-docs` skill once it exists. Found by `project-init`
(META-1), 2026-10-18.

## [MAPS-3] Follow up on the upstream cartopy fix for inside-out ObliqueMercator land

- **Status:** idea
- **Priority:** unknown
- **Size:** quick
- **Depends on:** MAPS-4
- **Tags:** rendering
- **Commits:** 8de4ebe
- **Blocked by:** cartopy merging and releasing a fix (SciTools/cartopy#2658)

When a land polygon crosses the projection's cut line (the antipodal great
circle), cartopy's `CRS._rings_to_multi_polygon()` returns its complement, so
ocean renders as land at small extents. The README's "doesn't work that well"
is this. Reported upstream as SciTools/cartopy#2650, with the fix in
SciTools/cartopy#2651; getting that accepted is MAPS-4.

As of 2026-10-18 the workaround is uncommitted work in progress: `map.py`
imports `cartopy_patch.py`, a monkey-patch that replaces any projected
geometry larger than half the boundary with its complement, and
`cartopy_bug_reproducer.py` shows the bug. Follow the upstream report; once
a fixed cartopy is released, pin to it and drop the patch, or commit the
patch with `map.py` until then.

### Notes
- 2026-12-27: committed the patch with `map.py` (8de4ebe). cartopy 0.26.0 still
  has the bug: at `--border` 0.10 and 0.15 the ocean draws as land without the
  patch. At the default 0.20 cartopy uses 110m data and the patch changes
  nothing.
- 2026-12-27: greglucas's SciTools/cartopy#2658 fixes the cause (how lines are
  attached to the boundary). Built at ced0ea8a, it draws `map.py` at 0.10
  correctly without the patch. It is open, with conflicts and a reported
  regression in the 10m ocean under Mercator. Wait for it, not for #2651.
- 2026-12-27: the patch's "over half the domain is inverted" test is wrong in
  general: the 110m ocean covers 56% of this projection. `map.py` avoids that
  by not drawing `OCEAN`.

## [MAPS-4] Respond to the review on cartopy PR #2651

- **Status:** done
- **Priority:** unknown
- **Size:** session
- **Depends on:** none
- **Related:** MAPS-3, META-15
- **Tags:** rendering

Jack's fix for MAPS-3, "Fix inside-out polygon artifact in ObliqueMercator
projection" (SciTools/cartopy#2651, branch
`fix/oblique-mercator-inverted-polygon` on the `fork` remote of
`~/git/cartopy`), has been open since 2026-03-25. Its one review, from QuLogic
on 2026-07-15, questions the heuristic at `lib/cartopy/crs.py:1209`:

> As noted in #2650, I don't know why this assertion holds. Surely if you zoom
> in enough, _any_ land or ocean polygon can fill up to the _entire_ domain.

That is, a projected polygon larger than half the domain is not necessarily
inside-out, so the fix likely needs a different test (and `cartopy_patch.py`
here shares the same heuristic). Answering it means changing the fix and
running cartopy's tests.

**Environment.** `~/git/cartopy` was installed editable in the Intel conda env
`py312`, which is being retired (META-15). Make a throwaway one in the clone:
`uv venv --python 3.14 && uv pip install -e . pytest`. Cartopy's compiled
extension builds with the Xcode command-line tools; pyproj and shapely come as
arm64 wheels, so conda is not needed. List `.venv` in the clone's
`.git/info/exclude`, not its `.gitignore`, since the repo is upstream's. No
lockfile or docs; delete the venv once the PR is merged or closed.

**The branch** is based on upstream `main` from March 2026, which has moved
since; a rebase may be expected when pushing the response. Jack's call.

### Acceptance criteria
- [x] The review comment has a reply conceding the heuristic is wrong
- [x] #2651 is closed in favor of SciTools/cartopy#2658

### Notes
- 2026-12-27: Jack agreed to concede the point and close #2651 rather than
  rework it, since #2658 fixes the cause (see MAPS-3). This replaces the
  earlier criteria (change the fix if needed; cartopy's tests pass), and makes
  the environment and rebase above unnecessary.
- 2026-12-27: replied to the review and closed #2651.

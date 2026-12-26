# Backlog — mapmaking

Prefix: MAPS · Next ID: 5 · Schema: v1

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
- **Depends on:** MAPS-4
- **Tags:** rendering
- **Blocked by:** cartopy accepting and releasing the fix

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

## [MAPS-4] Respond to the review on cartopy PR #2651

- **Status:** idea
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
- [ ] The review comment has a reply, with the fix changed if it needs to be
- [ ] cartopy's tests pass on the updated branch

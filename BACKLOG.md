# Backlog — mapmaking

Prefix: MAPS · Next ID: 5 · Schema: v1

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

"""
Minimal reproducer for cartopy inside-out polygon bug.

When projecting land features into an ObliqueMercator projection centred over
the North Pacific, polygons that cross the projection cut line are incorrectly
returned as their complement by CRS._rings_to_multi_polygon.  The resulting
"inside-out" polygon covers the entire projection domain minus a small hole,
so ocean areas render as land colour.

The bug appears at the smaller extent (right axes) where the inverted polygons
cover the whole view, but is less visible at the larger extent (left axes)
because the inverted polygon's uncovered region is still visible.

Run before and after applying the fix to lib/cartopy/crs.py to compare.
"""

import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature

# ObliqueMercator along the Seattle–Tokyo great-circle arc.
# Highpoint ≈ 54.5°N, 161°W.  The projection cut line (the antipodal great
# circle) passes through Alaska and eastern Russia, so several land polygons
# cross it and trigger the winding-order misidentification.
projection = ccrs.ObliqueMercator(
    central_longitude=-161.07,
    central_latitude=54.55,
    azimuth=90.0,
    scale_factor=1,
)

fig, axes = plt.subplots(1, 2, subplot_kw={'projection': projection},
                         figsize=(14, 4))
fig.suptitle('Cartopy inside-out polygon bug — ObliqueMercator over North Pacific')

# Using set_facecolor for the ocean background instead of cfeature.OCEAN
# because the OCEAN polygon has the same inversion artifact; the land bug
# is easier to see in isolation.
for ax, label, x_half, y_half in [
    (axes[0], 'larger extent (less affected)',   5_460_000, 1_560_000),
    (axes[1], 'smaller extent (ocean = tan bug)', 5_070_000, 1_170_000),
]:
    ax.set_facecolor(cfeature.COLORS['water'])
    ax.add_feature(cfeature.LAND)
    ax.add_feature(cfeature.COASTLINE)
    ax.set_extent([-x_half, x_half, -y_half, y_half], crs=projection)
    ax.set_title(label)

plt.tight_layout()
plt.savefig('cartopy_bug_reproducer.png', dpi=100)
print('Saved cartopy_bug_reproducer.png')
plt.show()

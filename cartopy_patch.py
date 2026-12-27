"""
Monkey-patch for a cartopy bug where land/ocean features render as inverted
polygons at small extents in complex projections like ObliqueMercator.

Root cause:
  When a polygon crosses the projection's cut line (the antipodal great
  circle), CRS._rings_to_multi_polygon() misidentifies the winding order and
  produces the complement of the intended shape — a giant polygon that covers
  the entire projection domain minus a small hole.

Fix:
  After projecting each feature geometry into the axes' CRS, if the result has
  area > half the total projection boundary area it is inverted: replace it
  with boundary.difference(polygon) to recover the correct shape.

  The proper upstream fix belongs in CRS._rings_to_multi_polygon() in
  cartopy/crs.py, where rings should be tested against the projection domain
  to detect and correct inverted winding before the polygon is returned.
"""

import warnings

import shapely
import shapely.geometry as sgeom
import matplotlib.artist

import cartopy.feature as cfeature
from cartopy.mpl import feature_artist as fa
import cartopy.mpl.path as cpath

_freeze = fa._freeze
_GeomKey = fa._GeomKey


@matplotlib.artist.allow_rasterization
def _feature_artist_draw(self, renderer):
    """
    Draw the geometries of the feature that intersect with the extent of
    the :class:`cartopy.mpl.geoaxes.GeoAxes` instance to which this
    object has been added.
    """
    if not self.get_visible():
        return

    ax = self.axes
    feature_crs = self._feature.crs

    extent = None
    try:
        extent = ax.get_extent(feature_crs)
    except ValueError:
        warnings.warn('Unable to determine extent. Defaulting to global.')

    if isinstance(self._feature, cfeature.ShapelyFeature):
        geoms = self._feature.geometries()
    else:
        geoms = self._feature.intersecting_geometries(extent)

    stylised_paths = {}
    no_style = _freeze({})

    key = ax.projection
    boundary_poly = sgeom.Polygon(ax.projection.boundary)
    boundary_area = boundary_poly.area

    for geom in geoms:
        geom_key = _GeomKey(geom)
        fa.FeatureArtist._geom_key_to_geometry_cache.setdefault(geom_key, geom)
        mapping = fa.FeatureArtist._geom_key_to_path_cache.setdefault(
            geom_key, {})
        geom_path = mapping.get(key)
        if geom_path is None:
            if ax.projection != feature_crs:
                projected_geom = ax.projection.project_geometry(
                    geom, feature_crs)
            else:
                projected_geom = geom

            # Detect and correct "inside-out" polygon artifacts.
            # When a polygon crosses the projection's cut line,
            # _rings_to_multi_polygon can misidentify the winding order,
            # producing the complement of the intended shape.  Any polygon
            # with area > half the projection boundary area is inverted.
            if (not projected_geom.is_empty
                    and projected_geom.area > 0.5 * boundary_area):
                projected_geom = boundary_poly.difference(
                    shapely.make_valid(projected_geom))

            geom_path = cpath.shapely_to_path(projected_geom)
            mapping[key] = geom_path

        if self._styler is None:
            stylised_paths.setdefault(no_style, []).append(geom_path)
        else:
            style = _freeze(self._styler(geom))
            stylised_paths.setdefault(style, []).append(geom_path)

    self.set_clip_path(ax.patch)

    for style, paths in stylised_paths.items():
        style = dict(style)
        orig_style = {k: getattr(self, f"get_{k}")() for k in style}
        self.set(paths=paths, **style)
        super(fa.FeatureArtist, self).draw(renderer)
        self.set(paths=[], **orig_style)


fa.FeatureArtist.draw = _feature_artist_draw

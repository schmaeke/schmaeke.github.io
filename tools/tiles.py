"""The three header tiles of schmaeke.dev, rendered with ParaView's path tracer from the results of the simulation
scripts next to this file (gyroid.jl, bz.jl, capsule.jl), which write them to tools/output/<tile>/.

    /Applications/ParaView-6.2.1.app/Contents/bin/pvpython tools/tiles.py [TILE ...]

Every tile is rendered twice, for the light and the dark colour scheme of the page: on the page's background (white or
black), with meshes shown in black or white on it. Both are lit alike by a light grey environment. The
camera is a parallel projection. ImageMagick's `magick` trims each image to its content, pads it to a square with a
narrow margin and writes tiles/<tile>-light.webp and tiles/<tile>-dark.webp next to index.html (600 × 600 pixels,
three times the size of a tile on the page). Fields are coloured by the Tango map of tango.json, cell sizes by a grey
scale from the mesh colour (small cells) towards the background (large ones).
"""
import os
import subprocess
import sys
import tempfile

from paraview.simple import (AxisAlignedReflect, Calculator, CellSize, Clip, ColorBy, Contour, CreateView,
                             ExtractSurface, FeatureEdges, GetColorTransferFunction, ImportPresets, Outline,
                             RotationalExtrusion, SaveScreenshot, Show, Slice, Tube, WarpByVector, XMLImageDataReader,
                             XMLUnstructuredGridReader)

TOOLS = os.path.dirname(os.path.abspath(__file__))
OUTPUT, TILES = os.path.join(TOOLS, "output"), os.path.join(TOOLS, "..", "tiles")
RENDER, SIZE, MARGIN = 1500, 600, 0.03          # render size, final size (pixels), margin (fraction of the size)

THEMES = {"light": {"background": [1.0, 1.0, 1.0], "fine": [0.0, 0.0, 0.0], "coarse": [0.88, 0.88, 0.88]},
          "dark": {"background": [0.0, 0.0, 0.0], "fine": [1.0, 1.0, 1.0], "coarse": [0.15, 0.15, 0.15]}}
GREY = [0.73, 0.74, 0.71]                       # Tango Aluminium for solid parts without a field

ImportPresets(os.path.join(TOOLS, "tango.json"))


def colormap(name, lo, hi):
    lut = GetColorTransferFunction(name)
    lut.ApplyPreset("Tango Default", True)
    lut.AutomaticRescaleRangeMode = "Never"
    lut.Discretize = 0                          # no banding from the lookup table
    lut.RescaleTransferFunction(lo, hi)
    return lut


def view(theme):
    v = CreateView("RenderView")
    v.ViewSize = [RENDER, RENDER]
    v.OrientationAxesVisibility = 0
    v.UseColorPaletteForBackground = 0
    v.Background = THEMES[theme]["background"]
    v.EnableRayTracing = 1
    v.BackEnd = "OSPRay pathtracer"
    v.SamplesPerPixel = 16
    v.Denoise = 1
    v.Shadows = 1
    v.Backgroundmode = "Both"                   # the backplate is the page colour, the environment lights the scene
    v.EnvironmentalBG = [0.85, 0.85, 0.85]
    v.UseGradientEnvironmentalBG = 0
    v.CameraParallelProjection = 1
    return v


def camera(v, focus, direction, up, scale):
    cam = v.GetActiveCamera()
    cam.SetFocalPoint(*focus)
    n = sum(d * d for d in direction) ** 0.5           # far enough that nothing is clipped by the near plane
    cam.SetPosition(*[f + 20 * scale * d / n for f, d in zip(focus, direction)])
    cam.SetViewUp(*up)
    cam.SetParallelScale(scale)


def capsule(v, theme):
    """Mach 10 flow around the Orion-like capsule (capsule.jl), as the README banner of SimplexAdapt.jl shows the
    cylinder: the meridian section through the axis, with the density above the axis and the adapted mesh below it
    (mirrored), and the capsule revolved about the axis, standing in the section. At the size of a tile the edges of
    the 150 000 cells would merge, so the mesh is shown by the size of its cells, h = √(2 × area), on a log scale: the
    refinement along the shock and in the shock layer reads as a sharp line."""
    r = XMLUnstructuredGridReader(FileName=[os.path.join(OUTPUT, "capsule", "final.vtu")])
    crop = Clip(Input=r, ClipType="Box", Invert=1)                  # x axial, y = r radial, nose at the origin
    crop.ClipType.Position, crop.ClipType.Length = [-0.45, -0.1, -1], [2.0, 1.25, 2]
    top = Show(crop, v)
    ColorBy(top, ("POINTS", "density"))
    top.SetScalarBarVisibility(v, False)
    mirror = AxisAlignedReflect(Input=crop, PlaneMode="Y Min", CopyInput=0)
    size = CellSize(Input=mirror, ComputeArea=1, ComputeLength=0, ComputeVolume=0, ComputeVertexCount=0)
    size = Calculator(Input=size, AttributeType="Cell Data", ResultArrayName="logh", Function="log10(sqrt(2*Area))")
    mesh = Show(size, v)
    ColorBy(mesh, ("CELLS", "logh"))
    mesh.SetScalarBarVisibility(v, False)
    mesh.Ambient, mesh.Diffuse = 1.0, 0.0                       # unlit: the greys of the scale, not shaded
    lut = GetColorTransferFunction("logh")
    lut.AutomaticRescaleRangeMode = "Never"
    lut.RGBPoints = [-3.5, *THEMES[theme]["fine"], -1.5, *THEMES[theme]["coarse"]]   # 1st and 99th percentiles
    # the capsule: the wall edges of the section, revolved about the axis: (x, r) -> (r, 0, x) to revolve about z,
    # then back, so that the section lies in the plane z = 0 again
    wall = Clip(Input=FeatureEdges(Input=ExtractSurface(Input=r), FeatureEdges=0, NonManifoldEdges=0),
                ClipType="Box", Invert=1)
    wall.ClipType.Position, wall.ClipType.Length = [-0.01, 0.001, -1], [0.69, 0.52, 2]
    wall = Calculator(Input=ExtractSurface(Input=wall), CoordinateResults=1, Function="coordsY*iHat+coordsX*kHat")
    body = RotationalExtrusion(Input=wall, Angle=360, Resolution=180)
    body = Calculator(Input=body, CoordinateResults=1, Function="coordsZ*iHat+coordsX*jHat+coordsY*kHat")
    b = Show(body, v)
    b.ColorArrayName = ["POINTS", ""]
    b.AmbientColor = b.DiffuseColor = GREY
    b.Specular = 0.4
    colormap("density", 0.0, 6.5)               # ρ∞ = 1; 5.7 behind the normal shock, 6.4 at the stagnation point
    camera(v, [0.55, 0.0, 0.0], [-0.55, 0.35, 1], [0, 1, 0], 1.1)


def gyroid(v, theme):
    """A sheet-gyroid lattice of Ti-6Al-4V compressed by 1 % between bonded platens (gyroid.jl): von Mises stress on
    its deformed boundary (displacement × 10), on the finest mesh (m = 200, about eight elements across a wall)."""
    r = XMLUnstructuredGridReader(FileName=[os.path.join(OUTPUT, "gyroid", "gyroid_surface.vtu")])
    w = WarpByVector(Input=r, Vectors=["POINTS", "displacement"], ScaleFactor=10.0)
    s = Show(w, v)
    ColorBy(s, ("POINTS", "von_mises"))
    s.SetScalarBarVisibility(v, False)
    s.Specular = 0.3
    colormap("von_mises", 0.0, 1500.0)          # MPa
    camera(v, [5, 5, 5], [-14, -18, 22], [0, 0, 1], 9.0)


def bz(v, theme):
    """An expanding scroll ring of the Belousov–Zhabotinsky reaction in a cube (bz.jl, the Oregonator model), cut in
    half through its axis: the cut plane y = 24 crosses the ring twice and is drawn as a wall coloured by the inhibitor
    v (it varies over the whole wavelength, the activator u only in a thin band), where the scroll ring shows as a pair
    of mirror-image spirals. In front of it, in the half y < 24, the wavefronts as the isosurface u = 0.2, also coloured
    by v (low on the fronts of the waves, high on their backs), and the edges of that half of the cube."""
    r = XMLImageDataReader(FileName=[os.path.join(OUTPUT, "bz", "bz_3.vti")])
    wall = Slice(Input=r, SliceType="Plane")
    wall.SliceType.Origin, wall.SliceType.Normal = [24, 24, 24], [0, 1, 0]
    w = Show(wall, v)
    ColorBy(w, ("POINTS", "v"))
    w.SetScalarBarVisibility(v, False)
    half = Clip(Input=r, ClipType="Plane", Invert=1, Crinkleclip=0)
    half.ClipType.Origin, half.ClipType.Normal = [24, 24, 24], [0, 1, 0]
    waves = Contour(Input=half, ContourBy=["POINTS", "u"], Isosurfaces=[0.2], ComputeScalars=0)
    s = Show(waves, v)
    ColorBy(s, ("POINTS", "v"))
    s.SetScalarBarVisibility(v, False)
    s.Specular = 0.3
    box = Show(Outline(Input=half), v)
    box.ColorArrayName = ["POINTS", ""]
    box.AmbientColor = box.DiffuseColor = THEMES[theme]["fine"]
    box.Ambient, box.Diffuse = 1.0, 0.0
    colormap("v", 0.0, 0.17)                    # the inhibitor: 0.003 at rest, up to 0.17 behind the fronts
    camera(v, [24, 12, 24], [-0.45, -1, 0.6], [0, 0, 1], 40.0)


def finish(png, out, background):
    """Snap the near-background noise of the path tracer to the page colour, trim to the content (the box is found on
    a median-filtered copy, so that single stray pixels of the path tracer don't widen it), pad to a square with a
    narrow margin in the page colour, scale to the final size, write WebP."""
    m, bg = round(MARGIN * RENDER), "rgb(%d,%d,%d)" % tuple(round(255 * c) for c in background)
    snap = ["-fuzz", "2%", "-fill", bg, "-opaque", bg]
    box = subprocess.run(["magick", png, *snap, "-statistic", "median", "5x5", "-fuzz", "5%", "-format", "%@", "info:"],
                         check=True, capture_output=True, text=True).stdout.strip()
    subprocess.run(["magick", png, *snap, "-crop", box, "+repage",
                    "-gravity", "center", "-background", bg, "-set", "option:side", "%[fx:max(w,h)]",
                    "-extent", "%[option:side]x%[option:side]", "-bordercolor", bg, "-border", str(m),
                    "-resize", f"{SIZE}x{SIZE}", "-quality", "90", out], check=True)


TILE = {"gyroid": gyroid, "bz": bz, "capsule": capsule}

if __name__ == "__main__":
    os.makedirs(TILES, exist_ok=True)
    tmp = tempfile.mkdtemp()
    for name in sys.argv[1:] or list(TILE):
        for theme in THEMES:
            v = view(theme)
            TILE[name](v, theme)
            png = os.path.join(tmp, f"{name}-{theme}.png")
            SaveScreenshot(png, v, ImageResolution=[RENDER, RENDER])
            out = os.path.normpath(os.path.join(TILES, f"{name}-{theme}.webp"))
            finish(png, out, THEMES[theme]["background"])
            print("wrote", out)

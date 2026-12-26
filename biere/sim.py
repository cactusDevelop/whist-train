"""Beer knocked over on the felt, Mantaflow FLIP (CHANTIER-TRAILER-RED/06).
blender -b --factory-startup --python sim.py -- <res> <out dir> [seconds]
Writes <out>/f%04d.bin per frame (Godot coordinates, Godot units) and <out>/glass.txt (angle per frame).
.bin: int32 nv, int32 ni, int32 nf (= nv), float32 xyz*nv, float32 normals*nv, int32 indices*ni, float32 foam*nf (0 beer, 1 head)
"""
import math
import os
import struct
import sys

import bmesh
import bpy
from mathutils import kdtree

a = sys.argv[sys.argv.index("--") + 1:]
RES = int(a[0])
OUT = os.path.abspath(a[1])
SECS = float(a[2]) if len(a) > 2 else 3.0
OPT = dict(x.split("=") for x in a[3:])  # visc=1 vv=0.02 snd=1 upres=1 ts=8 export=1 fps=60 isle=150
FPS = int(OPT.get("fps", 60))
S = 0.11  # Godot unit -> metres: the 1.37 glass is a 15 cm pint
os.makedirs(OUT, exist_ok=True)

sc = bpy.context.scene
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o)
sc.render.fps = FPS
sc.frame_start = 1
sc.frame_end = int(SECS * FPS) + 1


def g2b(x, y, z):  # Godot (y up) -> Blender (z up), metres
    return (x * S, -z * S, y * S)


def lathe(name, prof, k=64):
    """Closed solid of revolution about Godot y; prof = [(r, y)] going round the section."""
    vs, fs = [], []
    n = len(prof)
    for i in range(k):
        t = 2 * math.pi * i / k
        for r, y in prof:
            vs.append(g2b(math.cos(t) * r, y, math.sin(t) * r))
    for i in range(k):
        j = (i + 1) % k
        for p in range(n):
            q = (p + 1) % n
            fs.append((i * n + p, j * n + p, j * n + q, i * n + q))
    me = bpy.data.meshes.new(name)
    me.from_pydata(vs, [], fs)
    me.validate()
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6)  # the axis
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)  # outwards, or Mantaflow takes the inside for the outside
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    sc.collection.objects.link(ob)
    return ob


# glass() in trailer.gd: inside 0.31 at 0.10 to 0.40 at 1.02 (beer line), lip 0.45 at 1.36; wall padded outwards for the grid
glass = lathe("glass", [(0.0, 0.03), (0.55, 0.03), (0.65, 1.37), (0.41, 1.37), (0.31, 0.10), (0.0, 0.10)])
beer = lathe("beer", [(0.0, 0.11), (0.30, 0.11), (0.395, 1.12), (0.0, 1.12)])  # beer and its head, a hair inside

# toppling about the bottom rim on the -x side: theta'' = w2 sin(theta - a0), then it lies on its side
PIV = (-0.35, 0.03)
a0 = math.atan2(0.35, 0.62)
w2 = 92.0
lie = math.pi / 2 - math.atan2(0.10, 1.33)
th, om, dt = 0.0, 6.5, 1e-4
angles = []
t = 0.0
for f in range(sc.frame_end + 1):
    while t < f / FPS:
        om += w2 * math.sin(th - a0) * dt
        th += om * dt
        if th > lie:
            th, om = lie, -0.18 * om if abs(om) > 0.6 else 0.0
        t += dt
    angles.append(th)
for ob in (glass,):
    ob.rotation_mode = "XYZ"
pv = g2b(PIV[0], PIV[1], 0.0)
piv = bpy.data.objects.new("pivot", None)
sc.collection.objects.link(piv)
piv.location = pv
for ob in (glass,):
    ob.parent = piv
    ob.location = (-pv[0], -pv[1], -pv[2])
for f, th in enumerate(angles):
    piv.rotation_euler = (0.0, -th, 0.0)  # Blender -y rot = top goes to -x
    piv.keyframe_insert("rotation_euler", frame=f)
for fc in piv.animation_data.action.fcurves if hasattr(piv.animation_data.action, "fcurves") else []:
    for kp in fc.keyframe_points:
        kp.interpolation = "LINEAR"
with open(os.path.join(OUT, "glass.txt"), "w") as fh:
    fh.write("\n".join("%.6f" % x for x in angles))

# domain: the felt is its floor; wider than the camera sees, or the puddle stops on a straight cut (video 9)
X0, X1, Z0, Z1, Y1 = float(OPT.get("x0", -6.0)), 1.4, -float(OPT.get("zw", 2.6)), float(OPT.get("zw", 2.6)), 1.5
lo, hi = g2b(X0, 0.0, Z1), g2b(X1, Y1, Z0)
bpy.ops.mesh.primitive_cube_add(size=1)
dom = bpy.context.object
dom.location = [(p + q) / 2 for p, q in zip(lo, hi)]
dom.scale = [abs(q - p) for p, q in zip(lo, hi)]
bpy.ops.object.transform_apply(location=False, scale=True)
m = dom.modifiers.new("fluid", "FLUID")
m.fluid_type = "DOMAIN"
ds = m.domain_settings
ds.domain_type = "LIQUID"
ds.resolution_max = RES
ds.cache_directory = os.path.join(OUT, "cache")
ds.cache_type = "ALL"
ds.cache_frame_start = sc.frame_start
ds.cache_frame_end = sc.frame_end
ds.use_mesh = True
ds.mesh_scale = int(OPT.get("upres", 2))
ds.mesh_particle_radius = 2.0
ds.mesh_smoothen_pos = 2
ds.mesh_smoothen_neg = 2
ds.use_spray_particles = False  # never drawn: only foam, which colours the surface
ds.use_bubble_particles = False
ds.use_foam_particles = OPT.get("snd", "1") == "1"
ds.sndparticle_potential_max_trappedair = 20.0
ds.sndparticle_potential_max_wavecrest = 6.0
ds.sndparticle_life_min = 0.6
ds.sndparticle_life_max = 2.0
ds.use_viscosity = OPT.get("visc", "0") == "1"  # the viscosity solver keeps the beer stuck in the tipped glass (essai 11)
ds.viscosity_value = float(OPT.get("vv", 0.02))
ds.surface_tension = 0.03
ds.timesteps_max = int(OPT.get("ts", 8))
ds.cfl_condition = 2.0
ds.use_fractions = OPT.get("frac", "0") == "1"
for side in ("front", "back", "left", "right", "top"):
    setattr(ds, "use_collision_border_" + side, False)
ds.use_collision_border_bottom = True

m = beer.modifiers.new("fluid", "FLUID")
m.fluid_type = "FLOW"
m.flow_settings.flow_type = "LIQUID"
m.flow_settings.flow_behavior = "GEOMETRY"
m.flow_settings.flow_source = "MESH"
m.flow_settings.use_initial_velocity = False
beer.hide_render = True

# beer mats, "mats=x:z,x:z" in Godot units: a step of MAT_H on the felt (the foot of glass() already stands at 0.03);
# they go down through the floor, or a cardboard thinner than a cell would not be seen by the grid
MAT_R, MAT_H = 0.58, float(OPT.get("mh", 0.03))
mats = []
for i, at in enumerate(x for x in OPT.get("mats", "").split(",") if x):
    x, z = map(float, at.split(":"))
    mat = lathe("mat%d" % i, [(0.0, -0.3), (MAT_R, -0.3), (MAT_R, MAT_H), (0.0, MAT_H)])
    mat.location = g2b(x, 0.0, z)
    mats.append(mat)

for ob in [glass] + mats:
    m = ob.modifiers.new("fluid", "FLUID")
    m.fluid_type = "EFFECTOR"
    m.effector_settings.effector_type = "COLLISION"
    m.effector_settings.use_effector = True
    m.effector_settings.subframes = 4 if ob is glass else 0
    m.effector_settings.surface_distance = 0.5

# the felt holds the beer: a drag on what flows within GRIP_H of it (viscosity would hold it in the glass too)
GRIP, GRIP2, GRIP_H = float(OPT.get("grip", 0)), float(OPT.get("grip2", 0)), float(OPT.get("gh", 0.12))
if GRIP or GRIP2:
    bpy.ops.object.effector_add(type="DRAG", location=(0, 0, 0))
    fd = bpy.context.object.field
    fd.shape = "PLANE"
    fd.linear_drag, fd.quadratic_drag = GRIP, GRIP2
    fd.falloff_power = 0
    fd.use_max_distance, fd.distance_max = True, GRIP_H * S

bpy.context.view_layer.objects.active = dom
dom.select_set(True)
import time
t0 = time.time()
with bpy.context.temp_override(object=dom, active_object=dom):
    print("BAKE", bpy.ops.fluid.bake_all(), flush=True)
print("BAKE_SECONDS %.1f" % (time.time() - t0), flush=True)
if OPT.get("export", "1") == "0":
    sys.exit(0)

ISLE = int(OPT.get("isle", 150))
FADE = float(OPT.get("fade", 0.99))  # foam kept per frame: 0.99 at 60 fps halves it in ~1.2 s


def big_islands(nv, tris):
    """Vertex mask of the connected pieces with at least ISLE vertices: no lone droplets on screen."""
    up = list(range(nv))

    def root(x):
        while up[x] != x:
            up[x] = up[up[x]]
            x = up[x]
        return x
    for t in tris:
        a, b, c = root(t[0]), root(t[1]), root(t[2])
        up[b] = a
        up[root(c)] = a
    size = {}
    for v in range(nv):
        r = root(v)
        size[r] = size.get(r, 0) + 1
    return [size[root(v)] >= ISLE for v in range(nv)]


prev, pfoam = None, []
for f in range(sc.frame_start, sc.frame_end + 1):
    sc.frame_set(f)
    dg = bpy.context.evaluated_depsgraph_get()
    eo = dom.evaluated_get(dg)
    me = eo.to_mesh()
    me.calc_loop_triangles()
    M = eo.matrix_world
    R = M.to_3x3()
    tris = [tuple(t.vertices) for t in me.loop_triangles]
    keep = big_islands(len(me.vertices), tris)
    new = {}
    pts, vs, ns = [], [], []
    for v in me.vertices:
        if not keep[v.index]:
            continue
        new[v.index] = len(pts)
        p = M @ v.co
        n = (R @ v.normal).normalized()
        pts.append((p.x / S, p.z / S, -p.y / S))
        vs += pts[-1]
        ns += [n.x, n.z, -n.y]
    ix = []
    for t in tris:
        if keep[t[0]]:
            ix += [new[t[0]], new[t[2]], new[t[1]]]  # Godot winds the other way
    eo.to_mesh_clear()
    # foam rides the liquid: each vertex takes the foam of the nearest vertex of the last frame
    if prev is None:
        foam = [1.0 if q[1] > 1.0 else 0.0 for q in pts]  # the head of the still pint (beer line 1.02 in glass())
    else:
        foam = [pfoam[prev.find(q)[1]] * FADE for q in pts]
    fps_ = [ps for ps in eo.particle_systems if "foam" in ps.settings.name.lower()]  # the FLIP liquid particles are systems too
    if prev is None:
        print("FRAME systems", [(ps.name, ps.settings.name, len(ps.particles)) for ps in eo.particle_systems], flush=True)
    sp = kdtree.KDTree(sum(len(ps.particles) for ps in fps_))
    k = 0
    for ps in fps_:
        for p in ps.particles:
            if p.alive_state == "ALIVE":
                q = p.location
                sp.insert((q.x / S, q.z / S, -q.y / S), k)
                k += 1
    sp.balance()
    if k:
        for j, q in enumerate(pts):
            foam[j] = min(1.0, foam[j] + 0.08 * len(sp.find_range(q, 0.06)))
    if pts:
        prev = kdtree.KDTree(len(pts))
        for j, q in enumerate(pts):
            prev.insert(q, j)
        prev.balance()
        pfoam = foam
    with open(os.path.join(OUT, "f%04d.bin" % (f - 1)), "wb") as fh:
        fh.write(struct.pack("<3i", len(pts), len(ix), len(pts)))
        fh.write(struct.pack("<%df" % len(vs), *vs))
        fh.write(struct.pack("<%df" % len(ns), *ns))
        fh.write(struct.pack("<%di" % len(ix), *ix))
        fh.write(struct.pack("<%df" % len(foam), *foam))
    print("FRAME", f - 1, len(pts), "verts", k, "foam", flush=True)
print("DONE")

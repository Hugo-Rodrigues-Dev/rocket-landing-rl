"""Outils communs des scripts Blender : scène vide, maillages, modificateurs, matériaux PBR.

Tout est en mètres, z vers le haut, dans le repère du corps MuJoCo correspondant (voir demo/README.md).
"""

import math

import bmesh
import bpy
from mathutils import Matrix, Vector

TAU = 2 * math.pi


# ---------------------------------------------------------------------------------------- scène


def reset_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "METAL"
    prefs.get_devices()
    for device in prefs.devices:
        device.use = device.type == "METAL"
    scene.cycles.device = "GPU"


def collection(name: str) -> bpy.types.Collection:
    coll = bpy.data.collections.get(name) or bpy.data.collections.new(name)
    if coll.name not in bpy.context.scene.collection.children:
        bpy.context.scene.collection.children.link(coll)
    return coll


def new_object(name: str, mesh: bpy.types.Mesh, coll: bpy.types.Collection, parent=None) -> bpy.types.Object:
    obj = bpy.data.objects.new(name, mesh)
    coll.objects.link(obj)
    obj.parent = parent
    return obj


# ---------------------------------------------------------------------------------------- maillages


def mesh_from_bmesh(name: str, bm: bmesh.types.BMesh, smooth: bool = True) -> bpy.types.Mesh:
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    for poly in mesh.polygons:
        poly.use_smooth = smooth
    return mesh


def lathe(
    name: str,
    profile: list[tuple[float, float]],
    segments: int = 96,
    cap_bottom=False,
    cap_top=False,
    smooth=True,
) -> bpy.types.Mesh:
    """Surface de révolution autour de z à partir d'un profil (r, z), du bas vers le haut.
    Les UV suivent l'angle (u) et la longueur d'arc du profil (v, normalisée)."""
    bm = bmesh.new()
    rings = []
    for i in range(segments + 1):  # couture dupliquée pour des UV propres
        a = TAU * i / segments
        c, s = math.cos(a), math.sin(a)
        rings.append([bm.verts.new((r * c, r * s, z)) for r, z in profile])
    lengths = [0.0]
    for (r0, z0), (r1, z1) in zip(profile, profile[1:], strict=False):
        lengths.append(lengths[-1] + math.hypot(r1 - r0, z1 - z0))
    total = lengths[-1] or 1.0
    uv = bm.loops.layers.uv.new("UVMap")
    for i in range(segments):
        for j in range(len(profile) - 1):
            f = bm.faces.new((rings[i][j], rings[i + 1][j], rings[i + 1][j + 1], rings[i][j + 1]))
            coords = ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1))
            for loop, (ii, jj) in zip(f.loops, coords, strict=True):
                loop[uv].uv = (ii / segments, lengths[jj] / total)
    for cap, j in ((cap_bottom, 0), (cap_top, len(profile) - 1)):
        if cap and profile[j][0] > 1e-6:
            verts = [rings[i][j] for i in range(segments)]
            f = bm.faces.new(verts if j else list(reversed(verts)))
            for loop in f.loops:
                x, y, _ = loop.vert.co
                loop[uv].uv = (0.5 + x / (2 * profile[j][0]) * 0.5, 0.5 + y / (2 * profile[j][0]) * 0.5)
    bm.normal_update()
    return mesh_from_bmesh(name, bm, smooth)


def box(name: str, size, center=(0, 0, 0), bevel: float = 0.0, segments: int = 2) -> bpy.types.Mesh:
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=Vector(size), verts=bm.verts)
    bmesh.ops.translate(bm, vec=Vector(center), verts=bm.verts)
    if bevel > 0:
        bmesh.ops.bevel(
            bm, geom=bm.verts[:] + bm.edges[:], offset=bevel, segments=segments, affect="EDGES", profile=0.5
        )
    uv = bm.loops.layers.uv.new("UVMap")
    box_uv(bm, uv)
    return mesh_from_bmesh(name, bm, smooth=bevel > 0)


def box_uv(bm, uv, scale: float = 1.0) -> None:
    """Projection cubique simple : UV en mètres (textures tuilées)."""
    for f in bm.faces:
        n = f.normal
        axis = max(range(3), key=lambda k: abs(n[k]))
        a, b = [k for k in range(3) if k != axis]
        for loop in f.loops:
            loop[uv].uv = (loop.vert.co[a] * scale, loop.vert.co[b] * scale)


def tube(name: str, p0, p1, radius: float, segments: int = 24, caps=True) -> bpy.types.Mesh:
    """Cylindre de p0 à p1 (repère du parent)."""
    p0, p1 = Vector(p0), Vector(p1)
    length = (p1 - p0).length
    mesh = lathe(
        name,
        [(0.0, 0.0), (radius, 0.0), (radius, length), (0.0, length)]
        if caps
        else [(radius, 0.0), (radius, length)],
        segments,
    )
    mesh.transform(Matrix.Translation(p0) @ align((0, 0, 1), p1 - p0))
    return mesh


def rot_z(deg: float) -> Matrix:
    return Matrix.Rotation(math.radians(deg), 4, "Z")


def align(axis, direction) -> Matrix:
    """Rotation (4 × 4) qui amène l'axe local `axis` sur `direction`."""
    return Vector(axis).rotation_difference(Vector(direction).normalized()).to_matrix().to_4x4()


def join(name: str, objects: list[bpy.types.Object]) -> bpy.types.Object:
    """Fusionne des objets (modificateurs appliqués) en un seul, nommé `name`."""
    ctx = bpy.context
    for obj in objects:
        apply_modifiers(obj)
    bpy.ops.object.select_all(action="DESELECT")
    for obj in objects:
        obj.select_set(True)
    ctx.view_layer.objects.active = objects[0]
    bpy.ops.object.join()
    out = ctx.view_layer.objects.active
    out.name = out.data.name = name
    return out


def apply_modifiers(obj: bpy.types.Object) -> None:
    bpy.context.view_layer.objects.active = obj
    for mod in list(obj.modifiers):
        bpy.ops.object.modifier_apply(modifier=mod.name)


def bevel_mod(obj, width: float, segments: int = 2, angle_deg: float = 40) -> None:
    mod = obj.modifiers.new("bevel", "BEVEL")
    mod.width, mod.segments = width, segments
    mod.limit_method = "ANGLE"
    mod.angle_limit = math.radians(angle_deg)
    mod.harden_normals = True


def boolean(obj, cutter, operation: str = "DIFFERENCE") -> None:
    mod = obj.modifiers.new(f"bool_{cutter.name}", "BOOLEAN")
    mod.object, mod.operation, mod.solver = cutter, operation, "EXACT"
    apply_modifiers(obj)
    bpy.data.objects.remove(cutter)


def set_origin(obj: bpy.types.Object, point) -> None:
    """Déplace l'origine de l'objet en `point` (repère du parent) sans bouger la géométrie.
    Suppose un objet sans rotation ni échelle (c'est le cas de toutes nos pièces)."""
    point = Vector(point)
    obj.data.transform(Matrix.Translation(obj.location - point))
    obj.location = point


# ---------------------------------------------------------------------------------------- matériaux


def pbr(name: str, color, roughness: float = 0.5, metallic: float = 0.0, **extra) -> bpy.types.Material:
    """Matériau Principled simple (exporté tel quel en glTF)."""
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    for key, value in extra.items():
        bsdf.inputs[key].default_value = value
    return mat


def assign(obj: bpy.types.Object, *materials: bpy.types.Material) -> bpy.types.Object:
    obj.data.materials.clear()
    for mat in materials:
        obj.data.materials.append(mat)
    return obj

"""La barge, inspirée des drone ships de SpaceX, aux dimensions du contrat.

Repère : celui du corps `barge` de MuJoCo. Le pont fait 15 × 15 m, sa surface est en z = 1 (scene.xml) et
la ligne de flottaison en z = 0. Hors du pont, c'est « à l'eau » pour l'environnement : la coque ne dépasse
le pont que d'un liston de 12 cm, qui porte les murs anti-souffle (deux côtés) et les garde-corps.
"""

import math

import bmesh
import bpy
import numpy as np
import textures
from mathutils import Matrix, Vector

import common as c

HALF = 7.5  # demi-côté du pont (m)
DECK_Z = 1.0
RIM_Z = DECK_Z - 0.05  # dessus de la coque : la tôle du pont est posée dessus (pas de z-fighting)
RIM = 0.12  # liston autour du pont
HULL_BOTTOM = -2.6
WATERLINE = -0.05

LAMP_AIM = Vector((0.0, 0.0, DECK_Z))  # les projecteurs visent le centre du pont
TEXTURE_DIR = textures.TEXTURE_DIR


def materials() -> dict:
    tile = textures.tile_material
    return {
        "hull": tile(
            "hull", (0.035, 0.037, 0.04), 0.6, 0.2, size=1024, variation=0.35, cells=5, scratches=True
        ),
        "antifouling": tile("antifouling", (0.16, 0.035, 0.025), 0.7, 0.0, size=512, variation=0.3, cells=5),
        "wall": tile(
            "wall", (0.09, 0.092, 0.095), 0.55, 0.6, size=1024, variation=0.4, cells=6, scratches=True
        ),
        "rubber": c.pbr("rubber", (0.015, 0.015, 0.015), roughness=0.85),
        "steel": c.pbr("steel", (0.42, 0.42, 0.44), roughness=0.55, metallic=1.0),
        "yellow": c.pbr("yellow", (0.75, 0.5, 0.02), roughness=0.5),
        "lamp": c.pbr(
            "lamp",
            (1.0, 0.95, 0.85),
            roughness=0.2,
            **{"Emission Color": (1.0, 0.92, 0.8, 1.0), "Emission Strength": 4.0},
        ),
        "white": c.pbr("hull_lettering", (0.8, 0.8, 0.78), roughness=0.5),
    }


def deck(coll, mats) -> bpy.types.Object:
    """Tôle du pont, de 5 cm, posée sur la coque : dessus texturé (UV 0…1 sur les 15 × 15 m, texture 4096²),
    chants couleur coque. Aucune autre surface ne passe à moins de 5 cm du dessus."""
    maps = textures.deck_maps(TEXTURE_DIR, HALF)
    bm = bmesh.new()
    bmesh.ops.create_grid(bm, x_segments=8, y_segments=8, size=HALF)
    bmesh.ops.translate(bm, vec=(0, 0, DECK_Z), verts=bm.verts)
    uv = bm.loops.layers.uv.new("UVMap")
    for f in bm.faces:
        for loop in f.loops:
            x, y, _ = loop.vert.co
            loop[uv].uv = ((x + HALF) / (2 * HALF), (y + HALF) / (2 * HALF))
    border = [e for e in bm.edges if e.is_boundary]
    sides = bmesh.ops.extrude_edge_only(bm, edges=border)
    bmesh.ops.translate(
        bm, vec=(0, 0, RIM_Z - DECK_Z), verts=[v for v in sides["geom"] if isinstance(v, bmesh.types.BMVert)]
    )
    for f in sides["geom"]:
        if isinstance(f, bmesh.types.BMFace):
            f.material_index = 1
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    obj = c.new_object("deck", c.mesh_from_bmesh("deck", bm, smooth=False), coll)
    return c.assign(obj, textures.textured_material("barge_deck", maps), mats["hull"])


def hull(coll, mats) -> list:
    """Coque : œuvres mortes gris foncé, carène rouge sous la flottaison, liston en caoutchouc."""
    h = HALF + RIM
    upper = c.box(
        "hull_upper",
        (2 * h, 2 * h, RIM_Z - WATERLINE),
        (0, 0, (RIM_Z + WATERLINE) / 2),
        bevel=0.04,
    )
    lower = c.box(
        "hull_lower",
        (2 * h - 0.02, 2 * h - 0.02, WATERLINE - HULL_BOTTOM),
        (0, 0, (WATERLINE + HULL_BOTTOM) / 2),
        bevel=0.25,
        segments=3,
    )
    parts = [
        c.assign(c.new_object("hull_upper", upper, coll), mats["hull"]),
        c.assign(c.new_object("hull_lower", lower, coll), mats["antifouling"]),
    ]
    # liston : un boudin le long des quatre côtés
    for k in range(4):
        rail = c.tube(f"fender_{k}", (h + 0.06, -h, 0.55), (h + 0.06, h, 0.55), 0.09, segments=16)
        rail.transform(Matrix.Rotation(k * math.pi / 2, 4, "Z"))
        parts.append(c.assign(c.new_object(f"fender_{k}", rail, coll), mats["rubber"]))
    return parts


def blast_walls(coll, mats) -> list:
    """Murs anti-souffle en acier sur les côtés ±x, raidis par des montants, avec des trous de drainage."""
    parts = []
    height, thick = 0.75, 0.1
    for side in (-1, 1):
        x = side * (HALF + RIM - thick / 2)
        wall = c.box(
            f"wall_{side}",
            (thick, 2 * HALF - 1.0, DECK_Z + height - RIM_Z),
            (x, 0, (RIM_Z + DECK_Z + height) / 2),
            bevel=0.015,
        )
        parts.append(c.assign(c.new_object(f"wall_{side}", wall, coll), mats["wall"]))
        for k, y in enumerate(np.linspace(-HALF + 0.9, HALF - 0.9, 9)):
            rib = c.box(
                f"wall_{side}_rib{k}",
                (0.16, 0.06, DECK_Z + height - 0.02 - RIM_Z),
                (x - side * 0.1, y, (RIM_Z + DECK_Z + height - 0.02) / 2),
                bevel=0.01,
            )
            parts.append(c.assign(c.new_object(f"wall_{side}_rib{k}", rib, coll), mats["wall"]))
        cap = c.box(
            f"wall_{side}_cap",
            (0.2, 2 * HALF - 1.0, 0.04),
            (x - side * 0.03, 0, DECK_Z + height + 0.02),
            bevel=0.01,
        )
        parts.append(c.assign(c.new_object(f"wall_{side}_cap", cap, coll), mats["yellow"]))
    return parts


def railings(coll, mats) -> list:
    """Garde-corps sur les côtés ±y : chandeliers tous les 1,5 m et deux lisses."""
    parts = []
    y = HALF + RIM - 0.05
    for side in (-1, 1):
        for k, x in enumerate(np.arange(-HALF + 0.5, HALF - 0.4, 1.5)):
            post = c.tube(f"rail_{side}_post{k}", (x, side * y, RIM_Z), (x, side * y, DECK_Z + 1.0), 0.025)
            parts.append(c.assign(c.new_object(f"rail_{side}_post{k}", post, coll), mats["yellow"]))
        for z in (0.5, 1.0):
            bar = c.tube(
                f"rail_{side}_{z}",
                (-HALF + 0.5, side * y, DECK_Z + z),
                (HALF - 0.5, side * y, DECK_Z + z),
                0.02,
            )
            parts.append(c.assign(c.new_object(f"rail_{side}_{z}", bar, coll), mats["yellow"]))
    return parts


def deck_fittings(coll, mats) -> tuple[list, list[dict]]:
    """Bittes d'amarrage aux coins et mâts d'éclairage tournés vers le centre ; rend aussi la position et la
    cible de chaque projecteur (devant la lentille)."""
    parts, lamps = [], []
    for k, (sx, sy) in enumerate([(1, 1), (-1, 1), (-1, -1), (1, -1)]):
        corner = Vector((sx * (HALF - 0.35), sy * (HALF - 0.35), DECK_Z))
        for j, off in enumerate((-0.18, 0.18)):
            p = corner + Vector((off * sy, off * -sx, 0)) * 0.7
            bollard = c.lathe(
                f"bollard_{k}_{j}",
                [(0.11, 0), (0.11, 0.05), (0.08, 0.07), (0.08, 0.3), (0.12, 0.33), (0.12, 0.37), (0.0, 0.37)],
                segments=24,
            )
            bollard.transform(Matrix.Translation(p))
            parts.append(c.assign(c.new_object(f"bollard_{k}_{j}", bollard, coll), mats["steel"]))
        base = Vector((sx * (HALF + RIM - 0.05), sy * (HALF + RIM - 0.05), RIM_Z))
        mast = c.tube(f"mast_{k}", base, base + Vector((0, 0, 4.5)), 0.07, segments=16)
        parts.append(c.assign(c.new_object(f"mast_{k}", mast, coll), mats["steel"]))
        head_pos = base + Vector((0, 0, 4.5)) - Vector((sx, sy, 0)).normalized() * 0.18
        place = Matrix.Translation(head_pos) @ c.align(
            (1, 0, 0), LAMP_AIM - head_pos
        )  # projecteur vers le centre
        head = c.box(f"lamp_{k}", (0.32, 0.22, 0.16), (0, 0, 0), bevel=0.02)
        head.transform(place)
        parts.append(c.assign(c.new_object(f"lamp_{k}", head, coll), mats["wall"]))
        lens = c.box(f"lamp_{k}_lens", (0.02, 0.18, 0.12), (0.165, 0, 0))
        lens.transform(place)
        parts.append(c.assign(c.new_object(f"lamp_{k}_lens", lens, coll), mats["lamp"]))
        lamps.append({"position": list(place @ Vector((0.18, 0, 0))), "target": list(LAMP_AIM)})
    return parts, lamps


def lettering(coll, mats) -> list:
    """Nom peint sur les deux flancs ±x, en clin d'œil aux drone ships."""
    parts = []
    for side in (-1, 1):
        curve = bpy.data.curves.new(f"name_{side}", "FONT")
        curve.body = "JUST READ THE REWARD"
        curve.size, curve.extrude = 0.42, 0.004
        curve.align_x, curve.align_y = "CENTER", "CENTER"
        text = bpy.data.objects.new(f"name_{side}", curve)
        coll.objects.link(text)
        bpy.context.view_layer.objects.active = text
        bpy.ops.object.select_all(action="DESELECT")
        text.select_set(True)
        bpy.ops.object.convert(target="MESH")
        mesh = text.data
        x = side * (HALF + RIM + 0.015)  # assez loin du flanc pour ne pas scintiller
        mesh.transform(
            Matrix.Translation((x, 0, 0.42))
            @ Matrix.Rotation(side * math.pi / 2, 4, "Z")
            @ Matrix.Rotation(math.pi / 2, 4, "X")
        )
        parts.append(c.assign(text, mats["white"]))
    return parts


def build(coll) -> dict:
    """Construit la barge dans `coll` ; rend sa géométrie pour le visualiseur (rig.json, clé « barge »)."""
    mats = materials()
    fittings, lamps = deck_fittings(coll, mats)
    parts = [deck(coll, mats)] + hull(coll, mats) + blast_walls(coll, mats) + railings(coll, mats)
    c.join("barge", parts + fittings + lettering(coll, mats))
    return {"deck_top": DECK_Z, "deck_half": HALF, "hull_half": HALF + RIM, "lamps": lamps}

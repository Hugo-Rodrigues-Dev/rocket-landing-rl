"""Le premier étage, inspiré du Falcon 9 Block 5, à l'échelle de la fusée du contrat (10 m × 1 m).

Repère : celui du corps `fusee` de MuJoCo (origine au milieu du réservoir, z le long de l'axe). La physique
décide : les pieds sont exactement là où sont ceux de scene.xml, le moteur central pivote autour du site
« moteur ». Le reste suit les proportions du vrai booster (diamètre D = 1 m ici, 3,66 m en vrai) :

- jambes aux azimuts 0, 90, 180 et 270° (pieds de scene.xml), ailerons à grille juste au-dessus d'elles ;
- charnière des jambes sur la jupe arrière, vérin télescopique (trois étages) logé dans la jambe repliée ;
- deux modules RCS (azote) en haut de l'interétage, à mi-chemin entre deux ailerons, 4 tuyères chacun ;
- goulotte (raceway) entre deux jambes, à 90° des modules RCS ;
- neuf Merlin (8 en couronne + 1 central, seul le central sert à l'atterrissage et pivote).
"""

import math
from pathlib import Path

import bmesh
import bpy
import numpy as np
import textures
from mathutils import Matrix, Vector

import common as c

R = 0.5  # rayon du réservoir (contrat)
# Hauteurs (m) des bandes du revêtement extérieur
Z_BASE = -5.28  # bouclier thermique, sous la jupe arrière
Z_AFT_TOP = -4.72  # haut de la jupe arrière (bande noire)
Z_TANK_TOP = 3.40  # jonction réservoir / interétage
Z_JOINT_TOP = 3.45
Z_RIM = 4.96  # anneau de séparation
Z_TOP = 5.0

LEG_AZ = [0.0, 90.0, 180.0, 270.0]  # jambes 1 à 4 : +x, +y, −x, −y (scene.xml)
RCS_AZ = [45.0, 225.0]
RACEWAY_AZ = 135.0

# Jambe 1 (les autres s'en déduisent par rotation autour de z)
FOOT = Vector((2.1, 0.0, -5.9))  # centre de la sphère physique du pied (scene.xml)
FOOT_RADIUS = 0.2  # bas du pied en z = −6,1 : altitude 0 de l'environnement
HINGE = Vector((0.548, 0.0, -5.12))  # charnière, sur la jupe arrière
TIP = Vector((2.1, 0.0, -5.78))  # bout de la jambe : rotule du pied
PUSHER_BODY = Vector((0.516, 0.0, -4.60))  # attache du vérin sur le corps (dans la jambe repliée)
PUSHER_FRACTION = 0.8  # attache du vérin sur la jambe, à 80 % de la charnière vers le bout
PUSHER_STAGES = [(0.62, 0.030), (0.62, 0.024), (0.62, 0.018)]  # (longueur, rayon) des étages

ENGINE_PIVOT = Vector((0.0, 0.0, -5.4))  # site « moteur » de scene.xml
ENGINE_RING = 0.345  # rayon de la couronne des 8 moteurs (1,26 m sur le vrai)
BELL_TOP, BELL_THROAT, BELL_EXIT = -5.29, -5.36, -5.64
BELL_EXIT_R, BELL_THROAT_R = 0.125, 0.042

FIN_HINGE_Z = 3.56
FIN_ROOT_R, FIN_LENGTH, FIN_WIDTH, FIN_DEPTH = 0.56, 0.44, 0.34, 0.07

TEXTURE_DIR = Path(__file__).parent / "textures"


# ---------------------------------------------------------------------------------------- matériaux


def materials() -> dict[str, bpy.types.Material]:
    tile = textures.tile_material
    return {
        "carbon": tile("carbon", (0.022, 0.022, 0.024), 0.48, 0.0, size=512, variation=0.25, cells=6),
        "blanket": tile(
            "blanket", (0.03, 0.03, 0.029), 0.86, 0.0, size=512, variation=0.35, bump=2.0, cells=10
        ),
        "titanium": tile("titanium", (0.30, 0.285, 0.27), 0.42, 1.0, size=512, variation=0.3, scratches=True),
        "nozzle": tile(
            "nozzle", (0.26, 0.25, 0.24), 0.4, 1.0, size=512, variation=0.15, rough_var=0.06, bump=0.3
        ),
        # métaux usés, pas des miroirs : leurs reflets du soleil ne déclenchent pas le halo de la flamme
        "aluminium": c.pbr("aluminium", (0.5, 0.5, 0.52), roughness=0.5, metallic=1.0),
        "chrome": c.pbr("chrome", (0.62, 0.62, 0.64), roughness=0.32, metallic=1.0),
        "white": c.pbr("white_paint", (0.78, 0.78, 0.76), roughness=0.4),
        "interior": c.pbr("interior", (0.018, 0.018, 0.02), roughness=0.75),
        "dome": c.pbr("dome", (0.42, 0.42, 0.44), roughness=0.45, metallic=0.85),
        "dark_metal": c.pbr("dark_metal", (0.13, 0.13, 0.14), roughness=0.45, metallic=0.8),
    }


# ---------------------------------------------------------------------------------------- revêtement


SHELL_PROFILE = [
    (0.465, Z_BASE), (0.49, Z_BASE + 0.008), (0.505, Z_BASE + 0.035), (0.507, Z_AFT_TOP - 0.03),
    (0.5, Z_AFT_TOP), (0.5, Z_TANK_TOP), (0.506, Z_TANK_TOP + 0.004), (0.506, Z_JOINT_TOP - 0.004),
    (0.503, Z_JOINT_TOP), (0.503, Z_RIM), (0.507, Z_RIM + 0.004), (0.507, Z_TOP),
]  # fmt: skip


def shell_v_of_z(z):
    """Hauteur → coordonnée v des UV du revêtement (longueur d'arc normalisée du profil)."""
    r = np.array([p[0] for p in SHELL_PROFILE])
    zz = np.array([p[1] for p in SHELL_PROFILE])
    arc = np.concatenate(([0.0], np.cumsum(np.hypot(np.diff(r), np.diff(zz)))))
    return np.interp(z, zz, arc / arc[-1])


def shell(coll, mats) -> list:
    maps = textures.booster_body(
        {
            "aft": (Z_BASE, Z_AFT_TOP),
            "tank": (Z_AFT_TOP, Z_TANK_TOP),
            "joint": (Z_TANK_TOP, Z_JOINT_TOP),
            "interstage": (Z_JOINT_TOP, Z_RIM),
            "rim": (Z_RIM, Z_TOP + 0.01),
        },
        shell_v_of_z,
        TEXTURE_DIR,
        [math.radians(a) for a in LEG_AZ],
        math.radians(RACEWAY_AZ),
    )
    body_mat = textures.textured_material("booster_body", maps)
    outer = c.assign(c.new_object("shell", c.lathe("shell", SHELL_PROFILE, segments=128), coll), body_mat)

    # intérieur de l'interétage (ouvert en haut) : paroi, dôme avant du réservoir, poussoir de séparation
    inner = c.lathe(
        "interstage_inner", [(0.493, Z_TOP), (0.493, 3.62)], segments=96
    )  # z décroissant : vers l'intérieur
    rim = c.lathe(
        "rim_top", [(0.507, Z_TOP), (0.493, Z_TOP)], segments=96
    )  # r décroissant : face vers le haut
    dome_profile = [(0.493, 3.62)] + [
        (0.493 * math.cos(t), 3.62 + 0.16 * math.sin(t)) for t in np.linspace(0.05, math.pi / 2, 10)
    ]
    dome = c.lathe("dome", dome_profile, segments=96)  # vers le haut et vers l'axe : face vers le haut
    pusher = c.lathe("pusher", [(0.05, 3.72), (0.05, 3.86), (0.0, 3.86)], segments=32)
    objs = [
        outer,
        c.assign(c.new_object("interstage_inner", inner, coll), mats["interior"]),
        c.assign(c.new_object("rim_top", rim, coll), mats["aluminium"]),
        c.assign(c.new_object("dome", dome, coll), mats["dome"]),
        c.assign(c.new_object("pusher", pusher, coll), mats["aluminium"]),
    ]
    # bouclier thermique sous la jupe
    shield = c.lathe(
        "heat_shield", [(0.0, Z_BASE), (0.465, Z_BASE)], segments=96
    )  # r croissant : face vers le bas
    objs.append(c.assign(c.new_object("heat_shield", shield, coll), mats["blanket"]))
    return objs


def raceway(coll, mats):
    """Goulotte de câbles le long du réservoir, avec ses attaches."""
    parts = []
    length = Z_TANK_TOP - Z_AFT_TOP - 0.04
    zc = (Z_TANK_TOP + Z_AFT_TOP) / 2
    m = c.box("raceway", (0.03, 0.085, length), (R + 0.013, 0, zc), bevel=0.008)
    parts.append(c.assign(c.new_object("raceway", m, coll), mats["carbon"]))
    for k, z in enumerate(np.arange(Z_AFT_TOP + 0.25, Z_TANK_TOP - 0.1, 0.55)):
        clip = c.box(f"raceway_clip_{k}", (0.036, 0.1, 0.025), (R + 0.016, 0, z), bevel=0.004)
        parts.append(c.assign(c.new_object(f"raceway_clip_{k}", clip, coll), mats["aluminium"]))
    for p in parts:
        p.data.transform(c.rot_z(RACEWAY_AZ))
    return parts


# ---------------------------------------------------------------------------------------- moteurs


def bell_profile() -> list[tuple[float, float]]:
    """Profil fermé d'une tuyère Merlin : paroi intérieure (du col à la sortie), lèvre, paroi extérieure."""
    s = np.linspace(0, 1, 18)
    r_in = BELL_THROAT_R + (BELL_EXIT_R - BELL_THROAT_R) * s**0.62
    z = BELL_THROAT + (BELL_EXIT - BELL_THROAT) * s
    inner = list(zip(r_in, z, strict=True))  # z décroissant : normales vers l'intérieur
    wall = 0.005
    outer = [(r + wall, zz) for r, zz in reversed(inner)]  # z croissant : normales vers l'extérieur
    chamber = [(BELL_THROAT_R + wall + 0.004, BELL_THROAT + 0.03), (0.06, BELL_TOP)]
    return (
        [(BELL_THROAT_R * 0.7, BELL_THROAT + 0.02)]
        + inner
        + [(BELL_EXIT_R + 0.002, BELL_EXIT - 0.004)]
        + outer
        + chamber
    )


def engine(name: str, coll, mats, center: Vector) -> list:
    """Une tuyère, son anneau collecteur et sa « botte » thermique (repère fusée, centrée en `center`)."""
    move = Matrix.Translation(center)
    bell = c.lathe(f"{name}_bell", bell_profile(), segments=48)
    bell.transform(move)
    parts = [c.assign(c.new_object(f"{name}_bell", bell, coll), mats["nozzle"])]
    # anneau collecteur (tore) au tiers haut de la cloche
    s = 0.22
    ring_z = BELL_THROAT + (BELL_EXIT - BELL_THROAT) * s
    ring_r = BELL_THROAT_R + (BELL_EXIT_R - BELL_THROAT_R) * s**0.62 + 0.012
    ring = c.lathe(
        f"{name}_ring",
        [
            (ring_r + 0.009 * math.cos(t), ring_z + 0.009 * math.sin(t))
            for t in np.linspace(-math.pi / 2, 3 * math.pi / 2, 13)
        ],
        segments=48,
    )
    ring.transform(move)
    parts.append(c.assign(c.new_object(f"{name}_ring", ring, coll), mats["nozzle"]))
    return parts


def boot(name: str, coll, mats, center: Vector):
    """Couverture souple autour du haut du moteur, sous le bouclier thermique."""
    profile = [(0.058, BELL_THROAT + 0.035), (0.075, BELL_TOP - 0.01), (0.115, Z_BASE + 0.002)]
    mesh = c.lathe(f"{name}_boot", profile, segments=32)
    mesh.transform(Matrix.Translation(center))
    return c.assign(c.new_object(f"{name}_boot", mesh, coll), mats["blanket"])


def engines(coll, mats):
    fixed = []
    for k in range(8):
        a = math.radians(22.5 + 45 * k)
        center = Vector((ENGINE_RING * math.cos(a), ENGINE_RING * math.sin(a), 0.0))
        fixed += engine(f"engine_{k}", coll, mats, center)
        fixed.append(boot(f"engine_{k}", coll, mats, center))
    fixed.append(boot("engine_c", coll, mats, Vector()))
    gimbal = engine("engine_center", coll, mats, Vector())
    return fixed, gimbal


# ---------------------------------------------------------------------------------------- ailerons à grille


def grid_fin(name: str, coll, mats) -> list:
    """Aileron déployé à l'azimut 0 (le long de +x) : cadre, treillis à 45°, pied et vérin. Charnière en
    (FIN_ROOT_R, 0, FIN_HINGE_Z)."""
    x0, x1 = FIN_ROOT_R + 0.04, FIN_ROOT_R + FIN_LENGTH
    hw, hd = FIN_WIDTH / 2, FIN_DEPTH / 2
    z = FIN_HINGE_Z
    t = 0.012  # épaisseur du cadre
    # treillis : une plaque percée de losanges
    plate = c.new_object(
        f"{name}_lattice",
        c.box(
            f"{name}_lattice", (x1 - x0 - 2 * t, FIN_WIDTH - 2 * t, FIN_DEPTH * 0.92), ((x0 + x1) / 2, 0, z)
        ),
        coll,
    )
    d, blade = 0.041, 0.005
    cell = d - blade  # côté du trou carré, dans le repère tourné de 45°
    bm = bmesh.new()
    span = 0.9
    rot = Matrix.Rotation(math.radians(45), 4, "Z")
    for i in range(-int(span / d), int(span / d) + 1):
        for j in range(-int(span / d), int(span / d) + 1):
            p = rot @ Vector(((i + 0.5) * d, (j + 0.5) * d, 0))
            cx, cy = p.x + (x0 + x1) / 2, p.y
            if abs(cx - (x0 + x1) / 2) > (x1 - x0) / 2 + d or abs(cy) > hw + d:
                continue
            geom = bmesh.ops.create_cube(bm, size=1.0)
            verts = geom["verts"]
            bmesh.ops.scale(bm, vec=(cell, cell, FIN_DEPTH * 2), verts=verts)
            bmesh.ops.rotate(bm, cent=(0, 0, 0), matrix=rot, verts=verts)
            bmesh.ops.translate(bm, vec=(cx, cy, z), verts=verts)
    cutter = c.new_object(f"{name}_cells", c.mesh_from_bmesh(f"{name}_cells", bm, smooth=False), coll)
    c.boolean(plate, cutter)
    parts = [plate]
    # cadre extérieur, épais, à arêtes adoucies
    frame_parts = [
        ((x1 - x0, t, FIN_DEPTH), ((x0 + x1) / 2, hw - t / 2, z)),
        ((x1 - x0, t, FIN_DEPTH), ((x0 + x1) / 2, -hw + t / 2, z)),
        ((t * 1.6, FIN_WIDTH, FIN_DEPTH), (x1 - t * 0.8, 0, z)),
        ((t * 2.2, FIN_WIDTH, FIN_DEPTH * 1.1), (x0 + t * 1.1, 0, z)),
    ]
    for k, (size, center) in enumerate(frame_parts):
        parts.append(
            c.new_object(f"{name}_frame{k}", c.box(f"{name}_frame{k}", size, center, bevel=0.003), coll)
        )
    # pied en pointe (gable) vers l'actionneur, et axe
    bm = bmesh.new()
    verts = [
        bm.verts.new(v)
        for v in [
            (x0, -hw * 0.75, z - hd),
            (x0, hw * 0.75, z - hd),
            (x0, hw * 0.75, z + hd),
            (x0, -hw * 0.75, z + hd),
            (FIN_ROOT_R, -0.04, z - hd * 0.8),
            (FIN_ROOT_R, 0.04, z - hd * 0.8),
            (FIN_ROOT_R, 0.04, z + hd * 0.8),
            (FIN_ROOT_R, -0.04, z + hd * 0.8),
        ]
    ]
    bmesh.ops.convex_hull(bm, input=verts)
    root = c.new_object(f"{name}_root", c.mesh_from_bmesh(f"{name}_root", bm, smooth=False), coll)
    parts.append(root)
    for p in parts:
        c.assign(p, mats["titanium"])
    # boîtier d'actionneur sur l'interétage, et axe de charnière
    housing = c.box(f"{name}_housing", (0.05, 0.11, 0.22), (R + 0.02, 0, z + 0.07), bevel=0.012)
    parts.append(c.assign(c.new_object(f"{name}_housing", housing, coll), mats["carbon"]))
    pin = c.tube(f"{name}_pin", (FIN_ROOT_R, -0.05, z), (FIN_ROOT_R, 0.05, z), 0.012, segments=16)
    parts.append(c.assign(c.new_object(f"{name}_pin", pin, coll), mats["aluminium"]))
    return parts


# ---------------------------------------------------------------------------------------- RCS


RCS_POD_Z = 4.70
RCS_POD = (0.05, 0.12, 0.17)  # (radial, tangentiel, vertical)


def rcs_pods(coll, mats) -> tuple[list, list[dict]]:
    """Deux modules d'azote, 4 tuyères chacun : extérieure, gauche, droite, arrière (vers le bas)."""
    parts, nozzles = [], []
    rr, rt, rz = RCS_POD
    for pod, az in zip("ab", RCS_AZ, strict=True):
        turn = c.rot_z(az)
        body = c.box(f"rcs_{pod}", RCS_POD, (R + rr / 2, 0, RCS_POD_Z), bevel=0.012, segments=3)
        body.transform(turn)
        parts.append(c.assign(c.new_object(f"rcs_{pod}", body, coll), mats["white"]))
        layout = {
            "out": ((R + rr, 0, RCS_POD_Z + 0.03), (1, 0, 0)),
            "left": ((R + rr / 2, rt / 2, RCS_POD_Z + 0.03), (0, 1, 0)),
            "right": ((R + rr / 2, -rt / 2, RCS_POD_Z + 0.03), (0, -1, 0)),
            "aft": ((R + rr / 2, 0, RCS_POD_Z - rz / 2), (0, 0, -1)),
        }
        for key, (pos, direction) in layout.items():
            pos, direction = Vector(pos), Vector(direction)
            exit_ = pos + direction * 0.022
            # cône le long de +z local, sortie en z = 0 (fond sombre), pointe dans le module
            cone = c.lathe(
                f"rcs_{pod}_{key}", [(0.004, -0.024), (0.007, -0.022), (0.012, 0.0), (0.0, 0.0)], segments=16
            )
            cone.transform(turn @ Matrix.Translation(exit_) @ c.align((0, 0, 1), direction))
            parts.append(c.assign(c.new_object(f"rcs_{pod}_{key}_nozzle", cone, coll), mats["nozzle"]))
            nozzles.append(
                {
                    "name": f"rcs_{pod}_{key}",
                    "pos": list(turn @ exit_),
                    "dir": list(turn.to_3x3() @ direction),
                }
            )
    return parts, nozzles


def rcs_weights(nozzles: list[dict]) -> None:
    """Pour chaque tuyère, w : contribution (normalisée par axe) du couple qu'elle produit. Le gaz part
    selon `dir`, la poussée est opposée ; couple = r × F. Seuls les termes nets sont gardés."""
    torques = np.array([np.cross(n["pos"], -np.array(n["dir"])) for n in nozzles])
    scale = np.abs(torques).max(axis=0)
    for n, tau in zip(nozzles, torques, strict=True):
        w = tau / scale
        n["w"] = [float(x) if abs(x) > 0.25 else 0.0 for x in w]


# ---------------------------------------------------------------------------------------- jambes


def leg_geometry() -> dict:
    """Points de la jambe 1 au repos (déployée) et angle de repli."""
    d = TIP - HINGE
    length = d.length
    beta = math.atan2(d.x, d.z)  # rotation autour de +y qui amène l'axe (0, 0, 1) de la jambe repliée sur d
    deploy = Matrix.Rotation(beta, 4, "Y")
    inner = Vector((-0.032, 0, PUSHER_FRACTION * length))  # face intérieure (côté corps quand repliée)
    pusher_leg = HINGE + (deploy.to_3x3() @ inner)
    return {"length": length, "beta": beta, "deploy": deploy, "pusher_leg": pusher_leg}


def leg_beam_mesh(name: str, length: float) -> bpy.types.Mesh:
    """Jambe repliée, dans son repère : charnière à l'origine, axe +z, face extérieure vers +x.
    Triangle effilé (largeur 0,26 → 0,09 m), coque bombée, nervure centrale, embout arrondi."""
    bm = bmesh.new()
    stations = np.linspace(0, 1, 14)
    ring = []
    for s in stations:
        w = 0.13 * (1 - s) + 0.045 * s
        t = 0.042 * (1 - s) + 0.026 * s
        bulge = 0.018 * (1 - s) + 0.006 * s
        z = s * length
        # face extérieure bombée avec nervure, face intérieure en gouttière (le vérin s'y loge replié)
        loop = [
            (-t, -w),
            (-t * 0.45, -w * 0.55),
            (-t * 0.3, 0.0),
            (-t * 0.45, w * 0.55),
            (-t, w),
            (t, w * 0.92),
            (t + bulge, w * 0.45),
            (t + bulge * 1.3, 0.0),
            (t + bulge, -w * 0.45),
            (t, -w * 0.92),
        ]
        ring.append([bm.verts.new((x, y, z)) for x, y in loop])
    n = len(ring[0])
    for a, b in zip(ring, ring[1:], strict=False):
        for k in range(n):
            bm.faces.new((a[k], a[(k + 1) % n], b[(k + 1) % n], b[k]))
    bm.faces.new(list(reversed(ring[0])))
    tip_center = bm.verts.new((0.0, 0.0, length + 0.06))
    for k in range(n):
        bm.faces.new((ring[-1][k], ring[-1][(k + 1) % n], tip_center))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    uv = bm.loops.layers.uv.new("UVMap")
    c.box_uv(bm, uv, scale=2.0)
    return c.mesh_from_bmesh(name, bm, smooth=False)


def leg(i: int, coll, mats, geo: dict) -> dict:
    """Jambe i (1…4) : poutre (origine à la charnière), étages du vérin, pied. Rend aussi son gréement."""
    az = LEG_AZ[i - 1]
    turn = c.rot_z(az)
    deploy = geo["deploy"]
    place = turn @ Matrix.Translation(HINGE) @ deploy  # repère jambe → repère fusée (déployée)

    beam_parts = []
    beam = c.new_object(f"leg{i}_beam_shell", leg_beam_mesh(f"leg{i}_beam_shell", geo["length"]), coll)
    c.bevel_mod(beam, 0.006, segments=2, angle_deg=35)
    c.assign(beam, mats["carbon"])
    beam_parts.append(beam)
    # chapes de la charnière (côté jambe), axe, et chape du vérin
    for side in (-1, 1):
        lug = c.box(f"leg{i}_lug{side}", (0.07, 0.025, 0.1), (0.0, side * 0.1, 0.02), bevel=0.006)
        beam_parts.append(c.assign(c.new_object(f"leg{i}_lug{side}", lug, coll), mats["aluminium"]))
    pin = c.tube(f"leg{i}_pin", (0, -0.14, 0), (0, 0.14, 0), 0.022, segments=20)
    beam_parts.append(c.assign(c.new_object(f"leg{i}_pin", pin, coll), mats["aluminium"]))
    eye = Vector((-0.032, 0, PUSHER_FRACTION * geo["length"]))
    clevis = c.box(f"leg{i}_clevis", (0.03, 0.07, 0.06), eye + Vector((-0.005, 0, 0)), bevel=0.006)
    beam_parts.append(c.assign(c.new_object(f"leg{i}_clevis", clevis, coll), mats["aluminium"]))
    # embout du bout de la jambe : chape de la rotule du pied
    tip_local = deploy.inverted() @ (TIP - HINGE)
    tip_fit = c.box(f"leg{i}_tipfit", (0.05, 0.07, 0.07), tip_local, bevel=0.008)
    beam_parts.append(c.assign(c.new_object(f"leg{i}_tipfit", tip_fit, coll), mats["aluminium"]))
    for p in beam_parts:
        c.apply_modifiers(p)
        p.data.transform(place)
    beam = c.join(f"leg{i}_beam", beam_parts)
    hinge_world = turn @ HINGE
    c.set_origin(beam, hinge_world)

    # vérin télescopique : étages modélisés le long de +z local, origine à leur base
    stages = []
    for k, (length, radius) in enumerate(PUSHER_STAGES):
        mesh = c.lathe(
            f"leg{i}_pusher_s{k}",
            [(0.0, 0.0), (radius, 0.0), (radius, length - 0.01), (radius * 0.86, length), (0.0, length)],
            segments=20,
        )
        mat = mats["chrome"] if k == len(PUSHER_STAGES) - 1 else mats["carbon"]
        obj = c.assign(c.new_object(f"leg{i}_pusher_s{k}", mesh, coll), mat)
        stages.append({"obj": obj, "length": length, "radius": radius})

    # pied : patin rond sur rotule, au centre de la sphère physique
    foot = turn @ FOOT
    pad_bottom = FOOT.z - FOOT_RADIUS
    pad = c.lathe(
        f"leg{i}_pad",
        [
            (0.0, pad_bottom),
            (0.14, pad_bottom),
            (0.155, pad_bottom + 0.012),
            (0.155, pad_bottom + 0.035),
            (0.1, pad_bottom + 0.06),
            (0.0, pad_bottom + 0.06),
        ],
        segments=40,
    )
    ball = c.lathe(
        f"leg{i}_ball",
        [(0.0, FOOT.z - 0.12)]
        + [(0.035 * math.cos(t), FOOT.z - 0.08 + 0.035 * math.sin(t)) for t in np.linspace(-1.3, 1.5, 9)]
        + [(0.0, FOOT.z - 0.045)],
        segments=20,
    )
    post = c.tube(f"leg{i}_post", (0, 0, FOOT.z - 0.08), (0, 0, TIP.z), 0.026, segments=20)
    foot_parts = []
    for mesh, mat in ((pad, mats["dark_metal"]), (ball, mats["aluminium"]), (post, mats["aluminium"])):
        mesh.transform(
            turn @ Matrix.Translation((FOOT.x, FOOT.y, 0))
        )  # le bout de la jambe est à l'aplomb du pied
        foot_parts.append(c.assign(c.new_object(mesh.name, mesh, coll), mat))
    foot_obj = c.join(f"leg{i}_foot", foot_parts)
    c.set_origin(foot_obj, foot)

    # attache du vérin sur le corps
    pb = turn @ PUSHER_BODY
    bracket = c.box(f"leg{i}_bracket", (0.03, 0.08, 0.07), PUSHER_BODY + Vector((-0.004, 0, 0)), bevel=0.006)
    bracket.transform(turn)
    hinge_mount = []
    for side in (-1, 1):
        m = c.box(
            f"leg{i}_mount{side}", (0.05, 0.028, 0.12), (R + 0.02, side * 0.127, HINGE.z + 0.02), bevel=0.006
        )
        m.transform(turn)
        hinge_mount.append(c.assign(c.new_object(f"leg{i}_mount{side}", m, coll), mats["aluminium"]))
    fixed = [c.assign(c.new_object(f"leg{i}_bracket", bracket, coll), mats["aluminium"])] + hinge_mount

    axis = turn.to_3x3() @ Vector((0, 1, 0))
    rig = {
        "hinge": list(hinge_world),
        "axis": list(axis),
        "tip": list(turn @ TIP),
        "foot": list(foot),
        "pusher_body": list(pb),
        "pusher_leg": list(turn @ geo["pusher_leg"]),
        "stowed_angle": -geo["beta"],
        "stages": [{"length": s["length"], "radius": s["radius"]} for s in stages],
    }
    # au repos, chaque étage est posé par le même calcul que le visualiseur (README)
    place_pusher([s["obj"] for s in stages], [s["length"] for s in stages], pb, turn @ geo["pusher_leg"])
    return {"fixed": fixed, "rig": rig}


def place_pusher(objs, lengths, start: Vector, end: Vector) -> None:
    """Étage k : base en start + u·k·(d − ℓ_k)/(n − 1), orienté le long de u (comme le visualiseur)."""
    u = end - start
    d = u.length
    u.normalize()
    q = Vector((0, 0, 1)).rotation_difference(u)
    n = len(objs)
    for k, (obj, length) in enumerate(zip(objs, lengths, strict=True)):
        obj.location = start + u * (k * (d - length) / (n - 1))
        obj.rotation_mode = "QUATERNION"
        obj.rotation_quaternion = q


# ---------------------------------------------------------------------------------------- assemblage


def build(coll) -> dict:
    """Construit la fusée dans `coll` ; rend le gréement (rig.json)."""
    mats = materials()
    fixed = shell(coll, mats) + raceway(coll, mats)
    engine_fixed, gimbal_parts = engines(coll, mats)
    fixed += engine_fixed

    for k, az in enumerate(LEG_AZ):  # ailerons déployés, fixes : ils font partie du corps
        for p in grid_fin(f"gridfin{k + 1}", coll, mats):
            c.apply_modifiers(p)
            p.data.transform(c.rot_z(az))
            fixed.append(p)

    pods, nozzles = rcs_pods(coll, mats)
    fixed += pods
    rcs_weights(nozzles)

    geo = leg_geometry()
    legs_rig = []
    for i in range(1, 5):
        out = leg(i, coll, mats, geo)
        fixed += out["fixed"]
        legs_rig.append(out["rig"])

    c.join("body", fixed)
    gimbal = c.join("engine_gimbal", gimbal_parts)
    c.set_origin(gimbal, ENGINE_PIVOT)

    return {
        "base_offset": FOOT.z - FOOT_RADIUS,  # bas des pieds dans le repère de la fusée (site « base »)
        "engine": {"pivot": list(ENGINE_PIVOT), "exit": [0.0, 0.0, BELL_EXIT], "exit_radius": BELL_EXIT_R},
        "legs": legs_rig,
        "rcs": nozzles,
    }

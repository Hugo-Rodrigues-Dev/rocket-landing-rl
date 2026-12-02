"""Textures générées en numpy (pas de bake) : le corps de la fusée et le pont de la barge.

Les UV du corps sont cylindriques (u = angle / 2π, v = hauteur normalisée le long du profil) : on peint
directement chaque bande (jupe arrière, réservoir, jonction, interétage) à sa hauteur réelle, avec la suie,
les soudures et les zones restées propres sous les jambes repliées. Le pont est en UV planes (mètres).

Chaque texture produit trois cartes glTF : couleur (sRGB), ORM (occlusion, rugosité, métal ; linéaire),
normales (convention OpenGL, linéaire).
"""

from pathlib import Path

import bpy
import numpy as np

RNG = np.random.default_rng(7)
TEXTURE_DIR = Path(__file__).parent / "textures"  # PNG générés (ignorés par git)


# ---------------------------------------------------------------------------------------- bruit


def _interp(values: np.ndarray, n: int, periodic: bool) -> np.ndarray:
    """Rééchantillonne `values` à n points le long de son axe 0 (Catmull-Rom), périodique si demandé."""
    size = values.shape[0]
    x = np.arange(n) * size / n if periodic else np.linspace(0, size - 1, n)
    i = np.floor(x).astype(int)
    t = (x - i).reshape((n,) + (1,) * (values.ndim - 1))
    p0, p1, p2, p3 = (
        values[(i + k) % size if periodic else np.clip(i + k, 0, size - 1)] for k in (-1, 0, 1, 2)
    )
    return 0.5 * (
        2 * p1 + (p2 - p0) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t**2 + (3 * p1 - p0 - 3 * p2 + p3) * t**3
    )


def fbm(
    h: int,
    w: int,
    cells: tuple[int, int],
    octaves: int = 5,
    wrap_u: bool = True,
    wrap_v: bool = False,
    gain: float = 0.5,
) -> np.ndarray:
    """Bruit fractal dans [0, 1] ; `cells` = (lignes, colonnes) de la première octave."""
    out, amp, total = np.zeros((h, w), np.float32), 1.0, 0.0
    ch, cw = cells
    for _ in range(octaves):
        grid = RNG.random((ch, cw), dtype=np.float32)
        out += amp * _interp(_interp(grid, h, wrap_v).T, w, wrap_u).T
        total += amp
        amp *= gain
        ch, cw = ch * 2, cw * 2
    out /= total
    return (out - out.min()) / (out.max() - out.min() + 1e-6)


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def normal_from_height(
    height: np.ndarray, strength: float, wrap_u: bool = True, wrap_v: bool = False
) -> np.ndarray:
    """Carte de normales (OpenGL) depuis une carte de hauteur ; `strength` en pixels de relief."""
    dx = (np.roll(height, -1, 1) - np.roll(height, 1, 1)) if wrap_u else np.gradient(height, axis=1) * 2
    dy = (np.roll(height, -1, 0) - np.roll(height, 1, 0)) if wrap_v else np.gradient(height, axis=0) * 2
    n = np.dstack((-dx * strength, -dy * strength, np.ones_like(height)))
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    return n * 0.5 + 0.5


# ---------------------------------------------------------------------------------------- images


def save_image(name: str, rgb: np.ndarray, folder: Path, color: bool) -> bpy.types.Image:
    """Enregistre un PNG (ligne 0 = bas de l'image, convention Blender) et le charge dans Blender."""
    h, w, _ = rgb.shape
    folder.mkdir(parents=True, exist_ok=True)
    img = bpy.data.images.new(name, w, h, alpha=False, float_buffer=False)
    img.colorspace_settings.name = "sRGB" if color else "Non-Color"
    rgba = np.dstack((np.clip(rgb, 0, 1), np.ones((h, w, 1)))).astype(np.float32)
    img.pixels.foreach_set(rgba.ravel())
    img.filepath_raw = str(folder / f"{name}.png")
    img.file_format = "PNG"
    img.save()
    return img


def textured_material(name: str, maps: dict[str, bpy.types.Image]) -> bpy.types.Material:
    """Principled branché sur des cartes couleur, ORM et normales (structure lue par l'export glTF)."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    bsdf = nodes["Principled BSDF"]

    def tex(image, x, y):
        node = nodes.new("ShaderNodeTexImage")
        node.image, node.location = image, (x, y)
        return node

    links.new(tex(maps["color"], -700, 300).outputs["Color"], bsdf.inputs["Base Color"])
    orm = tex(maps["orm"], -900, 0)
    sep = nodes.new("ShaderNodeSeparateColor")
    sep.location = (-600, 0)
    links.new(orm.outputs["Color"], sep.inputs["Color"])
    links.new(sep.outputs["Green"], bsdf.inputs["Roughness"])
    links.new(sep.outputs["Blue"], bsdf.inputs["Metallic"])
    normal = nodes.new("ShaderNodeNormalMap")
    normal.location = (-400, -300)
    links.new(tex(maps["normal"], -700, -300).outputs["Color"], normal.inputs["Color"])
    links.new(normal.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


# ---------------------------------------------------------------------------------------- corps de la fusée


def booster_body(
    bands: dict[str, tuple[float, float]],
    v_of_z,
    folder: Path,
    legs_az: list[float],
    raceway_az: float,
    size=(4096, 2048),
) -> dict[str, bpy.types.Image]:
    """Cartes du revêtement extérieur. `bands` : nom → (z bas, z haut) ; `v_of_z` : hauteur → v (UV)."""
    h, w = size
    v = (np.arange(h) + 0.5) / h
    u = (np.arange(w) + 0.5) / w
    V, U = np.meshgrid(v, u, indexing="ij")
    # hauteur réelle de chaque ligne de pixels (inversion de v_of_z, monotone)
    zs = np.linspace(bands["aft"][0], bands["interstage"][1], 4000)
    Z = np.interp(V, v_of_z(zs), zs)
    az = U * 2 * np.pi

    def band(name):
        z0, z1 = bands[name]
        return (Z >= z0) & (Z < z1)

    def az_dist(a0):  # distance angulaire (rad) à l'azimut a0
        return np.abs((az - a0 + np.pi) % (2 * np.pi) - np.pi)

    color = np.zeros((h, w, 3), np.float32)
    rough = np.zeros((h, w), np.float32)
    metal = np.zeros((h, w), np.float32)
    height = np.zeros((h, w), np.float32)

    # --- suie : dense en bas et d'un côté (sous le vent à la rentrée), en larges coulures et en taches
    tank_z0, tank_z1 = bands["tank"]
    zn = (Z - tank_z0) / (tank_z1 - tank_z0)  # 0 en bas du réservoir, 1 en haut
    streaks = fbm(h, w, (3, 18), octaves=6)  # étiré verticalement : de larges coulures, pas un rayage fin
    blotch = fbm(h, w, (12, 24), octaves=6)
    fine = fbm(h, w, (64, 128), octaves=4)
    lee = 0.5 + 0.5 * np.cos(az - np.radians(200))  # côté le plus exposé
    # dense sur le bas (jusqu'à ~40 % de la hauteur), quelques traînées plus haut, haut du réservoir propre
    soot = smoothstep(0.75, 0.0, zn) ** 1.6 * (0.5 + 0.5 * lee)
    soot = soot * (0.45 + 0.55 * streaks + 0.45 * blotch) + 0.15 * blotch * smoothstep(0.7, 0.1, zn) * streaks
    # zones restées propres sous les jambes repliées (de la charnière au bout de la jambe repliée)
    for a in legs_az:
        width = np.radians(15) * (1 - 0.55 * np.clip((Z - bands["aft"][1]) / 1.7, 0, 1))
        mask = smoothstep(width, width * 0.7, az_dist(a)) * smoothstep(-3.25, -3.45, Z)
        soot *= 1 - 0.8 * mask
    soot = np.clip(soot + 0.08 * (fine - 0.5), 0, 1)

    # --- réservoir : peinture blanche satinée, salie
    m = band("tank")
    white = np.array([0.80, 0.80, 0.78])
    soot_color = np.array([0.045, 0.04, 0.035])
    t = np.clip(soot * 1.15, 0, 0.94)[..., None]
    paint = white * (1 - t) + soot_color * t
    paint *= (0.96 + 0.04 * fine)[..., None]
    color[m] = paint[m]
    rough[m] = (0.62 + 0.25 * soot + 0.05 * fine)[m]  # peinture satinée : reflets doux, pas de chrome
    # soudures circonférentielles (anneaux) et une ligne longitudinale de soudure
    rings = [tank_z0 + k * (tank_z1 - tank_z0) / 5 for k in range(1, 5)]
    for zr in rings:
        d = np.abs(Z - zr)
        groove = smoothstep(0.012, 0.0, d)
        height -= 0.6 * groove * m
        color[m] *= (1 - 0.18 * groove[m])[..., None]
    seam = smoothstep(0.004, 0.0, az_dist(np.radians(300)) * 0.5) * m
    height -= 0.3 * seam
    # bande du réservoir d'oxygène : léger changement de teinte au dôme commun (aspect des tôles)
    dome = smoothstep(0.02, 0.0, np.abs(Z - (tank_z0 + 0.62 * (tank_z1 - tank_z0))))
    height += 0.4 * dome * m

    # --- détails peints et usinés : plaque d'ombilical, trappes de visite, évents (repère : arc en mètres, z)
    arc = az * 0.5  # position le long du tour (m)

    def rect(arc0, z0, half_w, half_h):  # 1 dans le rectangle, bord adouci
        d = np.maximum(np.abs(arc - arc0) - half_w, np.abs(Z - z0) - half_h)
        return smoothstep(0.004, 0.0, d), smoothstep(0.006, 0.0, np.abs(d))

    plate, plate_edge = rect(np.radians(300) * 0.5, tank_z0 + 0.35, 0.07, 0.14)
    color[plate > 0.5] = np.array([0.06, 0.06, 0.065])
    metal += 0.6 * plate * m
    rough[plate > 0.5] = 0.45
    height -= 0.6 * plate_edge * m
    for a0, z0 in ((np.radians(60), tank_z1 - 0.45), (np.radians(240), tank_z1 - 0.62)):
        r = np.hypot(arc - a0 * 0.5, Z - z0)
        hatch = smoothstep(0.004, 0.0, np.abs(r - 0.055))
        height -= 0.7 * hatch * m
        color[m] *= (1 - 0.25 * hatch[m])[..., None]
        bolts = smoothstep(0.0045, 0.002, np.abs(r - 0.067)) * (
            np.cos(np.arctan2(Z - z0, arc - a0 * 0.5) * 12) > 0.85
        )
        height += 0.8 * bolts * m
    for k in range(5):  # rangée d'évents en haut du réservoir d'oxygène
        vent, vent_edge = rect(np.radians(150) * 0.5 + (k - 2) * 0.03, tank_z1 - 0.2, 0.008, 0.02)
        color[vent > 0.5] = np.array([0.02, 0.02, 0.02])
        height -= 0.5 * vent_edge * m

    # --- raceway : ombre portée légère de part et d'autre (la goulotte est un objet à part)
    shade = smoothstep(0.16, 0.05, az_dist(raceway_az)) * m
    color *= (1 - 0.12 * shade)[..., None]

    # --- jupe arrière : couverture thermique noire matelassée, rangées de boulons
    m = band("aft")
    quilt_u = np.abs(np.sin(az * 18))
    quilt_v = np.abs(np.sin((Z - bands["aft"][0]) / 0.09 * np.pi))
    quilt = smoothstep(0.0, 0.25, quilt_u) * smoothstep(0.0, 0.25, quilt_v)
    blanket = np.array([0.03, 0.03, 0.03]) * (0.8 + 0.4 * blotch)[..., None] + 0.015 * fine[..., None]
    color[m] = blanket[m]
    rough[m] = (0.82 + 0.1 * fine)[m]
    height += 0.12 * quilt * m
    for zb in (bands["aft"][0] + 0.03, bands["aft"][1] - 0.03):
        arc = ((U * 96) % 1 - 0.5) * (np.pi / 96)  # distance au boulon le plus proche le long du tour (m)
        bolts = smoothstep(0.007, 0.003, np.hypot(Z - zb, arc))
        height += 1.5 * bolts * m
        metal += 0.7 * bolts * m
        color[m] += (0.12 * bolts[m])[..., None]

    # --- jonction réservoir / interétage : anneau métallique
    m = band("joint")
    color[m] = (np.array([0.45, 0.45, 0.46]) * (0.75 + 0.25 * fine[..., None]))[m]
    rough[m] = 0.35
    metal[m] = 1.0

    # --- interétage : composite carbone noir, légèrement brillant, traces de chaleur
    m = band("interstage")
    carbon = np.array([0.022, 0.022, 0.024]) * (0.85 + 0.3 * blotch)[..., None]
    color[m] = carbon[m]
    rough[m] = (0.45 + 0.2 * blotch + 0.05 * fine)[m]
    for zr in (bands["interstage"][0] + 0.55, bands["interstage"][0] + 1.1):
        height -= 0.4 * smoothstep(0.01, 0.0, np.abs(Z - zr)) * m

    # --- rebord du haut : anneau de séparation clair
    m = band("rim")
    color[m] = np.array([0.62, 0.62, 0.6])
    rough[m] = 0.4
    metal[m] = 0.6

    occlusion = np.ones((h, w), np.float32)
    return {
        "color": save_image("booster_body_color", color, folder, color=True),
        "orm": save_image(
            "booster_body_orm", np.dstack((occlusion, rough, np.clip(metal, 0, 1))), folder, color=False
        ),
        "normal": save_image("booster_body_normal", normal_from_height(height, 6.0), folder, color=False),
    }


# ---------------------------------------------------------------------------------------- tuiles génériques


def tile_maps(
    name: str,
    base,
    rough: float,
    metal: float,
    folder: Path,
    size: int = 1024,
    variation: float = 0.15,
    rough_var: float = 0.12,
    bump: float = 1.0,
    cells: int = 8,
    scratches: bool = False,
):
    """Petite texture tuilable (métal, carbone, couverture) : couleur variée, rugosité, micro-relief."""
    n1 = fbm(size, size, (cells, cells), octaves=6, wrap_v=True)
    n2 = fbm(size, size, (cells * 3, cells * 3), octaves=4, wrap_v=True)
    col = np.array(base, np.float32) * (1 - variation + 2 * variation * n1)[..., None]
    r = np.clip(rough + rough_var * (n2 - 0.5) * 2, 0.05, 1)
    height = n2 * 0.5
    if scratches:
        s = fbm(size, size, (cells * 12, 2), octaves=3, wrap_v=True)
        lines = smoothstep(0.62, 0.68, s)
        r = np.clip(r - 0.12 * lines, 0.05, 1)
        height += 0.3 * lines
    orm = np.dstack((np.ones_like(r), r, np.full_like(r, metal)))
    return {
        "color": save_image(f"{name}_color", col, folder, color=True),
        "orm": save_image(f"{name}_orm", orm, folder, color=False),
        "normal": save_image(
            f"{name}_normal", normal_from_height(height, bump * 0.8, wrap_v=True), folder, color=False
        ),
    }


def tile_material(name: str, *args, folder: Path = TEXTURE_DIR, **kwargs) -> bpy.types.Material:
    """Matériau tuilé prêt à l'emploi : tile_maps puis textured_material."""
    return textured_material(name, tile_maps(name, *args, folder=folder, **kwargs))


# ---------------------------------------------------------------------------------------- pont de la barge


def deck_maps(folder: Path, half: float = 7.5, size: int = 4096) -> dict[str, bpy.types.Image]:
    """Pont de 15 × 15 m (UV 0…1 sur le pont) : tôles soudées, rouille, cible blanche, brûlure centrale."""
    xs = (np.arange(size) + 0.5) / size * 2 * half - half
    Y, X = np.meshgrid(xs, xs, indexing="ij")
    R = np.hypot(X, Y)
    big = fbm(size, size, (6, 6), octaves=7, wrap_u=False)
    mid = fbm(size, size, (24, 24), octaves=5, wrap_u=False)
    fine = fbm(size, size, (160, 160), octaves=3, wrap_u=False)
    steel = np.array([0.105, 0.108, 0.112])
    color = steel * (0.75 + 0.35 * big + 0.15 * (fine - 0.5))[..., None]
    rough = 0.62 + 0.18 * mid + 0.08 * (fine - 0.5)
    height = 0.25 * fine

    # tôles de 2,5 × 1,5 m, cordons de soudure en relief
    px, py = 2.5, 1.5
    offset = (np.floor(Y / py) % 2) * px / 2
    sx = np.abs(((X + offset) % px) - px / 2) - px / 2
    sy = np.abs((Y % py) - py / 2) - py / 2
    weld = np.maximum(smoothstep(-0.025, 0.0, sx), smoothstep(-0.025, 0.0, sy))
    height += 0.8 * weld
    color *= (1 - 0.15 * weld)[..., None]

    # rouille : coulures le long des soudures et en plaques
    rust = smoothstep(0.62, 0.85, big * 0.6 + mid * 0.5) * (0.4 + 0.6 * weld)
    rust_color = np.array([0.16, 0.06, 0.025])
    t = np.clip(rust * 0.75, 0, 1)[..., None]
    color = color * (1 - t) + rust_color * t * (0.7 + 0.6 * fine[..., None])
    rough += 0.15 * rust

    # cible : cercle blanc et croix, peinture usée
    paint_wear = smoothstep(0.35, 0.55, mid * 0.7 + fine * 0.5)
    circle = smoothstep(0.03, 0.0, np.abs(R - 2.9) - 0.12)
    d1 = np.abs(X - Y) / np.sqrt(2)
    d2 = np.abs(X + Y) / np.sqrt(2)
    bar = lambda d: smoothstep(0.03, 0.0, d - 0.22) * smoothstep(2.25, 2.2, R)  # noqa: E731
    cross = np.maximum(bar(d1), bar(d2))
    marks = np.maximum(circle, cross) * paint_wear
    paint = np.array([0.72, 0.72, 0.7])
    color = color * (1 - marks[..., None]) + paint * marks[..., None]
    rough = rough * (1 - marks) + 0.55 * marks

    # brûlure au centre : suie radiale et zone noircie
    burn = smoothstep(4.5, 0.5, R) * (0.55 + 0.45 * big)
    rays = 0.5 + 0.5 * np.sin(np.arctan2(Y, X) * 23 + 6 * mid)
    burn = np.clip(burn * (0.7 + 0.3 * rays), 0, 1)
    t = (burn * 0.85)[..., None]
    color = color * (1 - t) + np.array([0.012, 0.011, 0.01]) * t
    rough = rough * (1 - 0.3 * burn) + 0.85 * 0.3 * burn

    # bord du pont : bande de sécurité jaune et noire
    edge = np.maximum(np.abs(X), np.abs(Y))
    stripe = smoothstep(half - 0.32, half - 0.3, edge) * smoothstep(half - 0.04, half - 0.06, edge)
    hazard = np.floor((X + Y) / 0.4) % 2
    yellow = np.array([0.7, 0.48, 0.03]) * (0.8 + 0.3 * mid[..., None])
    stripe_col = np.where(hazard[..., None] > 0.5, yellow, np.array([0.02, 0.02, 0.02]))
    stripe = stripe * paint_wear
    color = color * (1 - stripe[..., None]) + stripe_col * stripe[..., None]

    occ = 1 - 0.25 * weld
    return {
        "color": save_image("barge_deck_color", np.clip(color, 0, 1), folder, color=True),
        "orm": save_image(
            "barge_deck_orm",
            np.dstack((occ, np.clip(rough, 0.05, 1), np.zeros_like(rough))),
            folder,
            color=False,
        ),
        "normal": save_image(
            "barge_deck_normal", normal_from_height(height, 5.0, wrap_u=False), folder, color=False
        ),
    }

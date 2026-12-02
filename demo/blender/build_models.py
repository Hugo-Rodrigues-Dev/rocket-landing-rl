"""Construire les modèles 3D de la démo, sans interface : fusée et barge en glTF, gréement en JSON.

    blender -b --factory-startup --python demo/blender/build_models.py -- [--only booster|barge] [--preview]

Sorties : demo/web/public/models/{booster,barge}.glb et rig.json ; avec --preview, des rendus Cycles de
contrôle dans demo/blender/previews/. Les textures générées (PNG) vont dans demo/blender/textures/ et sont
converties en WebP dans les .glb.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import barge  # noqa: E402
import booster  # noqa: E402

import common as c  # noqa: E402

OUT = HERE.parent / "web" / "public" / "models"
PREVIEWS = HERE / "previews"


def export_glb(coll: bpy.types.Collection, path: Path) -> None:
    """Exporte une collection : z vers le haut conservé, textures WebP, maillages compressés (meshopt)."""
    bpy.ops.object.select_all(action="DESELECT")
    for obj in coll.all_objects:
        obj.select_set(True)
    bpy.ops.export_scene.gltf(
        filepath=str(path),
        export_format="GLB",
        use_selection=True,
        export_yup=False,
        export_apply=True,
        export_image_format="WEBP",
        export_image_quality=88,
        export_meshopt_compression_enable=True,
        export_tangents=False,
        export_extras=False,
        export_cameras=False,
        export_lights=False,
        export_animations=False,
    )
    print(f"{path.name} : {path.stat().st_size / 1e6:.2f} Mo")


# ---------------------------------------------------------------------------------------- aperçus


def preview_world() -> None:
    """Ciel physique (Nishita, soleil compris, en unités réelles) : il demande une exposition négative."""
    scene = bpy.context.scene
    world = bpy.data.worlds.new("ciel")
    scene.world = world
    nodes, links = world.node_tree.nodes, world.node_tree.links
    sky = nodes.new("ShaderNodeTexSky")
    sky.sun_disc = True
    sky.sun_elevation, sky.sun_rotation = math.radians(28), math.radians(140)
    links.new(sky.outputs["Color"], nodes["Background"].inputs["Color"])
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.exposure = -4.5
    scene.cycles.samples = 96
    scene.cycles.use_denoising = True
    scene.render.resolution_x, scene.render.resolution_y = 1600, 900


def render(name: str, location, target, lens: float = 50) -> None:
    scene = bpy.context.scene
    cam_data = bpy.data.cameras.new(name)
    cam_data.lens = lens
    cam = bpy.data.objects.new(name, cam_data)
    scene.collection.objects.link(cam)
    cam.location = location
    cam.rotation_euler = (Vector(target) - Vector(location)).to_track_quat("-Z", "Y").to_euler()
    scene.camera = cam
    PREVIEWS.mkdir(exist_ok=True)
    scene.render.filepath = str(PREVIEWS / f"{name}.png")
    bpy.ops.render.render(write_still=True)


def previews(what: str) -> None:
    preview_world()
    if what == "booster":
        ground = c.new_object("sol", c.box("sol", (40, 40, 0.1), (0, 0, -6.15)), c.collection("apercu"))
        c.assign(ground, c.pbr("sol", (0.1, 0.1, 0.11), roughness=0.7))
        render("booster_full", (11, -9, -1.5), (0, 0, -0.5), lens=35)
        render("booster_base", (3.2, -3.6, -5.7), (0.6, 0, -5.4), lens=35)
        render("booster_top", (2.4, -2.2, 5.3), (0, 0, 4.2), lens=40)
        render("booster_leg", (2.6, -1.6, -4.9), (1.4, 0, -5.45), lens=40)
    else:
        render("barge_full", (22, -18, 12), (0, 0, 0), lens=35)
        render("barge_deck", (6, -9, 4), (0, 0, 1), lens=28)


# ---------------------------------------------------------------------------------------- principal


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=["booster", "barge"])
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)

    # rig.json : gréement de la fusée et géométrie de la barge ; une construction partielle garde l'autre
    rig_path = OUT / "rig.json"
    rig = json.loads(rig_path.read_text()) if rig_path.exists() else {}
    for what in ("booster", "barge"):
        if args.only and args.only != what:
            continue
        c.reset_scene()
        coll = c.collection(what)
        if what == "booster":
            rig.update(booster.build(coll))
        else:
            rig["barge"] = barge.build(coll)
        export_glb(coll, OUT / f"{what}.glb")
        if args.preview:
            previews(what)
    rig.pop("gridfins", None)  # ancienne clé : les ailerons font partie du corps
    rig_path.write_text(json.dumps(rounded(rig), indent=1))


def rounded(value, digits: int = 4):
    """Arrondit les nombres d'une structure JSON (dixième de mm) : un seul endroit pour la précision."""
    if isinstance(value, dict):
        return {k: rounded(v, digits) for k, v in value.items()}
    if isinstance(value, (list, tuple)) or type(value).__name__ == "Vector":
        return [rounded(v, digits) for v in value]
    return round(float(value), digits) if isinstance(value, float) else value


main()

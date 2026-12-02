/**
 * Chargement des modèles 3D (models/booster.glb, models/barge.glb, construits par demo/blender).
 * Les .glb sont exportés en z vers le haut (comme MuJoCo) : ils se posent tels quels dans la scène physique.
 */
import { Group, Mesh, Texture, type Material, type Object3D, type WebGLRenderer } from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { KTX2Loader } from "three/addons/loaders/KTX2Loader.js";
import { MeshoptDecoder } from "three/addons/libs/meshopt_decoder.module.js";

/** Appelle `fn` sur chaque matériau des maillages sous `root`. */
export function forEachMaterial(root: Object3D, fn: (material: Material, mesh: Mesh) => void): void {
  root.traverse((o) => {
    if (!(o instanceof Mesh)) return;
    for (const material of Array.isArray(o.material) ? o.material : [o.material]) fn(material, o);
  });
}

export class ModelLoader {
  private readonly loader: GLTFLoader;
  private readonly anisotropy: number;

  constructor(renderer: WebGLRenderer) {
    this.anisotropy = Math.min(8, renderer.capabilities.getMaxAnisotropy());
    const ktx2 = new KTX2Loader().detectSupport(renderer); // transcodeur fourni par three (import.meta.url)
    this.loader = new GLTFLoader().setMeshoptDecoder(MeshoptDecoder).setKTX2Loader(ktx2);
  }

  async load(url: string): Promise<Group> {
    const gltf = await this.loader.loadAsync(url);
    const root = new Group();
    // Les nœuds nommés deviennent enfants directs de la racine (transformations relatives à elle).
    gltf.scene.updateMatrixWorld(true);
    for (const child of [...gltf.scene.children]) root.attach(child);
    flattenNamedParts(root);
    forEachMaterial(root, (material, mesh) => {
      mesh.castShadow = mesh.receiveShadow = true;
      // filtrage anisotrope : les surfaces vues de biais (le pont surtout) restent nettes, sans grouillement
      for (const value of Object.values(material)) {
        if (value instanceof Texture) value.anisotropy = this.anisotropy;
      }
    });
    return root;
  }
}

/** Remonte sous la racine les nœuds du contrat qui seraient imbriqués (body, leg1_beam…). */
function flattenNamedParts(root: Group): void {
  const pattern = /^(body|barge|engine_gimbal|leg\d_(beam|foot|pusher_s\d))$/;
  const parts: Object3D[] = [];
  root.traverse((o) => {
    if (o !== root && pattern.test(o.name) && o.parent !== root) parts.push(o);
  });
  for (const node of parts) root.attach(node);
}

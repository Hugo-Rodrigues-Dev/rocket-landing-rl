/**
 * Démo 3D : rejoue les vols enregistrés depuis l'environnement MuJoCo (demo/export) avec la fusée et la barge
 * modélisées dans Blender (demo/blender). La physique n'est pas recalculée ici : on affiche ce qu'elle a produit.
 */
import "./style.css";
import { Group, MathUtils, Quaternion, Scene, Timer, Vector3 } from "three";
import {
  basePoint,
  deckPoint,
  Flight,
  FlightState,
  loadFlightIndex,
  type FlightIndexEntry,
  type SceneGeometry,
} from "./flight/flight";
import { Playback } from "./flight/playback";
import { Exhaust } from "./effects/exhaust";
import { BoosterRig } from "./rig/booster";
import { loadRig } from "./rig/rig";
import { CameraRig, toPhysics, toWorld, type CameraMode } from "./scene/cameras";
import { BargeLights } from "./scene/bargeLights";
import { Environment } from "./scene/environment";
import { ModelLoader } from "./scene/models";
import { Renderer } from "./scene/renderer";
import { Controls } from "./ui/controls";
import { Hud, outcomeOf } from "./ui/hud";

const BASE = import.meta.env.BASE_URL;
const DEPLOY_ALTITUDE = 60; // m au-dessus du pont : les jambes se déploient
const DEPLOY_DURATION = 1.5; // s
const DEPLOY_MARGIN = 4; // s : déployées au plus tard 4 s avant le premier contact
const CHAIN_DELAY = 4; // s à l'arrêt sur l'issue avant le vol suivant
const WARMUP = 2.5; // s rejouées pour les effets après un saut : la fumée est déjà là
const CAMERA_PARAMS: Record<string, CameraMode> = { poursuite: "chase", pont: "deck", libre: "free" };

async function main(): Promise<void> {
  const app = document.getElementById("app")!;
  const viewport = document.createElement("div");
  viewport.className = "viewport";
  const ui = document.createElement("div");
  ui.className = "ui";
  const loading = document.createElement("div");
  loading.className = "loading";
  loading.textContent = "Chargement de la scène…";
  app.append(viewport, ui, loading);

  const scene = new Scene();
  const cameras = new CameraRig(viewport);
  const renderer = new Renderer(viewport, scene, cameras.camera);
  const environment = new Environment(scene, renderer.gl);

  // La scène physique : z vers le haut, comme MuJoCo et les .glb.
  const physics = new Group();
  physics.rotation.x = -Math.PI / 2;
  physics.updateMatrix();
  scene.add(physics);
  const physicsInverse = physics.quaternion.clone().invert(); // rotation fixe : inversée une fois
  const toWorldQuaternion = (q: Quaternion, out: Quaternion) =>
    out.copy(physics.quaternion).multiply(q).multiply(physicsInverse);

  const rig = await loadRig(`${BASE}models/rig.json`);
  const geometry: SceneGeometry = { baseOffset: rig.base_offset, deckTop: rig.barge.deck_top };
  const models = new ModelLoader(renderer.gl);
  const [booster, barge, entries] = await Promise.all([
    models.load(`${BASE}models/booster.glb`),
    models.load(`${BASE}models/barge.glb`),
    loadFlightIndex(`${BASE}flights/index.json`),
  ]);
  physics.add(booster, barge);
  const bargeLights = new BargeLights(barge, rig.barge.lamps);
  environment.setHullHalf(rig.barge.hull_half);
  const boosterRig = new BoosterRig(booster, rig);
  const exhaust = new Exhaust(physics, boosterRig, geometry);

  const hud = new Hud(ui);
  hud.setFlights(entries);
  const playback = new Playback();

  let flight: Flight | null = null;
  let flightIndex = 0;
  let deployStart = 0;
  let endedFor = 0;
  const loadFlight = async (index: number) => {
    flightIndex = (index + entries.length) % entries.length;
    const entry: FlightIndexEntry = entries[flightIndex];
    flight = await Flight.load(`${BASE}flights/${entry.file}`, geometry);
    // départ déjà bas : jambes déployées d'emblée (le déploiement « a eu lieu » avant le début du vol)
    const trigger = Math.min(flight.timeBelow(DEPLOY_ALTITUDE), flight.contactTime - DEPLOY_MARGIN);
    deployStart = trigger < flight.start ? flight.start - DEPLOY_DURATION : trigger;
    playback.reset(flight.start, flight.end);
    hud.setFlight(flight, flightIndex);
    const outcome = outcomeOf(flight.result.outcome);
    controls.setTimeline(
      [
        { t: flight.ignitions[0] ?? Infinity, label: "Allumage" },
        { t: deployStart, label: "Jambes" },
        { t: flight.contactTime < flight.end ? flight.contactTime : Infinity, label: "Contact" },
        { t: flight.end, label: outcome.label, kind: outcome.good ? "good" : "bad" },
      ],
      flight.start,
      flight.end,
    );
    cameras.cut();
    endedFor = 0;
  };
  hud.flightSelect.onchange = () => loadFlight(Number(hud.flightSelect.value));
  const controls = new Controls(ui, playback, {
    onCamera: (mode) => cameras.setMode(mode),
    onFlightStep: (step) => loadFlight(flightIndex + step),
  });

  // Lien direct vers un moment : ?graine=10001&phase=3&t=11.5&camera=pont&pause (phase facultative)
  const params = new URLSearchParams(location.search);
  const seedIndex = entries.findIndex(
    (e) => String(e.seed) === params.get("graine") && (!params.has("phase") || String(e.phase) === params.get("phase")),
  );
  await loadFlight(Math.max(0, seedIndex));
  if (params.has("t")) playback.seek(Number(params.get("t")));
  if (params.has("pause")) playback.playing = false;
  const mode = CAMERA_PARAMS[params.get("camera") ?? ""];
  if (mode) controls.selectCamera(mode);
  loading.remove();

  const state = new FlightState();
  const velocity = new Vector3();
  const targets = { rocket: new Vector3(), base: new Vector3(), deck: new Vector3(), bargeQuaternion: new Quaternion() };
  const cameraPhysics = new Vector3();
  const timer = new Timer();
  let wasLit = false;

  /** Pose la fusée, la barge et les pièces mobiles à l'instant t du vol. */
  const pose = (f: Flight, t: number) => {
    f.sample(t, state);
    f.velocity(t, velocity);
    booster.position.copy(state.position);
    booster.quaternion.copy(state.quaternion);
    barge.position.copy(state.bargePosition);
    barge.quaternion.copy(state.bargeQuaternion);
    boosterRig.update(state, MathUtils.smoothstep(t, deployStart, deployStart + DEPLOY_DURATION));
  };

  renderer.gl.setAnimationLoop((time) => {
    timer.update(time);
    const dt = Math.min(timer.getDelta(), 0.1);
    if (!flight) return;
    const snap = playback.jumped;
    playback.jumped = false;
    let resetEffects = snap;
    if (snap) {
      cameras.cut(); // après un saut dans le vol, on recadre sans glisser
      bargeLights.invalidate(); // la fusée a pu quitter le champ des projecteurs
      // les effets rejouent les dernières secondes, pour arriver avec leur fumée
      const warm = 1 / 30;
      for (let t = Math.max(flight.start, playback.time - WARMUP); t < playback.time; t += warm) {
        pose(flight, t);
        exhaust.update(resetEffects ? 0 : warm, state, velocity, cameraPhysics, resetEffects, false);
        resetEffects = false;
      }
    }
    const step = playback.tick(dt);
    pose(flight, playback.time);

    toWorld(state.position, targets.rocket);
    toWorld(basePoint(state.position, state.quaternion, geometry, _v), targets.base);
    toWorld(deckPoint(state.bargePosition, state.bargeQuaternion, geometry, _v), targets.deck);
    toWorldQuaternion(state.bargeQuaternion, targets.bargeQuaternion);

    cameras.update(dt, targets);
    toPhysics(cameras.camera.position, cameraPhysics);
    exhaust.update(step, state, velocity, cameraPhysics, resetEffects);

    // secousse : à l'allumage près du pont, puis grondement tant que le jet frappe le pont
    const lit = exhaust.flame.shown > 0.3;
    if (lit && !wasLit && !snap) cameras.kick(0.6 * exhaust.impingement);
    wasLit = lit;
    cameras.kick(step * 1.2 * exhaust.impingement * exhaust.flame.shown);

    environment.update(dt, targets.deck, cameras.camera.position, barge, exhaust.flame.light);
    bargeLights.update(state.altitude);
    hud.update(state, velocity.z, Math.hypot(velocity.x, velocity.y));
    hud.showOutcome(playback.finished);
    controls.update();

    if (playback.finished && controls.chain) {
      endedFor += dt;
      if (endedFor > CHAIN_DELAY) {
        endedFor = -Infinity; // un seul chargement
        void loadFlight(flightIndex + 1);
      }
    }
    renderer.render();
  });
}

const _v = new Vector3();

main().catch((error: unknown) => {
  console.error(error);
  document.body.insertAdjacentHTML("beforeend", `<div class="loading error">Impossible de charger la démo : ${String(error)}</div>`);
});


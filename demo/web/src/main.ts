/**
 * Démo 3D : rejoue les vols enregistrés depuis l'environnement MuJoCo (demo/export) avec la fusée et la barge
 * modélisées dans Blender (demo/blender). La physique n'est pas recalculée ici : on affiche ce qu'elle a produit.
 *
 * Trois modes, une seule horloge (Playback) :
 * - démo (par défaut) : un teaser de 45 s, monté sur un extrait de la musique (show/teaser.ts) ;
 * - présentation : l'histoire du projet (story/story.ts), étape par étape, l'orateur avance (show/presentation.ts) ;
 * - explorateur : un vol à la fois, avec la barre de lecture, les vitesses, les caméras et l'enchaînement.
 *
 * `?record` : export vidéo image par image (record.ts, piloté par demo/export/record_video.py).
 */
import "./style.css";
import { Group, MathUtils, Quaternion, Scene, Timer, Vector3 } from "three";
import { Music, type Analysis } from "./audio/music";
import { SoundEngine } from "./audio/sound";
import { Exhaust } from "./effects/exhaust";
import { aftermathOf, Failure } from "./effects/failure";
import {
  basePoint,
  deckPoint,
  Flight,
  FlightState,
  loadFlightIndex,
  type SceneGeometry,
} from "./flight/flight";
import { Playback } from "./flight/playback";
import { BoosterRig } from "./rig/booster";
import { loadRig } from "./rig/rig";
import { BargeLights } from "./scene/bargeLights";
import { CameraRig, toPhysics, toWorld, type CameraMode } from "./scene/cameras";
import { Environment } from "./scene/environment";
import { ModelLoader } from "./scene/models";
import { Recorder } from "./record";
import { Renderer } from "./scene/renderer";
import { Trajectory } from "./scene/trajectory";
import { Presentation } from "./show/presentation";
import type { Segment } from "./show/show";
import { Teaser } from "./show/teaser";
import { BEATS, type ShotName, type Stop } from "./story/story";
import { Annotations, type Anchors } from "./ui/annotations";
import { Controls, type MissionEvent, type ViewMode } from "./ui/controls";
import { Hud, outcomeOf } from "./ui/hud";
import { Picker, PILOTS, SCENARIOS, type LibraryEntry } from "./ui/picker";
import { TeaserOverlay } from "./ui/teaser";
import { fetchJson } from "./util/fetchJson";

const BASE = import.meta.env.BASE_URL;
const DEPLOY_ALTITUDE = 60; // m au-dessus du pont : les jambes se déploient
const DEPLOY_DURATION = 1.5; // s
const DEPLOY_MARGIN = 4; // s : déployées au plus tard 4 s avant le premier contact
const CHAIN_DELAY = 4; // s à l'arrêt sur l'issue avant le vol suivant (explorateur)
const LOOP_DELAY = 3; // s de noir avant que le spectacle recommence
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
    loadFlightIndex(`${BASE}flights/library/index.json`) as Promise<LibraryEntry[]>,
  ]);
  physics.add(booster, barge);
  const bargeLights = new BargeLights(barge, rig.barge.lamps);
  environment.setHullHalf(rig.barge.hull_half);
  const boosterRig = new BoosterRig(booster, rig);
  const exhaust = new Exhaust(physics, boosterRig, geometry);
  const failure = new Failure(physics, geometry, rig.barge.deck_half);
  const trajectory = new Trajectory(physics, geometry);

  // Liens directs : ?t=48&pause (démo), ?mode=presentation&etape=5,
  // ?mode=explorer&graine=10001&phase=3&t=11.5&camera=pont&pause (phase facultative)
  const params = new URLSearchParams(location.search);
  // export vidéo : piste son calculée hors ligne, aussi longue que le morceau (le teaser n'en prend qu'un extrait)
  const recorder = params.has("record")
    ? new Recorder(
        Number(params.get("fps") ?? 60),
        await fetchJson<Analysis>(`${BASE}audio/music.json`, "analyse de la musique").then(
          (a) => a.duration,
          () => 300,
        ),
      )
    : null;

  // Son : synthétisé (sound.ts) ; musique facultative (music.ts). Le navigateur n'autorise le son qu'après un
  // geste de l'utilisateur : le premier clic ou la première touche le démarre.
  const sound = new SoundEngine(recorder?.ctx);
  const [music, storyFlights] = await Promise.all([
    Music.load(sound.ctx, sound.musicBus, BASE),
    Promise.all(BEATS.map((b) => Flight.load(`${BASE}flights/story/${b.file}`, geometry))),
  ]);
  const teaser = new Teaser(storyFlights, music?.analysis ?? null);
  const presentation = new Presentation(storyFlights);
  if (import.meta.env.DEV) Object.assign(window, { teaser }); // pour régler le montage à la console
  const unlock = () => sound.start();
  window.addEventListener("pointerdown", unlock);
  window.addEventListener("keydown", unlock);

  const hud = new Hud(ui);
  const annotations = new Annotations(ui);
  const teaserOverlay = new TeaserOverlay(ui);
  const anchors: Anchors = {
    top: new Vector3(),
    body: new Vector3(),
    bodyBottom: new Vector3(),
    base: new Vector3(),
    nozzle: new Vector3(),
    foot: new Vector3(),
    rcs: new Vector3(),
    deck: new Vector3(),
    deckEdge: new Vector3(),
    sea: new Vector3(),
  };
  /** Points remarquables de la fusée et de la barge (Three.js), pour les arrêts sur image. */
  const updateAnchors = () => {
    const local = (x: number, y: number, z: number, out: Vector3) =>
      toWorld(_a.set(x, y, z).applyQuaternion(state.quaternion).add(state.position), out);
    local(0, 0, 5, anchors.top);
    local(0, 0, 0, anchors.body);
    local(0, 0, -5, anchors.bodyBottom);
    local(0, 0, geometry.baseOffset, anchors.base);
    // le pied affiché le plus proche de la caméra (replié en vol : pas la position du pied déployé)
    let nearest = Infinity;
    for (let i = 0; i < 4; i++) {
      const d = boosterRig.footWorld(i, _c).distanceToSquared(cameras.camera.position);
      if (d < nearest) {
        nearest = d;
        anchors.foot.copy(_c);
      }
    }
    local(0.55, 0, 4.2, anchors.rcs);
    boosterRig.exhaust.getWorldPosition(anchors.nozzle);
    toWorld(deckPoint(state.bargePosition, state.bargeQuaternion, geometry, _a), anchors.deck);
    const edge = _b.set(-rig.barge.deck_half, 0, geometry.deckTop).applyQuaternion(state.bargeQuaternion).add(state.bargePosition);
    toWorld(edge, anchors.deckEdge);
    toWorld(_b.set(state.bargePosition.x - 16, state.bargePosition.y - 14, 0), anchors.sea);
  };
  /** Silhouette de ce que montre un arrêt (points monde) : la fusée, ou le pont de la barge. */
  const outline = Array.from({ length: 6 }, () => new Vector3());
  const outlineFor = (name: ShotName): Vector3[] => {
    if (name === "barge") {
      [-1, 1].forEach((sx, i) =>
        [-1, 1].forEach((sy, j) =>
          toWorld(
            _b.set(sx * rig.barge.deck_half, sy * rig.barge.deck_half, geometry.deckTop).applyQuaternion(state.bargeQuaternion).add(state.bargePosition),
            outline[2 * i + j],
          ),
        ),
      );
      return outline.slice(0, 4);
    }
    outline[0].copy(anchors.top);
    outline[1].copy(anchors.base);
    for (let i = 0; i < 4; i++) boosterRig.footWorld(i, outline[2 + i]);
    return outline;
  };
  /** Cadrage d'un arrêt sur image : de côté, à hauteur de ce qu'on montre. */
  const shotFor = (name: ShotName) => {
    const [target, distance, elevation, fov] =
      name === "agent"
        ? [anchors.body, 38, 3, 28]
        : name === "legs"
          ? [_c.copy(anchors.base).setY(anchors.base.y + 3), 24, 9, 34]
          : [anchors.deck, 62, 26, 36];
    const az = MathUtils.degToRad(222);
    const el = MathUtils.degToRad(elevation as number);
    const d = distance as number;
    shot.target.copy(target as Vector3);
    shot.position.set(
      shot.target.x + d * Math.cos(el) * Math.cos(az),
      shot.target.y + d * Math.sin(el),
      shot.target.z + d * Math.cos(el) * Math.sin(az),
    );
    shot.fov = fov as number;
    return shot;
  };
  const shot = { position: new Vector3(), target: new Vector3(), fov: 30 };
  const playback = new Playback();

  let mode: ViewMode = "show";
  let flight = storyFlights[0];
  let exploreEntry = entries[0]; // explorateur
  let stepIndex = 0; // présentation
  let pauseIndex = 0; // présentation : prochain arrêt sur image de l'étape
  let waiting = false; // présentation : l'image attend l'orateur sur cet arrêt
  let sceneKey = ""; // présentation : ce que montre la scène (vol, fusée) ; s'il change, fondu depuis le noir
  let sceneFade = 0;
  let deployStart = 0;
  let endedFor = 0;
  let segmentShown: Segment | null = null;
  let loadingFlight: Promise<void> = Promise.resolve();

  /** Le vol montré : jambes (le HUD est réglé par l'appelant). */
  const useFlight = (f: Flight) => {
    flight = f;
    failure.setFlight(f);
    trajectory.setFlight(f);
    // départ déjà bas : jambes déployées d'emblée (le déploiement « a eu lieu » avant le début du vol)
    const trigger = Math.min(f.timeBelow(DEPLOY_ALTITUDE), f.contactTime - DEPLOY_MARGIN);
    deployStart = trigger < f.start ? f.start - DEPLOY_DURATION : trigger;
  };

  const flightEvents = (f: Flight): MissionEvent[] => {
    const outcome = outcomeOf(f.result.outcome);
    return [
      { t: f.ignitions[0] ?? Infinity, label: "Allumage" },
      { t: deployStart, label: "Jambes" },
      { t: f.contactTime < f.end ? f.contactTime : Infinity, label: "Contact" },
      { t: f.end, label: outcome.label, kind: outcome.good ? "good" : "bad" },
    ];
  };

  const loadExploreFlight = async (entry: LibraryEntry) => {
    exploreEntry = entry;
    const f = await Flight.load(`${BASE}flights/library/${entry.file}`, geometry);
    if (mode !== "explore" || exploreEntry !== entry) return;
    useFlight(f);
    hud.setFlight(f, SCENARIOS[entry.scenario], PILOTS[entry.pilot]);
    playback.reset(f.start, f.end + aftermathOf(f));
    controls.setTimeline(flightEvents(f), f.start, f.end);
    cameras.cut();
    endedFor = 0;
  };

  const startShow = () => {
    segmentShown = null;
    playback.reset(0, teaser.duration);
    controls.setTimeline([], 0, teaser.duration);
    endedFor = 0;
  };

  /** Présentation : va à l'étape `index` et la joue depuis le début. */
  const startStep = (index: number) => {
    stepIndex = Math.min(presentation.steps.length - 1, Math.max(0, index));
    const current = presentation.steps[stepIndex];
    segmentShown = null;
    pauseIndex = 0;
    waiting = false;
    sceneFade = 1; // chaque étape commence par un fondu depuis le noir
    hud.showOutcome(false);
    playback.reset(0, presentation.duration(stepIndex));
    playback.playing = true;
    if (current.kind === "flight") {
      const segment = presentation.segmentOf(stepIndex);
      const f = segment.flight;
      useFlight(f);
      // instants du vol → instants de l'étape (les arrêts sur image décalent ce qui suit)
      const local = (t: number) =>
        t - f.start + segment.stops.filter((s) => s.at < t - f.start).reduce((sum, s) => sum + s.stop.hold, 0);
      const events = flightEvents(f).map((e) => ({ ...e, t: local(e.t) }));
      controls.setTimeline(events, 0, presentation.duration(stepIndex));
    } else controls.setTimeline([], 0, 1);
    controls.setStatus(`Étape ${stepIndex + 1} / ${presentation.steps.length}`);
  };

  /** Démo et présentation : plus de carton, de titre, de points ni de graphique. */
  const clearStory = () => {
    hud.showCard(null);
    hud.showChapterTitle(null);
    hud.showPanel(null);
    annotations.show(null);
    hud.showChart(null);
    teaserOverlay.clear();
  };

  const picker = new Picker(hud.mission, entries, (entry) => (loadingFlight = loadExploreFlight(entry)));
  let closeGate: (() => void) | null = null; // l'écran « Lancer le teaser », tant qu'il attend
  const controls = new Controls(ui, playback, {
    onCamera: (m) => cameras.setMode(m),
    onFlightStep: (step) => mode === "explore" && picker.step(step),
    onSound: (on) => sound.setEnabled(on),
    onMusic: (on) => music?.setEnabled(on),
    onMode: (m) => {
      closeGate?.();
      mode = m;
      playback.speed = 1;
      clearStory();
      if (m === "show") {
        startShow();
      } else if (m === "present") {
        startStep(stepIndex);
      } else {
        document.body.classList.remove("intro-mode");
        cameras.setMode("chase");
        picker.pick(exploreEntry);
      }
    },
    onStep: (action) => {
      if (mode !== "present") return;
      if (action === "previous") startStep(stepIndex - 1);
      else if (action === "replay") startStep(stepIndex);
      else if (action === "skip") startStep(stepIndex + 1);
      else advance();
    },
    onTrajectory: (on) => (trajectory.enabled = on),
  });

  /** Présentation : un temps de plus (voir presentation.ts) ; jamais deux choses à la fois. */
  function advance() {
    const pauses = presentation.pauses(stepIndex);
    const jump = (time: number, fade: boolean) => {
      playback.seek(time);
      playback.playing = true;
      if (fade) sceneFade = 1;
    };
    const pause = pauses[pauseIndex];
    if (waiting || (pause && playback.time >= pause.start)) {
      // arrêt affiché (ou en train d'arriver) : les étiquettes s'effacent, la caméra recule, le vol reprend
      waiting = false;
      pauseIndex++;
      jump(pause.resume, false);
    } else if (pause) {
      jump(pause.at, true); // vol en cours : droit au prochain arrêt (il attendra l'orateur)
    } else if (presentation.steps[stepIndex].kind === "flight" && playback.time < presentation.resultTime(stepIndex) - 0.05) {
      jump(presentation.resultTime(stepIndex), true); // vol en cours : droit au résultat
    } else startStep(stepIndex + 1);
  }

  // explorateur : ?mode=explorer&scenario=phase3&pilote=final&graine=10001 (chaque paramètre facultatif)
  const exploreParam = params.has("graine") || params.has("scenario") || params.has("pilote");
  exploreEntry = picker.find(params.get("scenario") ?? "phase2", params.get("pilote") ?? "final", Number(params.get("graine")));
  stepIndex = Math.max(0, Number(params.get("etape") ?? 1) - 1);
  const modeParam = params.get("mode");
  controls.setMode(modeParam === "explorer" || exploreParam ? "explore" : modeParam === "presentation" ? "present" : "show");
  const exploring = controls.mode === "explore";
  await loadingFlight;
  if (params.has("t")) playback.seek(Number(params.get("t")));
  if (params.has("pause")) playback.playing = false;
  const cameraParam = CAMERA_PARAMS[params.get("camera") ?? ""];
  if (cameraParam && exploring) controls.selectCamera(cameraParam);
  loading.remove();

  // Le navigateur refuse tout son avant un geste de l'utilisateur. Lancée muette, la démo perdait sa musique, qui
  // partait au premier clic au milieu du morceau. Elle attend donc ce geste, figée sur son ouverture : un clic ou
  // une touche démarre ensemble l'image, le son et la musique, depuis le début. (?gate, en dev : forcer l'écran.)
  const ctx = sound.ctx;
  if (!recorder && controls.mode === "show" && !params.has("t") && ctx instanceof AudioContext && (ctx.state !== "running" || (import.meta.env.DEV && params.has("gate")))) {
    playback.playing = false;
    const gate = document.createElement("div");
    gate.className = "start-gate";
    gate.innerHTML = `<button class="start-button"><span class="start-icon"></span>Lancer le teaser<small>avec le son</small></button>`;
    ui.before(gate); // sous l'interface : le sélecteur de mode reste cliquable
    document.body.classList.add("gated");
    const start = (e: Event) => {
      if (e instanceof KeyboardEvent && (e.metaKey || e.ctrlKey || e.altKey || e.key === "Shift")) return;
      e.preventDefault();
      e.stopImmediatePropagation(); // la touche lance la démo, rien d'autre
      sound.start();
      closeGate?.();
      startShow();
    };
    const onKey = (e: KeyboardEvent) => start(e);
    gate.addEventListener("click", start);
    window.addEventListener("keydown", onKey, { capture: true });
    closeGate = () => {
      closeGate = null;
      window.removeEventListener("keydown", onKey, { capture: true });
      document.body.classList.remove("gated");
      gate.classList.add("leaving");
      setTimeout(() => gate.remove(), 400);
    };
  }

  const state = new FlightState();
  const velocity = new Vector3();
  const targets = { rocket: new Vector3(), base: new Vector3(), deck: new Vector3(), bargeQuaternion: new Quaternion() };
  const cameraPhysics = new Vector3();
  const nozzle = new Vector3();
  const timer = new Timer();
  let wasLit = false;
  let lastFlight: Flight | null = null;
  let lastFlightTime = 0;
  let lastAudio = 0;

  /** Pose la fusée, la barge et les pièces mobiles à l'instant t du vol. */
  const pose = (f: Flight, t: number) => {
    f.sample(t, state);
    failure.pose(t, state); // après un échec : la suite (explosion, bascule, chute à la mer)
    f.velocity(t, velocity);
    booster.position.copy(state.position);
    booster.quaternion.copy(state.quaternion);
    barge.position.copy(state.bargePosition);
    barge.quaternion.copy(state.bargeQuaternion);
    boosterRig.update(state, MathUtils.smoothstep(t, deployStart, deployStart + DEPLOY_DURATION));
  };

  /** Une image : `dt` pour les mouvements de l'image, `clockDt` pour la lecture, `time` pour le grain. */
  const frame = (dt: number, clockDt: number, time?: number) => {
    const jumped = playback.jumped; // vrai saut (barre de lecture, nouveau vol, mode) : la musique se recale
    let snap = jumped; // la scène se recale aussi au changement de vol du spectacle
    playback.jumped = false;
    const step = playback.tick(clockDt);

    // ce qu'on montre : le spectacle à son heure, ou le vol de l'explorateur
    let t = playback.time;
    let shown = true; // fusée dans la scène (non : ouverture de la démo, barge seule)
    let musicTime = 0;
    let musicVolume = 1;
    let stop: Stop | null = null; // arrêt sur image en cours
    let stopTime = 0; // s depuis le début de l'arrêt
    /** Démo et présentation : le vol montré change → nouveau vol, la scène se recale. */
    const showSegment = (segment: Segment) => {
      if (segment === segmentShown) return;
      segmentShown = segment;
      useFlight(segment.flight);
      hud.setStoryFlight(segment);
      snap = true;
    };
    const setCamera = (m: CameraMode) => {
      if (m === cameras.mode) return;
      cameras.setMode(m); // coupe franche, sur la mesure
      cameras.cut();
    };
    // teaser : image en 2,39:1 entre deux bandes noires (style.css, .letterbox) ; les cadrages en tiennent compte
    cameras.letterbox = mode === "show" ? Math.min(1, window.innerWidth / 2.39 / window.innerHeight) : 1;
    cameras.zoom = 1;
    cameras.cinematic = mode === "show";
    renderer.setCinematic(mode === "show", cameras.letterbox);
    if (mode === "show") {
      const frame = teaser.frame(playback.time);
      showSegment(frame.segment);
      shown = frame.rocket;
      t = frame.t;
      setCamera(frame.camera);
      cameras.zoom = frame.zoom;
      teaserOverlay.show(frame.captions, frame.flash, frame.bars);
      musicTime = frame.music;
      musicVolume = frame.volume;
      renderer.setFade(frame.black);
    } else if (mode === "present") {
      const frame = presentation.frame(stepIndex, playback.time);
      stop = frame.stop;
      stopTime = stop ? frame.stopProgress * stop.hold : 0;
      // un arrêt sur image attend l'orateur, caméra arrivée et étiquettes affichées
      const pause = presentation.pauses(stepIndex)[pauseIndex];
      if (pause && !waiting && playback.time >= pause.at) {
        waiting = true;
        playback.playing = false;
      }
      // nouveau plan (autre vol, fusée qui apparaît ou disparaît) → fondu depuis le noir
      const key = `${frame.segment.beat.file}:${frame.rocket}`;
      if (key !== sceneKey) sceneFade = 1;
      sceneKey = key;
      const segment = frame.segment;
      showSegment(segment);
      // pas de fusée, carton plein écran ou panneau : la télémétrie s'efface
      document.body.classList.toggle("intro-mode", !frame.rocket || frame.card !== null || frame.panel !== null);
      shown = frame.rocket;
      t = frame.t;
      setCamera(frame.camera);
      const chapter = segment.chapter;
      hud.showCard(frame.card);
      hud.showChapterTitle(frame.chapterTitle ? chapter : null);
      hud.showPanel(frame.panel);
      hud.setSection(frame.section);
      hud.showChart(frame.chart && chapter.chart ? chapter.chart : null);
      hud.showOutcome(frame.verdict);
      renderer.setFade(sceneFade * sceneFade);
      sceneFade = Math.max(0, sceneFade - dt / 0.5);
    } else {
      hud.showOutcome(playback.finished);
      renderer.setFade(0);
    }

    if (snap) {
      cameras.cut(); // après un saut, on recadre sans glisser
      bargeLights.invalidate(); // la fusée a pu quitter le champ des projecteurs
      // les effets rejouent les dernières secondes, pour arriver avec leur fumée
      const warm = 1 / 30;
      let reset = true;
      failure.clear();
      for (let w = Math.max(flight.start, t - WARMUP); w < t; w += warm) {
        pose(flight, w);
        exhaust.update(reset ? 0 : warm, state, velocity, cameraPhysics, reset, false);
        failure.update(reset ? 0 : warm, w, state, cameraPhysics, false);
        reset = false;
      }
    }
    pose(flight, t);
    booster.visible = shown && failure.visibleAt(t);
    trajectory.update(t, mode === "explore");

    toWorld(state.position, targets.rocket);
    toWorld(basePoint(state.position, state.quaternion, geometry, _v), targets.base);
    toWorld(deckPoint(state.bargePosition, state.bargeQuaternion, geometry, _v), targets.deck);
    toWorldQuaternion(state.bargeQuaternion, targets.bargeQuaternion);
    if (!shown) {
      // ouverture : pas de fusée, la caméra tourne autour de la barge
      targets.rocket.copy(targets.deck);
      targets.base.copy(targets.deck);
    }

    cameras.update(dt, targets);
    // arrêt sur image : la caméra s'approche, les étiquettes apparaissent, puis tout repart
    updateAnchors();
    if (stop) {
      const h = stop.hold;
      const opening = stop.at === 0; // arrêt d'ouverture : on commence directement sur le gros plan
      const approach = opening ? 1 : MathUtils.smootherstep(stopTime, 0, 1.6);
      const weight = approach * (1 - MathUtils.smootherstep(stopTime, h - 1.6, h));
      cameras.focus(shotFor(stop.shot), weight);
      const shown = opening ? MathUtils.smoothstep(stopTime, 0.2, 0.8) : MathUtils.smoothstep(stopTime, 1.3, 1.9);
      const opacity = shown * (1 - MathUtils.smoothstep(stopTime, h - 1.8, h - 1.3));
      annotations.show(stop.labels, stop.title, stop.line, opacity);
      document.body.classList.add("stop-mode");
      annotations.update(cameras.camera, anchors, outlineFor(stop.shot));
    } else {
      annotations.show(null);
      document.body.classList.remove("stop-mode");
    }
    toPhysics(cameras.camera.position, cameraPhysics);
    const effectsStep = shown && !stop ? step : 0; // image figée : la fumée aussi
    exhaust.update(effectsStep, state, velocity, cameraPhysics, false);
    failure.update(effectsStep, t, state, cameraPhysics);
    if (failure.exploded) {
      sound.explosion();
      cameras.kick(2.2);
    }
    if (failure.splashed) sound.splash();

    // secousse : à l'allumage près du pont, puis grondement tant que le jet frappe le pont
    const lit = exhaust.flame.shown > 0.3;
    if (lit && !wasLit && !snap) cameras.kick(0.6 * exhaust.impingement);
    wasLit = lit;
    cameras.kick(effectsStep * 1.2 * exhaust.impingement * exhaust.flame.shown);

    // son et musique
    const playing = playback.playing && !playback.finished;
    sound.update(dt, {
      camera: cameras.camera,
      nozzle: boosterRig.exhaust.getWorldPosition(nozzle),
      thrust: booster.visible && !stop ? exhaust.flame.shown : 0,
      impingement: exhaust.impingement,
      rcs: booster.visible && !stop ? exhaust.rcsActivity : 0,
      playing,
    });
    if (!snap && flight === lastFlight && lastFlightTime < flight.contactTime && t >= flight.contactTime) {
      sound.touchdown(Math.abs(flight.result.impact_speed ?? 1) / 2); // 2 m/s : atterrissage dur
    }
    lastFlight = flight;
    lastFlightTime = t;
    // la musique n'accompagne que la démo
    music?.update(musicTime, mode === "show" && playing, exhaust.flame.shown, jumped, musicVolume);

    environment.update(dt, targets.deck, cameras.camera.position, barge, exhaust.flame.light);
    bargeLights.update(booster.visible ? state.altitude : Infinity);
    hud.update(state, velocity.z, Math.hypot(velocity.x, velocity.y));
    controls.update();

    // fin : le spectacle recommence après un temps de noir ; l'explorateur enchaîne le vol suivant
    if (playback.finished && (mode === "show" || (mode === "explore" && controls.chain))) {
      endedFor += dt;
      if (endedFor > (mode === "show" ? LOOP_DELAY : CHAIN_DELAY)) {
        endedFor = -Infinity; // une seule fois
        if (mode === "show") startShow();
        else picker.step(1);
      }
    }
    renderer.render(time);
  };

  if (recorder) {
    document.body.classList.add("record-mode");
    const api = {
      fps: recorder.fps,
      duration: teaser.duration,
      step: () => recorder.step((dt, time) => frame(dt, dt, time)),
      finish: (seconds: number, fadeOut: number) => recorder.finish(seconds, fadeOut),
      chunk: (start: number, length: number) => recorder.chunk(start, length),
    };
    (window as unknown as { demoRecord: typeof api }).demoRecord = api;
    return;
  }

  renderer.gl.setAnimationLoop((time) => {
    timer.update(time);
    const dt = Math.min(timer.getDelta(), 0.1);
    // pendant que la musique joue, le temps avance sur l'horloge audio : image et musique restent calées
    const audioNow = sound.ctx.currentTime;
    const clockDt = music?.playing ? Math.min(0.1, Math.max(0, audioNow - lastAudio)) : dt;
    lastAudio = audioNow;
    frame(dt, clockDt);
  });
}

const _v = new Vector3();
const _a = new Vector3();
const _b = new Vector3();
const _c = new Vector3();

main().catch((error: unknown) => {
  console.error(error);
  document.body.insertAdjacentHTML("beforeend", `<div class="loading error">Impossible de charger la démo : ${String(error)}</div>`);
});

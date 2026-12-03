"""Enregistrer des vols pour la démo 3D (demo/) : l'environnement du contrat, tel quel.

    uv run python demo/export/export_flights.py players/mathis/models/ppo-grouped-phase2.zip \\
        --phase 2 --seeds 10000 10001 10002 --out demo/web/public/flights

La physique reste celle de MuJoCo et la politique celle du modèle entraîné : on ne fait qu'écouter
la simulation. Chaque vol devient un JSON échantillonné à 100 Hz (tous les 5 sous-pas de 2 ms) :
pose de la fusée et de la barge, jambes (amortisseurs), poussée, tuyère, RCS, carburant, issue.
Repère MuJoCo (z vers le haut) ; les quaternions sont (w, x, y, z). Le visualiseur fait la conversion.
"""

import argparse
import json
import math
from pathlib import Path

import mujoco
import numpy as np

import rocket_mathis.env.landing_env as landing_env
from rocket_mathis.env import RocketLandingEnv
from rocket_mathis.env.config import add_config_args, config_from_args
from rocket_mathis.evaluation.evaluate import EVAL_SEEDS
from rocket_mathis.evaluation.policies import make_policy, policy_config
from rocket_mathis.sim.engine import GIMBAL_MAX, T_MAX

SUBSTEPS_PER_SAMPLE = 5  # 5 × 2 ms = 100 Hz


class _Recorder:
    """Se substitue au module mujoco dans landing_env : chaque mj_step passe sous-pas par sous-pas,
    et un échantillon est pris tous les SUBSTEPS_PER_SAMPLE sous-pas. Résultat identique (même
    intégrateur, mêmes sous-pas), seul le découpage des appels change."""

    def __init__(self, env: RocketLandingEnv):
        self.env, self.samples, self._count = env, [], 0
        m = env.model
        self.legs = [m.jnt_qposadr[m.joint(f"amortisseur_{i}").id] for i in range(1, 5)]
        self.barge = m.body("barge").id

    def __getattr__(self, name):
        return getattr(mujoco, name)

    def mj_step(self, model, data, nstep: int = 1):
        for _ in range(nstep):
            mujoco.mj_step(model, data)
            self._count += 1
            if self._count % SUBSTEPS_PER_SAMPLE == 0:
                self.sample()

    def sample(self):
        env, d = self.env, self.env.data
        ctrl = env.engine.ctrl
        thrust = float(np.linalg.norm(ctrl[:3]))
        u = ctrl[:3] / thrust if thrust > 0 else np.array([0.0, 0.0, 1.0])
        # tuyère : u = Rx(gx)·Ry(gy)·e_z → gy = asin(u_x), gx = atan2(−u_y, u_z)
        gx, gy = math.atan2(-u[1], u[2]), math.asin(float(np.clip(u[0], -1, 1)))
        rcs = ctrl[3:] / np.array(env.config.rcs_torque) if env.config.has_rcs else np.zeros(3)
        r = lambda v, n=4: [round(float(x), n) for x in v]  # noqa: E731
        self.samples.append(
            [
                round(float(d.time), 3),
                *r(d.qpos[0:3]),  # fusée : origine au milieu du réservoir
                *r(d.qpos[3:7], 5),
                *r(d.xpos[self.barge]),
                *r(d.xquat[self.barge], 5),
                *r(d.qpos[self.legs]),  # amortisseurs : 0 détendu, −0,3 m comprimé
                round(thrust / T_MAX, 4),
                round(gx / GIMBAL_MAX, 4),
                round(gy / GIMBAL_MAX, 4),
                *r(np.clip(rcs, -1, 1), 3),
                round(float(env.fuel), 2),
            ]
        )


FIELDS = [
    "t", "x", "y", "z", "qw", "qx", "qy", "qz",
    "bx", "by", "bz", "bqw", "bqx", "bqy", "bqz",
    "leg1", "leg2", "leg3", "leg4",
    "throttle", "gimbal_x", "gimbal_y", "rcs_x", "rcs_y", "rcs_z", "fuel",
]  # fmt: skip


def fly(env: RocketLandingEnv, policy, seed: int) -> dict:
    recorder = _Recorder(env)
    landing_env.mujoco = recorder
    try:
        obs, _ = env.reset(seed=seed)
        recorder.sample()  # état de départ
        done, info = False, {}
        while not done:
            obs, _, terminated, truncated, info = env.step(policy(obs))
            done = terminated or truncated
    finally:
        landing_env.mujoco = mujoco
    keep = ("outcome", "distance_to_center", "fuel_remaining", "ignitions", "impact_speed", "impact_tilt_deg")
    return {
        "seed": seed,
        "phase": env.config.phase,
        "rate": 1 / (SUBSTEPS_PER_SAMPLE * env.model.opt.timestep),
        "fields": FIELDS,
        "result": {k: (round(v, 3) if isinstance(v, float) else v) for k, v in info.items() if k in keep},
        "samples": recorder.samples,
    }


def main():
    parser = argparse.ArgumentParser(description="Enregistrer des vols pour la démo 3D")
    parser.add_argument("policy", help="chemin du .zip SB3, « pd » ou « burn »")
    add_config_args(parser)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(EVAL_SEEDS)[:10])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--name", default=None, help="préfixe des fichiers (défaut : phase<N>)")
    args = parser.parse_args()

    config = policy_config(args.policy, config_from_args(args))  # un modèle garde son observation
    env = RocketLandingEnv(config)
    args.out.mkdir(parents=True, exist_ok=True)
    prefix = args.name or f"phase{config.phase}"
    index_path = args.out / "index.json"
    index = json.loads(index_path.read_text()) if index_path.exists() else []
    index = [e for e in index if not e["file"].startswith(prefix + "-")]
    for seed in args.seeds:
        policy = make_policy(args.policy, env.config)  # les PD gardent un état : une par vol
        flight = fly(env, policy, seed)
        flight["policy"] = Path(args.policy).stem
        name = f"{prefix}-{seed}.json"
        (args.out / name).write_text(json.dumps(flight, separators=(",", ":")))
        index.append(
            {
                "file": name,
                "seed": seed,
                "phase": config.phase,
                "policy": flight["policy"],
                **flight["result"],
            }
        )
        print(f"{name}: {flight['result'].get('outcome')} ({len(flight['samples'])} échantillons)")
    index.sort(key=lambda e: e["file"])
    index_path.write_text(json.dumps(index, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()

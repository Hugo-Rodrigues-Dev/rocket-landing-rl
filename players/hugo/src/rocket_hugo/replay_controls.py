"""Panneau à la souris pour les relectures MuJoCo, sans dépendance supplémentaire."""

import tkinter as tk
from tkinter import ttk


# Présente un curseur discret : chaque cran correspond à un réseau sauvegardé.
class ReplayControls:
    # Construit le panneau et publie ses actions dans la même file que le clavier MuJoCo.
    def __init__(self, phase, stages, stage, seed, publish, direct_paths):
        self.stages, self.stage, self.publish = stages, stage, publish
        self.root = tk.Tk()
        self.root.title(f"Rejeu Hugo · Phase {phase}")
        self.root.resizable(False, False)
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.attributes("-topmost", True)

        content = ttk.Frame(self.root, padding=12)
        content.grid()
        self.seed_text = tk.StringVar(master=self.root, value=f"Départ {seed}")
        self.stage_text = tk.StringVar(master=self.root, value=self._stage_label())
        ttk.Label(content, textvariable=self.seed_text).grid(row=0, column=0, sticky="w")
        ttk.Button(content, text="Changer de départ", command=lambda: publish(ord("D"))).grid(row=0, column=1)
        ttk.Label(content, textvariable=self.stage_text).grid(
            row=1, column=0, columnspan=2, sticky="w", pady=4
        )

        self.slider = tk.Scale(
            content,
            from_=0,
            to=max(len(stages) - 1, 1),
            orient="horizontal",
            resolution=1,
            showvalue=False,
            length=285,
            command=self._select,
        )
        self.slider.grid(row=2, column=0, columnspan=2, sticky="ew")
        self.slider.set(stages.index(stage) if stage is not None else 0)
        if len(stages) < 2:
            self.slider.configure(state="disabled")

        ttk.Button(content, text="Lecture / pause", command=lambda: publish(ord("P"))).grid(row=3, column=0)
        ttk.Button(content, text="Autre phase", command=lambda: publish(ord("F"))).grid(row=3, column=1)
        if phase == 0:
            # Partage les raccourcis de MuJoCo pour redémarrer sur le même départ.
            for column, (label, mode, key) in enumerate(
                (("PPO sans pilote", "ppo-direct", "4"), ("SAC sans pilote", "sac-direct", "5"))
            ):
                button = ttk.Button(content, text=label, command=lambda key=key: publish(ord(key)))
                button.grid(row=4, column=column, pady=(6, 0))
                if mode not in direct_paths:
                    button.state(["disabled"])
        self.root.bind("<KeyPress>", self._on_key)
        self.root.update_idletasks()
        x = max(0, self.root.winfo_screenwidth() - self.root.winfo_reqwidth() - 36)
        y = max(0, self.root.winfo_screenheight() - self.root.winfo_reqheight() - 100)
        self.root.geometry(f"+{x}+{y}")

    # Met à jour le pion et le libellé si la fenêtre 3D reçoit V/B ou D.
    def sync(self, stage, seed):
        if self.root is None:
            return
        if stage != self.stage:
            self.stage = stage
            self.stage_text.set(self._stage_label())
            if stage is not None:
                self.slider.set(self.stages.index(stage))
        label = f"Départ {seed}"
        if label != self.seed_text.get():
            self.seed_text.set(label)
        self.root.update()

    # Ferme seulement le panneau ; la fenêtre 3D peut continuer au clavier.
    def close(self):
        if self.root is not None:
            root, self.root = self.root, None
            root.destroy()

    # Indique le budget réel de la version, plutôt que l'indice du curseur.
    def _stage_label(self):
        if self.stage is None:
            return "PPO / SAC · modèles indisponibles"
        return f"PPO / SAC · {self.stage:,} décisions apprises".replace(",", " ")

    # Envoie la version au visualiseur lorsqu'on pointe vers un autre cran du curseur.
    def _select(self, value):
        index = int(float(value))
        if self.root is not None and 0 <= index < len(self.stages):
            stage = self.stages[index]
            if stage != self.stage:
                self.publish(("training", stage))

    # Les raccourcis de rejeu fonctionnent aussi quand le panneau a le focus.
    def _on_key(self, event):
        if event.keysym.upper() in {"1", "2", "3", "4", "5", "D", "F", "P", "N", "R", "V", "B"}:
            self.publish(ord(event.keysym.upper()))

"""Run the unchanged official PPO script, adding complete-episode CSV logging.

The wrapper only observes transitions and writes metrics. Policy, reward,
actions, optimizer, resets, and PPO updates remain in the official script.
"""
import csv
import hashlib
import os
from pathlib import Path
import runpy

import torch
import mani_skill.vector.wrappers.gymnasium as vector_module

OriginalVectorEnv = vector_module.ManiSkillVectorEnv


class LoggedVectorEnv(OriginalVectorEnv):
    instances = 0
    training_steps = 0

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.phase = "train" if LoggedVectorEnv.instances == 0 else "eval"
        LoggedVectorEnv.instances += 1
        self.first_success = torch.full((self.num_envs,), -1, device=self.device, dtype=torch.int64)
        self.local_steps = torch.zeros(self.num_envs, device=self.device, dtype=torch.int64)
        self.episode_index = 0
        self.csv_file = None
        self.bank = None
        self.bank_sha256 = ""
        if self.phase == "eval" and os.environ.get("BASELINE_STATE_BANK"):
            path = Path(os.environ["BASELINE_STATE_BANK"])
            self.bank_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
            self.bank = torch.load(path, map_location=self.device, weights_only=True)
            assert self.bank["obs"].shape[0] == self.num_envs
        if self.phase == "eval" or not os.environ.get("BASELINE_EVALUATE_ONLY"):
            self.csv_file = open(os.environ["BASELINE_EPISODES_CSV"], "a", buffering=1)
            self.csv_writer = csv.DictWriter(self.csv_file, fieldnames=[
                "training_seed", "phase", "checkpoint_step", "episode_index", "env_index",
                "episode_len", "success_once", "success_at_end", "return", "steps_to_first_success", "bank_sha256",
            ])
            if self.csv_file.tell() == 0:
                self.csv_writer.writeheader()

    def reset(self, **kwargs):
        if getattr(self, "bank", None) is not None:
            options = dict(kwargs.get("options") or {})
            if "env_idx" in options:
                assert len(options["env_idx"]) == self.num_envs, "Evaluation must reset every environment"
            options["reset_to_env_states"] = {"env_states": self.bank["env_states"]}
            kwargs["options"] = options
        result = super().reset(**kwargs)
        if getattr(self, "bank", None) is not None:
            difference = (result[0] - self.bank["obs"]).abs().max().item()
            assert difference < 1e-5, f"Restored observation differs from fixed bank: {difference}"
        if hasattr(self, "first_success"):
            indices = (kwargs.get("options") or {}).get("env_idx", slice(None))
            self.first_success[indices] = -1
            self.local_steps[indices] = 0
        return result

    def step(self, actions):
        old_first = self.first_success.clone()
        elapsed = self.local_steps + 1
        if self.phase == "train" and not os.environ.get("BASELINE_EVALUATE_ONLY"):
            LoggedVectorEnv.training_steps += self.num_envs
        result = super().step(actions)
        infos = result[-1]
        end_info = infos.get("final_info", infos)
        success = end_info.get("success", torch.zeros_like(old_first, dtype=torch.bool))
        first = torch.where((old_first < 0) & success, elapsed, old_first)
        self.first_success = first
        self.local_steps = elapsed
        if "final_info" in infos:
            mask = infos["_final_info"]
            metrics = infos["final_info"]["episode"]
            indices = mask.nonzero(as_tuple=False).flatten().cpu().tolist()
            # Transfer metrics once per completed vector batch, never once per training step.
            metric_values = {k: v.detach().cpu().tolist() for k, v in metrics.items()}
            first_values = first.detach().cpu().tolist()
            checkpoint_step = int(os.environ.get("BASELINE_CHECKPOINT_STEP", LoggedVectorEnv.training_steps))
            if self.csv_file is not None:
                for index in indices:
                    self.csv_writer.writerow({
                        "training_seed": int(os.environ["BASELINE_TRAINING_SEED"]),
                        "phase": self.phase,
                        "checkpoint_step": checkpoint_step,
                        "episode_index": self.episode_index,
                        "env_index": index,
                        "episode_len": int(metric_values["episode_len"][index]),
                        "success_once": int(metric_values["success_once"][index]),
                        "success_at_end": (int(metric_values["success_at_end"][index])
                                           if "success_at_end" in metric_values else ""),
                        "return": float(metric_values["return"][index]),
                        "steps_to_first_success": (first_values[index] if first_values[index] >= 0 else ""),
                        "bank_sha256": self.bank_sha256,
                    })
                    self.episode_index += 1
                self.csv_file.flush()
            self.first_success[mask] = -1
            self.local_steps[mask] = 0
        return result

    def close(self):
        if self.csv_file is not None:
            self.csv_file.close()
            self.csv_file = None
        return super().close()


vector_module.ManiSkillVectorEnv = LoggedVectorEnv
project = Path(os.environ["MS_PROJECT_DIR"])
runpy.run_path(str(project / "ManiSkill/examples/baselines/ppo/ppo.py"), run_name="__main__")

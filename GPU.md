# Simulation replay on Linux and a CUDA GPU

The recorded environment used Ubuntu 22.04, Python 3.11.18, PyTorch 2.8.0+cu128, SAPIEN 3.0.3, ManiSkill 3.0.1 and RTX 5090. PhysX CUDA and the renderer need a working NVIDIA driver and Vulkan graphics support. An individual job uses one GPU. CPU rebuilding of all final numeric tables and plots is the verified path in this distribution. The commands below wrap the archived simulator code for a separate fresh run. We checked generated commands and inputs on the packaging machine; no new GPU training or simulation was performed during packaging.

## Install in a fresh Linux workspace

Start in this repository in a shell with Conda. Install the checked-out package so its import and the official PPO script resolve to the same commit. A source checkout plus package installation requires network access. The recorded pip freeze is in `config/gpu-pip-freeze.txt`; `gpu-install.txt` retains the pip pins with the build-time local reference for conda's packaging removed. The editable ManiSkill checkout is installed in its own step.

```sh
export GPU_WORK="$PWD/gpu-work"
mkdir -p "$GPU_WORK"
git clone --branch v3.0.1 --depth 1 https://github.com/mani-skill/ManiSkill.git "$GPU_WORK/ManiSkill"
git -C "$GPU_WORK/ManiSkill" rev-parse HEAD
conda create -y -p "$GPU_WORK/env" --file config/conda-linux-64.explicit.txt
conda activate "$GPU_WORK/env"
python -m pip install -r config/gpu-install.txt --extra-index-url https://download.pytorch.org/whl/cu128
python -m pip install --no-deps -e "$GPU_WORK/ManiSkill"
python -m pip check
nvidia-smi
export CUDA_VISIBLE_DEVICES=0
```

The expected commit is `a4a4f9272ad64b1564035874b605ceb687b63ed8`. Choose the GPU allocated to the job. The original shared server needed additional NVIDIA userspace Vulkan libraries for its installed driver; the original setup scripts, matching driver checksums and activation record are in `outputs/ppo-baseline-20261031/environment_metadata/` in the companion archive. Its `install_graphics.sh` and `activate.sh` refer to the original machine. On that same machine its existing environment can be used; on another host configure Vulkan for that host's installed driver.

## Train one seed or all three

The shell loop below schedules nine fresh training jobs in sequence. Each is a complete 1M-step run; the paired policy initializations for M and A are included in the repository. The learner writes checkpoints and TensorBoard events under `$GPU_WORK/runs/<run-name>/`. The wrapper stores episode logs and diagnostics in the specified output folder.

```sh
for arm in B M A; do
  for seed in 0 1 2; do
    python simulate.py train --arm "$arm" --seed "$seed" --workdir "$GPU_WORK" \
      --out "$GPU_WORK/logs/replay_${arm}_s${seed}"
  done
done
```

Training uses the official stock PushCube-v1 for B. M and A replace only the training environment's cube material distribution and start with the archived same-seed untrained B weights and a new optimizer. The fixed logging wrapper runs the pinned official PPO. The sampling distribution stays attached to 200 environments across resets. With 20 rollout steps and 250 iterations this gives 1M environmental transitions per seed. See `config/*_protocol.portable.json` for scopes, checkpoints, hyperparameters and controls. The originally prescribed 0–900k scheduled development checks run during training; the 1M checkpoint is measured separately in a stock nominal complete evaluation. For a newly trained model, use its actual checkpoint path:

```sh
python simulate.py evaluate-dev --stock --arm M --seed 0 --k 1 \
  --checkpoint "$GPU_WORK/runs/replay_M_s0/final_ckpt.pt" --workdir "$GPU_WORK" \
  --out "$GPU_WORK/cells/replay_dev_stock_M_s0"
```

## Evaluate checkpoints

All evaluation jobs run 100 fixed initial states for 50 steps. The default model is one of the nine archived final policies. The launcher validates its SHA-256. A complete replay of the originally reported 45 final cells (225,000 control steps) follows:

```sh
for arm in B M A; do
  for seed in 0 1 2; do
    for k in 0.5 0.75 1 1.25 1.5; do
      python simulate.py evaluate-final --arm "$arm" --seed "$seed" --k "$k" \
        --workdir "$GPU_WORK" --out "$GPU_WORK/cells/final_${arm}_s${seed}_k${k}"
    done
  done
done
```

Use `evaluate-dev` with the same arguments to re-evaluate a policy on development bank 20000. `evaluate-final` uses the archived bank 40000 and its original evaluator. `--checkpoint` accepts the final weights from a new training replica. Freshly scored results must identify that replay; retain the archived observations when reporting the original experiment. To inspect any command without running a GPU job, append `--dry-run`.

## Physics checks

The original probes launch the cube with matched positions and velocities. They verify the material intervention in forward and reversed condition order.

```sh
python simulation/friction/material_probe.py --output-dir "$GPU_WORK/probe-forward"
python simulation/friction/material_probe.py --reverse-condition-order --output-dir "$GPU_WORK/probe-reverse"
python simulation/friction/validate_physics.py --probe-dir "$GPU_WORK/probe-forward" \
  --reverse-dir "$GPU_WORK/probe-reverse" --output "$GPU_WORK/probe_validation.json"
```

The frozen original launchers, engineering aborts, raw step logs, TensorBoard and full-trajectory validation are in the companion archive. The computational package here includes all records needed to run the CPU report rebuild, and frozen initial/final models and state banks for GPU replay. A full rerun may vary on different CUDA/PhysX versions or GPU models.

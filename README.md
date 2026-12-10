# RESPA-WM

RESPA-WM is an action-conditioned visual world model for goal-conditioned planning. A global predictor updates all visual patches once. A learned patch selector routes a subset through multiple local dynamics substeps, then the model adds the resulting residuals to the global prediction.

![Closed-loop examples for Wall and Rope](assets/closed-loop.png)

Selected closed-loop examples at model steps 5, 10, and 15. [Fast-token visualization](assets/fast-tokens.png).

## Installation

Use the [DINO-WM setup instructions](https://github.com/gaoyuezhou/dino_wm#installation) for PyTorch, MuJoCo and the optional PyFleX bindings. Rope and Granular require the bindings. The evaluation adapters were developed with Python 3.10 and PyTorch 2.6. See `environment.yaml` for the inherited DINO-WM environment and `ddpwm_eval/requirements.txt` for the additional planning stack.

Download the [DINO-WM datasets](https://osf.io/bmw48/) and set `DATASET_DIR` to the absolute path containing `point_maze`, `pusht_noise`, `wall_single` and `deformable`. When using PyFleX, export the compiled binding and SDL library paths as described upstream.

## Checkpoints

Download `respa-wm-checkpoints.tar` from [GitHub Releases](https://github.com/bluedog-1/RESPA-WM/releases) and extract it in the repository root. It contains `checkpoints/outputs/respa_<task>/hydra.yaml` and `checkpoints/outputs/respa_<task>/checkpoints/model_latest.pth`. Each file retains the original checkpoint bytes from the selected epoch. [Checkpoint manifest and SHA-256](checkpoint_manifest.json).

| Task | Epoch | Learning rate | History frames |
| --- | ---: | --- | ---: |
| PointMaze | 2 | 5e-4 | 3 |
| Push-T | 7 | 5e-4 → 2e-4 after Ep 5 | 3 |
| Wall | 53 | 5e-4 | 1 |
| Rope | 91 | 5e-4 | 1 |
| Granular | 26 | 5e-4 | 1 |

## Train

The training entry point is `train.py` and the compact predictor configuration is `conf/predictor/respa_v2_small.yaml`. For example, the Granular H=1 training configuration is:

```bash
export WANDB_MODE=disabled
export TRAIN_BF16=1 PLAN_BF16=0
python train.py env=deformable_env env.kwargs.object_name=granular \
  env.dataset.object_name=granular predictor=respa_v2_small frameskip=1 \
  num_hist=1 num_pred=1 has_decoder=false model.train_decoder=false \
  training.seed=0 training.epochs=30 training.batch_size=16 \
  training.predictor_lr=5e-4 training.action_encoder_lr=5e-4 \
  training.save_every_x_epoch=1 plan_settings.plan_cfg_path=null
```

The released Push-T checkpoint uses the logged learning-rate switch after Ep 5. Rope Ep 91 comes from a continuation of the H=1 run. The packaged Hydra files record the model settings for loading. Training environment and hardware can affect retraining and simulator outcomes.

## Evaluate

Run PointMaze from the repository root. The four commands inside the subshell use the DDP-WM planning stack with RESPA as the dynamics model.

```bash
export WANDB_MODE=disabled
ckpts="$PWD/checkpoints"
python plan.py --config-name plan_point_maze.yaml \
  "ckpt_base_path=$ckpts" model_name=respa_point_maze \
  n_plot_samples=0 planner.max_iter=6 planner.sub_planner.eval_every=10

(
  cd ddpwm_eval
  python eval_respa.py --config-name plan_pusht.yaml \
    "ckpt_base_path=$ckpts" planner.sub_planner.use_cost_mask=false
  python eval_respa.py --config-name plan_wall.yaml \
    "ckpt_base_path=$ckpts" planner.sub_planner.use_cost_mask=false
  python evaluate_deformable.py --config-name plan_rope.yaml \
    "ckpt_base_path=$ckpts" goal_source=dset +allow_dset=true \
    planner.sub_planner.use_cost_mask=false
  python evaluate_deformable.py --config-name plan_granular.yaml \
    "ckpt_base_path=$ckpts" goal_source=dset +allow_dset=true \
    planner.sub_planner.use_cost_mask=false
)
```

For the masked Push-T, Wall, and Granular conditions, set `planner.sub_planner.use_cost_mask=true`. Rope and Granular report the lowest batch-mean Chamfer distance across the three MPC rounds. The Rope main-table result averages five independent executions with the same planning seed of 99. The continuous simulator advances each execution from its last state.

## Acknowledgements

The training code and PointMaze planning build on [DINO-WM](https://github.com/gaoyuezhou/dino_wm). The planning adapters in `ddpwm_eval/` build on [DDP-WM](https://github.com/HCPLab-SYSU/DDP-WM). Upstream notices are included alongside the respective source files.

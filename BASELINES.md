# DINO-WM and DDP-WM baseline reproduction

Download the [baseline evaluation source archive](https://github.com/bluedog-1/RESPA-WM/releases/download/v0.1.0/baseline-evaluation-source-mpc3.tar.gz), [DINO-WM weights](https://github.com/bluedog-1/RESPA-WM/releases/download/v0.1.0/dino-wm-baseline-checkpoints.tar), and [DDP-WM weights](https://github.com/bluedog-1/RESPA-WM/releases/download/v0.1.0/ddp-wm-baseline-checkpoints.tar) from the private release. The [manifest](baseline-checkpoint-manifest.json) lists the SHA-256 for each of the ten checkpoint files. The archives preserve the weights used in the main table and include portable Hydra configs.

- DINO-WM PointMaze, Push-T, and Wall use the original authors' published weights (Ep 10, 2, and 65, respectively). DINO-WM Rope and Granular use the DDP-WM authors' H=1 retrained ViT weights (Ep 100). [DINO-WM checkpoints](https://github.com/gaoyuezhou/dino_wm#pre-trained-model-checkpoints) · [DDP-WM weight release](https://huggingface.co/yinkx3/ddp-wm)
- DDP-WM uses the published weights for all five tasks. The source archive includes the DDP-WM planner and our continuous PyFleX execution code for Rope and Granular. [DDP-WM code](https://github.com/HCPLab-SYSU/DDP-WM)
- Both source trees retain their upstream license notices. Use a CUDA GPU for DDP-WM. Set `DATASET_DIR` and the MuJoCo and PyFleX library paths as in the [main README](README.md). Set `WANDB_MODE=disabled` for local logging.

The DINO-WM source bundle is based on [DINO-WM 0a9492f](https://github.com/gaoyuezhou/dino_wm/tree/0a9492fa12044b852ae9e001cc74604b79c8bb0c). The DDP-WM planning and model files match [DDP-WM a351ece](https://github.com/HCPLab-SYSU/DDP-WM/tree/a351ece7b4356abefdfa2140ade4a1ad66240e3d). The original benchmark host used the PyFleX bindings from [AdaptiGraph 9f002ab](https://github.com/Boey-li/AdaptiGraph/tree/9f002ab35b08727d5de9b220d48b43e52e126eaa), with the EGL device enumeration limit raised from 10 to 32 in `PyFleX/bindings/opengl/shadersGL.cpp`.

## Unpack

```bash
tar -xf baseline-evaluation-source-mpc3.tar.gz
tar -xf dino-wm-baseline-checkpoints.tar
tar -xf ddp-wm-baseline-checkpoints.tar
export BASELINE_CKPTS="$PWD/checkpoints"
ln -s point_maze "$BASELINE_CKPTS/outputs/dinowm_point_maze"
ln -s pusht "$BASELINE_CKPTS/outputs/dinowm_pusht"
ln -s wall_single "$BASELINE_CKPTS/outputs/dinowm_wall"
```

## PointMaze, Push-T, and Wall

Run the following from `baseline-code/DINO-WM`. Use the no-mask DINO-WM planner with 50 tasks and up to three MPC rounds. In the historical Wall log, DINO-WM reached 90% after round 3 and 92% after round 6.

```bash
python plan.py --config-name plan_point_maze.yaml ckpt_base_path="$BASELINE_CKPTS" model_name=point_maze model_epoch=latest n_plot_samples=0 planner.max_iter=3 planner.sub_planner.eval_every=10
python plan.py --config-name plan_pusht.yaml ckpt_base_path="$BASELINE_CKPTS" model_name=pusht model_epoch=latest n_plot_samples=0 planner.max_iter=3 planner.sub_planner.eval_every=30
python plan.py --config-name plan_wall.yaml ckpt_base_path="$BASELINE_CKPTS" model_name=wall_single model_epoch=latest n_plot_samples=0 planner.max_iter=3 planner.sub_planner.eval_every=10
```

For DDP-WM, run the following from `baseline-code/DDP-WM`. The main table uses 50 tasks and up to three rounds. Substitute `true` for `false` for the masked conditions. The rigid-body metric is `final_eval/success_rate`.

```bash
for task in point_maze pusht wall; do
  python plan.py --config-name "plan_$task.yaml" ckpt_base_path="$BASELINE_CKPTS" planner.sub_planner.use_cost_mask=false
done
```

## Rope and Granular

From `baseline-code/DDP-WM`, run the same continuous evaluation entry point for both baselines. The Rope and Granular configs default to `goal_source=dset` and generate tasks from the validation dataset. The commands below use these defaults. Rope repeats each model five times at seed 99. Granular runs once per model and mask setting. `+baseline=dino` selects the retrained DINO-WM checkpoint. The default selects the published DDP-WM checkpoint.

```bash
for model in dino ddp; do
  for repeat in 1 2 3 4 5; do
    python evaluate_flex.py --config-name plan_rope.yaml ckpt_base_path="$BASELINE_CKPTS" "hydra.run.dir=plan_outputs/rope-$model-$repeat" +baseline="$model" seed=99 n_evals=10 planner.max_iter=3 planner.sub_planner.opt_steps=10 planner.sub_planner.use_cost_mask=false
  done
  for mask in false true; do
    python evaluate_flex.py --config-name plan_granular.yaml ckpt_base_path="$BASELINE_CKPTS" "hydra.run.dir=plan_outputs/granular-$model-$mask" +baseline="$model" seed=99 n_evals=10 planner.max_iter=3 planner.sub_planner.opt_steps=30 planner.sub_planner.use_cost_mask="$mask"
  done
done
```

For each run, read `mpc/mean_chamfer_distance` for the three rounds in `logs.json` and take the minimum. For Rope, report the mean and sample standard deviation across five same-seed runs. PyFleX can still produce run-to-run variation.

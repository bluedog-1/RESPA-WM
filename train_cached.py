"""
Fast Full-Scale Trainer using Pre-Cached DINOv2 Patch Embeddings (100% checkpoint-compatible).

Trains VWorldModel (with either ViTPredictor or RESPAPredictor) directly on pre-cached
fp16 DINOv2 patch embeddings (196 x 384) via zero-copy np.memmap, achieving 12-20x speedup
while producing standard dino_wm checkpoints (`hydra.yaml` + `checkpoints/model_{epoch}.pth`)
that load directly in `plan.py` and `eval_respa_benchmark.py`.
"""

import argparse
import json
import os
import pickle
import queue
import threading
import time
from pathlib import Path

import hydra
import numpy as np
import torch
from einops import rearrange, repeat
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from datasets.pusht_dset import ACTION_MEAN, ACTION_STD, PROPRIO_MEAN, PROPRIO_STD
from models.dino import DinoV2Encoder
from models.proprio import ProprioceptiveEmbedding
from models.respa_predictor import RESPAPredictor
from models.visual_world_model import VWorldModel
from models.vit import ViTPredictor
from utils import seed


class ChunkedCachedPushTLoader:
    """
    High-throughput sequential-block buffered loader for 328 GB memmap DINOv2 cache.

    Avoids HDD random-seek thrashing by sequentially reading blocks of `block_eps`
    contiguous episodes (~3-4 GB) into RAM, extracting all valid slices from the block,
    and shuffling them in-memory before yielding GPU-ready batches.
    """

    def __init__(
        self,
        data_dir: str,
        cache_dir: str,
        split: str,
        batch_size: int = 32,
        num_hist: int = 3,
        num_pred: int = 1,
        frameskip: int = 5,
        block_eps: int = 256,
        prefetch_blocks: int = 3,
        shuffle: bool = True,
        action_scale: float = 100.0,
        seed_val: int = 0,
    ):
        self.split_dir = Path(data_dir) / split
        self.cache_split_dir = Path(cache_dir) / split
        self.batch_size = batch_size
        self.num_frames = num_hist + num_pred
        self.frameskip = frameskip
        self.block_eps = block_eps
        self.prefetch_blocks = max(1, prefetch_blocks)
        self.shuffle = shuffle
        self.seed_val = seed_val

        states = torch.load(self.split_dir / "states.pth", weights_only=False).float()
        actions = torch.load(self.split_dir / "rel_actions.pth", weights_only=False).float() / action_scale
        velocities = torch.load(self.split_dir / "velocities.pth", weights_only=False).float()
        with open(self.split_dir / "seq_lengths.pkl", "rb") as f:
            seq_lengths = pickle.load(f)

        n = len(states)
        proprios = torch.cat([states[:n, :, :2], velocities[:n]], dim=-1)
        self.actions = ((actions[:n] - ACTION_MEAN) / ACTION_STD).numpy().astype(np.float32)
        self.proprios = ((proprios - PROPRIO_MEAN) / PROPRIO_STD).numpy().astype(np.float32)
        self.seq_lengths = [int(seq_lengths[i]) for i in range(n)]

        meta_files = sorted(self.cache_split_dir.glob("shard_*_meta.pkl"))
        assert len(meta_files) > 0, f"No cache shards found in {self.cache_split_dir}"

        # Build contiguous episode blocks inside each shard so every read is 100% sequential
        self.blocks = []  # list of (bin_path, shape, [(ep_idx, offset, length), ...])
        self.total_slices = 0
        win = self.num_frames * self.frameskip
        for mf in meta_files:
            with open(mf, "rb") as f:
                meta = pickle.load(f)
            bin_path = str(self.cache_split_dir / f"shard_{meta['shard_id']}_feats.fp16.bin")
            sh = meta["shape"]
            eps = list(zip(meta["ep_indices"], meta["ep_offsets"], meta["ep_lengths"]))
            for b0 in range(0, len(eps), block_eps):
                chunk = eps[b0 : b0 + block_eps]
                self.blocks.append((bin_path, sh, chunk))
                for _, _, L in chunk:
                    if L >= win:
                        self.total_slices += L - win + 1

    def __len__(self):
        return self.total_slices // self.batch_size

    def iter_epoch(self, epoch: int):
        rng = np.random.default_rng(self.seed_val + epoch * 1009)
        block_order = np.arange(len(self.blocks))
        if self.shuffle:
            rng.shuffle(block_order)

        win = self.num_frames * self.frameskip
        f_offsets = np.arange(self.num_frames, dtype=np.int64) * self.frameskip
        a_offsets = np.arange(win, dtype=np.int32)

        # Background producer prefetches up to `prefetch_blocks` contiguous blocks into RAM
        q: queue.Queue = queue.Queue(maxsize=self.prefetch_blocks)
        stop_event = threading.Event()
        sentinel = object()

        def producer():
            try:
                for b_idx in block_order:
                    if stop_event.is_set():
                        break
                    bin_path, sh, chunk = self.blocks[int(b_idx)]
                    first_off = chunk[0][1]
                    last_end = chunk[-1][1] + chunk[-1][2]
                    n_frames = last_end - first_off
                    frame_bytes = 196 * 384 * 2  # float16
                    # Direct sequential read() releases Python GIL and leverages Linux page cache
                    with open(bin_path, "rb") as fb:
                        fb.seek(first_off * frame_bytes)
                        raw = fb.read(n_frames * frame_bytes)
                    block_feats = np.frombuffer(raw, dtype=np.float16).reshape(n_frames, 196, 384)
                    q.put((chunk, first_off, block_feats))
            except Exception as e:
                q.put(e)
            finally:
                q.put(sentinel)

        t_prod = threading.Thread(target=producer, daemon=True)
        t_prod.start()

        try:
            while True:
                item = q.get()
                if item is sentinel:
                    break
                if isinstance(item, Exception):
                    raise item
                chunk, first_off, block_feats = item

                # Build all slice pointers inside this block
                ep_ids = []
                local_starts = []
                ep_starts = []
                for ep_i, off, L in chunk:
                    if L >= win:
                        n_s = L - win + 1
                        ep_ids.append(np.full(n_s, ep_i, dtype=np.int32))
                        ep_starts.append(np.arange(n_s, dtype=np.int32))
                        local_starts.append(np.arange(n_s, dtype=np.int64) + (off - first_off))

                if not ep_ids:
                    del block_feats
                    continue
                ep_ids = np.concatenate(ep_ids)
                ep_starts = np.concatenate(ep_starts)
                local_starts = np.concatenate(local_starts)

                order = np.arange(len(ep_ids))
                if self.shuffle:
                    rng.shuffle(order)

                n_full = (len(order) // self.batch_size) * self.batch_size
                for i0 in range(0, n_full, self.batch_size):
                    sel = order[i0 : i0 + self.batch_size]
                    b_ep = ep_ids[sel]
                    b_es = ep_starts[sel]
                    b_ls = local_starts[sel]

                    vis_idx = b_ls[:, None] + f_offsets[None, :]
                    vis_np = block_feats[vis_idx]

                    p_idx = b_es[:, None] + f_offsets[None, :]
                    prop_np = self.proprios[b_ep[:, None], p_idx]

                    a_idx = b_es[:, None] + a_offsets[None, :]
                    act_np = self.actions[b_ep[:, None], a_idx].reshape(
                        self.batch_size, self.num_frames, -1
                    )

                    yield (
                        torch.from_numpy(vis_np),
                        torch.from_numpy(prop_np),
                        torch.from_numpy(act_np),
                    )
                del block_feats
        finally:
            stop_event.set()
            t_prod.join(timeout=5.0)


def forward_cached(
    model: VWorldModel,
    vis: torch.Tensor,
    prop: torch.Tensor,
    act: torch.Tensor,
):
    """Predict next-step features from cached DINOv2 visual patch tokens."""
    proprio_emb = model.encode_proprio(prop)
    act_emb = model.encode_act(act)
    P = vis.shape[2]

    proprio_tiled = repeat(proprio_emb.unsqueeze(2), "b t 1 a -> b t f a", f=P)
    proprio_repeated = proprio_tiled.repeat(1, 1, 1, model.num_proprio_repeat)
    act_tiled = repeat(act_emb.unsqueeze(2), "b t 1 a -> b t f a", f=P)
    act_repeated = act_tiled.repeat(1, 1, 1, model.num_action_repeat)

    z = torch.cat([vis, proprio_repeated, act_repeated], dim=3)
    nh = model.num_hist
    np_ = model.num_pred
    z_src = z[:, :nh, :, :]
    z_tgt = z[:, np_ : nh + np_, :, :]

    z_pred = model.predict(z_src)
    z_visual_loss = model.emb_criterion(
        z_pred[:, :, :, : -(model.proprio_dim + model.action_dim)],
        z_tgt[:, :, :, : -(model.proprio_dim + model.action_dim)].detach(),
    )
    z_proprio_loss = model.emb_criterion(
        z_pred[:, :, :, -(model.proprio_dim + model.action_dim) : -model.action_dim],
        z_tgt[:, :, :, -(model.proprio_dim + model.action_dim) : -model.action_dim].detach(),
    )
    z_loss = model.emb_criterion(
        z_pred[:, :, :, : -model.action_dim],
        z_tgt[:, :, :, : -model.action_dim].detach(),
    )

    loss = z_loss
    metrics = {
        "z_loss": z_loss.detach().item(),
        "z_visual_loss": z_visual_loss.detach().item(),
        "z_proprio_loss": z_proprio_loss.detach().item(),
    }

    pred_module = model.predictor.module if hasattr(model.predictor, "module") else model.predictor
    if hasattr(pred_module, "compute_aux_loss"):
        aux_loss, aux_metrics = pred_module.compute_aux_loss(z_src, z_tgt)
        loss = loss + aux_loss
        for k, v in aux_metrics.items():
            metrics[k] = float(v.item()) if torch.is_tensor(v) else float(v)

    return loss, metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--cache_dir", type=str, required=True)
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--predictor_cfg", type=str, default="conf/predictor/respa.yaml")
    parser.add_argument("--decoder_ckpt", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num_workers", type=int, default=6)
    parser.add_argument("--n_rollout", type=int, default=None)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--cosine_lr", action="store_true")
    parser.add_argument("--prefetch_blocks", type=int, default=4)
    parser.add_argument("--block_eps", type=int, default=256)
    parser.add_argument("--opt", type=str, default="adamw", choices=["adam", "adamw"])
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--save_every_steps", type=int, default=20000)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    seed(args.seed)
    device = torch.device("cuda:0")
    out_dir = Path(args.out_dir)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Load predictor config via OmegaConf/Hydra
    pred_cfg = OmegaConf.load(args.predictor_cfg)
    dim = 384 + 10 + 10  # 404
    predictor = hydra.utils.instantiate(pred_cfg, num_patches=196, num_frames=3, dim=dim).to(device)
    proprio_encoder = ProprioceptiveEmbedding(num_frames=1, tubelet_size=1, in_chans=4, emb_dim=10, use_3d_pos=False).to(device)
    action_encoder = ProprioceptiveEmbedding(num_frames=1, tubelet_size=1, in_chans=10, emb_dim=10, use_3d_pos=False).to(device)

    # Load frozen decoder from official checkpoint for full plan.py compatibility
    dec_payload = torch.load(args.decoder_ckpt, map_location="cpu", weights_only=False)
    decoder = dec_payload["decoder"] if isinstance(dec_payload, dict) else dec_payload
    for p in decoder.parameters():
        p.requires_grad = False

    # Encoder is only needed for VWorldModel metadata (not executed during cached training!)
    encoder = DinoV2Encoder(name="dinov2_vits14", feature_key="x_norm_patchtokens")
    for p in encoder.parameters():
        p.requires_grad = False

    model = VWorldModel(
        image_size=224,
        num_hist=3,
        num_pred=1,
        encoder=encoder,
        proprio_encoder=proprio_encoder,
        action_encoder=action_encoder,
        decoder=None,  # keep off GPU during cached training to save VRAM
        predictor=predictor,
        proprio_dim=10,
        action_dim=10,
        concat_dim=1,
        num_action_repeat=1,
        num_proprio_repeat=1,
        train_encoder=False,
        train_predictor=True,
        train_decoder=False,
    )
    model.proprio_encoder.to(device)
    model.action_encoder.to(device)
    model.predictor.to(device)

    start_epoch = 1
    if args.resume and (ckpt_dir / "model_latest.pth").exists():
        r_ckpt = torch.load(ckpt_dir / "model_latest.pth", map_location="cpu", weights_only=False)
        model.predictor.load_state_dict(r_ckpt["predictor"].state_dict())
        model.action_encoder.load_state_dict(r_ckpt["action_encoder"].state_dict())
        model.proprio_encoder.load_state_dict(r_ckpt["proprio_encoder"].state_dict())
        start_epoch = int(r_ckpt.get("epoch", 0)) + 1
        print(f"Resumed weights from {ckpt_dir / 'model_latest.pth'} -> starting at epoch {start_epoch}", flush=True)

    # Write standard hydra.yaml compatible with plan.py & eval_respa_benchmark.py
    hydra_cfg = OmegaConf.create(
        {
            "ckpt_base_path": str(out_dir.parent.parent),
            "training": {
                "seed": args.seed,
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "predictor_lr": args.lr,
                "action_encoder_lr": args.lr,
            },
            "img_size": 224,
            "frameskip": 5,
            "concat_dim": 1,
            "normalize_action": True,
            "action_emb_dim": 10,
            "num_action_repeat": 1,
            "proprio_emb_dim": 10,
            "num_proprio_repeat": 1,
            "num_hist": 3,
            "num_pred": 1,
            "has_predictor": True,
            "has_decoder": True,
            "model": {
                "_target_": "models.visual_world_model.VWorldModel",
                "image_size": 224,
                "num_hist": 3,
                "num_pred": 1,
                "train_encoder": False,
                "train_predictor": True,
                "train_decoder": False,
            },
            "env": {
                "name": "pusht",
                "args": [],
                "kwargs": {"with_velocity": True, "with_target": True},
                "dataset": {
                    "_target_": "datasets.pusht_dset.load_pusht_slice_train_val",
                    "with_velocity": True,
                    "n_rollout": None,
                    "normalize_action": True,
                    "data_path": "${oc.env:DATASET_DIR}/pusht_noise",
                    "split_ratio": 0.9,
                    "transform": {
                        "_target_": "datasets.img_transforms.default_transform",
                        "img_size": 224,
                    },
                },
                "decoder_path": args.decoder_ckpt,
                "num_workers": 4,
            },
            "encoder": {
                "_target_": "models.dino.DinoV2Encoder",
                "name": "dinov2_vits14",
                "feature_key": "x_norm_patchtokens",
            },
            "action_encoder": {
                "_target_": "models.proprio.ProprioceptiveEmbedding",
                "num_frames": 1,
                "tubelet_size": 1,
                "use_3d_pos": False,
            },
            "proprio_encoder": {
                "_target_": "models.proprio.ProprioceptiveEmbedding",
                "num_frames": 1,
                "tubelet_size": 1,
                "use_3d_pos": False,
            },
            "predictor": OmegaConf.to_container(pred_cfg, resolve=True),
            "saved_folder": str(out_dir),
        }
    )
    with open(out_dir / "hydra.yaml", "w") as f:
        f.write(OmegaConf.to_yaml(hydra_cfg))

    train_loader = ChunkedCachedPushTLoader(
        args.data_dir,
        args.cache_dir,
        "train",
        batch_size=args.batch_size,
        num_pred=1,
        block_eps=args.block_eps,
        prefetch_blocks=args.prefetch_blocks,
        shuffle=True,
        seed_val=args.seed,
    )
    val_loader = ChunkedCachedPushTLoader(
        args.data_dir,
        args.cache_dir,
        "val",
        batch_size=args.batch_size,
        num_pred=1,
        block_eps=64,
        shuffle=False,
        seed_val=args.seed,
    )
    print(
        f"Chunked cached loaders ready: train_slices={train_loader.total_slices:,} "
        f"({len(train_loader.blocks)} seq blocks), val_slices={val_loader.total_slices:,}, "
        f"predictor={type(predictor).__name__} ({sum(p.numel() for p in predictor.parameters())/1e6:.2f}M params), "
        f"cosine_lr={args.cosine_lr}",
        flush=True,
    )

    opt_cls = torch.optim.Adam if args.opt == "adam" else torch.optim.AdamW
    pred_opt = opt_cls(model.predictor.parameters(), lr=args.lr)
    act_opt = opt_cls(
        list(model.action_encoder.parameters()) + list(model.proprio_encoder.parameters()),
        lr=args.lr,
    )
    total_steps = max(1, args.epochs * len(train_loader))
    pred_sched = (
        torch.optim.lr_scheduler.CosineAnnealingLR(pred_opt, T_max=total_steps, eta_min=args.lr * 0.05)
        if args.cosine_lr
        else None
    )
    act_sched = (
        torch.optim.lr_scheduler.CosineAnnealingLR(act_opt, T_max=total_steps, eta_min=args.lr * 0.05)
        if args.cosine_lr
        else None
    )

    def save_checkpoint(tag, epoch_num):
        ckpt = {
            "epoch": epoch_num,
            "predictor": model.predictor,
            "action_encoder": model.action_encoder,
            "proprio_encoder": model.proprio_encoder,
            "decoder": decoder,
        }
        torch.save(ckpt, ckpt_dir / "model_latest.pth")
        torch.save(ckpt, ckpt_dir / f"model_{tag}.pth")
        print(f"Saved checkpoint: {ckpt_dir / f'model_{tag}.pth'}", flush=True)

    history = []
    global_step = (start_epoch - 1) * len(train_loader)
    t_start = time.time()

    for epoch in range(start_epoch, args.epochs + 1):
        model.predictor.train()
        model.action_encoder.train()
        model.proprio_encoder.train()

        running = {}
        n_batches = 0
        t_ep = time.time()
        pbar = tqdm(
            train_loader.iter_epoch(epoch),
            total=len(train_loader),
            desc=f"Epoch {epoch}/{args.epochs} Train",
            mininterval=10.0,
        )
        for vis, prop, act in pbar:
            vis = vis.to(device, dtype=torch.float32, non_blocking=True)
            prop = prop.to(device, non_blocking=True)
            act = act.to(device, non_blocking=True)

            pred_opt.zero_grad(set_to_none=True)
            act_opt.zero_grad(set_to_none=True)

            if args.bf16:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    loss, metrics = forward_cached(model, vis, prop, act)
            else:
                loss, metrics = forward_cached(model, vis, prop, act)

            loss.backward()
            if args.grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(model.predictor.parameters(), args.grad_clip)
            pred_opt.step()
            act_opt.step()
            if pred_sched is not None:
                pred_sched.step()
                act_sched.step()

            global_step += 1
            n_batches += 1
            for k, v in metrics.items():
                running[k] = running.get(k, 0.0) + v

            if global_step % 2000 == 0:
                avg_z = running["z_loss"] / n_batches
                rate = global_step / max(time.time() - t_start, 1e-3)
                print(
                    f"  [Ep {epoch} step {global_step:,}] z_loss={avg_z:.4f} "
                    f"vis={running['z_visual_loss']/n_batches:.4f} "
                    f"prop={running['z_proprio_loss']/n_batches:.4f} "
                    f"gate={running.get('respa_gate_rate', 0.0)/n_batches:.2f} | {rate:.1f} it/s",
                    flush=True,
                )
            if args.save_every_steps > 0 and global_step % args.save_every_steps == 0:
                save_checkpoint(f"step{global_step}", epoch)

        train_summary = {f"train_{k}": v / max(n_batches, 1) for k, v in running.items()}

        # Validation
        model.predictor.eval()
        model.action_encoder.eval()
        model.proprio_encoder.eval()
        val_running = {}
        n_val = 0
        with torch.no_grad():
            for vis, prop, act in val_loader.iter_epoch(0):
                vis = vis.to(device, dtype=torch.float32, non_blocking=True)
                prop = prop.to(device, non_blocking=True)
                act = act.to(device, non_blocking=True)
                if args.bf16:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        _, metrics = forward_cached(model, vis, prop, act)
                else:
                    _, metrics = forward_cached(model, vis, prop, act)
                n_val += 1
                for k, v in metrics.items():
                    val_running[k] = val_running.get(k, 0.0) + v

        val_summary = {f"val_{k}": v / max(n_val, 1) for k, v in val_running.items()}
        ep_min = (time.time() - t_ep) / 60.0
        entry = {"epoch": epoch, "global_step": global_step, "epoch_min": round(ep_min, 2)}
        entry.update(train_summary)
        entry.update(val_summary)
        history.append(entry)
        with open(out_dir / "train_history.json", "w") as f:
            json.dump(history, f, indent=2)

        print(
            f"[Epoch {epoch}/{args.epochs} DONE in {ep_min:.1f} min] "
            f"train_z={train_summary['train_z_loss']:.4f} | val_z={val_summary['val_z_loss']:.4f} | "
            f"val_vis={val_summary['val_z_visual_loss']:.4f} | val_prop={val_summary['val_z_proprio_loss']:.4f}",
            flush=True,
        )
        save_checkpoint(epoch, epoch)


if __name__ == "__main__":
    main()

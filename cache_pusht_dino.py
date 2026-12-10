"""
Parallel sharded DINOv2 (dinov2_vits14) patch feature pre-caching for pusht_noise.

Applies the exact preprocessing pipeline of PushTDataset + VWorldModel.encode_obs():
  1. VideoReader -> frame / 255.0 -> (T, 3, H, W)
  2. default_transform(224): Resize(224), CenterCrop(224), Normalize([0.5]*3, [0.5]*3)
  3. VWorldModel encoder_transform: Resize(196)  (14 * 14 = 196)
  4. dinov2_vits14.forward_features(x)["x_norm_patchtokens"] -> (T, 196, 384) float16

Writes:
  <out_dir>/<split>/shard_<id>_feats.fp16.bin  (flat float16 memmap: total_frames x 196 x 384)
  <out_dir>/<split>/shard_<id>_meta.pkl        (dict: ep_indices, ep_offsets, ep_lengths, total_frames)
"""

import argparse
import os
import pickle
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from einops import rearrange
from torchvision import transforms

from datasets.img_transforms import default_transform
from models.dino import DinoV2Encoder


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, required=True, help="Path to pusht_noise root (contains train/ and val/)")
    parser.add_argument("--split", type=str, choices=["train", "val"], required=True)
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--shard_id", type=int, default=0)
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=256)
    args = parser.parse_args()

    split_dir = Path(args.data_dir) / args.split
    vid_dir = split_dir / "obses"
    with open(split_dir / "seq_lengths.pkl", "rb") as f:
        seq_lengths = pickle.load(f)

    n_total = len(seq_lengths)
    # Contiguous shard assignment
    per_shard = (n_total + args.num_shards - 1) // args.num_shards
    ep_start = args.shard_id * per_shard
    ep_end = min(n_total, ep_start + per_shard)
    ep_indices = list(range(ep_start, ep_end))

    out_split_dir = Path(args.out_dir) / args.split
    out_split_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_split_dir / f"shard_{args.shard_id}_meta.pkl"
    bin_path = out_split_dir / f"shard_{args.shard_id}_feats.fp16.bin"

    if meta_path.exists() and bin_path.exists():
        print(f"[Shard {args.shard_id}] Already exists at {bin_path}, skipping.")
        return

    ep_lengths = [int(seq_lengths[i]) for i in ep_indices]
    total_frames = sum(ep_lengths)
    ep_offsets = []
    cur = 0
    for L in ep_lengths:
        ep_offsets.append(cur)
        cur += L

    print(
        f"[Split={args.split} Shard {args.shard_id}/{args.num_shards}] "
        f"Episodes [{ep_start}, {ep_end}) = {len(ep_indices)} rollouts, "
        f"{total_frames:,} frames ({total_frames * 196 * 384 * 2 / 1e9:.2f} GB fp16)",
        flush=True,
    )

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    encoder = DinoV2Encoder(name="dinov2_vits14", feature_key="x_norm_patchtokens").to(device).eval()
    for p in encoder.parameters():
        p.requires_grad = False

    img_tf = default_transform(224)
    enc_tf = transforms.Resize(196)

    # Pre-allocate memmap file
    mm = np.memmap(bin_path, dtype=np.float16, mode="w+", shape=(total_frames, 196, 384))

    t0 = time.time()
    frames_done = 0
    last_log = t0

    with torch.no_grad():
        for local_i, ep_idx in enumerate(ep_indices):
            L = ep_lengths[local_i]
            offset = ep_offsets[local_i]
            vid_path = str(vid_dir / f"episode_{ep_idx:03d}.mp4")
            cap = cv2.VideoCapture(vid_path)
            frames = []
            while len(frames) < L:
                ok, frame = cap.read()
                if not ok:
                    break
                frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            cap.release()
            assert len(frames) == L, f"Expected {L} frames in {vid_path}, got {len(frames)}"
            imgs = torch.from_numpy(np.stack(frames, axis=0)).float() / 255.0
            imgs = rearrange(imgs, "T H W C -> T C H W")
            imgs = enc_tf(img_tf(imgs))  # (L, 3, 196, 196)

            # Encode in GPU mini-batches
            out_chunks = []
            for b0 in range(0, L, args.batch_size):
                batch = imgs[b0 : b0 + args.batch_size].to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    feats = encoder(batch)  # (b, 196, 384)
                out_chunks.append(feats.half().cpu().numpy())
            ep_feats = np.concatenate(out_chunks, axis=0)
            mm[offset : offset + L] = ep_feats
            frames_done += L

            now = time.time()
            if (local_i + 1) % 200 == 0 or (local_i + 1) == len(ep_indices) or (now - last_log) >= 30.0:
                fps = frames_done / max(now - t0, 1e-3)
                eta_min = (total_frames - frames_done) / max(fps, 1.0) / 60.0
                pct = frames_done / max(total_frames, 1) * 100.0
                print(
                    f"  [Shard {args.shard_id}] ep {local_i+1}/{len(ep_indices)} "
                    f"({pct:5.1f}%) | {fps:7.1f} frames/s | ETA {eta_min:5.1f} min",
                    flush=True,
                )
                last_log = now

    mm.flush()
    del mm

    meta = {
        "split": args.split,
        "shard_id": args.shard_id,
        "num_shards": args.num_shards,
        "ep_indices": ep_indices,
        "ep_offsets": ep_offsets,
        "ep_lengths": ep_lengths,
        "total_frames": total_frames,
        "shape": (total_frames, 196, 384),
        "dtype": "float16",
    }
    with open(meta_path, "wb") as f:
        pickle.dump(meta, f)

    print(
        f"[Shard {args.shard_id}] DONE in {(time.time()-t0)/60.0:.2f} min -> {bin_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()

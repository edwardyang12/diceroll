#!/usr/bin/env python3
"""Unified Track 2 training launcher for ACT, Diffusion Policy, and SmolVLA on LeRobot 0.7.2.

Features:
  - Supports `--policy act`, `--policy diffusion`, and `--policy smolvla` (finetuning
    `lerobot/smolvla_base` by default or initializing from SmolVLM2 with `--from-scratch`).
  - Supports **Sim-only**, **Real-only**, or **Sim + Real Co-Training** via `--extra-dataset`
    (automatically aggregates compatible LeRobot v3 datasets via `lerobot.datasets.aggregate`).
  - Applies Kendama-tuned 50 Hz defaults (chunk sizes, DDIM fast inference steps, optional
    ACT temporal ensembling, image augmentations for sim-to-real robustness, bf16 on GPU).
  - Always disables `push_to_hub` by default so local training runs cleanly offline.

Examples:
  # 1. Train ACT on MuJoCo-distilled demos (fast 50 Hz baseline):
  python vla_il\\train_vla.py --policy act --dataset data\\kendama_sim_demos --steps 20000

  # 2. Train Diffusion Policy (DDIM 10-step fast inference):
  python vla_il\\train_vla.py --policy diffusion --dataset data\\kendama_sim_demos --steps 20000

  # 3. Finetune pretrained SmolVLA (best zero-shot visual sim-to-real candidate):
  python vla_il\\train_vla.py --policy smolvla --dataset data\\kendama_sim_demos --steps 20000

  # 4. Sim + Real Co-Training (e.g., 60 sim demos + 15 real catches):
  python vla_il\\train_vla.py --policy act --dataset data\\kendama_sim_demos ^
      --extra-dataset data\\kendama_real_demos --steps 20000
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from vla_il.schema import IMAGE_KEY


def _infer_repo_id(dataset_root: Path, fallback: str) -> str:
    """Read local dataset info or derive a clean repo_id string."""
    info_path = dataset_root / "meta" / "info.json"
    if not info_path.is_file():
        raise FileNotFoundError(
            f"Not a valid finalized LeRobot dataset (missing {info_path}). "
            "Run vla_il/collect_sim_demos.py or vla_il/record_demos.py first."
        )
    return fallback


def _read_image_hw(dataset_root: Path) -> tuple[int, int]:
    info_path = dataset_root / "meta" / "info.json"
    info = json.loads(info_path.read_text(encoding="utf-8"))
    feat = info.get("features", {}).get(IMAGE_KEY, {})
    shape = feat.get("shape", [240, 320, 3])
    return int(shape[0]), int(shape[1])


def _merge_datasets_for_cotraining(
    dataset_roots: list[Path],
    merged_root: Path,
    aggr_repo_id: str,
) -> Path:
    """Aggregate multiple compatible local LeRobot v3 datasets (e.g. sim + real) into one."""
    from lerobot.datasets.aggregate import aggregate_datasets

    if merged_root.exists():
        shutil.rmtree(merged_root)

    repo_ids = [f"local/src_{i}_{p.name}" for i, p in enumerate(dataset_roots)]
    print(f"[TrainVLA] Aggregating {len(dataset_roots)} datasets into {merged_root}:")
    for p in dataset_roots:
        print(f"  - {p.resolve()}")

    aggregate_datasets(
        repo_ids=repo_ids,
        aggr_repo_id=aggr_repo_id,
        roots=dataset_roots,
        aggr_root=merged_root,
    )
    return merged_root


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train Track 2 VLA / IL policy (ACT, Diffusion Policy, SmolVLA) via LeRobot 0.7.2"
    )
    parser.add_argument(
        "--policy",
        choices=["act", "diffusion", "smolvla"],
        default="act",
        help="Policy family to train",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        required=True,
        help="Primary local LeRobot dataset directory (e.g. data/kendama_sim_demos or data/kendama_real_demos)",
    )
    parser.add_argument(
        "--extra-dataset",
        type=Path,
        action="append",
        default=[],
        help="Optional extra local LeRobot dataset(s) to merge for Sim+Real co-training (repeatable)",
    )
    parser.add_argument("--repo-id", type=str, default=None, help="Optional dataset repo_id label")
    parser.add_argument("--runs-root", type=Path, default=Path("runs"))
    parser.add_argument("--run-name", type=str, default=None, help="Defaults to vla_<policy>_<unix_ts>")

    # Training schedule & hardware
    parser.add_argument("--steps", type=int, default=20_000)
    parser.add_argument("--batch-size", type=int, default=None, help="Defaults: act=32, diffusion=32, smolvla=16")
    parser.add_argument("--save-freq", type=int, default=5_000)
    parser.add_argument("--log-freq", type=int, default=200)
    parser.add_argument("--eval-split", type=float, default=0.0, help="Held-out episode fraction (e.g. 0.1)")
    parser.add_argument("--num-workers", type=int, default=4, help="DataLoader workers (use 0 for quick smoke tests)")
    parser.add_argument("--device", type=str, default="cuda", help="cuda or cpu")
    parser.add_argument("--mixed-precision", choices=["no", "fp16", "bf16"], default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--video-backend", type=str, default="pyav", help="Video decoder backend (pyav or torchcodec)")
    parser.add_argument(
        "--image-aug",
        action="store_true",
        default=True,
        help="Enable LeRobot image augmentations during training (default: on)",
    )
    parser.add_argument("--no-image-aug", dest="image_aug", action="store_false")

    # Policy-specific knobs
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=None,
        help="ACT/SmolVLA chunk_size (default: 50 = 1.0 s @ 50 Hz) or Diffusion horizon (default: 32, multiple of 8)",
    )
    parser.add_argument(
        "--n-action-steps",
        type=int,
        default=None,
        help="Open-loop steps executed per policy call (defaults: act=25, diffusion=16, smolvla=25)",
    )
    parser.add_argument(
        "--temporal-ensemble-coeff",
        type=float,
        default=None,
        help="ACT only: enable temporal ensembling (e.g. 0.01; automatically sets n_action_steps=1)",
    )
    parser.add_argument(
        "--num-inference-steps",
        type=int,
        default=10,
        help="Diffusion only: DDIM denoising steps at inference (default: 10 for 50 Hz speed)",
    )
    parser.add_argument(
        "--pretrained",
        type=str,
        default=None,
        help="Pretrained checkpoint / HF repo ID (for smolvla defaults to 'lerobot/smolvla_base' unless --from-scratch)",
    )
    parser.add_argument(
        "--from-scratch",
        action="store_true",
        help="For smolvla: initialize fresh action expert on SmolVLM2 instead of loading lerobot/smolvla_base",
    )
    parser.add_argument("--unfreeze-vision", action="store_true", help="SmolVLA: also finetune vision encoder")
    parser.add_argument("--dry-run", action="store_true", help="Print the resolved lerobot-train command and exit")
    parser.add_argument("--trackio", action="store_true", help="Enable LeRobot Trackio logging (default: disabled for local runs)")
    parser.add_argument(
        "--extra-arg",
        action="append",
        default=[],
        help="Extra raw CLI argument forwarded to lerobot_train (e.g. --extra-arg=--optimizer.lr=5e-5)",
    )
    return parser.parse_args()


def build_lerobot_train_cmd(
    args: argparse.Namespace,
    dataset_root: Path,
    repo_id: str,
    output_dir: Path,
) -> list[str]:
    img_h, img_w = _read_image_hw(dataset_root)

    batch_size = args.batch_size
    if batch_size is None:
        batch_size = 16 if args.policy == "smolvla" else 32

    mixed_precision = args.mixed_precision
    if mixed_precision is None:
        mixed_precision = "bf16" if (args.policy == "smolvla" and args.device == "cuda") else "no"

    cmd = [
        sys.executable,
        "-m",
        "lerobot.scripts.lerobot_train",
        f"--dataset.repo_id={repo_id}",
        f"--dataset.root={dataset_root.resolve()}",
        f"--dataset.video_backend={args.video_backend}",
        f"--dataset.image_transforms.enable={'true' if args.image_aug else 'false'}",
        f"--output_dir={output_dir.resolve()}",
        f"--job_name={output_dir.name}",
        f"--steps={args.steps}",
        f"--batch_size={batch_size}",
        f"--save_freq={args.save_freq}",
        f"--log_freq={args.log_freq}",
        f"--num_workers={args.num_workers}",
        f"--seed={args.seed}",
        f"--policy.device={args.device}",
        "--policy.push_to_hub=false",
        f"--trackio.enable={'true' if args.trackio else 'false'}",
    ]
    if mixed_precision in ("fp16", "bf16"):
        cmd.append(f"--accelerator.mixed_precision={mixed_precision}")

    if args.num_workers == 0:
        cmd.append("--persistent_workers=false")
        cmd.append("--dataloader_multiprocessing_context=null")

    if args.eval_split > 0.0:
        cmd.append(f"--dataset.eval_split={args.eval_split}")
        cmd.append(f"--eval_steps={max(1, min(args.save_freq, args.steps))}")

    if args.policy == "act":
        chunk_size = args.chunk_size if args.chunk_size is not None else 50
        if args.pretrained:
            cmd.append(f"--policy.path={args.pretrained}")
        else:
            cmd.append("--policy.type=act")
        cmd.append(f"--policy.chunk_size={chunk_size}")
        if args.temporal_ensemble_coeff is not None:
            cmd.append(f"--policy.temporal_ensemble_coeff={args.temporal_ensemble_coeff}")
            cmd.append("--policy.n_action_steps=1")
        else:
            n_act = args.n_action_steps if args.n_action_steps is not None else min(25, chunk_size)
            cmd.append(f"--policy.n_action_steps={n_act}")

    elif args.policy == "diffusion":
        horizon = args.chunk_size if args.chunk_size is not None else 32
        if horizon % 8 != 0:
            raise ValueError(f"Diffusion Policy --chunk-size (horizon) must be a multiple of 8, got {horizon}.")
        n_obs = 2
        n_act = args.n_action_steps if args.n_action_steps is not None else min(16, horizon)
        drop_last = max(0, horizon - n_act - n_obs + 1)
        if args.pretrained:
            cmd.append(f"--policy.path={args.pretrained}")
        else:
            cmd.append("--policy.type=diffusion")
        cmd.extend(
            [
                f"--policy.n_obs_steps={n_obs}",
                f"--policy.horizon={horizon}",
                f"--policy.n_action_steps={n_act}",
                f"--policy.drop_n_last_frames={drop_last}",
                "--policy.noise_scheduler_type=DDIM",
                f"--policy.num_inference_steps={args.num_inference_steps}",
                f"--policy.resize_shape=[{img_h},{img_w}]",
                "--policy.crop_ratio=0.95",
            ]
        )

    elif args.policy == "smolvla":
        chunk_size = args.chunk_size if args.chunk_size is not None else 50
        n_act = args.n_action_steps if args.n_action_steps is not None else min(25, chunk_size)
        pretrained = None if args.from_scratch else (args.pretrained or "lerobot/smolvla_base")

        if pretrained is not None:
            cmd.append(f"--policy.path={pretrained}")
            # `lerobot/smolvla_base` expects camera1/camera2/camera3; map our front camera cleanly
            if "smolvla_base" in pretrained:
                rename_json = json.dumps({IMAGE_KEY: "observation.images.camera1"})
                cmd.append(f"--rename_map={rename_json}")
                cmd.append("--policy.empty_cameras=2")
        else:
            cmd.append("--policy.type=smolvla")
            cmd.append("--policy.load_vlm_weights=true")

        cmd.extend(
            [
                f"--policy.chunk_size={chunk_size}",
                f"--policy.n_action_steps={n_act}",
                f"--policy.freeze_vision_encoder={'false' if args.unfreeze_vision else 'true'}",
                f"--policy.train_expert_only={'false' if args.unfreeze_vision else 'true'}",
            ]
        )

    cmd.extend(args.extra_arg)
    return cmd


def main() -> None:
    args = parse_args()

    run_ts = int(time.time())
    run_name = args.run_name or f"vla_{args.policy}_{run_ts}"
    output_dir = args.runs_root / run_name

    # Resolve primary (or merged Sim+Real co-training) dataset root
    all_roots = [args.dataset] + list(args.extra_dataset)
    for r in all_roots:
        _infer_repo_id(r, f"local/{r.name}")

    if len(all_roots) > 1:
        repo_id = args.repo_id or f"local/so101_kendama_cotrain_{run_ts}"
        merged_root = args.runs_root / "_merged_datasets" / f"cotrain_{run_ts}"
        dataset_root = _merge_datasets_for_cotraining(all_roots, merged_root, repo_id)
    else:
        dataset_root = args.dataset
        repo_id = args.repo_id or f"local/{dataset_root.name}"

    cmd = build_lerobot_train_cmd(args, dataset_root, repo_id, output_dir)

    print("\n[TrainVLA] Resolved LeRobot training command:")
    print("  " + " ".join(cmd))

    if args.dry_run:
        return

    # Run lerobot_train in-process with a Windows-safe `update_last_checkpoint` fallback
    # (Windows raises WinError 1314 on `os.symlink` without Developer Mode / Admin rights).
    import lerobot.common.train_utils as lerobot_train_utils
    import lerobot.scripts.lerobot_train as lerobot_train_mod

    orig_update_last = lerobot_train_utils.update_last_checkpoint

    def _safe_update_last_checkpoint(checkpoint_dir: Path) -> None:
        try:
            orig_update_last(checkpoint_dir)
            return
        except OSError:
            pass

        last_dir = checkpoint_dir.parent / "last"
        if last_dir.exists() or last_dir.is_symlink():
            if last_dir.is_symlink() or (os.name == "nt" and last_dir.is_dir()):
                try:
                    last_dir.rmdir()
                except OSError:
                    shutil.rmtree(last_dir, ignore_errors=True)
            else:
                last_dir.unlink(missing_ok=True)

        # On Windows, directory junctions (`mklink /J`) work without elevated privileges
        if os.name == "nt":
            res = subprocess.run(
                ["cmd", "/c", "mklink", "/J", str(last_dir), str(checkpoint_dir.resolve())],
                capture_output=True,
                text=True,
                check=False,
            )
            if res.returncode == 0:
                return

        # Fallback pointer file if junction also fails
        (checkpoint_dir.parent / "last_checkpoint.txt").write_text(
            str(checkpoint_dir.resolve()) + "\n", encoding="utf-8"
        )

    lerobot_train_utils.update_last_checkpoint = _safe_update_last_checkpoint
    lerobot_train_mod.update_last_checkpoint = _safe_update_last_checkpoint

    t0 = time.perf_counter()
    prev_argv = sys.argv
    try:
        # Strip `[python, -m, lerobot.scripts.lerobot_train]` -> keep CLI flags only
        sys.argv = ["lerobot-train", *cmd[3:]]
        lerobot_train_mod.main()
    finally:
        sys.argv = prev_argv
    elapsed_min = (time.perf_counter() - t0) / 60.0

    meta = {
        "policy": args.policy,
        "source_datasets": [str(p.resolve()) for p in all_roots],
        "effective_dataset_root": str(dataset_root.resolve()),
        "repo_id": repo_id,
        "steps": args.steps,
        "elapsed_minutes": round(elapsed_min, 2),
        "command": cmd,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "vla_run_config.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"\n[TrainVLA] Training finished in {elapsed_min:.2f} min -> {output_dir.resolve()}")


if __name__ == "__main__":
    main()

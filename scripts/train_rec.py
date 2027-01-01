#!/usr/bin/env python3
"""Train Mongolia-OCR Hybrid CTC-Attention Recognizer (Colab / AutoDL / Local MPS ready).

Features:
- Automatic device & AMP precision selection (bf16 on 4090/L4/A100, fp16+GradScaler on T4, fp32 on MPS/CPU)
- Automatic seamless checkpoint & resume (`--resume auto`) for Google Colab / preemptible cloud GPUs
- Full diagnostic validation (Strict CER/WER, Exact Line Acc, Base CER, Visual-Equiv CER,
  NNBSP/MVS/FVS F1, plus CTC-head CER) logged to stdout and TensorBoard
- Built-in `--overfit-smoke` mode for quick local end-to-end verification

Usage:
    # Full Cloud / Colab training with automatic resume:
    python scripts/train_rec.py --config configs/train_rec_hybrid.yaml --resume auto

    # Quick local sanity / overfit smoke test on preview shard:
    python scripts/train_rec.py --config configs/train_rec_hybrid.yaml \
        --train-shards outputs/synth_preview/shards/train-000000.tar \
        --val-shards outputs/synth_preview/shards/train-000000.tar \
        --output-dir outputs/smoke_ckpt --overfit-smoke --max-steps 25
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from mongolia_ocr.data import (
    InMemoryTarDataset,
    OCRBatch,
    OCRCollator,
    build_webdataset_loader,
)
from mongolia_ocr.eval import OCREvalSummary, evaluate_predictions
from mongolia_ocr.models import HybridOCRConfig, MongolianHybridOCR
from mongolia_ocr.unicode_utils import MongolianCharset, normalize_mongolian


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_device_and_amp(device_arg: str) -> tuple[torch.device, torch.dtype | None, bool]:
    """Return `(device, amp_dtype, use_grad_scaler)`."""
    if device_arg == "auto":
        if torch.cuda.is_available():
            dev = torch.device("cuda")
        elif torch.backends.mps.is_available():
            dev = torch.device("mps")
        else:
            dev = torch.device("cpu")
    else:
        dev = torch.device(device_arg)

    if dev.type == "cuda":
        if torch.cuda.is_bf16_supported():
            return dev, torch.bfloat16, False
        return dev, torch.float16, True
    return dev, None, False


def compute_lr(
    step: int,
    *,
    base_lr: float,
    min_lr: float,
    warmup_steps: int,
    total_steps: int,
) -> float:
    """Linear warmup followed by cosine decay down to min_lr."""
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * float(step + 1) / float(warmup_steps)
    progress = min(1.0, max(0.0, (step - warmup_steps) / float(max(1, total_steps - warmup_steps))))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + (base_lr - min_lr) * cosine


def save_checkpoint(
    path: Path,
    *,
    model: MongolianHybridOCR,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    epoch: int,
    global_step: int,
    best_cer: float,
    cfg: dict[str, Any],
) -> None:
    """Atomically write checkpoint (safe against Colab disconnect mid-write)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".pt.tmp")
    payload = {
        "model_config": model.cfg.to_dict(),
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scaler_state": scaler.state_dict(),
        "epoch": epoch,
        "global_step": global_step,
        "best_cer": best_cer,
        "train_config": cfg,
    }
    torch.save(payload, tmp_path)
    tmp_path.replace(path)


def load_checkpoint(
    path: Path,
    *,
    model: MongolianHybridOCR,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
) -> tuple[int, int, float]:
    """Restore model, optimizer, scaler, and progress counters from checkpoint."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    optimizer.load_state_dict(ckpt["optimizer_state"])
    if ckpt.get("scaler_state"):
        scaler.load_state_dict(ckpt["scaler_state"])
    return int(ckpt["epoch"]), int(ckpt["global_step"]), float(ckpt.get("best_cer", 1.0))


@torch.no_grad()
def evaluate_model(
    model: MongolianHybridOCR,
    val_loader: DataLoader[Any],
    charset: MongolianCharset,
    device: torch.device,
    *,
    max_len: int = 160,
    max_batches: int | None = None,
) -> tuple[OCREvalSummary, float, list[tuple[str, str]]]:
    """Run full diagnostic evaluation on validation DataLoader."""
    model.eval()
    refs: list[str] = []
    dec_preds: list[str] = []
    ctc_preds: list[str] = []

    for b_idx, batch in enumerate(val_loader):
        if max_batches is not None and b_idx >= max_batches:
            break
        batch = batch.to(device)
        dec_results = model.greedy_decode(batch.images, batch.image_widths, max_len=max_len)
        ctc_ids_list = model.ctc_greedy_decode(batch.images, batch.image_widths)

        for gt, dr, cids in zip(batch.raw_texts, dec_results, ctc_ids_list):
            refs.append(gt)
            dec_preds.append(normalize_mongolian(charset.decode(dr.token_ids)))
            ctc_preds.append(normalize_mongolian(charset.ctc_decode(cids)))

    dec_summary = evaluate_predictions(refs, dec_preds)
    ctc_summary = evaluate_predictions(refs, ctc_preds)
    samples = list(zip(refs[:3], dec_preds[:3]))
    return dec_summary, ctc_summary.strict_cer, samples


def main() -> int:
    parser = argparse.ArgumentParser(description="Train Mongolia-OCR Hybrid CTC-Attention model.")
    parser.add_argument("--config", type=Path, default=Path("configs/train_rec_hybrid.yaml"))
    parser.add_argument("--train-shards", type=str, default=None, help="Override data.train_shards")
    parser.add_argument("--val-shards", type=str, default=None, help="Override data.val_shards")
    parser.add_argument("--output-dir", type=Path, default=None, help="Override checkpoint.output_dir")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "mps", "cpu"])
    parser.add_argument(
        "--resume",
        type=str,
        default="none",
        help="'none', 'auto' (resume from <output_dir>/latest.pt if present), or explicit .pt path.",
    )
    parser.add_argument(
        "--init-from",
        type=Path,
        default=None,
        help="Optional v1 checkpoint `.pt` to warm-start model weights (resets optimizer & LR schedule).",
    )
    parser.add_argument("--max-steps", type=int, default=None, help="Optional hard step limit.")
    parser.add_argument(
        "--overfit-smoke",
        action="store_true",
        help="Use small in-memory dataset & smaller model/batch for fast local smoke test.",
    )
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.train_shards:
        cfg["data"]["train_shards"] = args.train_shards
    if args.val_shards:
        cfg["data"]["val_shards"] = args.val_shards
    if args.output_dir:
        cfg["checkpoint"]["output_dir"] = str(args.output_dir)

    seed_everything(int(cfg.get("seed", 42)))
    device, amp_dtype, use_scaler = select_device_and_amp(args.device)
    charset = MongolianCharset.from_yaml(cfg["charset_path"])

    data_cfg = cfg["data"]
    model_cfg_dict = dict(cfg["model"])
    loss_cfg = cfg["loss"]
    optim_cfg = cfg["optim"]
    ckpt_cfg = cfg["checkpoint"]

    if args.overfit_smoke:
        data_cfg["batch_size"] = min(int(data_cfg["batch_size"]), 6)
        data_cfg["val_batch_size"] = min(int(data_cfg["val_batch_size"]), 6)
        data_cfg["num_workers"] = 0
        data_cfg["train_augment"] = False
        optim_cfg["warmup_steps"] = 5
        ckpt_cfg["log_every_steps"] = 5
        ckpt_cfg["eval_every_steps"] = 15
        ckpt_cfg["save_every_steps"] = 15

    model_cfg = HybridOCRConfig(
        vocab_size=charset.vocab_size,
        pad_id=charset.pad_id,
        bos_id=charset.bos_id,
        eos_id=charset.eos_id,
        blank_id=charset.blank_id,
        img_height=int(data_cfg["img_height"]),
        horiz_downsample=int(model_cfg_dict.get("horiz_downsample", 4)),
        d_model=int(model_cfg_dict["d_model"]),
        nhead=int(model_cfg_dict["nhead"]),
        enc_layers=int(model_cfg_dict["enc_layers"]),
        dec_layers=int(model_cfg_dict["dec_layers"]),
        dim_feedforward=int(model_cfg_dict["dim_feedforward"]),
        dropout=float(model_cfg_dict["dropout"]),
        max_pos_len=int(model_cfg_dict["max_pos_len"]),
    )
    model = MongolianHybridOCR(model_cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"Initialized MongolianHybridOCR ({n_params / 1e6:.2f}M params) on {device} "
        f"(amp={amp_dtype}, vocab={charset.vocab_size})"
    )

    train_collator = OCRCollator(
        charset,
        img_height=int(data_cfg["img_height"]),
        max_img_width=int(data_cfg["max_img_width"]),
        max_label_len=int(data_cfg["max_label_len"]),
        augment=bool(data_cfg.get("train_augment", True)),
    )
    val_collator = OCRCollator(
        charset,
        img_height=int(data_cfg["img_height"]),
        max_img_width=int(data_cfg["max_img_width"]),
        max_label_len=int(data_cfg["max_label_len"]),
        augment=False,
    )

    if args.overfit_smoke:
        train_ds = InMemoryTarDataset(data_cfg["train_shards"])
        val_ds = InMemoryTarDataset(data_cfg["val_shards"])
        train_loader: DataLoader[Any] = DataLoader(
            train_ds,
            batch_size=int(data_cfg["batch_size"]),
            shuffle=True,
            collate_fn=train_collator,
            num_workers=0,
        )
        val_loader: DataLoader[Any] = DataLoader(
            val_ds,
            batch_size=int(data_cfg["val_batch_size"]),
            shuffle=False,
            collate_fn=val_collator,
            num_workers=0,
        )
    else:
        train_loader = build_webdataset_loader(
            data_cfg["train_shards"],
            train_collator,
            batch_size=int(data_cfg["batch_size"]),
            num_workers=int(data_cfg["num_workers"]),
            shuffle_buffer=int(data_cfg["shuffle_buffer"]),
            is_train=True,
        )
        val_ds = InMemoryTarDataset(data_cfg["val_shards"])
        val_loader = DataLoader(
            val_ds,
            batch_size=int(data_cfg["val_batch_size"]),
            shuffle=False,
            collate_fn=val_collator,
            num_workers=min(2, int(data_cfg["num_workers"])),
        )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(optim_cfg["lr"]),
        betas=tuple(optim_cfg["betas"]),
        weight_decay=float(optim_cfg["weight_decay"]),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    out_dir = Path(ckpt_cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    latest_ckpt = out_dir / "latest.pt"
    best_ckpt = out_dir / "best.pt"
    tb_writer = SummaryWriter(log_dir=str(out_dir / "tb"))

    start_epoch = 0
    global_step = 0
    best_cer = 1.0

    resume_path: Path | None = None
    if args.resume == "auto" and latest_ckpt.exists():
        resume_path = latest_ckpt
    elif args.resume not in {"none", "auto"}:
        resume_path = Path(args.resume)

    if resume_path is not None and resume_path.exists():
        start_epoch, global_step, best_cer = load_checkpoint(
            resume_path, model=model, optimizer=optimizer, scaler=scaler, device=device
        )
        print(
            f"Resumed checkpoint {resume_path} (epoch={start_epoch}, "
            f"global_step={global_step}, best_cer={best_cer:.4f})"
        )
    elif args.init_from is not None and args.init_from.exists():
        init_ckpt = torch.load(args.init_from, map_location=device, weights_only=False)
        src_state: dict[str, torch.Tensor] = init_ckpt["model_state"]
        dst_state = model.state_dict()
        loaded_keys = 0
        interp_keys: list[str] = []
        skipped_keys: list[str] = []
        for k, v in src_state.items():
            if k not in dst_state:
                skipped_keys.append(k)
                continue
            if dst_state[k].shape == v.shape:
                dst_state[k] = v.to(dst_state[k].device, dtype=dst_state[k].dtype)
                loaded_keys += 1
            elif (
                k == "backbone.collapse_h.0.weight"
                and v.ndim == 4
                and dst_state[k].ndim == 4
                and v.shape[:2] == dst_state[k].shape[:2]
            ):
                # Smoothly interpolate vertical collapse kernel (e.g. 48px k=3 -> 64px k=4)
                interp = torch.nn.functional.interpolate(
                    v.float(),
                    size=(dst_state[k].shape[2], dst_state[k].shape[3]),
                    mode="bilinear",
                    align_corners=False,
                )
                dst_state[k] = interp.to(dst_state[k].device, dtype=dst_state[k].dtype)
                interp_keys.append(k)
                loaded_keys += 1
            else:
                skipped_keys.append(k)
        model.load_state_dict(dst_state, strict=False)
        print(
            f"Warm-started {loaded_keys}/{len(dst_state)} tensors from {args.init_from} "
            f"(interpolated={interp_keys}, skipped={len(skipped_keys)}, "
            f"prev best_cer={init_ckpt.get('best_cer', 'N/A')}) with fresh optimizer & LR schedule."
        )

    max_epochs = int(optim_cfg["max_epochs"])
    est_steps_per_epoch = int(optim_cfg["steps_per_epoch"] or 2000)
    total_steps = args.max_steps or (max_epochs * est_steps_per_epoch)

    def _run_eval_and_save(cur_epoch: int, cur_step: int) -> None:
        nonlocal best_cer
        summary, ctc_cer, samples = evaluate_model(
            model, val_loader, charset, device, max_len=int(data_cfg["max_label_len"])
        )
        print(
            f"\n[Eval step={cur_step}] "
            f"StrictCER={summary.strict_cer:.4f} (Acc={summary.strict_char_acc:.2%}) | "
            f"WER={summary.strict_wer:.4f} | ExactLine={summary.exact_line_acc:.2%} | "
            f"BaseCER={summary.base_cer:.4f} | VisCER={summary.visual_equiv_cer:.4f} | "
            f"CTC_CER={ctc_cer:.4f} | "
            f"F1(NNBSP={summary.nnbsp_scores.f1:.3f}, MVS={summary.mvs_scores.f1:.3f}, FVS={summary.fvs_scores.f1:.3f})"
        )
        for i, (gt, pr) in enumerate(samples):
            print(f"  Sample #{i + 1} GT  : {gt}")
            print(f"  Sample #{i + 1} PRED: {pr}")

        tb_writer.add_scalar("val/strict_cer", summary.strict_cer, cur_step)
        tb_writer.add_scalar("val/strict_wer", summary.strict_wer, cur_step)
        tb_writer.add_scalar("val/exact_line_acc", summary.exact_line_acc, cur_step)
        tb_writer.add_scalar("val/visual_equiv_cer", summary.visual_equiv_cer, cur_step)
        tb_writer.add_scalar("val/ctc_cer", ctc_cer, cur_step)
        tb_writer.add_scalar("val/nnbsp_f1", summary.nnbsp_scores.f1, cur_step)
        tb_writer.add_scalar("val/mvs_f1", summary.mvs_scores.f1, cur_step)

        save_checkpoint(
            latest_ckpt,
            model=model,
            optimizer=optimizer,
            scaler=scaler,
            epoch=cur_epoch,
            global_step=cur_step,
            best_cer=best_cer,
            cfg=cfg,
        )
        if summary.strict_cer < best_cer:
            best_cer = summary.strict_cer
            save_checkpoint(
                best_ckpt,
                model=model,
                optimizer=optimizer,
                scaler=scaler,
                epoch=cur_epoch,
                global_step=cur_step,
                best_cer=best_cer,
                cfg=cfg,
            )
            print(f"  -> Saved new best checkpoint ({best_ckpt}) with StrictCER={best_cer:.4f}")
        model.train()

    model.train()
    t0 = time.perf_counter()
    running_loss = 0.0
    running_dec = 0.0
    running_ctc = 0.0
    running_n = 0

    stop_training = False
    last_epoch = start_epoch
    for epoch in range(start_epoch, max_epochs):
        last_epoch = epoch
        if stop_training:
            break
        for batch in train_loader:
            assert isinstance(batch, OCRBatch)
            if args.max_steps is not None and global_step >= args.max_steps:
                stop_training = True
                break

            lr = compute_lr(
                global_step,
                base_lr=float(optim_cfg["lr"]),
                min_lr=float(optim_cfg["min_lr"]),
                warmup_steps=int(optim_cfg["warmup_steps"]),
                total_steps=total_steps,
            )
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            batch = batch.to(device)
            optimizer.zero_grad(set_to_none=True)

            if amp_dtype is not None:
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype):
                    outputs = model(batch.images, batch.dec_in, batch.image_widths)
                    losses = model.compute_loss(
                        outputs,
                        batch.dec_tgt,
                        batch.ctc_targets,
                        batch.ctc_target_lengths,
                        ctc_weight=float(loss_cfg["ctc_weight"]),
                        label_smoothing=float(loss_cfg["label_smoothing"]),
                    )
            else:
                outputs = model(batch.images, batch.dec_in, batch.image_widths)
                losses = model.compute_loss(
                    outputs,
                    batch.dec_tgt,
                    batch.ctc_targets,
                    batch.ctc_target_lengths,
                    ctc_weight=float(loss_cfg["ctc_weight"]),
                    label_smoothing=float(loss_cfg["label_smoothing"]),
                )

            if use_scaler:
                scaler.scale(losses["loss"]).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(optim_cfg["grad_clip"]))
                scaler.step(optimizer)
                scaler.update()
            else:
                losses["loss"].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(optim_cfg["grad_clip"]))
                optimizer.step()

            global_step += 1
            running_loss += float(losses["loss"].item())
            running_dec += float(losses["dec_loss"].item())
            running_ctc += float(losses["ctc_loss"].item())
            running_n += 1

            if global_step % int(ckpt_cfg["log_every_steps"]) == 0:
                dt = time.perf_counter() - t0
                avg_l = running_loss / running_n
                avg_d = running_dec / running_n
                avg_c = running_ctc / running_n
                print(
                    f"epoch={epoch} step={global_step} lr={lr:.2e} "
                    f"loss={avg_l:.4f} (dec={avg_d:.4f}, ctc={avg_c:.4f}) "
                    f"[{running_n / max(dt, 1e-6):.1f} steps/s]"
                )
                tb_writer.add_scalar("train/loss", avg_l, global_step)
                tb_writer.add_scalar("train/dec_loss", avg_d, global_step)
                tb_writer.add_scalar("train/ctc_loss", avg_c, global_step)
                tb_writer.add_scalar("train/lr", lr, global_step)
                running_loss = running_dec = running_ctc = 0.0
                running_n = 0
                t0 = time.perf_counter()

            if global_step % int(ckpt_cfg["eval_every_steps"]) == 0:
                _run_eval_and_save(epoch, global_step)
            elif global_step % int(ckpt_cfg["save_every_steps"]) == 0:
                save_checkpoint(
                    latest_ckpt,
                    model=model,
                    optimizer=optimizer,
                    scaler=scaler,
                    epoch=epoch,
                    global_step=global_step,
                    best_cer=best_cer,
                    cfg=cfg,
                )

    _run_eval_and_save(cur_epoch=last_epoch, cur_step=global_step)
    tb_writer.close()

    summary_path = out_dir / "train_summary.json"
    summary_path.write_text(
        json.dumps({"global_step": global_step, "best_cer": best_cer}, indent=2),
        encoding="utf-8",
    )
    print(f"Training complete! Best Strict CER: {best_cer:.4f} (saved in {out_dir})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

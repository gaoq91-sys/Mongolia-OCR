"""Dynamic-width Hybrid CTC + Transformer Decoder recognizer for Traditional Mongolian.

Architecture highlights tailored specifically for Traditional Mongolian books & newspapers:
1. Anisotropic OCR CNN Backbone (`stride=(48->1)` vertically, ONLY `4x` horizontally):
   Preserves fine Mongolian teeth, dots (`n`/`g`), and long vertical column aspect ratios
   (up to 1:32, e.g. `48 x 1536` after 90° CCW rotation) without squashing into a square!
2. Contextual Vision Sequence Encoder (Pre-Norm Transformer Encoder with exact width padding mask):
   Captures full-line visual context for vowel harmony and faded-ink recovery.
3. Dual Training Heads:
   - Auxiliary CTC Head on Encoder outputs: enforces strict monotonic visual-to-character
     alignment, eliminating skipping/repetition hallucinations on long book lines.
   - Autoregressive Transformer Decoder: models Mongolian spelling, vowel harmony (`o/u`,
     `ö/ü`, `t/d`, `a/e`), `NNBSP` case suffixes, `MVS`, and `FVS1-4`.
4. Compact (~24M params): trains fast on Colab T4/L4 or RTX 4090 and runs in milliseconds on CPU/MPS.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn


@dataclass
class HybridOCRConfig:
    """Model architecture hyperparameters (serialized inside every checkpoint)."""

    vocab_size: int
    pad_id: int = 0
    bos_id: int = 1
    eos_id: int = 2
    blank_id: int = 4
    img_height: int = 48
    horiz_downsample: int = 4
    d_model: int = 384
    nhead: int = 6
    enc_layers: int = 4
    dec_layers: int = 4
    dim_feedforward: int = 1536
    dropout: float = 0.1
    max_pos_len: int = 1024

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> HybridOCRConfig:
        valid_fields = {f for f in cls.__dataclass_fields__}
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered)


@dataclass(frozen=True)
class DecodeResult:
    """Decoded hypothesis with per-token confidence scores (for LM reranking & Web UI highlighting)."""

    token_ids: list[int]
    token_probs: list[float]
    log_prob: float

    @property
    def mean_confidence(self) -> float:
        return sum(self.token_probs) / len(self.token_probs) if self.token_probs else 1.0


class _ResBlock(nn.Module):
    """Residual block supporting anisotropic strides `(stride_h, stride_w)` for OCR strips."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        stride: tuple[int, int] = (1, 1),
    ) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.act = nn.GELU()

        if stride != (1, 1) or in_ch != out_ch:
            self.shortcut: nn.Module = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.act(out + self.shortcut(x))


class AnisotropicOCRBackbone(nn.Module):
    """Extracts a `(B, W//downsample_w, d_model)` visual feature sequence from `(B, 3, H, W)` strips.

    Supports both:
    - v1/v2 (`img_height=48, horiz_downsample=4`): H: 48->24->12->6->3->1, W: W->W/4
    - v3 high-res (`img_height=64, horiz_downsample=2`): H: 64->32->16->8->4->1, W: W->W/2
      (2.67x higher horizontal resolution per vertical unit, eliminating dense Mongolian
      tooth merging like `a+n` in `ᠤᠯᠠᠭᠠᠨᠮᠥ᠋ᠴᠢᠷ`!)
    """

    DOWNSAMPLE_W = 4

    def __init__(
        self,
        d_model: int = 384,
        *,
        img_height: int = 48,
        horiz_downsample: int = 4,
    ) -> None:
        super().__init__()
        if horiz_downsample not in {2, 4}:
            raise ValueError(f"horiz_downsample must be 2 or 4, got {horiz_downsample}")
        self.downsample_w = horiz_downsample
        self.DOWNSAMPLE_W = horiz_downsample

        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=(2, 2), padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
        )  # H: H->H/2, W: W->W/2

        stage1_w_stride = 2 if horiz_downsample == 4 else 1
        self.stage1 = nn.Sequential(
            _ResBlock(64, 128, stride=(2, stage1_w_stride)),  # H: H/2->H/4, W: W/2 or W/4
            _ResBlock(128, 128, stride=(1, 1)),
        )
        self.stage2 = nn.Sequential(
            _ResBlock(128, 256, stride=(2, 1)),  # H: H/4->H/8
            _ResBlock(256, 256, stride=(1, 1)),
            _ResBlock(256, 256, stride=(1, 1)),
        )
        self.stage3 = nn.Sequential(
            _ResBlock(256, d_model, stride=(2, 1)),  # H: H/8->H/16 (3 for H=48, 4 for H=64)
            _ResBlock(d_model, d_model, stride=(1, 1)),
            _ResBlock(d_model, d_model, stride=(1, 1)),
        )
        collapse_k = max(1, img_height // 16)
        self.collapse_h = nn.Sequential(
            nn.Conv2d(
                d_model, d_model, kernel_size=(collapse_k, 1), stride=(collapse_k, 1), padding=0, bias=False
            ),
            nn.BatchNorm2d(d_model),
            nn.GELU(),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        x = self.stem(images)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.collapse_h(x)  # (B, d_model, 1, T)
        if x.size(2) != 1:
            x = F.adaptive_avg_pool2d(x, (1, x.size(3)))
        return x.squeeze(2).transpose(1, 2).contiguous()  # (B, T, d_model)


class SinusoidalPositionalEncoding(nn.Module):
    """Standard sinusoidal 1D positional encoding for variable-length sequences."""

    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 1024) -> None:
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)  # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.size(1)
        pe: torch.Tensor = self.pe  # type: ignore[assignment]
        if seq_len > pe.size(1):
            raise ValueError(
                f"Sequence length {seq_len} exceeds max_pos_len {pe.size(1)}. Increase max_pos_len."
            )
        return self.dropout(x + pe[:, :seq_len])


class MongolianHybridOCR(nn.Module):
    """Hybrid CTC + Autoregressive Transformer Decoder for strict Unicode Mongolian OCR."""

    def __init__(self, cfg: HybridOCRConfig) -> None:
        super().__init__()
        self.cfg = cfg

        self.backbone = AnisotropicOCRBackbone(
            d_model=cfg.d_model,
            img_height=cfg.img_height,
            horiz_downsample=cfg.horiz_downsample,
        )
        self.enc_pos = SinusoidalPositionalEncoding(
            cfg.d_model, dropout=cfg.dropout, max_len=cfg.max_pos_len
        )
        enc_layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.nhead,
            dim_feedforward=cfg.dim_feedforward,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            enc_layer, num_layers=cfg.enc_layers, enable_nested_tensor=False
        )
        self.enc_norm = nn.LayerNorm(cfg.d_model)

        # Auxiliary CTC head for monotonic visual alignment
        self.ctc_head = nn.Linear(cfg.d_model, cfg.vocab_size)

        # Autoregressive Transformer Decoder for contextual Mongolian spelling & control chars
        self.tok_embed = nn.Embedding(cfg.vocab_size, cfg.d_model, padding_idx=cfg.pad_id)
        self.dec_pos = SinusoidalPositionalEncoding(
            cfg.d_model, dropout=cfg.dropout, max_len=cfg.max_pos_len
        )
        dec_layer = nn.TransformerDecoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.nhead,
            dim_feedforward=cfg.dim_feedforward,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=cfg.dec_layers)
        self.dec_norm = nn.LayerNorm(cfg.d_model)
        self.dec_out_proj = nn.Linear(cfg.d_model, cfg.vocab_size)

        self._init_parameters()

    def _init_parameters(self) -> None:
        for name, param in self.named_parameters():
            if param.dim() > 1 and "backbone" not in name:
                nn.init.xavier_uniform_(param)

    def encode_images(
        self,
        images: torch.Tensor,
        image_widths: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode variable-width image batch into contextual visual memory.

        Returns:
            memory: (B, T, d_model)
            enc_lens: (B,) valid visual sequence length per sample
            src_key_padding_mask: (B, T) bool mask (True = padded/ignored)
        """
        feat = self.backbone(images)  # (B, T, d_model)
        bsz, seq_len, _ = feat.shape
        device = feat.device

        if image_widths is None:
            enc_lens = torch.full((bsz,), seq_len, dtype=torch.long, device=device)
        else:
            enc_lens = torch.clamp(
                (image_widths.to(device) + self.backbone.DOWNSAMPLE_W - 1)
                // self.backbone.DOWNSAMPLE_W,
                min=1,
                max=seq_len,
            )

        positions = torch.arange(seq_len, device=device).unsqueeze(0)  # (1, T)
        src_key_padding_mask = positions >= enc_lens.unsqueeze(1)  # (B, T)

        memory = self.encoder(self.enc_pos(feat), src_key_padding_mask=src_key_padding_mask)
        memory = self.enc_norm(memory)
        return memory, enc_lens, src_key_padding_mask

    def decode_step(
        self,
        dec_in: torch.Tensor,
        memory: torch.Tensor,
        memory_key_padding_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Run autoregressive Transformer Decoder and return logits `(B, L, vocab_size)`."""
        seq_len = dec_in.size(1)
        device = dec_in.device
        tgt_mask = torch.triu(
            torch.ones((seq_len, seq_len), dtype=torch.bool, device=device), diagonal=1
        )
        tgt_key_padding_mask = dec_in == self.cfg.pad_id

        emb = self.tok_embed(dec_in) * math.sqrt(self.cfg.d_model)
        emb = self.dec_pos(emb)

        dec_out = self.decoder(
            tgt=emb,
            memory=memory,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
            memory_key_padding_mask=memory_key_padding_mask,
        )
        return self.dec_out_proj(self.dec_norm(dec_out))

    def forward(
        self,
        images: torch.Tensor,
        dec_in: torch.Tensor,
        image_widths: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Training forward pass returning both Decoder logits and CTC log-probabilities."""
        memory, enc_lens, src_pad_mask = self.encode_images(images, image_widths)
        ctc_log_probs = F.log_softmax(self.ctc_head(memory), dim=-1)  # (B, T, V)
        dec_logits = self.decode_step(dec_in, memory, src_pad_mask)  # (B, L, V)
        return {
            "dec_logits": dec_logits,
            "ctc_log_probs": ctc_log_probs,
            "enc_lens": enc_lens,
        }

    def compute_loss(
        self,
        outputs: dict[str, torch.Tensor],
        dec_tgt: torch.Tensor,
        ctc_targets: torch.Tensor,
        ctc_target_lengths: torch.Tensor,
        *,
        ctc_weight: float = 0.30,
        label_smoothing: float = 0.05,
    ) -> dict[str, torch.Tensor]:
        """Compute joint Hybrid CTC + Label-Smoothed Cross-Entropy Decoder loss."""
        dec_logits = outputs["dec_logits"]  # (B, L, V)
        dec_loss = F.cross_entropy(
            dec_logits.reshape(-1, dec_logits.size(-1)),
            dec_tgt.reshape(-1),
            ignore_index=self.cfg.pad_id,
            label_smoothing=label_smoothing,
        )

        # CTC loss expects (T, B, V) in fp32 for numerical stability
        ctc_log_probs = outputs["ctc_log_probs"].transpose(0, 1).float()
        enc_lens = outputs["enc_lens"].to(dtype=torch.long)
        ctc_loss = F.ctc_loss(
            ctc_log_probs,
            ctc_targets.to(ctc_log_probs.device, dtype=torch.long),
            enc_lens,
            ctc_target_lengths.to(ctc_log_probs.device, dtype=torch.long),
            blank=self.cfg.blank_id,
            reduction="mean",
            zero_infinity=True,
        )

        total_loss = (1.0 - ctc_weight) * dec_loss + ctc_weight * ctc_loss
        return {
            "loss": total_loss,
            "dec_loss": dec_loss.detach(),
            "ctc_loss": ctc_loss.detach(),
        }

    @torch.no_grad()
    def greedy_decode(
        self,
        images: torch.Tensor,
        image_widths: torch.Tensor | None = None,
        *,
        max_len: int = 160,
    ) -> list[DecodeResult]:
        """Fast batched greedy decoding with per-token probabilities."""
        self.eval()
        memory, _, src_pad_mask = self.encode_images(images, image_widths)
        bsz = images.size(0)
        device = images.device

        ys = torch.full((bsz, 1), self.cfg.bos_id, dtype=torch.long, device=device)
        finished = torch.zeros(bsz, dtype=torch.bool, device=device)
        probs_hist: list[list[float]] = [[] for _ in range(bsz)]
        log_probs_sum = [0.0] * bsz

        for _ in range(max_len):
            logits = self.decode_step(ys, memory, src_pad_mask)[:, -1, :]  # (B, V)
            log_probs = F.log_softmax(logits, dim=-1)
            next_lp, next_tok = log_probs.max(dim=-1)

            next_tok = torch.where(finished, torch.full_like(next_tok, self.cfg.eos_id), next_tok)
            ys = torch.cat([ys, next_tok.unsqueeze(1)], dim=1)

            for i in range(bsz):
                if not finished[i]:
                    tok_i = int(next_tok[i].item())
                    if tok_i == self.cfg.eos_id:
                        finished[i] = True
                    else:
                        lp_i = float(next_lp[i].item())
                        probs_hist[i].append(math.exp(lp_i))
                        log_probs_sum[i] += lp_i
            if bool(finished.all()):
                break

        results: list[DecodeResult] = []
        for i in range(bsz):
            seq = ys[i, 1:].tolist()
            if self.cfg.eos_id in seq:
                seq = seq[: seq.index(self.cfg.eos_id)]
            results.append(
                DecodeResult(
                    token_ids=seq,
                    token_probs=probs_hist[i][: len(seq)],
                    log_prob=log_probs_sum[i],
                )
            )
        return results

    @torch.no_grad()
    def beam_search_decode(
        self,
        images: torch.Tensor,
        image_widths: torch.Tensor | None = None,
        *,
        beam_size: int = 5,
        max_len: int = 160,
        length_penalty: float = 0.6,
    ) -> list[list[DecodeResult]]:
        """Length-normalized beam search returning Top-K candidates per image for LM reranking."""
        self.eval()
        memory, _, src_pad_mask = self.encode_images(images, image_widths)
        bsz = images.size(0)
        device = images.device
        all_results: list[list[DecodeResult]] = []

        for b in range(bsz):
            mem_b = memory[b : b + 1]  # (1, T, D)
            mask_b = src_pad_mask[b : b + 1]  # (1, T)

            # Each beam: (tokens_list_incl_bos, token_probs, cumulative_log_prob, is_done)
            beams: list[tuple[list[int], list[float], float, bool]] = [
                ([self.cfg.bos_id], [], 0.0, False)
            ]

            for _ in range(max_len):
                active_indices = [idx for idx, bm in enumerate(beams) if not bm[3]]
                if not active_indices:
                    break

                max_l = max(len(beams[idx][0]) for idx in active_indices)
                inp = torch.full(
                    (len(active_indices), max_l), self.cfg.pad_id, dtype=torch.long, device=device
                )
                for row, idx in enumerate(active_indices):
                    toks = beams[idx][0]
                    inp[row, : len(toks)] = torch.tensor(toks, dtype=torch.long, device=device)

                mem_exp = mem_b.expand(len(active_indices), -1, -1)
                mask_exp = mask_b.expand(len(active_indices), -1)
                logits = self.decode_step(inp, mem_exp, mask_exp)  # (A, L, V)

                next_candidates: list[tuple[list[int], list[float], float, bool]] = [
                    bm for bm in beams if bm[3]
                ]
                for row, idx in enumerate(active_indices):
                    toks, probs, cum_lp, _ = beams[idx]
                    step_lp = F.log_softmax(logits[row, len(toks) - 1], dim=-1)
                    top_lp, top_tok = torch.topk(step_lp, k=beam_size)
                    for lp_val, tok_val in zip(top_lp.tolist(), top_tok.tolist()):
                        if tok_val == self.cfg.eos_id:
                            next_candidates.append((toks, probs, cum_lp + lp_val, True))
                        else:
                            next_candidates.append(
                                (toks + [tok_val], probs + [math.exp(lp_val)], cum_lp + lp_val, False)
                            )

                def _score(cand: tuple[list[int], list[float], float, bool]) -> float:
                    length = max(1, len(cand[0]) - 1)
                    norm = ((5.0 + length) / 6.0) ** length_penalty
                    return cand[2] / norm

                next_candidates.sort(key=_score, reverse=True)
                beams = next_candidates[:beam_size]

            sample_hyps = [
                DecodeResult(token_ids=bm[0][1:], token_probs=bm[1], log_prob=bm[2])
                for bm in beams
            ]
            all_results.append(sample_hyps)

        return all_results

    @torch.no_grad()
    def ctc_greedy_decode(
        self,
        images: torch.Tensor,
        image_widths: torch.Tensor | None = None,
    ) -> list[list[int]]:
        """Ultra-fast CTC-only greedy decode from the Encoder (for diagnostics & latency comparison)."""
        self.eval()
        memory, enc_lens, _ = self.encode_images(images, image_widths)
        pred_ids = self.ctc_head(memory).argmax(dim=-1)  # (B, T)
        return [pred_ids[i, : int(enc_lens[i].item())].tolist() for i in range(images.size(0))]

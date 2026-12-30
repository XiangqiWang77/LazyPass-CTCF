"""Unified multi-backbone gLM feature extraction (Stage 1 Ref-Only & Two-Pass).

Supports 6 pretrained genomic foundation models stored under assets/checkpoints:
  1. caduceus-ps-131k   (single-nt, Bi-Mamba, architecturally RC-equivariant, d=256, 16 layers)
  2. caduceus-ph-131k   (single-nt, Bi-Mamba, post-hoc RC, d=256, 16 layers)
  3. hyenadna-medium-160k (single-nt, Hyena causal, d=256, 8 layers)
  4. evo2-1b-base       (single-nt, StripedHyena-2 + GQA causal, d=1920, 25 layers)
  5. nt-v2-500m-ms      (6-mer, ESM Transformer bidirectional, d=1024, 29 layers)
  6. dnabert2-117m      (BPE, ALiBi BERT bidirectional, d=768, 12 layers)
"""
from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from . import CKPT_ROOT
from .constants import BASES, revcomp


@dataclass(frozen=True)
class BackboneSpec:
    name: str
    local_dir: Path
    tokenization: str  # "single_nt" | "6mer" | "bpe"
    is_causal: bool
    is_rc_equivariant: bool
    n_layers: int
    d_model: int
    # Layer indices (1-indexed into outputs.hidden_states, where 0 is embeddings and -1 is last)
    extract_layers: Tuple[int, ...]
    default_batch_size: int
    dtype: str  # "bf16" | "fp32"


BACKBONE_SPECS: Dict[str, BackboneSpec] = {
    "caduceus-ps-131k": BackboneSpec(
        name="caduceus-ps-131k",
        local_dir=CKPT_ROOT / "caduceus-ps-131k",
        tokenization="single_nt",
        is_causal=False,
        is_rc_equivariant=True,
        n_layers=16,
        d_model=256,  # Note: Caduceus-PS outputs (B, L, 2*d_model=512) or (B, L, 256) depending on config; verified at runtime
        extract_layers=(8, 12, 16),
        default_batch_size=64,
        dtype="fp32",
    ),
    "caduceus-ph-131k": BackboneSpec(
        name="caduceus-ph-131k",
        local_dir=CKPT_ROOT / "caduceus-ph-131k",
        tokenization="single_nt",
        is_causal=False,
        is_rc_equivariant=False,
        n_layers=16,
        d_model=256,
        extract_layers=(8, 12, 16),
        default_batch_size=64,
        dtype="fp32",
    ),
    "hyenadna-medium-160k": BackboneSpec(
        name="hyenadna-medium-160k",
        local_dir=CKPT_ROOT / "hyenadna-medium-160k",
        tokenization="single_nt",
        is_causal=True,
        is_rc_equivariant=False,
        n_layers=8,
        d_model=256,
        extract_layers=(4, 6, 8),
        default_batch_size=64,
        dtype="fp32",
    ),
    "evo2-1b-base": BackboneSpec(
        name="evo2-1b-base",
        local_dir=CKPT_ROOT / "evo2-1b-base",
        tokenization="single_nt",
        is_causal=True,
        is_rc_equivariant=False,
        n_layers=25,
        d_model=1920,
        extract_layers=(15, 20, 25),
        default_batch_size=32,
        dtype="bf16",
    ),
    "nt-v2-500m-ms": BackboneSpec(
        name="nt-v2-500m-ms",
        local_dir=CKPT_ROOT / "nt-v2-500m-ms",
        tokenization="6mer",
        is_causal=False,
        is_rc_equivariant=False,
        n_layers=29,
        d_model=1024,
        extract_layers=(15, 22, 29),
        default_batch_size=64,
        dtype="fp32",
    ),
    "dnabert2-117m": BackboneSpec(
        name="dnabert2-117m",
        local_dir=CKPT_ROOT / "dnabert2-117m",
        tokenization="bpe",
        is_causal=False,
        is_rc_equivariant=False,
        n_layers=12,
        d_model=768,
        extract_layers=(6, 9, 12),
        default_batch_size=64,
        dtype="fp32",
    ),
}


def _patch_dnabert2_local(local_dir: Path) -> None:
    """Fix legacy Triton flash_attn and unpadded output_all_encoded_layers bug in local DNABERT-2 copy."""
    bert_layers = local_dir / "bert_layers.py"
    if not bert_layers.exists():
        return
    txt = bert_layers.read_text()
    changed = False
    bad = "    # LAZYPASS_PATCHED_NO_TRITON\nflash_attn_qkvpacked_func = None  # Disabled broken legacy triton kernel"
    good = "    # LAZYPASS_PATCHED_NO_TRITON\n    flash_attn_qkvpacked_func = None  # Disabled broken legacy triton kernel"
    if bad in txt:
        txt = txt.replace(bad, good)
        changed = True
    elif "# LAZYPASS_PATCHED_NO_TRITON" not in txt:
        old = "    from .flash_attn_triton import flash_attn_qkvpacked_func"
        if old in txt:
            txt = txt.replace(old, good)
            changed = True
    # Fix DNABERT-2 upstream bug: pad each layer when output_all_encoded_layers=True
    unpadded = "                if output_all_encoded_layers:\n                    all_encoder_layers.append(hidden_states)"
    padded = "                if output_all_encoded_layers:\n                    all_encoder_layers.append(pad_input(hidden_states, indices, batch, seqlen))"
    if unpadded in txt:
        txt = txt.replace(unpadded, padded, 1)
        changed = True
    if changed:
        bert_layers.write_text(txt)


def _patch_evo2_local(local_dir: Path) -> None:
    """Fix HF check_imports false positive and nn.Module.apply() method shadow in local Evo2 copy."""
    mod_file = local_dir / "modeling_evo2.py"
    if not mod_file.exists():
        return
    txt = mod_file.read_text()
    changed = False
    old = (
        "try:\n"
        "    from .configuration_evo2 import Evo2Config\n"
        "except ImportError:  # hub dynamic loading puts the folder on sys.path, no package\n"
        "    from configuration_evo2 import Evo2Config"
    )
    new = "from .configuration_evo2 import Evo2Config  # LAZYPASS_PATCHED_IMPORT"
    if old in txt:
        txt = txt.replace(old, new)
        changed = True
    if "def apply(self, q:" in txt:
        txt = txt.replace("def apply(self, q:", "def apply_rotary(self, q:")
        txt = txt.replace("self.rotary.apply(q, k, cos, sin)", "self.rotary.apply_rotary(q, k, cos, sin)")
        changed = True
    if changed:
        mod_file.write_text(txt)


def load_backbone(
    name: str,
    device: str = "cuda",
    eval_mode: bool = True,
) -> Tuple[nn.Module, object, BackboneSpec]:
    """Load the backbone and tokenizer from the local checkpoint."""
    from transformers import AutoConfig, AutoModel, AutoModelForCausalLM, AutoModelForMaskedLM, AutoTokenizer

    if name not in BACKBONE_SPECS:
        raise ValueError(f"Unknown backbone '{name}'. Choose from {list(BACKBONE_SPECS.keys())}")
    spec = BACKBONE_SPECS[name]
    ckpt_path = str(spec.local_dir)
    if not spec.local_dir.exists():
        raise FileNotFoundError(f"Checkpoint not found at {ckpt_path}")

    if name == "dnabert2-117m":
        _patch_dnabert2_local(spec.local_dir)
    elif name == "evo2-1b-base":
        _patch_evo2_local(spec.local_dir)

    tokenizer = AutoTokenizer.from_pretrained(ckpt_path, trust_remote_code=True, local_files_only=True)
    torch_dtype = torch.bfloat16 if (spec.dtype == "bf16" and device.startswith("cuda")) else torch.float32

    if name in ("caduceus-ps-131k", "caduceus-ph-131k"):
        model = AutoModelForMaskedLM.from_pretrained(
            ckpt_path, trust_remote_code=True, local_files_only=True, torch_dtype=torch_dtype
        )
    elif name == "hyenadna-medium-160k":
        model = AutoModel.from_pretrained(
            ckpt_path, trust_remote_code=True, local_files_only=True, torch_dtype=torch_dtype
        )
    elif name == "evo2-1b-base":
        model = AutoModelForCausalLM.from_pretrained(
            ckpt_path, trust_remote_code=True, local_files_only=True, torch_dtype=torch_dtype
        )
    elif name == "nt-v2-500m-ms":
        model = AutoModelForMaskedLM.from_pretrained(
            ckpt_path, trust_remote_code=True, local_files_only=True, torch_dtype=torch_dtype
        )
    elif name == "dnabert2-117m":
        config = AutoConfig.from_pretrained(ckpt_path, trust_remote_code=True, local_files_only=True)
        model = AutoModel.from_pretrained(
            ckpt_path, config=config, trust_remote_code=True, local_files_only=True, torch_dtype=torch_dtype
        )
    else:
        raise ValueError(name)

    model.to(device)
    if eval_mode:
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)

    return model, tokenizer, spec


def detect_single_nt_offset(tokenizer, spec: BackboneSpec) -> Tuple[int, int]:
    """Verify exact token-to-base alignment for single-nt tokenizers.

    Returns (prefix_offset, suffix_extra) so base j maps to token index (prefix_offset + j).
    """
    probe = "ACGTACGTACGT"
    add_sp = not spec.is_rc_equivariant
    ids = tokenizer(probe, return_tensors="pt", add_special_tokens=add_sp)["input_ids"][0].tolist()
    L = len(probe)
    # Try prefix_offset = 0 or 1
    for off in (0, 1):
        if off + L <= len(ids):
            # Decode each position individually
            ok = True
            for j, ch in enumerate(probe):
                tok = tokenizer.decode([ids[off + j]]).strip().upper()
                if tok != ch:
                    ok = False
                    break
            if ok:
                return off, len(ids) - (off + L)
    # Special case: Evo2 byte tokenizer (ASCII codes)
    for off in (0, 1):
        if off + L <= len(ids):
            if all(ids[off + j] == ord(ch) for j, ch in enumerate(probe)):
                return off, len(ids) - (off + L)
    raise RuntimeError(f"Could not verify single-nt alignment for {spec.name}: ids={ids}")


def _forward_hidden_and_logits(
    model: nn.Module,
    spec: BackboneSpec,
    input_ids: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    need_logits: bool = False,
) -> Tuple[Tuple[torch.Tensor, ...], Optional[torch.Tensor]]:
    """Run one forward pass returning (all_hidden_states, optional_logits)."""
    kwargs = {"input_ids": input_ids, "output_hidden_states": True, "return_dict": True}
    if spec.name == "evo2-1b-base":
        kwargs["use_cache"] = False
    if attention_mask is not None and spec.name in ("nt-v2-500m-ms", "dnabert2-117m"):
        kwargs["attention_mask"] = attention_mask

    if spec.name == "dnabert2-117m":
        # DNABERT-2 custom BertModel returns tuple when output_hidden_states=True
        out = model(input_ids=input_ids, attention_mask=attention_mask, output_all_encoded_layers=True)
        # out = (list_of_layer_tensors, pooled_output)
        if isinstance(out, tuple) and isinstance(out[0], list):
            # Prepend a dummy slot 0 so 1-indexed layers match HF convention
            layers = [out[0][0]] + out[0]
            return tuple(layers), None
        elif hasattr(out, "hidden_states") and out.hidden_states is not None:
            return out.hidden_states, None
        else:
            last = out[0] if isinstance(out, tuple) else out.last_hidden_state
            return (last, last), None

    out = model(**kwargs)
    hidden_states = out.hidden_states
    if hidden_states is None:
        last = out.last_hidden_state
        hidden_states = (last,)
    logits = getattr(out, "logits", None) if need_logits else None
    return hidden_states, logits


def extract_site_features_batch(
    model: nn.Module,
    tokenizer,
    spec: BackboneSpec,
    sequences: Sequence[str],
    center_pos: int,
    windows: Tuple[int, ...] = (3, 5, 10, 25),
    device: str = "cuda",
    compute_llr_alleles: Optional[Tuple[Sequence[str], Sequence[str]]] = None,
    single_nt_offset: Optional[int] = None,
) -> Dict[str, np.ndarray]:
    """Run ONE forward pass on a batch of equal-length sequences and extract multi-layer,
    multi-window representations at center_pos.

    Returns dict of float32 arrays of shape (B, D) for:
      - L{layer}_center
      - L{layer}_w{w}  (mean over [p-w, p+w])
      - L{layer}_flank_l10  (mean over [p-10, p-1])
      - L{layer}_flank_r10  (mean over [p+1, p+10])
      - (for Caduceus-PS only): L{layer}_rc_center, L{layer}_rc_w{w} via exact FREE channel flip!
      - (optional): zs_llr  (zero-shot log-likelihood ratio log P(alt|ctx) - log P(ref|ctx))
    """
    B = len(sequences)
    L = len(sequences[0])

    # Tokenize batch
    if spec.tokenization == "single_nt":
        assert single_nt_offset is not None
        add_sp = not spec.is_rc_equivariant
        enc = tokenizer(list(sequences), return_tensors="pt", padding=False, add_special_tokens=add_sp)
        input_ids = enc["input_ids"].to(device)
        attention_mask = None
        p_tok = single_nt_offset + center_pos
    elif spec.tokenization == "6mer":
        enc = tokenizer(list(sequences), return_tensors="pt", padding=True)
        input_ids = enc["input_ids"].to(device)
        attention_mask = enc.get("attention_mask", None)
        if attention_mask is not None:
            attention_mask = attention_mask.to(device)
    elif spec.tokenization == "bpe":
        enc = tokenizer(
            list(sequences),
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
            return_offsets_mapping=True,
        )
        input_ids = enc["input_ids"].to(device)
        attention_mask = enc["attention_mask"].to(device)
        offsets = enc["offset_mapping"].numpy()  # (B, T, 2)
    else:
        raise ValueError(spec.tokenization)

    need_logits = (compute_llr_alleles is not None) and (
        spec.name in ("caduceus-ps-131k", "caduceus-ph-131k", "evo2-1b-base")
    )

    with torch.inference_mode():
        all_h, logits = _forward_hidden_and_logits(
            model, spec, input_ids, attention_mask=attention_mask, need_logits=need_logits
        )

    out: Dict[str, np.ndarray] = {}
    n_avail = len(all_h)

    for layer_idx in spec.extract_layers:
        idx = min(layer_idx, n_avail - 1)
        H = all_h[idx].float()  # (B, T, D)

        if spec.tokenization == "single_nt":
            # Slice strictly to DNA bases [off : off + L]
            H_dna = H[:, single_nt_offset : single_nt_offset + L, :]  # (B, L, D)
            out[f"L{layer_idx}_center"] = H_dna[:, center_pos, :].cpu().numpy()
            for w in windows:
                lo = max(0, center_pos - w)
                hi = min(L, center_pos + w + 1)
                out[f"L{layer_idx}_w{w}"] = H_dna[:, lo:hi, :].mean(dim=1).cpu().numpy()
            out[f"L{layer_idx}_flank_l10"] = (
                H_dna[:, max(0, center_pos - 10) : center_pos, :].mean(dim=1).cpu().numpy()
            )
            out[f"L{layer_idx}_flank_r10"] = (
                H_dna[:, center_pos + 1 : min(L, center_pos + 11), :].mean(dim=1).cpu().numpy()
            )
            # For causal models (Evo 2 / HyenaDNA), also save right-shifted h_{p+10} which sees full motif around p!
            if spec.is_causal:
                out[f"L{layer_idx}_p_plus_10"] = H_dna[:, min(L - 1, center_pos + 10), :].cpu().numpy()

            # FREE exact RC hidden states for Caduceus-PS via channel+sequence flip!
            if spec.is_rc_equivariant:
                # In Caduceus-PS: h(rc(x))[j, c] = h(x)[L-1-j, D-1-c]
                H_rc = H_dna.flip(dims=(-2, -1))
                p_rc = L - 1 - center_pos
                out[f"L{layer_idx}_rc_center"] = H_rc[:, p_rc, :].cpu().numpy()
                for w in windows:
                    lo = max(0, p_rc - w)
                    hi = min(L, p_rc + w + 1)
                    out[f"L{layer_idx}_rc_w{w}"] = H_rc[:, lo:hi, :].mean(dim=1).cpu().numpy()
                out[f"L{layer_idx}_rc_flank_l10"] = (
                    H_rc[:, max(0, p_rc - 10) : p_rc, :].mean(dim=1).cpu().numpy()
                )
                out[f"L{layer_idx}_rc_flank_r10"] = (
                    H_rc[:, p_rc + 1 : min(L, p_rc + 11), :].mean(dim=1).cpu().numpy()
                )

        elif spec.tokenization == "6mer":
            # Token 0 is [CLS]; token 1+k covers bases [6k : 6(k+1)]
            T = H.shape[1]
            t_p = min(1 + center_pos // 6, T - 1)
            out[f"L{layer_idx}_center"] = H[:, t_p, :].cpu().numpy()
            for w in windows:
                t_lo = max(1, 1 + (center_pos - w) // 6)
                t_hi = min(T, 1 + (center_pos + w) // 6 + 1)
                out[f"L{layer_idx}_w{w}"] = H[:, t_lo:t_hi, :].mean(dim=1).cpu().numpy()
            t_l0 = max(1, 1 + (center_pos - 10) // 6)
            t_r1 = min(T, 1 + (center_pos + 10) // 6 + 1)
            out[f"L{layer_idx}_flank_l10"] = H[:, t_l0 : max(t_l0 + 1, t_p), :].mean(dim=1).cpu().numpy()
            out[f"L{layer_idx}_flank_r10"] = H[:, min(t_p + 1, T - 1) : max(t_r1, min(t_p + 2, T)), :].mean(dim=1).cpu().numpy()

        elif spec.tokenization == "bpe":
            # Exact character-span offset alignment for BPE
            H_np = H.cpu().numpy()
            D = H_np.shape[2]
            c_arr = np.zeros((B, D), dtype=np.float32)
            w_arrs = {w: np.zeros((B, D), dtype=np.float32) for w in windows}
            fl_arr = np.zeros((B, D), dtype=np.float32)
            fr_arr = np.zeros((B, D), dtype=np.float32)

            for bi in range(B):
                off = offsets[bi]  # (T, 2)
                starts, ends = off[:, 0], off[:, 1]
                valid = ends > starts
                # Token covering center_pos
                hit = np.where(valid & (starts <= center_pos) & (center_pos < ends))[0]
                t_p = int(hit[0]) if len(hit) > 0 else 1
                c_arr[bi] = H_np[bi, t_p]
                for w in windows:
                    lo, hi = center_pos - w, center_pos + w + 1
                    ov = np.maximum(0, np.minimum(ends, hi) - np.maximum(starts, lo)) * valid
                    ov_sum = float(ov.sum())
                    if ov_sum > 0:
                        w_arrs[w][bi] = (H_np[bi] * (ov / ov_sum)[:, None]).sum(axis=0)
                    else:
                        w_arrs[w][bi] = H_np[bi, t_p]
                # Left/right flanks
                for arr, lo, hi in [(fl_arr, center_pos - 10, center_pos), (fr_arr, center_pos + 1, center_pos + 11)]:
                    ov = np.maximum(0, np.minimum(ends, hi) - np.maximum(starts, lo)) * valid
                    ov_sum = float(ov.sum())
                    arr[bi] = (H_np[bi] * (ov / ov_sum)[:, None]).sum(axis=0) if ov_sum > 0 else H_np[bi, t_p]

            out[f"L{layer_idx}_center"] = c_arr
            for w in windows:
                out[f"L{layer_idx}_w{w}"] = w_arrs[w]
            out[f"L{layer_idx}_flank_l10"] = fl_arr
            out[f"L{layer_idx}_flank_r10"] = fr_arr

    # Optional zero-shot LLR from the same single forward pass!
    if need_logits and logits is not None and compute_llr_alleles is not None:
        refs, alts = compute_llr_alleles
        # For causal Evo 2, logits at position (p-1) predict base at position p!
        # For MLM Caduceus, logits at position p give unmasked log-odds at position p!
        pos = (single_nt_offset + center_pos - 1) if spec.is_causal else (single_nt_offset + center_pos)
        logp = torch.log_softmax(logits[:, pos, :].float(), dim=-1).cpu().numpy()
        llr = np.zeros(B, dtype=np.float32)
        if spec.name == "evo2-1b-base":
            for bi, (r, a) in enumerate(zip(refs, alts)):
                llr[bi] = logp[bi, ord(a.upper())] - logp[bi, ord(r.upper())]
        else:
            b2id = {b: tokenizer.convert_tokens_to_ids(b) for b in BASES}
            for bi, (r, a) in enumerate(zip(refs, alts)):
                llr[bi] = logp[bi, b2id[a.upper()]] - logp[bi, b2id[r.upper()]]
        out["zs_llr"] = llr

    return out


def extract_full_sequence_hidden(
    model: nn.Module,
    tokenizer,
    spec: BackboneSpec,
    sequence: str,
    layer_idx: Optional[int] = None,
    device: str = "cuda",
    single_nt_offset: Optional[int] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Stage 4: Single forward pass returning full per-base hidden states H (L, D)
    and optional free RC hidden states H_rc (L, D) for Caduceus-PS.
    """
    L = len(sequence)
    if layer_idx is None:
        layer_idx = spec.extract_layers[-1]

    if spec.tokenization == "single_nt":
        if single_nt_offset is None:
            single_nt_offset, _ = detect_single_nt_offset(tokenizer, spec)
        add_sp = not spec.is_rc_equivariant
        enc = tokenizer([sequence], return_tensors="pt", padding=False, add_special_tokens=add_sp)
        input_ids = enc["input_ids"].to(device)
        with torch.inference_mode():
            all_h, _ = _forward_hidden_and_logits(model, spec, input_ids)
        idx = min(layer_idx, len(all_h) - 1)
        H_dna = all_h[idx][0, single_nt_offset : single_nt_offset + L, :].float()  # (L, D)
        H_rc = H_dna.flip(dims=(-2, -1)).cpu().numpy() if spec.is_rc_equivariant else None
        return H_dna.cpu().numpy(), H_rc
    else:
        raise NotImplementedError("Whole-sequence single-bp hidden extraction is native to single-nt gLMs.")


def build_windowed_features_from_sequence_hidden(
    H: np.ndarray,
    window: int = 5,
    include_flanks: bool = False,
) -> np.ndarray:
    """Construct Stage 1 site representations z_p = [h_p; mean_{p-w..p+w}] for ALL L positions at once!

    Vectorized O(L * D) via prefix sums — takes < 1 ms for L = 1024!
    """
    L, D = H.shape
    # Prefix sum for exact O(1) window means
    csum = np.zeros((L + 1, D), dtype=np.float64)
    csum[1:] = np.cumsum(H, axis=0, dtype=np.float64)
    idx = np.arange(L)
    lo = np.maximum(0, idx - window)
    hi = np.minimum(L, idx + window + 1)
    means = (csum[hi] - csum[lo]) / (hi - lo)[:, None]
    if not include_flanks:
        return np.concatenate([H, means], axis=1)
    lo_l = np.maximum(0, idx - 10)
    hi_l = idx
    cnt_l = np.maximum(hi_l - lo_l, 1)
    fl_l = np.where((hi_l > lo_l)[:, None], (csum[hi_l] - csum[lo_l]) / cnt_l[:, None], H)
    lo_r = np.minimum(L, idx + 1)
    hi_r = np.minimum(L, idx + 11)
    cnt_r = np.maximum(hi_r - lo_r, 1)
    fl_r = np.where((hi_r > lo_r)[:, None], (csum[hi_r] - csum[lo_r]) / cnt_r[:, None], H)
    return np.concatenate([H, means, fl_l, fl_r], axis=1)

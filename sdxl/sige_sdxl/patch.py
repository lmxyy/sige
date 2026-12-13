"""Patch a diffusers SDXL ``UNet2DConditionModel`` in place with SIGE wrappers."""

from typing import Dict, Optional, Sequence, Tuple

import torch
from torch import nn
from torch.nn import functional as F

from sige.nn import SIGEModel, SIGEModule
from .modules import SIGEDownsample2D, SIGEResnetBlock2D, SIGETransformer2D, SIGEUpsample2D, _SIGEWrapper

CONV_WRAPPERS = (SIGEResnetBlock2D, SIGEDownsample2D, SIGEUpsample2D)

# Configurations compared in the experiments.
CONFIGS = ("dense", "sige_conv", "sige_conv_attn")

# Token-selection policies for the transformers at the selection resolution (``TokenPolicy.res``):
#   tile    -- SIGE's own tiles (existing behaviour, SIGE gather/scatter kernels); ``k`` unused
#   tiletok -- tokens of the b x b tiles (b = ``block``) that overlap the edit mask, on the token engine
#   exact   -- only the tokens inside the edit mask
#   attn    -- edit mask + the k tokens that attend most to the edited tokens (reference-pass attention)
#   attnrev -- edit mask + the k tokens the edited tokens attend to most (reverse direction, ablation)
#   random  -- edit mask + k uniformly random tokens
#   near    -- edit mask + the k tokens closest to the mask (distance-based dilation with an exact budget)
POLICIES = ("tile", "tiletok", "exact", "attn", "attnrev", "random", "near")


class TokenPolicy:
    def __init__(self, name: str = "tile", k: int = 0, res: Sequence[int] = (16,), block: int = 4, seed: int = 0,
                 refresh: str = "every_step"):
        assert name in POLICIES, name
        assert refresh in ("every_step", "first_step")
        self.name, self.k, self.block, self.seed, self.refresh = name, int(k), int(block), int(seed), refresh
        self.res = {(r, r) for r in res}  # transformer input resolutions the policy applies to

    @property
    def uses_attention(self) -> bool:
        return self.name in ("attn", "attnrev")

    @property
    def token_engine(self) -> bool:
        return self.name != "tile"

    def tag(self) -> str:
        if self.name == "tile":
            return "tile"
        if self.name == "tiletok":
            return "tiletok%d" % self.block
        if self.name == "exact":
            return "exact"
        return "%s_k%d" % (self.name, self.k)


class SIGEUNet(SIGEModel):
    """Controller for a patched U-Net. ``self.unet`` is the (patched) diffusers model; call it as usual.

    Usage per denoising step (see ``pipeline.SIGESDXLEditor``)::

        sige_unet.set_config("sige_conv_attn")
        sige_unet.set_mode("full");   unet(original latents)   # fills caches
        sige_unet.set_masks(masks)                             # once, after the first full pass
        sige_unet.set_mode("sparse"); unet(edited latents)     # only active blocks are recomputed

    ``set_config("dense")`` makes every wrapper call its original module, i.e. stock SDXL.
    ``set_config("sige_conv")`` keeps the transformers dense (they recompute every token every pass)
    and sparsifies only the convolutional layers.
    """

    def __init__(self, unet: nn.Module):
        super().__init__()
        self.unet = unet
        self.config_name = "sige_conv_attn"
        self.policy = TokenPolicy()
        self._masks = None
        self.selection_stats: Dict = {}

    def transformers(self):
        return [m for m in self.unet.modules() if isinstance(m, SIGETransformer2D)]

    def set_attn_block_size(self, block_size: int):
        """Rebuild the transformers' SIGE gather / scatter with another tile size (no weights involved)."""
        from types import SimpleNamespace
        from sige.nn import Gather, Scatter

        spec = SimpleNamespace(kernel_size=(1, 1), stride=(1, 1), padding=(0, 0))
        for t in self.transformers():
            if tuple(t.gather.block_size) == (block_size, block_size):
                continue
            res = t.gather.input_res
            t.gather = Gather(spec, block_size)
            t.gather.input_res = res
            t.scatter = Scatter(t.gather)
            t.timestamp = None
        self.set_mode(self.mode)

    def forward(self, *args, **kwargs):
        return self.unet(*args, **kwargs)

    def wrappers(self):
        return [m for m in self.unet.modules() if isinstance(m, _SIGEWrapper)]

    def set_config(self, config_name: str):
        assert config_name in CONFIGS, config_name
        self.config_name = config_name
        self.set_mode(self.mode)

    def _wrapper_mode(self, wrapper: _SIGEWrapper, mode: str) -> str:
        if self.config_name == "dense" or mode == "dense":
            return "dense"
        if self.config_name == "sige_conv" and isinstance(wrapper, SIGETransformer2D):
            return "dense"
        return mode

    def set_mode(self, mode: str):
        assert mode in ("dense", "full", "sparse"), mode
        self.mode = mode
        for w in self.wrappers():
            m = self._wrapper_mode(w, mode)
            for sub in w.modules():
                if isinstance(sub, SIGEModule):
                    sub.set_mode(m)

    def set_masks(self, masks: Dict[Tuple[int, int], torch.Tensor]):
        """Reduce the masks to active block indices for every wrapper that is not dense."""
        self.timestamp += 1
        cache = {}
        for w in self.wrappers():
            if w.mode == "dense":
                continue
            for sub in w.modules():
                if isinstance(sub, SIGEModule):
                    sub.set_mask(masks, cache, self.timestamp)
        self._masks = masks
        self.apply_token_policy()

    # ------------------------------------------------------------------ token selection
    def set_token_policy(self, policy: Optional[TokenPolicy]):
        """Choose how the transformers at ``policy.res`` pick the tokens they recompute. Call before the first
        full pass: the attention policies make that pass record the self-attention maps."""
        self.policy = policy or TokenPolicy()
        for t in self.transformers():
            t.sel_idx = None
            t.capture_res = set(self.policy.res) if self.policy.uses_attention else set()
            t.reset_attention()

    def reset_attention(self):
        for t in self.transformers():
            t.reset_attention()

    def aggregated_attention(self, res: Tuple[int, int]) -> Optional[torch.Tensor]:
        """Reference-pass attention [HW, HW] averaged over every transformer layer at ``res``."""
        maps = [t.attention_map() for t in self.transformers() if t.res == res and t.attention_map() is not None]
        return None if not maps else torch.stack(maps).mean(0)

    def apply_token_policy(self):
        """(Re)compute the selected token set of every transformer at the policy resolution. Called by
        set_masks, and after every full pass by the pipeline when the policy reads the attention maps."""
        pol, masks = self.policy, self._masks
        self.selection_stats = {}
        if masks is None:
            return
        for t in self.transformers():
            t.sel_idx = None
            if not pol.token_engine or t.mode == "dense" or t.res not in pol.res:
                continue
            res = t.res
            if res not in self.selection_stats:
                self.selection_stats[res] = self._select(res, masks[res])
            t.sel_idx = self.selection_stats[res]["idx"]

    def _select(self, res: Tuple[int, int], mask: torch.Tensor) -> Dict:
        pol = self.policy
        H, W = res
        m = mask.reshape(-1).bool()
        device = m.device
        n_all = H * W
        if pol.name == "tiletok":
            b = pol.block
            mm = F.max_pool2d(mask.float()[None, None], b, b, ceil_mode=True)
            mm = F.interpolate(mm, scale_factor=b, mode="nearest")[0, 0, :H, :W]
            sel = mm.reshape(-1) > 0
        else:
            sel = m.clone()
            k = min(pol.k, int((~m).sum().item())) if pol.name not in ("exact",) else 0
            if k > 0:
                if pol.name in ("attn", "attnrev"):
                    A = self.aggregated_attention(res)
                    assert A is not None, "attention policy needs a full pass with attention capture first"
                    mf = m.float()
                    # attn: how much token j (query) attends to the edited tokens (keys)
                    # attnrev: how much the edited tokens (queries) attend to token j (key)
                    score = A @ mf if pol.name == "attn" else mf @ A
                elif pol.name == "random":
                    g = torch.Generator(device="cpu").manual_seed(pol.seed)
                    score = torch.rand(n_all, generator=g).to(device)
                elif pol.name == "near":
                    yy, xx = torch.meshgrid(torch.arange(H, device=device), torch.arange(W, device=device), indexing="ij")
                    pts = torch.stack([yy.reshape(-1), xx.reshape(-1)], 1).float()
                    edited = pts[m]
                    if edited.numel() == 0:
                        dist = torch.zeros(n_all, device=device)
                    else:
                        dist = torch.cdist(pts, edited).min(1).values
                    # nearer is better; tiny seeded jitter breaks distance ties without a spatial bias
                    g = torch.Generator(device="cpu").manual_seed(pol.seed)
                    score = -dist + 1e-3 * torch.rand(n_all, generator=g).to(device)
                else:
                    raise NotImplementedError(pol.name)
                score = score.masked_fill(m, float("-inf"))
                extra = torch.topk(score, k).indices
                sel[extra] = True
        idx = torch.nonzero(sel).squeeze(1).contiguous()
        return {"idx": idx, "n_edit": int(m.sum().item()), "n_sel": int(idx.numel()), "n_all": n_all}

    def needs_refresh(self) -> bool:
        return self.policy.uses_attention and self.policy.refresh == "every_step"

    def clear_cache(self):
        for m in self.unet.modules():
            if isinstance(m, SIGEModule):
                m.clear_cache()
        for t in self.transformers():
            t.sel_idx = None
        self._masks = None
        self.selection_stats = {}


def patch_unet(
    unet: nn.Module,
    main_block_size: int = 6,
    shortcut_block_size: int = 4,
    downsample_block_size: int = 5,
    upsample_block_size: int = 6,
    attn_block_size: int = 4,
    verbose: bool = True,
) -> SIGEUNet:
    """Replace ResnetBlock2D / Downsample2D / Upsample2D / Transformer2DModel children with SIGE wrappers.

    The stem (``conv_in``), the output head (``conv_norm_out``/``conv_out``) and the time/text embeddings
    stay dense, as in SIGE's SD1.x port.
    """
    counts = {"ResnetBlock2D": 0, "Downsample2D": 0, "Upsample2D": 0, "Transformer2DModel": 0}
    for parent in list(unet.modules()):
        if isinstance(parent, _SIGEWrapper):
            continue
        for name, child in list(parent.named_children()):
            cls = type(child).__name__
            if cls == "ResnetBlock2D":
                new = SIGEResnetBlock2D(child, main_block_size, shortcut_block_size)
            elif cls == "Downsample2D":
                new = SIGEDownsample2D(child, downsample_block_size)
            elif cls == "Upsample2D":
                new = SIGEUpsample2D(child, upsample_block_size)
            elif cls == "Transformer2DModel":
                new = SIGETransformer2D(child, attn_block_size)
            else:
                continue
            setattr(parent, name, new)
            counts[cls] += 1
    if verbose:
        print("[SIGE] patched U-Net: " + ", ".join("%d %s" % (v, k) for k, v in counts.items()))
    return SIGEUNet(unet)

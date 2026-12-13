"""SDEdit with SDXL, with and without SIGE.

Mirrors ``stable-diffusion/runners/sdedit_runner.py`` + ``DDIMSampler.sige_img2img_decode``:
the original and edited images are encoded, noised with the *same* noise, and denoised side by side.
At every step the original latent goes through a ``full`` pass (populating SIGE's caches) and the
edited latent through a ``sparse`` pass. As in the SIGE paper, the reported SIGE latency is the sparse
pass alone: in an interactive editor the original image's activations are computed once and reused
across edits.
"""

import contextlib
import copy
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image

from sige.utils import compute_difference_mask, dilate_mask, downsample_mask
from .patch import CONFIGS, patch_unet


def pil_to_tensor(img: Image.Image) -> torch.Tensor:
    arr = np.asarray(img.convert("RGB")).astype(np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1)[None] * 2.0 - 1.0


def tensor_to_pil(x: torch.Tensor) -> Image.Image:
    x = ((x[0].clamp(-1, 1) + 1) / 2).permute(1, 2, 0).cpu().numpy()
    return Image.fromarray((x * 255).round().astype(np.uint8))


def compute_masks(init: torch.Tensor, edited: torch.Tensor) -> Tuple[Dict, float]:
    """Pixel-space difference mask -> masks at every U-Net resolution (same recipe as SIGE SD1.x)."""
    diff = compute_difference_mask(init, edited)
    ratio = diff.float().mean().item()
    diff = dilate_mask(diff, 5)
    return downsample_mask(diff, min_res=(4, 4), dilation=1), ratio


@dataclass
class EditResult:
    image: Image.Image
    config: str
    edit_ratio: float = 0.0
    unet_ms: List[float] = field(default_factory=list)  # per-step latency of the edited-image U-Net call
    full_ms: List[float] = field(default_factory=list)  # per-step latency of the cache-filling pass (SIGE only)
    original_image: Optional[Image.Image] = None  # SIGE only: SDEdit result for the unedited image
    latents: Optional[torch.Tensor] = None
    n_selected: List[int] = field(default_factory=list)  # per step: tokens recomputed at the policy resolution
    n_edit_tokens: int = 0  # tokens inside the edit mask at the policy resolution


class SIGESDXLEditor:
    def __init__(
        self,
        model_id: str = "stabilityai/stable-diffusion-xl-base-1.0",
        device: str = "cuda",
        text_encoders_on_cpu: bool = False,
        offload_vae: bool = False,
        patch_kwargs: Optional[dict] = None,
    ):
        from diffusers import DDIMScheduler, StableDiffusionXLPipeline

        # SIGE's gather/scatter kernels are float32-only, so the whole U-Net runs in float32
        # (the dense baseline too, for a fair comparison).
        pipe = StableDiffusionXLPipeline.from_pretrained(model_id, torch_dtype=torch.float32)
        pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
        pipe.unet.to(device).eval()
        # offload_vae: keep the VAE on the CPU and move it to the GPU only while encoding / decoding.
        # On 12 GB cards the fp32 U-Net plus SIGE's caches otherwise exceed dedicated memory and the
        # cache-filling passes become ~10x slower.
        self.offload_vae = offload_vae and torch.device(device).type == "cuda"
        pipe.vae.to("cpu" if self.offload_vae else device).eval()
        te_device = "cpu" if text_encoders_on_cpu else device
        pipe.text_encoder.to(te_device)
        pipe.text_encoder_2.to(te_device)
        self.te_device = te_device
        self.pipe = pipe
        self.device = torch.device(device)
        self.sige = patch_unet(pipe.unet, **(patch_kwargs or {}))
        self._prompt_cache = {}

    # ------------------------------------------------------------------ helpers
    @torch.no_grad()
    def encode_prompt(self, prompt: str, negative_prompt: Optional[str] = None):
        # An empty negative prompt means stock SDXL behaviour: diffusers only zeroes the negative
        # embeddings (force_zeros_for_empty_prompt) when negative_prompt is None, not when it is "".
        negative_prompt = negative_prompt or None
        key = (prompt, negative_prompt)
        if key not in self._prompt_cache:
            pe, npe, pooled, npooled = self.pipe.encode_prompt(
                prompt=prompt,
                device=torch.device(self.te_device),
                num_images_per_prompt=1,
                do_classifier_free_guidance=True,
                negative_prompt=negative_prompt,
            )
            self._prompt_cache[key] = tuple(t.to(self.device, torch.float32) for t in (pe, npe, pooled, npooled))
        return self._prompt_cache[key]

    @torch.no_grad()
    def encode_image(self, img: torch.Tensor) -> torch.Tensor:
        vae = self.pipe.vae
        with self._vae_on_device():
            return vae.encode(img.to(self.device)).latent_dist.mode() * vae.config.scaling_factor

    @torch.no_grad()
    def decode_latents(self, z: torch.Tensor) -> Image.Image:
        vae = self.pipe.vae
        with self._vae_on_device():
            return tensor_to_pil(vae.decode(z / vae.config.scaling_factor).sample)

    @contextlib.contextmanager
    def _vae_on_device(self):
        if not self.offload_vae:
            yield
            return
        self.pipe.vae.to(self.device)
        try:
            yield
        finally:
            self.pipe.vae.to("cpu")
            torch.cuda.empty_cache()

    def _sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize()

    def _conditioning(self, prompt: str, negative_prompt: str, H: int, W: int):
        pe, npe, pooled, npooled = self.encode_prompt(prompt, negative_prompt)
        ctx = torch.cat([npe, pe])
        time_ids = torch.tensor([[H, W, 0, 0, H, W]], dtype=torch.float32, device=self.device).repeat(2, 1)
        return ctx, {"text_embeds": torch.cat([npooled, pooled]), "time_ids": time_ids}

    def _cfg_eps(self, sched, ctx, added, guidance):
        unet = self.pipe.unet

        def eps(z, t):
            zin = sched.scale_model_input(torch.cat([z, z]), t)
            out = unet(zin, t, encoder_hidden_states=ctx, added_cond_kwargs=added, return_dict=False)[0]
            u, c = out.chunk(2)
            return u + guidance * (c - u)

        return eps

    @torch.no_grad()
    def generate(
        self, prompt: str, size: int = 1024, steps: int = 30, guidance: float = 5.0, seed: int = 0, negative_prompt: str = ""
    ) -> Image.Image:
        """Plain (dense) SDXL text-to-image, used to create original images for the experiments."""
        self.sige.set_config("dense")
        self.sige.set_mode("dense")
        ctx, added = self._conditioning(prompt, negative_prompt, size, size)
        sched = copy.deepcopy(self.pipe.scheduler)
        sched.set_timesteps(steps, device=self.device)
        eps = self._cfg_eps(sched, ctx, added, guidance)
        g = torch.Generator(device="cpu").manual_seed(seed)
        z = torch.randn(1, 4, size // 8, size // 8, generator=g).to(self.device) * sched.init_noise_sigma
        for t in sched.timesteps:
            z = sched.step(eps(z, t), t, z).prev_sample
        return self.decode_latents(z)

    # ------------------------------------------------------------------ SDEdit
    @torch.no_grad()
    def edit(
        self,
        init_image: Image.Image,
        edited_image: Image.Image,
        prompt: str,
        config: str = "sige_conv_attn",
        negative_prompt: str = "",
        strength: float = 0.8,
        steps: int = 50,
        guidance: float = 5.0,
        seed: int = 0,
        decode: bool = True,
        preserve_unedited: bool = False,
    ) -> EditResult:
        """SDEdit on ``edited_image``.

        ``preserve_unedited=False`` is plain SDEdit, as in SIGE's ``sdedit_runner.py``: the whole image is
        re-noised and regenerated, and the cache-filling pass follows the original image's own trajectory.

        ``preserve_unedited=True`` mirrors SIGE's ``inpainting_runner.py`` (``DDIMSampler.sample`` with
        ``mask``/``x0``): before every step the latent outside the edit mask is reset to the original
        image noised to the current timestep, so only the edited region is generated and the rest of the
        image is kept. The cache-filling pass then runs on that noised original latent.
        """
        assert config in CONFIGS, config
        assert init_image.size == edited_image.size
        W, H = edited_image.size
        assert H % 64 == 0 and W % 64 == 0, "use image sizes that are multiples of 64"

        init_px = pil_to_tensor(init_image).to(self.device)
        edit_px = pil_to_tensor(edited_image).to(self.device)
        masks, ratio = compute_masks(init_px, edit_px)

        ctx, added = self._conditioning(prompt, negative_prompt, H, W)
        sched = copy.deepcopy(self.pipe.scheduler)
        sched.set_timesteps(steps, device=self.device)
        n_denoise = min(int(steps * strength), steps)
        timesteps = sched.timesteps[steps - n_denoise :]

        g = torch.Generator(device="cpu").manual_seed(seed)
        z_edit0 = self.encode_image(edit_px)
        noise = torch.randn(z_edit0.shape, generator=g).to(self.device)
        z_edit = sched.add_noise(z_edit0, noise, timesteps[:1])
        use_sige = config != "dense"
        if use_sige or preserve_unedited:
            z_init0 = self.encode_image(init_px)
        if use_sige and not preserve_unedited:
            sched_init = copy.deepcopy(sched)
            z_init = sched.add_noise(z_init0, noise, timesteps[:1])
        if preserve_unedited:
            # 1 inside the (dilated) edit region at latent resolution, 0 where the original is kept
            edit_region = masks[tuple(z_edit0.shape[2:])][None, None].to(z_edit0.dtype)

        self.sige.set_config(config)
        eps = self._cfg_eps(sched, ctx, added, guidance)

        res = EditResult(image=None, config=config, edit_ratio=ratio)
        for i, t in enumerate(timesteps):
            if preserve_unedited:
                # same noise at every step keeps the run deterministic and identical across configs
                z_init = sched.add_noise(z_init0, noise, t.reshape(1))
                z_edit = edit_region * z_edit + (1.0 - edit_region) * z_init
            if use_sige:
                self.sige.set_mode("full")
                if i == 0 or self.sige.needs_refresh():
                    self.sige.reset_attention()  # the attention map of this step's reference pass only
                self._sync()
                t0 = time.perf_counter()
                e_init = eps(z_init, t)
                self._sync()
                res.full_ms.append((time.perf_counter() - t0) * 1e3)
                if not preserve_unedited:
                    z_init = sched_init.step(e_init, t, z_init).prev_sample
                if i == 0:
                    self.sige.set_masks(masks)
                elif self.sige.needs_refresh():
                    self.sige.apply_token_policy()  # re-pick the tokens from this step's attention
                for st in self.sige.selection_stats.values():
                    res.n_selected.append(st["n_sel"])
                    res.n_edit_tokens = st["n_edit"]
                    break
                self.sige.set_mode("sparse")
            else:
                self.sige.set_mode("dense")
            self._sync()
            t0 = time.perf_counter()
            e_edit = eps(z_edit, t)
            self._sync()
            res.unet_ms.append((time.perf_counter() - t0) * 1e3)
            z_edit = sched.step(e_edit, t, z_edit).prev_sample

        if preserve_unedited:
            z_edit = edit_region * z_edit + (1.0 - edit_region) * z_init0
        self.sige.set_mode("dense")
        self.sige.clear_cache()
        res.latents = z_edit
        if decode:
            res.image = self.decode_latents(z_edit)
            if use_sige and not preserve_unedited:
                res.original_image = self.decode_latents(z_init)
        return res

    # ------------------------------------------------------------------ profiling
    @torch.no_grad()
    def profile_unet(
        self, init_image: Image.Image, edited_image: Image.Image, prompt: str, config: str, t: int = 500, warmup: int = 3, repeats: int = 10
    ) -> Dict[str, float]:
        """MACs (via torch's FlopCounterMode) and latency of one CFG U-Net call on the edited latent."""
        from torch.utils.flop_counter import FlopCounterMode

        W, H = edited_image.size
        init_px = pil_to_tensor(init_image).to(self.device)
        edit_px = pil_to_tensor(edited_image).to(self.device)
        masks, ratio = compute_masks(init_px, edit_px)
        ctx, added = self._conditioning(prompt, "", H, W)
        z_init = self.encode_image(init_px).repeat(2, 1, 1, 1)
        z_edit = self.encode_image(edit_px).repeat(2, 1, 1, 1)
        tt = torch.tensor(t, device=self.device)
        unet = self.pipe.unet

        def call(z):
            return unet(z, tt, encoder_hidden_states=ctx, added_cond_kwargs=added, return_dict=False)[0]

        self._setup_sparse(config, call, z_init, masks)
        sel = next(iter(self.sige.selection_stats.values()), None)

        with FlopCounterMode(display=False) as fc:
            call(z_edit)
        macs = fc.get_total_flops() / 2

        for _ in range(warmup):
            call(z_edit)
        times = []
        for _ in range(repeats):
            self._sync()
            t0 = time.perf_counter()
            call(z_edit)
            self._sync()
            times.append((time.perf_counter() - t0) * 1e3)

        self.sige.set_mode("dense")
        self.sige.clear_cache()
        out = {
            "config": config,
            "edit_ratio": ratio,
            "gmacs": macs / 1e9,
            "latency_ms": float(np.mean(times)),
            "latency_std_ms": float(np.std(times)),
        }
        if sel is not None:
            out.update(n_edit_tokens=sel["n_edit"], n_sel_tokens=sel["n_sel"], n_all_tokens=sel["n_all"])
        return out

    def _setup_sparse(self, config, call, z_init, masks):
        """Reference (full) pass on the original latent, then switch to sparse mode for the edited latent."""
        self.sige.set_config(config)
        if config == "dense":
            self.sige.set_mode("dense")
            return
        self.sige.set_mode("full")
        self.sige.reset_attention()
        call(z_init)
        self.sige.set_masks(masks)
        self.sige.set_mode("sparse")

    # ------------------------------------------------------------------ cost breakdown
    @torch.no_grad()
    def cost_breakdown(
        self, init_image: Image.Image, edited_image: Image.Image, prompt: str, config: str, t: int = 500,
        repeats: int = 10, profile_iters: int = 3,
    ) -> Dict:
        """Where the time of one CFG U-Net call on the edited latent goes.

        * warmup: latency of the 1st / 2nd call after the reference pass + set_masks (new shapes: cuBLAS /
          cuDNN / SDPA heuristics, allocator growth) vs. the steady state.
        * host: CPU time to enqueue the call (Python + dispatcher + kernel launches, no sync) vs. wall time.
        * kernels: torch.profiler GPU kernel time per category (GEMM, attention, conv, SIGE gather/scatter,
          token index gather/scatter, KV-cache / tensor copies, norms, elementwise, other), number of kernel
          launches, and GPU idle time = wall - busy (launch / dispatch overhead the GPU waits on).
        * modules: GPU-timeline span of each wrapper type (CUDA events around forward), incl. idle gaps.
        """
        from torch.profiler import ProfilerActivity, profile

        W, H = edited_image.size
        init_px = pil_to_tensor(init_image).to(self.device)
        edit_px = pil_to_tensor(edited_image).to(self.device)
        masks, ratio = compute_masks(init_px, edit_px)
        ctx, added = self._conditioning(prompt, "", H, W)
        z_init = self.encode_image(init_px).repeat(2, 1, 1, 1)
        z_edit = self.encode_image(edit_px).repeat(2, 1, 1, 1)
        tt = torch.tensor(t, device=self.device)
        unet = self.pipe.unet

        def call(z):
            return unet(z, tt, encoder_hidden_states=ctx, added_cond_kwargs=added, return_dict=False)[0]

        def timed(z):
            self._sync()
            t0 = time.perf_counter()
            call(z)
            t1 = time.perf_counter()
            self._sync()
            t2 = time.perf_counter()
            return (t2 - t0) * 1e3, (t1 - t0) * 1e3

        self._sync()
        t0 = time.perf_counter()
        self._setup_sparse(config, call, z_init, masks)
        self._sync()
        setup_ms = (time.perf_counter() - t0) * 1e3
        sel = next(iter(self.sige.selection_stats.values()), None)

        first_ms, _ = timed(z_edit)
        second_ms, _ = timed(z_edit)
        for _ in range(2):
            call(z_edit)
        walls, hosts = zip(*[timed(z_edit) for _ in range(repeats)])
        wall_ms, host_ms = float(np.mean(walls)), float(np.mean(hosts))

        # ---- kernels
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            for _ in range(profile_iters):
                call(z_edit)
            self._sync()
        cats: Dict[str, float] = {}
        n_kernels = 0
        busy_us = 0.0
        for ev in prof.key_averages():
            dt = getattr(ev, "self_device_time_total", None)
            if dt is None:
                dt = getattr(ev, "self_cuda_time_total", 0.0)
            if not dt or str(getattr(ev, "device_type", "")).split(".")[-1] != "CUDA":
                continue
            c = kernel_category(ev.key)
            cats[c] = cats.get(c, 0.0) + dt / 1e3 / profile_iters
            busy_us += dt
            n_kernels += ev.count
        busy_ms = busy_us / 1e3 / profile_iters
        n_kernels = n_kernels / profile_iters

        # ---- module spans (CUDA events)
        spans = self._module_spans(call, z_edit, repeats=3)

        self.sige.set_mode("dense")
        self.sige.clear_cache()
        out = {
            "config": config, "edit_ratio": ratio, "setup_ms": setup_ms,
            "first_call_ms": first_ms, "second_call_ms": second_ms, "steady_ms": wall_ms,
            "warmup_overhead_ms": first_ms - wall_ms, "host_enqueue_ms": host_ms,
            "gpu_busy_ms": busy_ms, "gpu_idle_ms": max(wall_ms - busy_ms, 0.0), "n_kernels": n_kernels,
            "launch_overhead_us_per_kernel": max(wall_ms - busy_ms, 0.0) * 1e3 / max(n_kernels, 1),
        }
        out.update({"k_" + c: v for c, v in cats.items()})
        out.update({"m_" + c: v for c, v in spans.items()})
        if sel is not None:
            out.update(n_edit_tokens=sel["n_edit"], n_sel_tokens=sel["n_sel"], n_all_tokens=sel["n_all"])
        return out

    def _module_spans(self, call, z, repeats=3) -> Dict[str, float]:
        """Mean GPU-timeline span (ms) per wrapper group, measured with CUDA events around each forward."""
        from .modules import SIGEDownsample2D, SIGEResnetBlock2D, SIGETransformer2D, SIGEUpsample2D

        if self.device.type != "cuda":
            return {}
        records = []
        hooks = []

        def group(m):
            if isinstance(m, SIGETransformer2D):
                return "transformer_%dx%d" % tuple(m.res) if m.res is not None else "transformer"
            if isinstance(m, SIGEResnetBlock2D):
                return "resnet"
            if isinstance(m, (SIGEDownsample2D, SIGEUpsample2D)):
                return "updown"
            return "other"

        for m in self.sige.wrappers():
            def pre(mod, args, kwargs, _m=m):
                ev = torch.cuda.Event(enable_timing=True)
                ev.record()
                mod._span_start = ev

            def post(mod, args, kwargs, output, _m=m):
                ev = torch.cuda.Event(enable_timing=True)
                ev.record()
                records.append((group(mod), mod._span_start, ev))

            hooks.append(m.register_forward_pre_hook(pre, with_kwargs=True))
            hooks.append(m.register_forward_hook(post, with_kwargs=True))
        totals: Dict[str, float] = {}
        try:
            for _ in range(repeats):
                s = torch.cuda.Event(enable_timing=True)
                e = torch.cuda.Event(enable_timing=True)
                s.record()
                call(z)
                e.record()
                torch.cuda.synchronize()
                totals["unet_total"] = totals.get("unet_total", 0.0) + s.elapsed_time(e)
                for g, a, b in records:
                    totals[g] = totals.get(g, 0.0) + a.elapsed_time(b)
                records.clear()
        finally:
            for h in hooks:
                h.remove()
        totals = {k: v / repeats for k, v in totals.items()}
        totals["stem_head_emb"] = totals["unet_total"] - sum(v for k, v in totals.items() if k != "unet_total")
        return totals


def kernel_category(name: str) -> str:
    n = name.lower()
    if "gather_cuda_kernel" in n or "scatter_cuda_kernel" in n or "scatter_map" in n or "calibrate_residual" in n:
        return "sige_gather_scatter"
    if "index" in n or "scatter" in n or "gather" in n:
        return "token_index"
    if "memcpy" in n or "memset" in n or "copy_kernel" in n or "copy_" in n or "catarray" in n:
        return "copy"
    if "fmha" in n or "flash" in n or "attention" in n or "attn" in n or "softmax" in n:
        return "attention"
    if "conv" in n or "winograd" in n or "implicit_gemm" in n or "implicit_convolve" in n or "nchw" in n or "nhwc" in n:
        return "conv"
    if "gemm" in n or "cutlass" in n or "cublas" in n or "sm80_xmma" in n or "splitk" in n or "gemv" in n:
        return "gemm"
    if "norm" in n or "welford" in n or "reduce" in n:
        return "norm_reduce"
    if "elementwise" in n or "vectorized" in n or "silu" in n or "gelu" in n:
        return "elementwise"
    return "other"

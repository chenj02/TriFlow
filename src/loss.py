"""
TriFlow Loss for Z-Image few-step distillation.

Three disjoint time intervals share a single ZImageTransformer2DModel:
  - [0, 1] (`t`):       Consistency Model (CM) loss with DDE + DMD optimization
  - [1, 2] (`2 - t`):   Real Flow Matching (FM) anchor loss (against frozen teacher CFG)
  - [2, 3] (`2 + t`):   Fake score loss (trained on off-policy student 0-1 predictions)

Training alternates between:
  - `global_step % dmd_ratio == 0`: Full-batch DMD step optimizing [0, 1] using real
    score ([1, 2] student branch, t = 2 - s) and fake score ([2, 3] student branch,
    t = 2 + s), in velocity space (`--dmd_space v`, default, Eq. 7-8) or normalized
    x0 space (`--dmd_space x0`).
  - `global_step % dmd_ratio != 0`: 1:1:1 batch split jointly training [1, 2] real FM
    anchor, [2, 3] fake score, and [0, 1] CM loss.
"""

import contextlib
import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.distributed as dist


def compute_loss_weighting_for_sd3(
    weighting_scheme: str,
    sigmas: torch.Tensor,
) -> torch.Tensor:
    """Compute SD3/Flow-Matching loss weighting without relying on diffusers internals."""
    if weighting_scheme == "sigma_sqrt":
        weighting = (sigmas ** -2.0).float()
    elif weighting_scheme == "cosmap":
        bot = 1.0 - 2.0 * sigmas + 2.0 * sigmas ** 2
        weighting = 2.0 / (math.pi * bot)
    else:
        weighting = torch.ones_like(sigmas)
    return weighting


def custom_mse_loss(
    noise_pred: torch.Tensor,
    target: torch.Tensor,
    weighting: Optional[torch.Tensor] = None,
    threshold: float = 50.0,
) -> torch.Tensor:
    noise_pred = noise_pred.float()
    target = target.float()
    diff = noise_pred - target
    mse_loss = diff ** 2
    mask = torch.abs(diff) <= threshold
    masked_loss = mse_loss * mask
    if weighting is not None:
        masked_loss = masked_loss * weighting
    return masked_loss.mean()


def norm_l2_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    p: float = 0.5,
    c: float = 1e-3,
) -> torch.Tensor:
    reduce_dims = tuple(range(1, pred.ndim))
    err = ((pred.float() - target.float()) ** 2).mean(dim=reduce_dims)
    return err / (err + c).pow(p).detach()


def mse_loss_flat(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    reduce_dims = tuple(range(1, pred.ndim))
    return ((pred.float() - target.float()) ** 2).mean(dim=reduce_dims)


def _select_list(items: Optional[List], indices: List[int]) -> Optional[List]:
    if items is None:
        return None
    return [items[i] for i in indices]


def _ratio_split_indices(
    bsz: int,
    device: torch.device,
    weights: List[float],
    generator: Optional[torch.Generator] = None,
) -> List[torch.Tensor]:
    """Split `bsz` indices into `len(weights)` non-empty groups matching `weights`."""
    num_groups = len(weights)
    if bsz < num_groups:
        raise ValueError(
            f"Batch size ({bsz}) must be >= {num_groups} for the FM/FMF/CM batch split."
        )
    total_w = float(sum(weights))
    raw = [bsz * (float(w) / total_w) for w in weights]
    counts = [max(1, int(math.floor(x))) for x in raw]

    while sum(counts) > bsz:
        idx = max(
            (i for i in range(num_groups) if counts[i] > 1),
            key=lambda i: counts[i] - raw[i],
        )
        counts[idx] -= 1

    remainders = [raw[i] - counts[i] for i in range(num_groups)]
    while sum(counts) < bsz:
        idx = max(range(num_groups), key=lambda i: remainders[i])
        counts[idx] += 1
        remainders[idx] = -1.0

    perm = torch.randperm(bsz, device=device, generator=generator)
    groups = []
    start = 0
    for count in counts:
        groups.append(perm[start : start + count])
        start += count
    return groups


class TriFlowLoss:
    """Three-interval (0-1 CM + 1-2 Real FM + 2-3 Fake + DMD) loss for Z-Image."""

    def __init__(self, args, noise_scheduler):
        self.args = args
        self.noise_scheduler = noise_scheduler
        self._scheduler_configured = False

    def _ensure_uniform_scheduler(self, device: torch.device) -> None:
        if self._scheduler_configured and self.noise_scheduler.timesteps.device == device:
            return
        self.noise_scheduler.sigma_min = 0.0
        train_shift = getattr(self.args, "train_shift", None)
        if train_shift is not None:
            if hasattr(self.noise_scheduler, "set_shift"):
                self.noise_scheduler.set_shift(train_shift)
            else:
                self.noise_scheduler.register_to_config(
                    shift=train_shift,
                    use_dynamic_shifting=False,
                )
        self.noise_scheduler.set_timesteps(self.args.train_sampling_steps, device=device)
        self._scheduler_configured = True

    def _resample_uniform_time(
        self,
        bsz: int,
        device: torch.device,
        ndim: int,
        dtype: torch.dtype,
        generator: Optional[torch.Generator] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Sample shifted timesteps uniformly from the discrete schedule."""
        self._ensure_uniform_scheduler(device)
        num_steps = len(self.noise_scheduler.timesteps)
        indices = torch.randint(0, num_steps, (bsz,), device=device, generator=generator)
        raw_timesteps = self.noise_scheduler.timesteps.to(device=device)[indices]
        sigmas = self.noise_scheduler.sigmas.to(device=device, dtype=dtype)[indices].flatten()
        while sigmas.ndim < ndim:
            sigmas = sigmas.unsqueeze(-1)
        timesteps_norm = (1000.0 - raw_timesteps) / 1000.0
        return timesteps_norm, sigmas

    def _uniform_anneal_ratio(self, global_step: int) -> float:
        start_step = int(self.args.facm_uniform_start_step)
        end_step = int(self.args.facm_uniform_end_step)
        if start_step < 0 or end_step < 0 or global_step < start_step:
            return 0.0
        if end_step <= start_step:
            return 1.0
        return min(1.0, float(global_step - start_step) / float(end_step - start_step))

    def sample_t(
        self,
        latents: torch.Tensor,
        noise: torch.Tensor,
        device: torch.device,
        global_step: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample continuous clean-fraction time t in [0, 1] via arctan log-normal."""
        bsz = latents.shape[0]
        t_mean = self.args.t_mean
        t_std = self.args.t_std
        uniform_ratio = self._uniform_anneal_ratio(global_step)

        if uniform_ratio <= 0.0:
            normal_base = torch.randn(bsz, device=device, dtype=torch.float32)
            sigma = torch.exp(normal_base * t_std - t_mean)
            t = 1.0 - torch.arctan(sigma) * (2.0 / math.pi)
        else:
            uniform_t = torch.rand(bsz, device=device, dtype=torch.float32)
            clamped_u = uniform_t.clamp(1e-6, 1.0 - 1e-6)
            normal_base = torch.erfinv(2.0 * clamped_u - 1.0) * math.sqrt(2.0)
            sigma = torch.exp(normal_base * t_std - t_mean)
            default_t = 1.0 - torch.arctan(sigma) * (2.0 / math.pi)
            t = (1.0 - uniform_ratio) * default_t + uniform_ratio * uniform_t

        t = t.clamp(0.0, 1.0)
        t_bc = t.view(-1, *([1] * (latents.ndim - 1))).to(latents.dtype)
        noisy_latents = t_bc * latents + (1.0 - t_bc) * noise
        sigmas = (1.0 - t_bc).to(latents.dtype)
        return noisy_latents, t, sigmas

    @staticmethod
    def _save_cuda_rng(device: torch.device):
        return torch.cuda.get_rng_state(device) if device.type == "cuda" else None

    @staticmethod
    def _restore_cuda_rng(device: torch.device, state):
        if state is not None and device.type == "cuda":
            torch.cuda.set_rng_state(state, device)

    def get_teacher_velocity(
        self,
        teacher_model,
        x_t: torch.Tensor,
        timesteps: torch.Tensor,
        prompt_embeds: List[torch.Tensor],
        negative_prompt_embeds: Optional[List[torch.Tensor]],
        cfg_scale: float,
    ) -> torch.Tensor:
        """Query frozen teacher model with optional CFG on [glow, ghigh]."""
        device = x_t.device
        with torch.no_grad():
            cuda_state = self._save_cuda_rng(device)
            v_cond = teacher_model(x=x_t, t=timesteps, cap_feats=prompt_embeds)[0]

            use_cfg = cfg_scale > 0.0 and negative_prompt_embeds is not None
            if not use_cfg:
                return v_cond

            cfg_mask = (timesteps >= self.args.glow) & (timesteps <= self.args.ghigh)
            if not cfg_mask.any():
                return v_cond

            self._restore_cuda_rng(device, cuda_state)
            v_uncond = teacher_model(x=x_t, t=timesteps, cap_feats=negative_prompt_embeds)[0]
            v_cfg = v_cond + cfg_scale * (v_cond - v_uncond)
            cfg_mask_bc = cfg_mask.view(-1, *([1] * (v_cond.ndim - 1)))
            return torch.where(cfg_mask_bc, v_cfg, v_cond)

    def dde(
        self,
        model,
        x_t: torch.Tensor,
        timesteps: torch.Tensor,
        prompt_embeds: List[torch.Tensor],
        velocity: torch.Tensor,
        weight_dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Directional Derivative Estimation (finite-difference JVP replacement)."""
        device = x_t.device
        delta_t = self.args.delta_t
        t_plus = (timesteps + delta_t).clamp(max=1.0)
        t_minus = (timesteps - delta_t).clamp(min=0.0)
        dt = (t_plus - t_minus).clamp_min(1e-6)

        view_shape = (-1,) + (1,) * (x_t.ndim - 1)
        x_plus = (x_t + (t_plus - timesteps).view(view_shape) * velocity).to(weight_dtype)
        x_minus = (x_t - (timesteps - t_minus).view(view_shape) * velocity).to(weight_dtype)

        cuda_state = self._save_cuda_rng(device)
        with torch.no_grad():
            F_plus = model(x=x_plus, t=t_plus, cap_feats=prompt_embeds)[0]
            self._restore_cuda_rng(device, cuda_state)
            F_minus = model(x=x_minus, t=t_minus, cap_feats=prompt_embeds)[0]
            F_avg_grad = (F_plus - F_minus) / dt.view(view_shape)

        self._restore_cuda_rng(device, cuda_state)
        F_avg = model(x=x_t, t=timesteps, cap_feats=prompt_embeds)[0]
        return F_avg, F_avg_grad

    def compute_fm_loss(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        sigmas: torch.Tensor,
    ) -> torch.Tensor:
        weighting = compute_loss_weighting_for_sd3(
            weighting_scheme=self.args.weighting_scheme,
            sigmas=sigmas,
        )
        return custom_mse_loss(
            pred.float(),
            target.float(),
            weighting=weighting.float(),
            threshold=50.0,
        )

    @staticmethod
    def compute_dmd_x0_grad(
        x0_pre: torch.Tensor,
        x_s: torch.Tensor,
        sigmas_s: torch.Tensor,
        F_real: torch.Tensor,
        F_fake: torch.Tensor,
    ) -> torch.Tensor:
        """DMD2-aligned x0-space score-difference gradient."""
        pred_real_x0 = x_s.float() + sigmas_s.float() * F_real.float()
        pred_fake_x0 = x_s.float() + sigmas_s.float() * F_fake.float()
        p_real = x0_pre.float() - pred_real_x0
        p_fake = x0_pre.float() - pred_fake_x0
        reduce_dims = tuple(range(1, p_real.ndim))
        norm_factor = p_real.abs().mean(dim=reduce_dims, keepdim=True) + 1e-8
        return torch.nan_to_num((p_real - p_fake) / norm_factor)

    def _build_rollout_sigmas(self, num_steps: int, device: torch.device) -> torch.Tensor:
        """Build shifted sigma schedule matching cm_sampler / DMD2 rollout."""
        raw_sigmas = torch.linspace(1.0, 0.0, num_steps + 1, device=device, dtype=torch.float32)
        shift = getattr(self.args, "train_shift", None)
        if shift is None:
            shift = self.noise_scheduler.config.get("shift", 1.0)
        shift = float(shift)
        sigmas = shift * raw_sigmas / (1.0 + (shift - 1.0) * raw_sigmas)
        return sigmas.clamp(0.0, 1.0)

    @staticmethod
    def _sample_exit_index(
        num_steps: int,
        device: torch.device,
        generator: Optional[torch.Generator] = None,
    ) -> int:
        """Sample a rank-synchronized random exit step in [0, num_steps - 1] for FSDP safety."""
        if dist.is_available() and dist.is_initialized():
            if dist.get_rank() == 0:
                exit_tensor = torch.randint(0, num_steps, (), device=device, generator=generator, dtype=torch.long)
            else:
                exit_tensor = torch.zeros((), device=device, dtype=torch.long)
            dist.broadcast(exit_tensor, src=0)
            return int(exit_tensor.item())
        return int(torch.randint(0, num_steps, (), device=device, generator=generator).item())

    def _rollout_student_x0(
        self,
        model,
        latents: torch.Tensor,
        prompt_embeds: List[torch.Tensor],
        device: torch.device,
        weight_dtype: torch.dtype,
        generator: Optional[torch.Generator],
        compute_grad: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, int]:
        """
        DMD2-style on-policy backward simulation from pure noise over `dmd_num_steps`.

        Runs steps 0 .. exit_idx - 1 under no_grad (predict x0 then re-noise to sigma_next),
        and runs the randomly sampled `exit_idx` step with grad (DMD) or no_grad (Fake score).
        """
        num_steps = int(self.args.dmd_num_steps)
        sigmas = self._build_rollout_sigmas(num_steps, device)
        exit_idx = self._sample_exit_index(num_steps, device, generator)
        bsz = latents.shape[0]

        x = torch.randn(latents.shape, device=device, dtype=torch.float32, generator=generator)
        x0_pred = None
        F_student = None

        for index in range(num_steps):
            sigma = sigmas[index]
            sigma_next = sigmas[index + 1]
            timestep = (1.0 - sigma).expand(bsz)
            sigma_bc = sigma.view((1,) + (1,) * (x.ndim - 1))

            if index == exit_idx:
                grad_ctx = contextlib.nullcontext() if compute_grad else torch.no_grad()
                with grad_ctx:
                    F_student = model(x=x.to(weight_dtype), t=timestep, cap_feats=prompt_embeds)[0]
                    x0_pred = x.to(F_student.dtype) + sigma_bc.to(F_student.dtype) * F_student
                break

            with torch.no_grad():
                v_pred = model(x=x.to(weight_dtype), t=timestep, cap_feats=prompt_embeds)[0]
                pred_x0 = x + sigma_bc * v_pred.float()
                if sigma_next.item() > 0.0:
                    renoise = torch.randn(latents.shape, device=device, dtype=torch.float32, generator=generator)
                    x = ((1.0 - sigma_next) * pred_x0 + sigma_next * renoise).detach()
                else:
                    x = pred_x0.detach()

        return x0_pred, F_student, exit_idx

    def _dmd_step(
        self,
        model,
        latents: torch.Tensor,
        prompt_embeds: List[torch.Tensor],
        device: torch.device,
        weight_dtype: torch.dtype,
        generator: Optional[torch.Generator],
    ):
        """Full-batch DMD step optimizing [0, 1] using [1, 2] real and [2, 3] fake scores."""
        bsz = latents.shape[0]
        zero = torch.tensor(0.0, device=device, dtype=torch.float32)

        # 1. Student [0, 1] prediction (on-policy DMD rollout when dmd_num_steps > 0, else off-policy single-step)
        dmd_num_steps = int(getattr(self.args, "dmd_num_steps", 0))
        if dmd_num_steps > 0:
            x0_pred, F_student, exit_idx = self._rollout_student_x0(
                model=model,
                latents=latents,
                prompt_embeds=prompt_embeds,
                device=device,
                weight_dtype=weight_dtype,
                generator=generator,
                compute_grad=True,
            )
        else:
            timesteps, sigmas = self._resample_uniform_time(
                bsz=bsz, device=device, ndim=latents.ndim, dtype=latents.dtype, generator=generator
            )
            base_noise = torch.randn(latents.shape, device=device, dtype=latents.dtype, generator=generator)
            x_t = ((1.0 - sigmas) * latents + sigmas * base_noise).detach().to(weight_dtype)
            F_student = model(x=x_t, t=timesteps, cap_feats=prompt_embeds)[0]
            x0_pred = x_t + sigmas * F_student
            exit_idx = -1

        # 2. Re-noise detached x0_pred at uniform shifted s and evaluate [1, 2] real & [2, 3] fake
        timesteps_s, sigmas_s = self._resample_uniform_time(
            bsz=bsz, device=device, ndim=latents.ndim, dtype=latents.dtype, generator=generator
        )
        renoise = torch.randn(latents.shape, device=device, dtype=latents.dtype, generator=generator)
        x0_pre = x0_pred.detach()
        x_s = ((1.0 - sigmas_s) * x0_pre + sigmas_s * renoise).detach().to(weight_dtype)

        with torch.no_grad():
            F_real = model(x=x_s, t=2.0 - timesteps_s, cap_feats=prompt_embeds)[0]
            F_fake = model(x=x_s, t=2.0 + timesteps_s, cap_feats=prompt_embeds)[0]

        # 3. Distribution matching loss in velocity space ("v", Eq. 7-8) or x0 space ("x0")
        dmd_space = getattr(self.args, "dmd_space", "v")
        if dmd_space == "v":
            dmd_grad = torch.nan_to_num(F_fake.float() - F_real.float())
            dmd_loss = (
                self.args.dmd_weight
                * mse_loss_flat(F_student, (F_student.float() - dmd_grad).detach())
            ).mean()
        elif dmd_space == "x0":
            dmd_grad = self.compute_dmd_x0_grad(
                x0_pre=x0_pre,
                x_s=x_s,
                sigmas_s=sigmas_s,
                F_real=F_real,
                F_fake=F_fake,
            )
            dmd_loss = (
                self.args.dmd_weight
                * 0.5
                * mse_loss_flat(x0_pred, (x0_pred - dmd_grad).detach())
            ).mean()
        else:
            raise ValueError(f"Unsupported dmd_space: {dmd_space} (expected 'v' or 'x0').")

        metrics: Dict[str, float] = {
            "total_loss": dmd_loss.item(),
            "fm_loss": 0.0,
            "cm_loss": 0.0,
            "fmf_loss": 0.0,
            "dmd_loss": dmd_loss.item(),
            "dmd_active": 1.0,
            "rollout_steps": float(dmd_num_steps),
            "exit_idx": float(exit_idx),
        }
        return dmd_loss, zero, zero, zero, dmd_loss, metrics

    def _split_step(
        self,
        model,
        teacher_model,
        latents: torch.Tensor,
        prompt_embeds: List[torch.Tensor],
        negative_prompt_embeds: Optional[List[torch.Tensor]],
        device: torch.device,
        weight_dtype: torch.dtype,
        generator: Optional[torch.Generator],
        global_step: int,
    ):
        """1:1:1 batch split: [1, 2] real FM anchor + [2, 3] fake score + [0, 1] CM."""
        bsz = latents.shape[0]
        zero = torch.tensor(0.0, device=device, dtype=torch.float32)

        noise = torch.randn(latents.shape, device=device, dtype=latents.dtype, generator=generator)
        noisy_latents, timesteps, sigmas = self.sample_t(
            latents=latents, noise=noise, device=device, global_step=global_step
        )

        fm_idx, fmf_idx, cm_idx = _ratio_split_indices(
            bsz=bsz, device=device, weights=[1.0, 1.0, 1.0], generator=generator
        )
        fm_idx_list = fm_idx.tolist()
        fmf_idx_list = fmf_idx.tolist()
        cm_idx_list = cm_idx.tolist()

        # ---------- 1. [1, 2] Real FM Anchor Loss ----------
        fm_noisy = noisy_latents[fm_idx].to(weight_dtype)
        fm_t = timesteps[fm_idx]
        fm_sigmas = sigmas[fm_idx]
        fm_prompts = _select_list(prompt_embeds, fm_idx_list)
        fm_neg_prompts = _select_list(negative_prompt_embeds, fm_idx_list)

        v_target_fm = self.get_teacher_velocity(
            teacher_model=teacher_model,
            x_t=fm_noisy,
            timesteps=fm_t,
            prompt_embeds=fm_prompts,
            negative_prompt_embeds=fm_neg_prompts,
            cfg_scale=self.args.cfgw,
        )
        F_fm = model(x=fm_noisy, t=2.0 - fm_t, cap_feats=fm_prompts)[0]
        fm_ratio = float(len(fm_idx_list)) / float(bsz)
        fm_loss = self.compute_fm_loss(F_fm, v_target_fm.detach(), fm_sigmas) * self.args.fm_weight * fm_ratio

        # ---------- 2. [2, 3] Fake Score Loss (on-policy rollout or off-policy single-step) ----------
        fmf_latents = latents[fmf_idx]
        fmf_prompts = _select_list(prompt_embeds, fmf_idx_list)
        fmf_bsz = len(fmf_idx_list)

        dmd_num_steps = int(getattr(self.args, "dmd_num_steps", 0))
        if dmd_num_steps > 0:
            x0_fake_raw, _, fake_exit_idx = self._rollout_student_x0(
                model=model,
                latents=fmf_latents,
                prompt_embeds=fmf_prompts,
                device=device,
                weight_dtype=weight_dtype,
                generator=generator,
                compute_grad=False,
            )
            x0_fake = x0_fake_raw.detach()
        else:
            t_off, sigma_off = self._resample_uniform_time(
                bsz=fmf_bsz, device=device, ndim=fmf_latents.ndim, dtype=fmf_latents.dtype, generator=generator
            )
            base_noise = torch.randn(fmf_latents.shape, device=device, dtype=fmf_latents.dtype, generator=generator)
            x_off = ((1.0 - sigma_off) * fmf_latents + sigma_off * base_noise).detach().to(weight_dtype)
            with torch.no_grad():
                v_off = model(x=x_off, t=t_off, cap_feats=fmf_prompts)[0]
                x0_fake = (x_off + sigma_off * v_off).detach()
            fake_exit_idx = -1

        t_fmf, sigma_fmf = self._resample_uniform_time(
            bsz=fmf_bsz, device=device, ndim=fmf_latents.ndim, dtype=fmf_latents.dtype, generator=generator
        )
        renoise = torch.randn(x0_fake.shape, device=device, dtype=x0_fake.dtype, generator=generator)
        x_fmf = ((1.0 - sigma_fmf) * x0_fake + sigma_fmf * renoise).detach().to(weight_dtype)
        v_fake_target = (x0_fake - renoise).detach()

        F_fmf = model(x=x_fmf, t=2.0 + t_fmf, cap_feats=fmf_prompts)[0]
        fmf_ratio = float(fmf_bsz) / float(bsz)
        fmf_loss = self.compute_fm_loss(F_fmf, v_fake_target, sigma_fmf) * self.args.fake_weight * fmf_ratio

        # ---------- 3. [0, 1] CM Loss with DDE ----------
        cm_noisy = noisy_latents[cm_idx].to(weight_dtype)
        cm_t = timesteps[cm_idx]
        cm_prompts = _select_list(prompt_embeds, cm_idx_list)
        cm_neg_prompts = _select_list(negative_prompt_embeds, cm_idx_list)

        v_target_cm = self.get_teacher_velocity(
            teacher_model=teacher_model,
            x_t=cm_noisy,
            timesteps=cm_t,
            prompt_embeds=cm_prompts,
            negative_prompt_embeds=cm_neg_prompts,
            cfg_scale=self.args.cfgw,
        )
        F_avg, F_avg_grad = self.dde(
            model=model,
            x_t=cm_noisy,
            timesteps=cm_t,
            prompt_embeds=cm_prompts,
            velocity=v_target_cm,
            weight_dtype=weight_dtype,
        )

        view_shape = (-1,) + (1,) * (F_avg.ndim - 1)
        t_bc = cm_t.view(view_shape)
        v_bar = v_target_cm + (1.0 - t_bc) * F_avg_grad.detach()
        g = F_avg.detach() - v_bar
        alpha = 1.0 - (t_bc ** self.args.p)
        cm_target = F_avg.detach() - alpha * g.clamp(-1.0, 1.0)
        beta = torch.cos(cm_t * (math.pi / 2.0))

        cm_ratio = float(len(cm_idx_list)) / float(bsz)
        cm_loss = (
            (norm_l2_loss(F_avg, cm_target, p=0.5, c=1e-3) * beta).mean()
            * self.args.cm_weight
            * cm_ratio
        )

        total_loss = fm_loss + fmf_loss + cm_loss
        metrics: Dict[str, float] = {
            "total_loss": total_loss.item(),
            "fm_loss": fm_loss.item(),
            "cm_loss": cm_loss.item(),
            "fmf_loss": fmf_loss.item(),
            "dmd_loss": 0.0,
            "dmd_active": 0.0,
            "rollout_steps": float(dmd_num_steps),
            "exit_idx": float(fake_exit_idx),
        }
        return total_loss, fm_loss, cm_loss, fmf_loss, zero, metrics

    def __call__(
        self,
        model,
        teacher_model,
        latents: torch.Tensor,
        prompt_embeds: List[torch.Tensor],
        negative_prompt_embeds: Optional[List[torch.Tensor]],
        device: torch.device,
        weight_dtype: torch.dtype,
        generator: Optional[torch.Generator] = None,
        global_step: int = 0,
    ):
        if global_step % self.args.dmd_ratio == 0 and self.args.dmd_weight > 0:
            return self._dmd_step(
                model=model,
                latents=latents,
                prompt_embeds=prompt_embeds,
                device=device,
                weight_dtype=weight_dtype,
                generator=generator,
            )
        return self._split_step(
            model=model,
            teacher_model=teacher_model,
            latents=latents,
            prompt_embeds=prompt_embeds,
            negative_prompt_embeds=negative_prompt_embeds,
            device=device,
            weight_dtype=weight_dtype,
            generator=generator,
            global_step=global_step,
        )

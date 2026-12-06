"""
Validation samplers and visualization utilities for Z-Image TriFlow training:
  - fm_sampler: Flow Matching Euler sampler for teacher (`t` + CFG),
    student real anchor (`2 - t`), student native (`t`), and student fake (`2 + t`).
  - cm_sampler: Multi-step Consistency Model sampler on [0, 1].
"""

import math
from typing import List, Optional

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont


def calculate_shift(
    image_seq_len: int,
    base_seq_len: int = 256,
    max_seq_len: int = 4096,
    base_shift: float = 0.5,
    max_shift: float = 1.15,
) -> float:
    m = (max_shift - base_shift) / (max_seq_len - base_seq_len)
    b = base_shift - m * base_seq_len
    return image_seq_len * m + b


@torch.no_grad()
def fm_sampler(
    model,
    latents: torch.Tensor,
    prompt_embeds: List[torch.Tensor],
    negative_prompt_embeds: Optional[List[torch.Tensor]] = None,
    num_steps: int = 50,
    guidance_scale: float = 3.0,
    time_mode: str = "teacher",
    weight_dtype: torch.dtype = torch.bfloat16,
    num_train_timesteps: int = 1000,
    shift: float = 3.0,
    use_dynamic_shifting: bool = False,
) -> torch.Tensor:
    """Flow Matching Euler sampler aligned with Z-Image."""
    device = latents.device
    batch_size = latents.shape[0]

    image_seq_len = (latents.shape[2] // 2) * (latents.shape[3] // 2)
    mu = calculate_shift(image_seq_len)

    def time_shift(mu_val: float, sigma_val: float, t_arr: np.ndarray) -> np.ndarray:
        result = np.zeros_like(t_arr)
        valid = (t_arr > 0) & (t_arr < 1)
        result[t_arr >= 1] = 1.0
        result[t_arr <= 0] = 0.0
        result[valid] = math.exp(mu_val) / (math.exp(mu_val) + (1.0 / t_arr[valid] - 1.0) ** sigma_val)
        return result

    sigmas = np.linspace(1.0, 0.0, num_steps + 1).astype(np.float32)[:-1]
    if use_dynamic_shifting:
        sigmas = time_shift(mu, 1.0, sigmas)
    else:
        sigmas = shift * sigmas / (1.0 + (shift - 1.0) * sigmas)

    timesteps = sigmas * num_train_timesteps
    sigmas = np.concatenate([sigmas, np.array([0.0], dtype=np.float32)])

    scheduler_timesteps = torch.from_numpy(timesteps).to(device=device, dtype=torch.float32)
    sigmas_tensor = torch.from_numpy(sigmas).to(device=device, dtype=torch.float32)

    x = latents.to(torch.float32)
    do_cfg = time_mode == "teacher" and guidance_scale > 1.0 and negative_prompt_embeds is not None

    for i, t in enumerate(scheduler_timesteps):
        if t.item() == 0:
            continue

        timestep = ((num_train_timesteps - t) / num_train_timesteps).expand(batch_size)
        if time_mode == "real":
            t_model = 2.0 - timestep
        elif time_mode == "fake":
            t_model = 2.0 + timestep
        else:
            t_model = timestep

        if do_cfg:
            latent_input = x.to(weight_dtype).repeat(2, 1, 1, 1)
            t_input = t_model.repeat(2)
            embeds_input = prompt_embeds + negative_prompt_embeds
        else:
            latent_input = x.to(weight_dtype)
            t_input = t_model
            embeds_input = prompt_embeds

        latent_input_list = list(latent_input.unsqueeze(2).unbind(dim=0))
        model_out_list = model(latent_input_list, t_input, embeds_input)[0]

        if do_cfg:
            pos_out = model_out_list[:batch_size]
            neg_out = model_out_list[batch_size:]
            noise_pred = torch.stack(
                [pos_out[j].float() + guidance_scale * (pos_out[j].float() - neg_out[j].float()) for j in range(batch_size)],
                dim=0,
            )
        else:
            noise_pred = torch.stack([o.float() for o in model_out_list], dim=0)

        noise_pred = -noise_pred.squeeze(2)
        dt = sigmas_tensor[i + 1] - sigmas_tensor[i]
        x = x + dt * noise_pred

    return x


@torch.no_grad()
def cm_sampler(
    model,
    latents: torch.Tensor,
    prompt_embeds: List[torch.Tensor],
    num_steps: int = 4,
    weight_dtype: torch.dtype = torch.bfloat16,
    shift: float = 3.0,
) -> torch.Tensor:
    """Few-step Consistency Model sampler on [0, 1] (`model_t = 1 - sigma`)."""
    device = latents.device
    batch_size = latents.shape[0]

    sigmas = torch.linspace(1.0, 0.0, num_steps + 1, dtype=torch.float32, device=device)
    if shift is not None:
        sigmas = shift * sigmas / (1.0 + (shift - 1.0) * sigmas)

    x = latents.to(torch.float32)
    for i in range(num_steps):
        sigma = sigmas[i]
        sigma_next = sigmas[i + 1]
        model_t = (1.0 - sigma).expand(batch_size)

        latent_input_list = list(x.to(weight_dtype).unsqueeze(2).unbind(dim=0))
        model_out_list = model(latent_input_list, model_t, prompt_embeds)[0]
        model_output = torch.stack([o.float() for o in model_out_list], dim=0).squeeze(2)

        x_end = x + sigma * model_output
        if sigma_next > 0:
            x = (1.0 - sigma_next) * x_end + sigma_next * torch.randn_like(x_end)
        else:
            x = x_end

    return x


@torch.no_grad()
def decode_latents(vae, latents: torch.Tensor) -> torch.Tensor:
    latents = latents.to(vae.dtype)
    latents = (latents / vae.config.scaling_factor) + vae.config.shift_factor
    return vae.decode(latents, return_dict=False)[0]


def tensor_to_pil(images: torch.Tensor) -> List[Image.Image]:
    images = (images / 2.0 + 0.5).clamp(0.0, 1.0)
    images = images.cpu().permute(0, 2, 3, 1).float().numpy()
    images = (images * 255.0).round().astype("uint8")
    return [Image.fromarray(img) for img in images]


def _load_font(size: int):
    try:
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", size)
    except Exception:
        return ImageFont.load_default()


def create_text_image(text: str, width: int, height: int, font_size: int = 80) -> Image.Image:
    img = Image.new("RGB", (width, height), color="white")
    draw = ImageDraw.Draw(img)
    font = _load_font(font_size)

    words = text.split()
    lines = []
    current_line = ""
    max_width = width - 40
    for word in words:
        candidate = f"{current_line} {word}".strip()
        bbox = draw.textbbox((0, 0), candidate, font=font)
        if bbox[2] - bbox[0] <= max_width:
            current_line = candidate
        else:
            if current_line:
                lines.append(current_line)
            current_line = word
    if current_line:
        lines.append(current_line)

    y = 20
    line_height = int(font_size * 1.3)
    for line in lines:
        draw.text((20, y), line, fill="black", font=font)
        y += line_height
        if y > height - line_height:
            break
    return img


def create_grid(
    images: List[Image.Image],
    rows: int,
    cols: int,
    titles: Optional[List[str]] = None,
    title_font_size: int = 70,
) -> Image.Image:
    w, h = images[0].size
    title_height = int(title_font_size * 1.5) if titles else 0
    grid = Image.new("RGB", (cols * w, rows * (h + title_height)), color="white")
    draw = ImageDraw.Draw(grid)
    font = _load_font(title_font_size)

    for idx, img in enumerate(images[: rows * cols]):
        row = idx // cols
        col = idx % cols
        x = col * w
        y = row * (h + title_height)
        if titles and idx < len(titles):
            draw.text((x + 10, y + 10), titles[idx], fill="black", font=font)
        grid.paste(img, (x, y + title_height))
    return grid

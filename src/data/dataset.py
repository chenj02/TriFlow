import csv
import json
import os
import random
from typing import Optional

import torch
from PIL import Image
from torch.utils.data import BatchSampler, Dataset, Sampler
import torchvision.transforms as transforms


class ImageBatchSampler(BatchSampler):
    """Fixed-size batch sampler wrapping a base Sampler (e.g. DistributedSampler)."""

    def __init__(
        self,
        sampler: Sampler,
        batch_size: int,
        drop_last: bool = True,
    ) -> None:
        if not isinstance(sampler, Sampler):
            raise TypeError(f"sampler must be a torch.utils.data.Sampler, got {type(sampler)}")
        if not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError(f"batch_size must be a positive int, got {batch_size}")
        self.sampler = sampler
        self.batch_size = batch_size
        self.drop_last = drop_last

    def __iter__(self):
        batch = []
        for idx in self.sampler:
            batch.append(idx)
            if len(batch) == self.batch_size:
                yield batch
                batch = []
        if batch and not self.drop_last:
            yield batch

    def __len__(self):
        if self.drop_last:
            return len(self.sampler) // self.batch_size
        return (len(self.sampler) + self.batch_size - 1) // self.batch_size


class ZImageDataset(Dataset):
    """
    Image dataset for Z-Image TriFlow training.

    Supports two modes:
      1. Precomputed latents (`use_precomputed_latents=True`):
         Loads `<image_path><vae_suffix>` (or `vae_latent_path`) and
         `<image_path><text_suffix>` (or `text_embed_path`).
      2. Raw images (`use_precomputed_latents=False`):
         Loads RGB images from `file_path`, resizes and center-crops to
         `image_sample_size`, and normalizes to [-1, 1].
    """

    def __init__(
        self,
        ann_path: str,
        data_root: Optional[str] = None,
        image_sample_size: int = 1024,
        text_drop_ratio: float = 0.0,
        use_precomputed_latents: bool = True,
        precomputed_vae_latent_suffix: str = ".vae_latent.pt",
        precomputed_text_embed_suffix: str = ".text_embed.pt",
    ):
        print(f"Loading annotations from {ann_path} ...")
        if ann_path.endswith(".csv"):
            with open(ann_path, "r", encoding="utf-8") as f:
                self.dataset = list(csv.DictReader(f))
        elif ann_path.endswith(".json"):
            with open(ann_path, "r", encoding="utf-8") as f:
                self.dataset = json.load(f)
        else:
            raise ValueError(f"Unsupported annotation format: {ann_path} (expected .json or .csv)")

        self.data_root = data_root
        self.length = len(self.dataset)
        print(f"Dataset size: {self.length}")

        self.use_precomputed_latents = use_precomputed_latents
        self.precomputed_vae_latent_suffix = precomputed_vae_latent_suffix
        self.precomputed_text_embed_suffix = precomputed_text_embed_suffix
        self.text_drop_ratio = text_drop_ratio

        size = (
            tuple(image_sample_size)
            if not isinstance(image_sample_size, int)
            else (image_sample_size, image_sample_size)
        )
        self.image_transforms = transforms.Compose(
            [
                transforms.Resize(min(size)),
                transforms.CenterCrop(size),
                transforms.ToTensor(),
                transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
            ]
        )

    def _resolve_path(self, path: str) -> str:
        if self.data_root is not None and not os.path.isabs(path):
            return os.path.join(self.data_root, path)
        return path

    def _load_sample(self, idx: int):
        data_info = self.dataset[idx % self.length]
        image_path = self._resolve_path(data_info["file_path"])
        text = data_info.get("text", "")
        negative_prompt = data_info.get("negative_prompt", None)

        if self.use_precomputed_latents:
            vae_latent_path = data_info.get("vae_latent_path") or f"{image_path}{self.precomputed_vae_latent_suffix}"
            text_embed_path = data_info.get("text_embed_path") or f"{image_path}{self.precomputed_text_embed_suffix}"
            vae_payload = torch.load(vae_latent_path, map_location="cpu", weights_only=True)
            text_payload = torch.load(text_embed_path, map_location="cpu", weights_only=True)

            vae_latent = vae_payload.get("vae_latent", vae_payload) if isinstance(vae_payload, dict) else vae_payload
            prompt_embeds = (
                text_payload.get("prompt_embeds", text_payload) if isinstance(text_payload, dict) else text_payload
            )
            return {
                "vae_latents": vae_latent,
                "prompt_embeds": prompt_embeds,
                "text": text,
                "negative_prompt": negative_prompt,
                "idx": idx,
            }

        image = Image.open(image_path).convert("RGB")
        pixel_values = self.image_transforms(image).unsqueeze(0)  # [1, C, H, W]
        if self.text_drop_ratio > 0 and random.random() < self.text_drop_ratio:
            text = ""
        return {
            "pixel_values": pixel_values,
            "text": text,
            "negative_prompt": negative_prompt,
            "idx": idx,
        }

    def __len__(self):
        return self.length

    def __getitem__(self, idx: int):
        for _ in range(16):
            try:
                return self._load_sample(idx)
            except Exception as exc:
                print(f"[ZImageDataset] Failed to load idx={idx}: {exc}")
                idx = random.randint(0, self.length - 1)
        return self._load_sample(idx)

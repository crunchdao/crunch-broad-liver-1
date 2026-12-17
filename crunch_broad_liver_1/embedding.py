import json
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
import torch.nn.functional as F
import transformers

from crunch_broad_liver_1._units import check_counts
from crunch_broad_liver_1._constants import TARGET_CHANNEL_NAMES, TargetChannelName
from crunch_broad_liver_1._interface import BoolArray, CountArray, Float32Array

_IMAGE_SIZE = 224
_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


class DinoEmbedder:
    """Embeds predicted crops exactly as the scorer embeds the real ones.

    `dino_directory_path` is the `dinov2-small` directory of the data: `train()` and `infer()` receive it if they have a
    parameter with that name. No gradient goes through this class, so it cannot be used in a loss.
    """

    def __init__(self, dino_directory_path: str | os.PathLike[str], device: str = "cpu") -> None:
        directory = Path(dino_directory_path)
        with open(directory.parent / "intensity_limits.json") as file:
            self._limits = cast(dict[str, tuple[float, float]], json.load(file)["limits"])

        auto_model = cast(Any, transformers.AutoModel)
        self._model = cast(torch.nn.Module, auto_model.from_pretrained(str(directory))).to(device).eval()
        self._device = device
        self._mean = torch.tensor(_IMAGENET_MEAN).view(1, 3, 1, 1)
        self._std = torch.tensor(_IMAGENET_STD).view(1, 3, 1, 1)

    def embed(
        self,
        crops: CountArray,
        cell_masks: BoolArray,
        channel_name: TargetChannelName,
        batch_size: int = 256,
    ) -> Float32Array:
        """[N, 256, 256] raw counts (uint16) of one channel -> [N, 384]"""
        check_counts(crops)
        return np.concatenate([
            self._embed_batch(crops[start:start + batch_size], cell_masks[start:start + batch_size], channel_name)
            for start in range(0, len(crops), batch_size)
        ])

    def embed_targets(
        self,
        images: CountArray,
        cell_masks: BoolArray,
        channel_names: Sequence[TargetChannelName] = TARGET_CHANNEL_NAMES,
    ) -> Float32Array:
        """[N, 2, 256, 256] raw counts (uint16), BODIPY then MitoTracker -> [N, 2, 384], as `PredictionWriter.write()` takes them"""
        return np.stack([self.embed(images[:, index], cell_masks, name) for index, name in enumerate(channel_names)], axis=1)

    def _embed_batch(self, crops: CountArray, cell_masks: BoolArray, channel_name: TargetChannelName) -> Float32Array:
        low, high = self._limits[channel_name]

        with torch.no_grad():
            x = torch.as_tensor(np.asarray(crops, dtype=np.float32))
            mask = torch.as_tensor(np.asarray(cell_masks, dtype=np.bool_))

            x = ((x - low) / (high - low)).clamp(0, 1) * mask
            x = x.unsqueeze(1).repeat(1, 3, 1, 1)
            x = F.interpolate(x, size=(_IMAGE_SIZE, _IMAGE_SIZE), mode="bilinear", align_corners=False)
            x = ((x - self._mean) / self._std).to(self._device)

            cls_token = cast(torch.Tensor, self._model(pixel_values=x).last_hidden_state[:, 0])
            return np.asarray(cls_token.float().cpu(), np.float32)

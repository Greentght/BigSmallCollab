"""Official EEG tokens + NeuralBench's exact attentive probe + linear head."""
from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
from neuralbench.modules import AttentivePool


EXPECTED_WEIGHT_BYTES = 521567528


def checkpoint_status(directory):
    directory = Path(directory)
    weights = directory / 'model.safetensors'
    return {'directory': str(directory), 'config_exists': (directory / 'config.json').is_file(),
            'weight_bytes': weights.stat().st_size if weights.is_file() else None,
            'ready': (directory / 'config.json').is_file() and weights.is_file()
                     and weights.stat().st_size == EXPECTED_WEIGHT_BYTES}


class UniversalBrainClassifier(nn.Module):
    def __init__(self, num_classes, channel_positions, checkpoint_dir=None, *,
                 encoder=None, emb_dim=None):
        super().__init__()
        if encoder is None:
            import json
            from universal_brain import load_encoder
            directory = Path(checkpoint_dir)
            if not (directory / 'model.safetensors').is_file():
                raise FileNotFoundError(f'checkpoint still downloading: {directory}/model.safetensors')
            # Use the official loader, never reimplement the pretrained model.
            from .compat import official_encoder_compatibility
            with official_encoder_compatibility() as backend:
                encoder = load_encoder(directory, device='eeg', progress=False)
            if emb_dim is None:
                emb_dim = json.loads((directory / 'config.json').read_text())['brain_model_config']['encoder_dim']
        if emb_dim is None:
            raise ValueError('custom encoders must specify emb_dim')
        if emb_dim % 8:
            raise ValueError('AP-FT requires an embedding dimension divisible by 8')
        self.encoder = encoder
        self.encoder_backend = locals().get('backend', 'custom_encoder')
        self.emb_dim = int(emb_dim)
        positions = torch.as_tensor(channel_positions, dtype=torch.float32)
        if positions.ndim != 2 or positions.shape[1] != 3 or not torch.isfinite(positions).all():
            raise ValueError('channel_positions must be finite [C, 3] MNI305 metres')
        self.register_buffer('channel_positions', positions)
        self.pool = AttentivePool(self.emb_dim, num_heads=8)
        self.head = nn.Linear(self.emb_dim, num_classes)
        # Preserve permanently frozen upstream parameters when releasing probe freeze.
        self._encoder_trainable = [p for p in encoder.parameters() if p.requires_grad]

    def freeze_encoder(self):
        for param in self._encoder_trainable:
            param.requires_grad_(False)

    def unfreeze_encoder(self):
        for param in self._encoder_trainable:
            param.requires_grad_(True)

    def forward(self, x):
        if x.ndim != 3 or x.shape[1] != len(self.channel_positions) or x.shape[-1] % 100:
            raise ValueError('expected [B, native channels, whole 100-sample patches] at 200 Hz')
        positions = self.channel_positions.unsqueeze(0).expand(len(x), -1, -1)
        tokens = self.encoder(x=x, channel_positions=positions)
        feat = self.pool(tokens)
        return feat, self.head(feat)

import torch
from torch import nn

from patchEmbedding import PatchEmbeddings
from encoder import Encoder
from decoder import Decoder


class VisionTransformer(nn.Module):

    def __init__(self, config):
        super().__init__()

        self.config = config

        self.image_size = config["image_size"]
        self.patch_size = config["patch_size"]
        self.hidden_size = config["hidden_size"]

        self.num_patches = (
            self.image_size // self.patch_size
        ) ** 2

        self.num_sources = 5

        # Shared patch embedding for all images
        self.patch_embeddings = PatchEmbeddings(config)

        # Spatial positional embeddings
        self.position_embeddings = nn.Parameter(
            torch.randn(1, self.num_patches, self.hidden_size) * 0.02
        )

        # Identify the despeckling method
        self.source_embeddings = nn.Parameter(
            torch.randn(1, self.num_sources, 1, self.hidden_size) * 0.02
        )

        # Transformer Encoder
        self.encoder = Encoder(config)

        # Image reconstruction
        self.decoder = Decoder(config)

    def forward(self, noisy, despeckled, output_attentions=False):

        batch_size = noisy.shape[0]

        # ==================================
        # 1. QUERY: NOISY IMAGE
        # ==================================

        q = self.patch_embeddings(noisy)

        q = q + self.position_embeddings

        # ==================================
        # 2. KEY / VALUE: 5 DESPECKLED IMAGES
        # ==================================

        # (B, 5, 1, 256, 256)
        kv = despeckled.reshape(
            batch_size * self.num_sources,
            1,
            self.image_size,
            self.image_size
        )

        # Shared patch embedding
        kv = self.patch_embeddings(kv)

        # (B, 5, 256, 768)
        kv = kv.reshape(
            batch_size,
            self.num_sources,
            self.num_patches,
            self.hidden_size
        )

        # Add spatial positional embeddings
        kv = kv + self.position_embeddings.unsqueeze(1)

        # Add source identity embeddings
        kv = kv + self.source_embeddings

        # Concatenate the five sequences
        # (B, 5, 256, 768) -> (B, 1280, 768)
        kv = kv.reshape(
            batch_size,
            self.num_sources * self.num_patches,
            self.hidden_size
        )

        # ==================================
        # 3. CROSS-ATTENTION ENCODER
        # ==================================

        encoded, attentions = self.encoder(
            q,
            kv,
            output_attentions=output_attentions
        )

        # ==================================
        # 4. DECODER
        # ==================================

        output = self.decoder(encoded)

        if output_attentions:
            return output, attentions

        return output

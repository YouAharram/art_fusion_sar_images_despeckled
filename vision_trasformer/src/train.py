# train.py

import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import DataLoader
from transformers import ViTConfig

from dataset import create_datasets
from visionTransformer import VisionTransformer


# ============================================================
# CONFIGURAZIONE
# ============================================================

ROOT = "/images/Vision_Trasformer_dataset/training/"

BATCH_SIZE = 5
EPOCHS = 100
LEARNING_RATE = 1e-4
TRAIN_SPLIT = 0.8
SEED = 42

NUM_WORKERS = 0

CHECKPOINT_DIR = Path("../checkpoints/")
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

BEST_MODEL_PATH = CHECKPOINT_DIR / "best_model.pth"


# ============================================================
# RIPRODUCIBILITÀ
# ============================================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print(f"Device: {device}")


# ============================================================
# DATASET E DATALOADER
# ============================================================

train_dataset, val_dataset = create_datasets(
    root_dir=ROOT,
    train_split=TRAIN_SPLIT,
    seed=SEED
)

print(f"Campioni training: {len(train_dataset)}")
print(f"Campioni validation: {len(val_dataset)}")

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS,
    pin_memory=(device.type == "cuda")
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=(device.type == "cuda")
)


# ============================================================
# CONFIGURAZIONE VISION TRANSFORMER
# ============================================================

config = ViTConfig(
    image_size=256,
    patch_size=16,
    num_channels=1,

    hidden_size=768,
    intermediate_size=3072,

    num_attention_heads=12,
    num_hidden_layers=4,

    qkv_bias=True,

    hidden_dropout_prob=0.1,
    attention_probs_dropout_prob=0.1
)


# ============================================================
# MODELLO
# ============================================================

model = VisionTransformer(config).to(device)

print(
    f"Numero di parametri: "
    f"{sum(p.numel() for p in model.parameters()):,}"
)


# ============================================================
# LOSS E OPTIMIZER
# ============================================================

criterion = nn.MSELoss()

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE
)


# ============================================================
# TRAINING
# ============================================================

best_val_loss = float("inf")

for epoch in range(EPOCHS):

    # --------------------------------------------------------
    # TRAIN
    # --------------------------------------------------------

    model.train()

    train_loss_sum = 0.0
    train_samples = 0

    for noisy, despeckled, clean in train_loader:

        noisy = noisy.to(device)
        despeckled = despeckled.to(device)
        clean = clean.to(device)

        optimizer.zero_grad()

        # Forward pass.
        output = model(noisy, despeckled)

        # Loss rispetto alla ground truth.
        loss = criterion(output, clean)

        # Backpropagation.
        loss.backward()

        optimizer.step()

        batch_size = noisy.size(0)

        train_loss_sum += loss.item() * batch_size
        train_samples += batch_size

    train_loss = train_loss_sum / train_samples


    # --------------------------------------------------------
    # VALIDATION
    # --------------------------------------------------------

    model.eval()

    val_loss_sum = 0.0
    val_samples = 0

    with torch.no_grad():

        for noisy, despeckled, clean in val_loader:

            noisy = noisy.to(device)
            despeckled = despeckled.to(device)
            clean = clean.to(device)

            output = model(noisy, despeckled)

            loss = criterion(output, clean)

            batch_size = noisy.size(0)

            val_loss_sum += loss.item() * batch_size
            val_samples += batch_size

    val_loss = val_loss_sum / val_samples


    # --------------------------------------------------------
    # RISULTATI E CHECKPOINT
    # --------------------------------------------------------

    print(
        f"Epoch [{epoch + 1}/{EPOCHS}] "
        f"| Train Loss: {train_loss:.6f} "
        f"| Val Loss: {val_loss:.6f}"
    )

    # Salva il modello con la migliore validation loss.
    if val_loss < best_val_loss:

        best_val_loss = val_loss

        torch.save(
            {
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "train_loss": train_loss,
                "val_loss": val_loss,
                "config": config.to_dict()
            },
            BEST_MODEL_PATH
        )

        print(
            f"  -> Miglior modello salvato: "
            f"{BEST_MODEL_PATH}"
        )


print("\nTraining completato.")
print(f"Migliore validation loss: {best_val_loss:.6f}")

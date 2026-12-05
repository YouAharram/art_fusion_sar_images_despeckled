import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import wandb

from tqdm.auto import tqdm
from torch.utils.data import DataLoader

from dataset import create_datasets
from vision_transformer import VisionTransformer


# ============================================================
# CONFIGURAZIONE
# ============================================================

ROOT_DIR = "/images/Vision_Trasformer_dataset/training/"

PROJECT_NAME = "sar-despeckling-vit"
RUN_NAME = "vit-cross-attention"

EPOCHS = 100
BATCH_SIZE = 1
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4

TRAIN_SPLIT = 0.8
SEED = 42

NUM_WORKERS = 0

CHECKPOINT_DIR = "checkpoints"
os.makedirs(CHECKPOINT_DIR, exist_ok=True)


# ============================================================
# RIPRODUCIBILITÀ
# ============================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


set_seed(SEED)


# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print(f"Device utilizzato: {device}")


# ============================================================
# MODEL CONFIGURATION
# ============================================================

config = {
    "image_size": 256,
    "patch_size": 16,
    "num_channels": 1,
    "hidden_size": 768,
    "intermediate_size": 3072,
    "num_attention_heads": 12,
    "num_hidden_layers": 4,
    "qkv_bias": True,
    "hidden_dropout_prob": 0.1,
    "attention_probs_dropout_prob": 0.1
}


# ============================================================
# WANDB INITIALIZATION
# ============================================================

wandb.init(
    project=PROJECT_NAME,
    name=RUN_NAME,
    config={
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "train_split": TRAIN_SPLIT,
        "seed": SEED,
        "num_workers": NUM_WORKERS,
        "model_config": config
    }
)

# Definisce gli assi dei grafici nella dashboard
wandb.define_metric("global_step")

wandb.define_metric(
    "train/batch_loss",
    step_metric="global_step"
)

wandb.define_metric(
    "epoch/*",
    step_metric="epoch"
)


# ============================================================
# DATASET
# ============================================================

train_dataset, val_dataset = create_datasets(
    root_dir=ROOT_DIR,
    train_split=TRAIN_SPLIT,
    seed=SEED
)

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

print(f"Training samples: {len(train_dataset)}")
print(f"Validation samples: {len(val_dataset)}")


# ============================================================
# MODEL
# ============================================================

model = VisionTransformer(config).to(device)

criterion = nn.MSELoss()

optimizer = optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)


# ============================================================
# WANDB MODEL WATCH (opzionale)
# ============================================================

# Attivare solo se vuoi monitorare anche i gradienti.
# Può aumentare il costo computazionale e la quantità di dati registrati.

# wandb.watch(model, log="gradients", log_freq=100)


# ============================================================
# TRAINING
# ============================================================

best_val_loss = float("inf")
global_step = 0

try:

    for epoch in range(EPOCHS):

        # ----------------------------------------------------
        # TRAIN
        # ----------------------------------------------------

        model.train()

        train_loss = 0.0
        train_samples = 0

        train_progress = tqdm(
            train_loader,
            desc=f"Epoch {epoch + 1}/{EPOCHS} [Train]",
            leave=True
        )

        for noisy, despeckled, clean in train_progress:

            noisy = noisy.to(device)
            despeckled = despeckled.to(device)
            clean = clean.to(device)

            optimizer.zero_grad(set_to_none=True)

            output = model(noisy, despeckled)

            loss = criterion(output, clean)

            loss.backward()

            optimizer.step()

            batch_size = noisy.size(0)

            train_loss += loss.item() * batch_size
            train_samples += batch_size

            global_step += 1

            current_train_loss = loss.item()

            train_progress.set_postfix(
                loss=f"{current_train_loss:.6f}"
            )

            # Loss per batch su W&B
            wandb.log({
                "global_step": global_step,
                "train/batch_loss": current_train_loss
            })

        train_loss /= train_samples


        # ----------------------------------------------------
        # VALIDATION
        # ----------------------------------------------------

        model.eval()

        val_loss = 0.0
        val_samples = 0

        val_progress = tqdm(
            val_loader,
            desc=f"Epoch {epoch + 1}/{EPOCHS} [Val]",
            leave=True
        )

        with torch.no_grad():

            for noisy, despeckled, clean in val_progress:

                noisy = noisy.to(device)
                despeckled = despeckled.to(device)
                clean = clean.to(device)

                output = model(noisy, despeckled)

                loss = criterion(output, clean)

                batch_size = noisy.size(0)

                val_loss += loss.item() * batch_size
                val_samples += batch_size

                val_progress.set_postfix(
                    loss=f"{loss.item():.6f}"
                )

        val_loss /= val_samples


        # ----------------------------------------------------
        # EPOCH METRICS
        # ----------------------------------------------------

        current_lr = optimizer.param_groups[0]["lr"]

        print(
            f"\nEpoch [{epoch + 1}/{EPOCHS}] "
            f"Train Loss: {train_loss:.6f} | "
            f"Val Loss: {val_loss:.6f}"
        )

        wandb.log({
            "epoch": epoch + 1,
            "epoch/train_loss": train_loss,
            "epoch/val_loss": val_loss,
            "epoch/learning_rate": current_lr
        })


        # ----------------------------------------------------
        # SAVE BEST CHECKPOINT
        # ----------------------------------------------------

        if val_loss < best_val_loss:

            best_val_loss = val_loss

            checkpoint_path = os.path.join(
                CHECKPOINT_DIR,
                "best_model.pth"
            )

            torch.save({
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "train_loss": train_loss,
                "val_loss": val_loss,
                "config": config
            }, checkpoint_path)

            wandb.run.summary["best_val_loss"] = best_val_loss
            wandb.run.summary["best_epoch"] = epoch + 1

            print(
                f"Checkpoint salvato! "
                f"Best validation loss: {best_val_loss:.6f}"
            )


    print("\nTraining completato.")

finally:
    wandb.finish()

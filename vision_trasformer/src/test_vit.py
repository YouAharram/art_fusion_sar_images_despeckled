import torch
import torch.nn as nn
import torch.optim as optim
import wandb
import numpy as np
import random

from tqdm.auto import tqdm
from torch.utils.data import DataLoader

from dataset import create_datasets
from visionTransformer import VisionTransformer


# ============================================================
# CONFIGURAZIONE
# ============================================================

ROOT_DIR = "/images/Vision_Trasformer_dataset/training/"

EPOCHS = 5
BATCH_SIZE = 1
LEARNING_RATE = 1e-4

TRAIN_SPLIT = 0.8
SEED = 42

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)


# ============================================================
# SEED
# ============================================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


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
# WANDB
# ============================================================

wandb.init(
    project="sar-despeckling-vit",
    name="short-training-test",
    config={
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "seed": SEED
    }
)


# ============================================================
# DATASET
# ============================================================

print("\nLoading dataset...")

train_dataset, val_dataset = create_datasets(
    root_dir=ROOT_DIR,
    train_split=TRAIN_SPLIT,
    seed=SEED
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

print("Training samples:", len(train_dataset))
print("Validation samples:", len(val_dataset))


# ============================================================
# MODEL
# ============================================================

model = VisionTransformer(config).to(device)

criterion = nn.MSELoss()

optimizer = optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=1e-4
)


# ============================================================
# TRAINING
# ============================================================

best_val_loss = float("inf")

try:

    for epoch in range(EPOCHS):

        # ================================================
        # TRAIN
        # ================================================

        model.train()

        train_loss = 0.0
        train_samples = 0

        progress = tqdm(
            train_loader,
            desc=f"Epoch {epoch+1}/{EPOCHS} - Train"
        )

        for noisy, despeckled, clean in progress:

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

            progress.set_postfix(
                loss=f"{loss.item():.6f}"
            )

        train_loss /= train_samples


        # ================================================
        # VALIDATION
        # ================================================

        model.eval()

        val_loss = 0.0
        val_samples = 0

        with torch.no_grad():

            progress = tqdm(
                val_loader,
                desc=f"Epoch {epoch+1}/{EPOCHS} - Validation"
            )

            for noisy, despeckled, clean in progress:

                noisy = noisy.to(device)
                despeckled = despeckled.to(device)
                clean = clean.to(device)

                output = model(noisy, despeckled)

                loss = criterion(output, clean)

                batch_size = noisy.size(0)

                val_loss += loss.item() * batch_size
                val_samples += batch_size

                progress.set_postfix(
                    loss=f"{loss.item():.6f}"
                )

        val_loss /= val_samples


        # ================================================
        # WANDB LOGGING
        # ================================================

        wandb.log({
            "epoch": epoch + 1,
            "train/loss": train_loss,
            "validation/loss": val_loss,
            "learning_rate": optimizer.param_groups[0]["lr"]
        })

        print(
            f"\nEpoch {epoch+1}/{EPOCHS} | "
            f"Train: {train_loss:.6f} | "
            f"Validation: {val_loss:.6f}"
        )


        # ================================================
        # SAVE BEST MODEL
        # ================================================

        if val_loss < best_val_loss:

            best_val_loss = val_loss

            torch.save({
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "train_loss": train_loss,
                "val_loss": val_loss,
                "config": config
            }, "test_best_model.pth")

            print("Best checkpoint saved!")


    print("\nTEST COMPLETED")
    print("Best validation loss:", best_val_loss)

    wandb.run.summary["best_val_loss"] = best_val_loss

finally:

    wandb.finish()

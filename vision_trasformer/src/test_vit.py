import torch
import torch.nn as nn

from torch.utils.data import DataLoader

from dataset import create_datasets
from visionTransformer import VisionTransformer


# ==================================================
# CONFIGURATION
# ==================================================

ROOT = "/images/Vision_Trasformer_dataset/training/"
BATCH_SIZE = 2
SEED = 42

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)


# ==================================================
# DATASET
# ==================================================

print("\n[1] Loading dataset...")

train_dataset, val_dataset = create_datasets(
    root_dir=ROOT,
    train_split=0.8,
    seed=SEED
)

loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

noisy, despeckled, clean = next(iter(loader))

print("Noisy shape:", noisy.shape)
print("Despeckled shape:", despeckled.shape)
print("Clean shape:", clean.shape)


# ==================================================
# CHECK INPUT DIMENSIONS
# ==================================================

print("\n[2] Checking input dimensions...")

assert noisy.shape == (BATCH_SIZE, 1, 256, 256)

assert despeckled.shape == (
    BATCH_SIZE, 5, 1, 256, 256
)

assert clean.shape == (BATCH_SIZE, 1, 256, 256)

print("Input dimensions: OK")


# ==================================================
# MODEL CONFIGURATION
# ==================================================

print("\n[3] Creating model...")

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

model = VisionTransformer(config).to(device)

print(
    "Parameters:",
    sum(p.numel() for p in model.parameters())
)


# ==================================================
# FORWARD PASS
# ==================================================

print("\n[4] Testing forward pass...")

noisy = noisy.to(device)
despeckled = despeckled.to(device)
clean = clean.to(device)

model.train()

output = model(noisy, despeckled)

print("Output shape:", output.shape)

assert output.shape == clean.shape

print("Forward pass: OK")


# ==================================================
# LOSS
# ==================================================

print("\n[5] Testing MSE loss...")

criterion = nn.MSELoss()

loss = criterion(output, clean)

print("MSE Loss:", loss.item())

assert torch.isfinite(loss)

print("Loss calculation: OK")


# ==================================================
# BACKPROPAGATION
# ==================================================

print("\n[6] Testing backpropagation...")

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=1e-4
)

optimizer.zero_grad()

loss.backward()

# Check gradients
gradients = [
    p.grad for p in model.parameters()
    if p.requires_grad
]

valid_gradients = [
    g for g in gradients
    if g is not None
]

print(
    f"Parameters with gradients: "
    f"{len(valid_gradients)}/{len(gradients)}"
)

assert len(valid_gradients) > 0

assert all(
    torch.isfinite(g).all()
    for g in valid_gradients
)

print("Backpropagation: OK")


# ==================================================
# OPTIMIZER STEP
# ==================================================

print("\n[7] Testing optimizer...")

optimizer.step()

print("Optimizer step: OK")


# ==================================================
# FINAL RESULT
# ==================================================

print("\n" + "=" * 50)
print("ALL TESTS PASSED!")
print("=" * 50)

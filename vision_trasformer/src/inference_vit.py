import argparse
import torch
import numpy as np
import scipy.io as sio
import matplotlib.pyplot as plt

from pathlib import Path

from visionTransformer import VisionTransformer


# ============================================================
# CONFIGURATION
# ============================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

VARIABLES = {
    "noisy": "imSpeckle",
    "sarcam": "denoised_image",
    "kuan": "imgD",
    "gamma": "imgD",
    "sarbm3d": "imgD",
    "fans": "imgD"
}


# ============================================================
# LOAD MAT IMAGE
# ============================================================

def load_image(path, variable_name):

    data = sio.loadmat(path)

    if variable_name not in data:
        raise KeyError(
            f"Variable '{variable_name}' not found in {path}"
        )

    image = np.asarray(
        data[variable_name],
        dtype=np.float32
    )

    image = np.squeeze(image)

    if image.shape != (256, 256):
        raise ValueError(
            f"Invalid image shape in {path}: {image.shape}"
        )

    if not np.isfinite(image).all():
        raise ValueError(f"Invalid values in {path}")

    return torch.from_numpy(image).unsqueeze(0)


# ============================================================
# LOAD MODEL
# ============================================================

def load_model(checkpoint_path):

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=True
    )

    config = checkpoint["config"]

    model = VisionTransformer(config).to(DEVICE)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    print(
        f"Model loaded from: {checkpoint_path}"
    )

    return model


# ============================================================
# INFERENCE
# ============================================================

def inference(args):

    print("\nLoading images...")

    # Query: noisy image
    noisy = load_image(
        args.noisy,
        VARIABLES["noisy"]
    )

    # Five Key/Value images
    methods = ["sarcam", "kuan", "gamma", "sarbm3d", "fans"]

    despeckled = []

    for method in methods:

        image = load_image(
            getattr(args, method),
            VARIABLES[method]
        )

        despeckled.append(image)

    # (5, 1, 256, 256)
    despeckled = torch.stack(
        despeckled,
        dim=0
    )

    # Add batch dimension
    noisy = noisy.unsqueeze(0)
    despeckled = despeckled.unsqueeze(0)

    print("Noisy:", noisy.shape)
    print("Despeckled:", despeckled.shape)

    # Move to device
    noisy = noisy.to(DEVICE)
    despeckled = despeckled.to(DEVICE)

    # Load trained model
    model = load_model(args.checkpoint)

    # Forward pass
    print("\nRunning inference...")

    with torch.inference_mode():

        output = model(noisy, despeckled)

    print("Output shape:", output.shape)

    # Convert to NumPy
    output_image = (
        output.squeeze(0)
        .squeeze(0)
        .cpu()
        .numpy()
    )

    # Save original numerical values in MAT format
    output_path = Path(args.output)

    if output_path.suffix.lower() != ".mat":
        output_path = output_path.with_suffix(".mat")

    sio.savemat(
        str(output_path),
        {"imgFused": output_image}
    )

    print(f"\nFused image saved: {output_path}")

    # Save PNG preview for visualization
    png_path = output_path.with_suffix(".png")

    plt.figure(figsize=(7, 7))

    plt.imshow(
        output_image,
        cmap="gray"
    )

    plt.title("ViT Fused Output")
    plt.axis("off")

    plt.savefig(
        png_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.show()

    print(f"PNG preview saved: {png_path}")


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="SAR Despeckling ViT Inference"
    )

    parser.add_argument("--checkpoint", required=True)

    parser.add_argument("--noisy", required=True)

    parser.add_argument("--sarcam", required=True)

    parser.add_argument("--kuan", required=True)

    parser.add_argument("--gamma", required=True)

    parser.add_argument("--sarbm3d", required=True)

    parser.add_argument("--fans", required=True)

    # Clean is optional: it is not used during inference.
    parser.add_argument("--clean", default=None)

    parser.add_argument(
        "--output",
        default="fused_output.mat"
    )

    args = parser.parse_args()

    inference(args)

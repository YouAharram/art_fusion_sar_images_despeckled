from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class DespecklingDataset(Dataset):
    """
    Restituisce:
        noisy:       (1, 256, 256)
        despeckled:  (5, 1, 256, 256)
        clean:       (1, 256, 256)

    Non applica normalizzazione né augmentation.
    """

    def __init__(self, root_dir):
        self.root_dir = Path(root_dir)

        self.variables = {
            "clean": "img",
            "speckle": "imSpeckle",
            "sarcam": "denoised_image",
            "kuan": "imgD",
            "gamma": "imgD",
            "sarbm3d": "imgD",
            "fans": "imgD",
        }

        self.despeckling_methods = [
            "sarcam",
            "kuan",
            "gamma",
            "sarbm3d",
            "fans",
        ]

        # Verifica che tutte le cartelle esistano.
        for folder in self.variables:
            folder_path = self.root_dir / folder

            if not folder_path.is_dir():
                raise FileNotFoundError(
                    f"Cartella non trovata: {folder_path}"
                )

        # I file vengono individuati nella cartella clean.
        self.files = sorted(
            path.name
            for path in (self.root_dir / "clean").glob("*.mat")
        )

        if len(self.files) == 0:
            raise RuntimeError(
                f"Nessun file .mat trovato in {self.root_dir / 'clean'}"
            )

        # Verifica che i nomi dei file coincidano in tutte le cartelle.
        reference_files = set(self.files)

        for folder in self.variables:
            current_files = {
                path.name
                for path in (self.root_dir / folder).glob("*.mat")
            }

            if current_files != reference_files:
                missing = reference_files - current_files
                extra = current_files - reference_files

                raise RuntimeError(
                    f"File non corrispondenti nella cartella '{folder}'. "
                    f"Mancanti: {missing}. Extra: {extra}."
                )

    def __len__(self):
        return len(self.files)

    def load_image(self, folder, filename):
        from scipy.io import loadmat

        path = self.root_dir / folder / filename
        variable_name = self.variables[folder]

        mat_data = loadmat(path)

        if variable_name not in mat_data:
            raise KeyError(
                f"Variabile '{variable_name}' non trovata in {path}"
            )

        image = np.asarray(
            mat_data[variable_name],
            dtype=np.float32
        )

        image = np.squeeze(image)

        if image.shape != (256, 256):
            raise ValueError(
                f"Dimensione errata per {path}: {image.shape}. "
                "Attesa: (256, 256)."
            )

        if not np.isfinite(image).all():
            raise ValueError(
                f"Valori NaN o inf trovati in {path}"
            )

        # Aggiunge la dimensione del canale.
        return torch.from_numpy(image).unsqueeze(0)

    def __getitem__(self, index):
        filename = self.files[index]

        noisy = self.load_image("speckle", filename)

        clean = self.load_image("clean", filename)

        despeckled = [
            self.load_image(method, filename)
            for method in self.despeckling_methods
        ]

        # (5, 1, 256, 256)
        despeckled = torch.stack(despeckled, dim=0)

        return noisy, despeckled, clean


class DatasetView(Dataset):
    """
    Vista su un sottoinsieme del dataset.
    L'augmentation viene applicata solo se augment=True.
    """

    def __init__(self, base_dataset, indices, augment=False):
        self.base_dataset = base_dataset
        self.indices = list(indices)
        self.augment = augment

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        real_index = self.indices[index]

        noisy, despeckled, clean = self.base_dataset[real_index]

        if self.augment:

            # Flip orizzontale.
            if torch.rand(()) < 0.5:
                noisy = torch.flip(noisy, dims=[2])
                despeckled = torch.flip(despeckled, dims=[3])
                clean = torch.flip(clean, dims=[2])

            # Flip verticale.
            if torch.rand(()) < 0.5:
                noisy = torch.flip(noisy, dims=[1])
                despeckled = torch.flip(despeckled, dims=[2])
                clean = torch.flip(clean, dims=[1])

        return noisy, despeckled, clean


def create_datasets(root_dir, train_split=0.8, seed=42):
    """
    Crea training e validation a partire da un'unica
    istanza del dataset.

    L'augmentation viene applicata solo al training.
    """

    if not 0 < train_split < 1:
        raise ValueError("train_split deve essere compreso tra 0 e 1.")

    base_dataset = DespecklingDataset(root_dir)

    n_samples = len(base_dataset)

    if n_samples < 2:
        raise ValueError(
            "Servono almeno 2 campioni per creare train e validation."
        )

    # Permutazione riproducibile degli indici.
    generator = torch.Generator().manual_seed(seed)

    indices = torch.randperm(
        n_samples,
        generator=generator
    ).tolist()

    n_train = int(n_samples * train_split)

    # Garantisce almeno un campione per ciascun insieme.
    n_train = max(1, min(n_train, n_samples - 1))

    train_indices = indices[:n_train]
    val_indices = indices[n_train:]

    train_dataset = DatasetView(
        base_dataset,
        train_indices,
        augment=True
    )

    val_dataset = DatasetView(
        base_dataset,
        val_indices,
        augment=False
    )

    return train_dataset, val_dataset

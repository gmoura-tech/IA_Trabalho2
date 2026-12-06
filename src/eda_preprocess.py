from pathlib import Path
import json
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.model_selection import train_test_split
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

# Configurações globais reproduzíveis
SEED = 42
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
FIGURES_DIR = Path("results/figures")
METRICS_DIR = Path("results/metrics")


def set_seed(seed: int = SEED) -> None:
    """Fixa sementes aleatórias para reprodutibilidade."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _read_image_array(path: str) -> np.ndarray:
    """Lê a imagem como array NumPy e normaliza para formato (H, W, 3) em float32."""
    arr = mpimg.imread(path)

    if arr.ndim == 2:
        # Imagem em escala de cinza (H, W) -> (H, W, 3)
        arr = np.stack([arr, arr, arr], axis=-1)
    elif arr.ndim == 3 and arr.shape[-1] == 4:
        # Imagem RGBA (H, W, 4) -> compõe sobre fundo branco (1.0 se float, 255.0 se uint8)
        white = 1.0 if np.issubdtype(arr.dtype, np.floating) else 255.0
        rgb = arr[..., :3].astype(np.float32)
        alpha = arr[..., 3:4].astype(np.float32)
        if white == 255.0:
            alpha = alpha / 255.0
        arr = rgb * alpha + white * (1.0 - alpha)
    elif arr.ndim == 3 and arr.shape[-1] >= 3:
        arr = arr[..., :3]
    else:
        raise ValueError(f"Formato de array inesperado {arr.shape} em '{path}'.")

    arr = arr.astype(np.float32)
    # Padroniza escala para [0.0, 255.0] antes da interpolação
    if arr.max() <= 1.0:
        arr = arr * 255.0
    return arr


def discover_images(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """
    Localiza imagens em data/raw/, infere o rótulo pela subpasta e coleta
    dimensões e canais sem dependências externas de imagem.
    """
    records = []
    if not raw_dir.exists():
        raise FileNotFoundError(
            f"Diretório '{raw_dir}' não encontrado. Baixe e extraia o dataset em data/raw/."
        )

    for path in sorted(raw_dir.rglob("*")):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            label = path.parent.name
            try:
                raw_arr = mpimg.imread(str(path))
                height = int(raw_arr.shape[0])
                width = int(raw_arr.shape[1])
                channels = 1 if raw_arr.ndim == 2 else int(raw_arr.shape[2])
                records.append(
                    {
                        "filepath": str(path),
                        "label": label,
                        "width": width,
                        "height": height,
                        "channels": channels,
                    }
                )
            except Exception as exc:
                print(f"[AVISO] Imagem ignorada por erro de leitura ({path}): {exc}")

    df = pd.DataFrame(records)
    if df.empty:
        raise RuntimeError(
            f"Nenhuma imagem válida encontrada em '{raw_dir}'. Verifique a extração."
        )
    return df


def run_eda(df: pd.DataFrame) -> dict:
    """Calcula estatísticas descritivas do dataset e salva gráficos em results/figures/."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    class_counts = df["label"].value_counts()
    summary = {
        "total_images": int(len(df)),
        "num_classes": int(df["label"].nunique()),
        "min_images_per_class": int(class_counts.min()),
        "max_images_per_class": int(class_counts.max()),
        "mean_images_per_class": round(float(class_counts.mean()), 2),
        "median_images_per_class": float(class_counts.median()),
        "channels_distribution": df["channels"].value_counts().to_dict(),
        "width_min_max": [int(df["width"].min()), int(df["width"].max())],
        "height_min_max": [int(df["height"].min()), int(df["height"].max())],
    }

    print("\n=== RESUMO DA INSPEÇÃO DO DATASET ===")
    for key, val in summary.items():
        print(f"  {key}: {val}")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    sns.histplot(class_counts.values, bins=20, kde=True, ax=axes[0], color="#2b5c8f")
    axes[0].set_title("Distribuição de Imagens por Classe")
    axes[0].set_xlabel("Quantidade de imagens na classe")
    axes[0].set_ylabel("Número de classes")

    top_n = class_counts.head(20)
    sns.barplot(x=top_n.values, y=top_n.index, hue=top_n.index, legend=False, ax=axes[1], palette="viridis")
    axes[1].set_title("Top 20 Classes com Mais Imagens")
    axes[1].set_xlabel("Quantidade de imagens")
    axes[1].set_ylabel("Classe (Pokémon)")

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "eda_class_distribution.png", dpi=150)
    plt.close()

    with open(METRICS_DIR / "eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    return summary


def create_stratified_splits(
    df: pd.DataFrame,
    min_samples_per_class: int = 5,
    val_size: float = 0.15,
    test_size: float = 0.15,
    seed: int = SEED,
) -> tuple[pd.DataFrame, dict]:
    """
    Filtra classes pequenas para permitir estratificação e gera divisões
    fixas de treino (70%), validação (15%) e teste (15%).
    """
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    counts = df["label"].value_counts()
    valid_labels = counts[counts >= min_samples_per_class].index
    filtered_df = df[df["label"].isin(valid_labels)].copy().reset_index(drop=True)

    removed_classes = len(counts) - len(valid_labels)
    if removed_classes > 0:
        print(
            f"[INFO] {removed_classes} classes com menos de {min_samples_per_class} "
            f"imagens foram removidas para viabilizar divisão estratificada."
        )

    classes = sorted(filtered_df["label"].unique())
    label_to_idx = {cls_name: idx for idx, cls_name in enumerate(classes)}
    filtered_df["label_idx"] = filtered_df["label"].map(label_to_idx)

    train_val_df, test_df = train_test_split(
        filtered_df,
        test_size=test_size,
        stratify=filtered_df["label_idx"],
        random_state=seed,
    )
    relative_val_size = val_size / (1.0 - test_size)
    train_df, val_df = train_test_split(
        train_val_df,
        test_size=relative_val_size,
        stratify=train_val_df["label_idx"],
        random_state=seed,
    )

    train_df = train_df.assign(split="train")
    val_df = val_df.assign(split="val")
    test_df = test_df.assign(split="test")

    splits_df = pd.concat([train_df, val_df, test_df], ignore_index=True)
    splits_df.to_csv(PROCESSED_DIR / "splits.csv", index=False)

    with open(PROCESSED_DIR / "label_to_idx.json", "w", encoding="utf-8") as f:
        json.dump(label_to_idx, f, indent=2, ensure_ascii=False)

    print(
        f"[OK] Splits salvos em '{PROCESSED_DIR / 'splits.csv'}': "
        f"Treino={len(train_df)} | Validação={len(val_df)} | Teste={len(test_df)} | "
        f"Classes={len(classes)}"
    )
    return splits_df, label_to_idx


def _apply_augmentations(tensor: torch.Tensor) -> torch.Tensor:
    """Aplica aumentos simples com PyTorch puro (flip horizontal e rotação 90°)."""
    if torch.rand(1).item() < 0.5:
        tensor = torch.flip(tensor, dims=[2])
    if torch.rand(1).item() < 0.5:
        k = int(torch.randint(1, 4, (1,)).item())
        tensor = torch.rot90(tensor, k=k, dims=[1, 2])
    return tensor


class PokemonImageDataset(Dataset):
    """
    Dataset PyTorch puro para imagens de Pokémon.
    - Redimensiona via F.interpolate para (img_size, img_size).
    - Normaliza para [-1.0, 1.0].
    - Se flatten=True, retorna vetor 1D (3*H*W,) para a MLP.
    - Se flatten=False, retorna tensor 3D (3, H, W) para a CNN.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        img_size: int = 64,
        flatten: bool = False,
        augment: bool = False,
    ) -> None:
        self.filepaths = df["filepath"].tolist()
        self.labels = df["label_idx"].tolist()
        self.img_size = img_size
        self.flatten = flatten
        self.augment = augment

    def __len__(self) -> int:
        return len(self.filepaths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        arr = _read_image_array(self.filepaths[idx])
        # (H, W, 3) -> (1, 3, H, W)
        tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
        tensor = F.interpolate(
            tensor,
            size=(self.img_size, self.img_size),
            mode="bilinear",
            align_corners=False,
        ).squeeze(0)

        # Escala [0, 255] -> [0, 1] -> normalização [-1, 1] (média=0.5, std=0.5)
        tensor = (tensor / 255.0 - 0.5) / 0.5

        if self.augment:
            tensor = _apply_augmentations(tensor)

        if self.flatten:
            tensor = tensor.reshape(-1)

        return tensor, int(self.labels[idx])


def get_dataloaders(
    img_size: int = 64,
    batch_size: int = 32,
    flatten: bool = False,
    use_augmentation: bool = False,
    num_workers: int = 2,
) -> tuple[DataLoader, DataLoader, DataLoader, int]:
    """Cria DataLoaders de treino, validação e teste a partir de data/processed/splits.csv."""
    splits_path = PROCESSED_DIR / "splits.csv"
    if not splits_path.exists():
        raise FileNotFoundError(
            "Arquivo 'data/processed/splits.csv' não encontrado. Execute 'python src/eda_preprocess.py' primeiro."
        )

    splits_df = pd.read_csv(splits_path)
    num_classes = int(splits_df["label_idx"].nunique())

    train_ds = PokemonImageDataset(
        splits_df[splits_df["split"] == "train"],
        img_size=img_size,
        flatten=flatten,
        augment=use_augmentation,
    )
    val_ds = PokemonImageDataset(
        splits_df[splits_df["split"] == "val"],
        img_size=img_size,
        flatten=flatten,
        augment=False,
    )
    test_ds = PokemonImageDataset(
        splits_df[splits_df["split"] == "test"],
        img_size=img_size,
        flatten=flatten,
        augment=False,
    )

    pin_mem = torch.cuda.is_available()
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_mem,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_mem,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_mem,
    )

    return train_loader, val_loader, test_loader, num_classes


if __name__ == "__main__":
    set_seed(SEED)
    df_images = discover_images(RAW_DIR)
    run_eda(df_images)
    create_stratified_splits(df_images, min_samples_per_class=5)

    tr_mlp, _, _, n_cls = get_dataloaders(img_size=64, batch_size=8, flatten=True)
    x_mlp, y_mlp = next(iter(tr_mlp))
    print(
        f"[TESTE TENSOR MLP] X shape: {tuple(x_mlp.shape)} | "
        f"y shape: {tuple(y_mlp.shape)} | Classes: {n_cls}"
    )

    tr_cnn, _, _, _ = get_dataloaders(img_size=64, batch_size=8, flatten=False)
    x_cnn, y_cnn = next(iter(tr_cnn))
    print(
        f"[TESTE TENSOR CNN] X shape: {tuple(x_cnn.shape)} | "
        f"y shape: {tuple(y_cnn.shape)} | Classes: {n_cls}"
    )
"""
Rede Neural Convolucional (CNN) treinada do zero (from scratch) em PyTorch
para o dataset noodulz/pokemon-dataset-1000 (Cenário A — Visão Computacional).

Utiliza apenas Python padrão, torch, numpy, pandas, scikit-learn,
matplotlib e seaborn (sem Transfer Learning, PIL ou torchvision).
"""

from pathlib import Path
import json
import time
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
import torch
import torch.nn as nn

from eda_preprocess import SEED, get_dataloaders, set_seed

CHECKPOINTS_DIR = Path("checkpoints")
FIGURES_DIR = Path("results/figures")
METRICS_DIR = Path("results/metrics")


class PokemonCNN(nn.Module):
    """
    Rede Neural Convolucional treinada do zero para classificação espacial de imagens.
    Recebe tensor de formato (batch_size, 3, img_size, img_size) e retorna logits
    para num_classes classes.
    """

    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        img_size: int = 64,
        channels: list[int] | None = None,
        fc_dim: int = 512,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        if channels is None:
            channels = [32, 64, 128]

        conv_blocks: list[nn.Module] = []
        curr_c = in_channels
        curr_h = img_size
        curr_w = img_size

        for out_c in channels:
            conv_blocks.append(
                nn.Conv2d(curr_c, out_c, kernel_size=3, padding=1, bias=False)
            )
            conv_blocks.append(nn.BatchNorm2d(out_c))
            conv_blocks.append(nn.ReLU(inplace=True))
            conv_blocks.append(nn.MaxPool2d(kernel_size=2, stride=2))
            curr_c = out_c
            curr_h //= 2
            curr_w //= 2

        self.features = nn.Sequential(*conv_blocks)
        flattened_dim = curr_c * curr_h * curr_w

        classifier_layers: list[nn.Module] = [
            nn.Flatten(),
            nn.Linear(flattened_dim, fc_dim),
            nn.BatchNorm1d(fc_dim),
            nn.ReLU(inplace=True),
        ]
        if dropout > 0.0:
            classifier_layers.append(nn.Dropout(p=dropout))
        classifier_layers.append(nn.Linear(fc_dim, num_classes))

        self.classifier = nn.Sequential(*classifier_layers)
        self._init_weights()

    def _init_weights(self) -> None:
        """Inicialização Kaiming para camadas convolucionais e lineares com ReLU."""
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if getattr(m, "bias", None) is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


def count_parameters(model: nn.Module) -> int:
    """Retorna o total de parâmetros treináveis do modelo."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def _run_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[float, float, float]:
    """Executa uma época de treino (se optimizer informado) ou avaliação."""
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    total_loss = 0.0
    all_preds: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []

    ctx = torch.enable_grad() if is_train else torch.no_grad()
    with ctx:
        for inputs, targets in loader:
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            if is_train:
                optimizer.zero_grad()

            outputs = model(inputs)
            loss = criterion(outputs, targets)

            if is_train:
                loss.backward()
                optimizer.step()

            batch_size = targets.size(0)
            total_loss += loss.item() * batch_size

            preds = torch.argmax(outputs, dim=1).detach().cpu().numpy()
            all_preds.append(preds)
            all_targets.append(targets.detach().cpu().numpy())

    epoch_loss = total_loss / len(loader.dataset)
    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_targets)

    acc = float(accuracy_score(y_true, y_pred))
    f1_macro = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    return epoch_loss, acc, f1_macro


def plot_learning_curves(history_df: pd.DataFrame, save_path: Path) -> None:
    """Plota curvas de loss e acurácia de treino e validação ao longo das épocas."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = history_df["epoch"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].plot(epochs, history_df["train_loss"], label="Treino", marker="o", markersize=3)
    axes[0].plot(epochs, history_df["val_loss"], label="Validação", marker="s", markersize=3)
    axes[0].set_title("CNN Especializada — Loss por Época")
    axes[0].set_xlabel("Época")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs, history_df["train_acc"], label="Treino", marker="o", markersize=3)
    axes[1].plot(epochs, history_df["val_acc"], label="Validação", marker="s", markersize=3)
    axes[1].set_title("CNN Especializada — Acurácia por Época")
    axes[1].set_xlabel("Época")
    axes[1].set_ylabel("Acurácia")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def train_cnn(
    img_size: int = 64,
    batch_size: int = 64,
    epochs: int = 15,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    channels: list[int] | None = None,
    fc_dim: int = 512,
    dropout: float = 0.3,
    use_augmentation: bool = False,
    num_workers: int = 2,
    run_tag: str = "cnn_from_scratch",
) -> dict:
    """Treina a CNN do zero, salva o melhor checkpoint e retorna métricas."""
    set_seed(SEED)
    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    if channels is None:
        channels = [32, 64, 128]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Dispositivo selecionado: {device}")

    train_loader, val_loader, test_loader, num_classes = get_dataloaders(
        img_size=img_size,
        batch_size=batch_size,
        flatten=False,
        use_augmentation=use_augmentation,
        num_workers=num_workers,
    )

    model = PokemonCNN(
        in_channels=3,
        num_classes=num_classes,
        img_size=img_size,
        channels=channels,
        fc_dim=fc_dim,
        dropout=dropout,
    ).to(device)

    total_params = count_parameters(model)
    print(
        f"[INFO] Modelo: {run_tag} | Entrada: (3, {img_size}, {img_size}) | "
        f"Canais conv: {channels} | FC: {fc_dim} | Classes: {num_classes} | "
        f"Parâmetros treináveis: {total_params:,}"
    )

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_val_loss = float("inf")
    best_checkpoint_path = CHECKPOINTS_DIR / f"{run_tag}_best.pt"
    history: list[dict] = []

    start_time = time.perf_counter()
    for epoch in range(1, epochs + 1):
        epoch_t0 = time.perf_counter()
        tr_loss, tr_acc, tr_f1 = _run_epoch(
            model, train_loader, criterion, device, optimizer=optimizer
        )
        val_loss, val_acc, val_f1 = _run_epoch(
            model, val_loader, criterion, device, optimizer=None
        )
        epoch_time = time.perf_counter() - epoch_t0

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(tr_loss, 6),
                "train_acc": round(tr_acc, 6),
                "train_f1_macro": round(tr_f1, 6),
                "val_loss": round(val_loss, 6),
                "val_acc": round(val_acc, 6),
                "val_f1_macro": round(val_f1, 6),
                "epoch_time_sec": round(epoch_time, 2),
            }
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "in_channels": 3,
                    "num_classes": num_classes,
                    "img_size": img_size,
                    "channels": channels,
                    "fc_dim": fc_dim,
                    "dropout": dropout,
                    "epoch": epoch,
                    "val_loss": best_val_loss,
                },
                best_checkpoint_path,
            )

        print(
            f"Época [{epoch:02d}/{epochs:02d}] ({epoch_time:.1f}s) | "
            f"Train Loss: {tr_loss:.4f} Acc: {tr_acc:.4f} | "
            f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} F1: {val_f1:.4f}"
        )

    total_train_time = time.perf_counter() - start_time
    history_df = pd.DataFrame(history)
    history_csv_path = METRICS_DIR / f"{run_tag}_history.csv"
    history_df.to_csv(history_csv_path, index=False)

    plot_learning_curves(
        history_df,
        save_path=FIGURES_DIR / f"{run_tag}_learning_curves.png",
    )

    checkpoint = torch.load(best_checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_loss, test_acc, test_f1 = _run_epoch(
        model, test_loader, criterion, device, optimizer=None
    )

    summary = {
        "model": run_tag,
        "device": str(device),
        "img_size": img_size,
        "channels": channels,
        "fc_dim": fc_dim,
        "dropout": dropout,
        "use_augmentation": use_augmentation,
        "batch_size": batch_size,
        "epochs": epochs,
        "lr": lr,
        "weight_decay": weight_decay,
        "trainable_params": total_params,
        "training_time_sec": round(total_train_time, 2),
        "best_val_loss": round(best_val_loss, 6),
        "test_loss": round(test_loss, 6),
        "test_acc": round(test_acc, 6),
        "test_f1_macro": round(test_f1, 6),
        "checkpoint_path": str(best_checkpoint_path),
    }

    with open(METRICS_DIR / f"{run_tag}_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n=== RESULTADO FINAL — CNN DO ZERO (TESTE) ===")
    print(f"  Tempo total de treino: {total_train_time:.1f}s")
    print(f"  Melhor Val Loss:     {best_val_loss:.4f} (época {checkpoint['epoch']})")
    print(f"  Test Loss:           {test_loss:.4f}")
    print(f"  Test Accuracy:       {test_acc:.4f}")
    print(f"  Test F1 (Macro):     {test_f1:.4f}")
    return summary


if __name__ == "__main__":
    train_cnn(
        img_size=64,
        batch_size=64,
        epochs=15,
        lr=1e-3,
        weight_decay=1e-4,
        channels=[32, 64, 128],
        fc_dim=512,
        dropout=0.3,
        use_augmentation=False,
        num_workers=2,
        run_tag="cnn_from_scratch",
    )
"""
Avaliação comparativa entre a baseline MLP e a CNN treinada do zero (from scratch)
em PyTorch para o dataset noodulz/pokemon-dataset-1000 (Cenário A).

Gera tabela comparativa em CSV/JSON, curvas comparativas de treino/validação e
matrizes de confusão usando apenas Python padrão, torch, numpy, pandas,
scikit-learn, matplotlib e seaborn.
"""

from pathlib import Path
import json
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
import torch
import torch.nn as nn

from eda_preprocess import PROCESSED_DIR, SEED, get_dataloaders, set_seed
from model_cnn import PokemonCNN, count_parameters as count_cnn_params
from model_mlp import PokemonMLP, count_parameters as count_mlp_params

CHECKPOINTS_DIR = Path("checkpoints")
FIGURES_DIR = Path("results/figures")
METRICS_DIR = Path("results/metrics")


def _load_idx_to_label() -> dict[int, str]:
    """Carrega o mapeamento índice -> nome da classe salvo no pré-processamento."""
    mapping_path = PROCESSED_DIR / "label_to_idx.json"
    if not mapping_path.exists():
        return {}
    with open(mapping_path, "r", encoding="utf-8") as f:
        label_to_idx = json.load(f)
    return {int(idx): str(label) for label, idx in label_to_idx.items()}


def _predict_loader(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Executa inferência no loader e retorna loss média, y_true e y_pred."""
    model.eval()
    total_loss = 0.0
    all_preds: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []

    with torch.no_grad():
        for inputs, targets in loader:
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            outputs = model(inputs)
            loss = criterion(outputs, targets)

            total_loss += loss.item() * targets.size(0)
            preds = torch.argmax(outputs, dim=1).detach().cpu().numpy()
            all_preds.append(preds)
            all_targets.append(targets.detach().cpu().numpy())

    avg_loss = total_loss / len(loader.dataset)
    y_true = np.concatenate(all_targets)
    y_pred = np.concatenate(all_preds)
    return avg_loss, y_true, y_pred


def evaluate_mlp_checkpoint(
    checkpoint_path: Path,
    batch_size: int = 64,
    num_workers: int = 2,
    device: torch.device | None = None,
) -> dict:
    """Carrega o melhor checkpoint da MLP e avalia no conjunto de teste."""
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint da MLP não encontrado em '{checkpoint_path}'.")

    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)

    img_size = int(ckpt["img_size"])
    input_dim = int(ckpt["input_dim"])
    num_classes = int(ckpt["num_classes"])
    hidden_dims = list(ckpt["hidden_dims"])
    dropout = float(ckpt.get("dropout", 0.3))

    _, _, test_loader, _ = get_dataloaders(
        img_size=img_size,
        batch_size=batch_size,
        flatten=True,
        use_augmentation=False,
        num_workers=num_workers,
    )

    model = PokemonMLP(
        input_dim=input_dim,
        num_classes=num_classes,
        hidden_dims=hidden_dims,
        dropout=dropout,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])

    criterion = nn.CrossEntropyLoss()
    test_loss, y_true, y_pred = _predict_loader(model, test_loader, criterion, device)

    summary_path = METRICS_DIR / "mlp_baseline_summary.json"
    extra_meta = {}
    if summary_path.exists():
        with open(summary_path, "r", encoding="utf-8") as f:
            extra_meta = json.load(f)

    return {
        "modelo": "MLP Baseline",
        "params_treinaveis": int(count_mlp_params(model)),
        "tempo_treino_s": extra_meta.get("training_time_sec", np.nan),
        "melhor_epoca_val": int(ckpt.get("epoch", -1)),
        "best_val_loss": extra_meta.get("best_val_loss", float(ckpt.get("val_loss", np.nan))),
        "test_loss": round(float(test_loss), 6),
        "test_acc": round(float(accuracy_score(y_true, y_pred)), 6),
        "test_f1_macro": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 6),
        "test_f1_weighted": round(
            float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 6
        ),
        "test_precision_macro": round(
            float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 6
        ),
        "test_recall_macro": round(
            float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 6
        ),
        "y_true": y_true,
        "y_pred": y_pred,
        "num_classes": num_classes,
    }


def evaluate_cnn_checkpoint(
    checkpoint_path: Path,
    batch_size: int = 64,
    num_workers: int = 2,
    device: torch.device | None = None,
) -> dict:
    """Carrega o melhor checkpoint da CNN e avalia no conjunto de teste."""
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint da CNN não encontrado em '{checkpoint_path}'.")

    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)

    img_size = int(ckpt["img_size"])
    in_channels = int(ckpt.get("in_channels", 3))
    num_classes = int(ckpt["num_classes"])
    channels = list(ckpt["channels"])
    fc_dim = int(ckpt.get("fc_dim", 512))
    dropout = float(ckpt.get("dropout", 0.3))

    _, _, test_loader, _ = get_dataloaders(
        img_size=img_size,
        batch_size=batch_size,
        flatten=False,
        use_augmentation=False,
        num_workers=num_workers,
    )

    model = PokemonCNN(
        in_channels=in_channels,
        num_classes=num_classes,
        img_size=img_size,
        channels=channels,
        fc_dim=fc_dim,
        dropout=dropout,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])

    criterion = nn.CrossEntropyLoss()
    test_loss, y_true, y_pred = _predict_loader(model, test_loader, criterion, device)

    summary_path = METRICS_DIR / "cnn_from_scratch_summary.json"
    extra_meta = {}
    if summary_path.exists():
        with open(summary_path, "r", encoding="utf-8") as f:
            extra_meta = json.load(f)

    return {
        "modelo": "CNN (From Scratch)",
        "params_treinaveis": int(count_cnn_params(model)),
        "tempo_treino_s": extra_meta.get("training_time_sec", np.nan),
        "melhor_epoca_val": int(ckpt.get("epoch", -1)),
        "best_val_loss": extra_meta.get("best_val_loss", float(ckpt.get("val_loss", np.nan))),
        "test_loss": round(float(test_loss), 6),
        "test_acc": round(float(accuracy_score(y_true, y_pred)), 6),
        "test_f1_macro": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 6),
        "test_f1_weighted": round(
            float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 6
        ),
        "test_precision_macro": round(
            float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 6
        ),
        "test_recall_macro": round(
            float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 6
        ),
        "y_true": y_true,
        "y_pred": y_pred,
        "num_classes": num_classes,
    }


def plot_side_by_side_curves(mlp_hist_path: Path, cnn_hist_path: Path, save_path: Path) -> None:
    """Compara curvas de loss e acurácia de treino/validação entre MLP e CNN."""
    if not mlp_hist_path.exists() or not cnn_hist_path.exists():
        print("[AVISO] Históricos completos não encontrados para plot comparativo.")
        return

    mlp_df = pd.read_csv(mlp_hist_path)
    cnn_df = pd.read_csv(cnn_hist_path)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(mlp_df["epoch"], mlp_df["train_loss"], "--", color="#1f77b4", label="MLP Treino")
    axes[0].plot(mlp_df["epoch"], mlp_df["val_loss"], "-", color="#1f77b4", label="MLP Validação")
    axes[0].plot(cnn_df["epoch"], cnn_df["train_loss"], "--", color="#d62728", label="CNN Treino")
    axes[0].plot(cnn_df["epoch"], cnn_df["val_loss"], "-", color="#d62728", label="CNN Validação")
    axes[0].set_title("Comparação de Loss por Época (MLP vs. CNN)")
    axes[0].set_xlabel("Época")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(mlp_df["epoch"], mlp_df["train_acc"], "--", color="#1f77b4", label="MLP Treino")
    axes[1].plot(mlp_df["epoch"], mlp_df["val_acc"], "-", color="#1f77b4", label="MLP Validação")
    axes[1].plot(cnn_df["epoch"], cnn_df["train_acc"], "--", color="#d62728", label="CNN Treino")
    axes[1].plot(cnn_df["epoch"], cnn_df["val_acc"], "-", color="#d62728", label="CNN Validação")
    axes[1].set_title("Comparação de Acurácia por Época (MLP vs. CNN)")
    axes[1].set_xlabel("Época")
    axes[1].set_ylabel("Acurácia")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def save_confusion_matrices(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int,
    idx_to_label: dict[int, str],
    prefix: str,
    top_k: int = 15,
) -> None:
    """
    Salva matriz de confusão completa em .npy e gera heatmap legível das top_k classes
    com maior ocorrência no conjunto de teste.
    """
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    full_cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
    np.save(METRICS_DIR / f"{prefix}_confusion_matrix_full.npy", full_cm)

    # Seleciona as top_k classes mais frequentes no teste para visualização legível
    unique_cls, counts = np.unique(y_true, return_counts=True)
    top_indices = unique_cls[np.argsort(counts)[::-1][: min(top_k, len(unique_cls))]]
    top_labels = [f"{idx_to_label.get(int(i), str(i))}" for i in top_indices]

    sub_cm = confusion_matrix(y_true, y_pred, labels=top_indices)

    plt.figure(figsize=(11, 9))
    sns.heatmap(
        sub_cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=top_labels,
        yticklabels=top_labels,
    )
    plt.title(f"Matriz de Confusão (Top {len(top_indices)} Classes no Teste) — {prefix}")
    plt.xlabel("Classe Predita")
    plt.ylabel("Classe Verdadeira")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / f"{prefix}_confusion_matrix_top{len(top_indices)}.png", dpi=150)
    plt.close()


def run_evaluation(batch_size: int = 64, num_workers: int = 2, top_k: int = 15) -> pd.DataFrame:
    """Avalia MLP e CNN, salva tabela comparativa, relatórios e gráficos."""
    set_seed(SEED)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Avaliando modelos em: {device}")

    idx_to_label = _load_idx_to_label()
    target_names = [idx_to_label.get(i, str(i)) for i in range(1000)]

    mlp_res = evaluate_mlp_checkpoint(
        CHECKPOINTS_DIR / "mlp_baseline_best.pt",
        batch_size=batch_size,
        num_workers=num_workers,
        device=device,
    )
    cnn_res = evaluate_cnn_checkpoint(
        CHECKPOINTS_DIR / "cnn_from_scratch_best.pt",
        batch_size=batch_size,
        num_workers=num_workers,
        device=device,
    )

    # Salva relatórios detalhados por classe em JSON
    for name, res in [("mlp_baseline", mlp_res), ("cnn_from_scratch", cnn_res)]:
        classes_in_eval = sorted(list(set(res["y_true"]).union(set(res["y_pred"]))))
        names_in_eval = [idx_to_label.get(int(i), str(i)) for i in classes_in_eval]
        rep = classification_report(
            res["y_true"],
            res["y_pred"],
            labels=classes_in_eval,
            target_names=names_in_eval,
            output_dict=True,
            zero_division=0,
        )
        with open(METRICS_DIR / f"{name}_classification_report.json", "w", encoding="utf-8") as f:
            json.dump(rep, f, indent=2, ensure_ascii=False)

        save_confusion_matrices(
            y_true=res["y_true"],
            y_pred=res["y_pred"],
            num_classes=res["num_classes"],
            idx_to_label=idx_to_label,
            prefix=name,
            top_k=top_k,
        )

    plot_side_by_side_curves(
        METRICS_DIR / "mlp_baseline_history.csv",
        METRICS_DIR / "cnn_from_scratch_history.csv",
        FIGURES_DIR / "comparison_mlp_vs_cnn_curves.png",
    )

    table_rows = []
    for res in [mlp_res, cnn_res]:
        row = {k: v for k, v in res.items() if k not in {"y_true", "y_pred", "num_classes"}}
        table_rows.append(row)

    comp_df = pd.DataFrame(table_rows)
    comp_csv = METRICS_DIR / "comparison_mlp_vs_cnn.csv"
    comp_df.to_csv(comp_csv, index=False)

    with open(METRICS_DIR / "comparison_mlp_vs_cnn.json", "w", encoding="utf-8") as f:
        json.dump(table_rows, f, indent=2, ensure_ascii=False)

    print("\n=== TABELA COMPARATIVA (TESTE) ===")
    print(comp_df.to_string(index=False))
    print(f"\n[OK] Tabela salva em '{comp_csv}' e figuras em '{FIGURES_DIR}'.")
    return comp_df


if __name__ == "__main__":
    run_evaluation(batch_size=64, num_workers=2, top_k=15)
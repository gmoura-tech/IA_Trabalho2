# IA_Trabalho2 — Classificação de Imagens de Pokémon (Cenário A)

Implementação em **PyTorch** para o **Trabalho 2 de Inteligência Artificial (UFABC)**, treinando **do zero (*from scratch*)** uma **MLP baseline** e uma **CNN especializada** no dataset `noodulz/pokemon-dataset-1000` (53.078 imagens em 1.000 classes), sem *transfer learning* nem bibliotecas externas proibidas (`PIL` ou `torchvision`).

## Dataset e Pré-processamento

* **Base de dados:** `noodulz/pokemon-dataset-1000` (53.078 imagens em 1.000 classes, 12 a 80 amostras por classe).
* **Transformação:** conversão de $128 \times 128$ RGBA para RGB de 3 canais, redimensionamento para $64 \times 64$ e normalização em `float32` no intervalo $[0, 1]$.
* **Particionamento estratificado:** 37.154 treino (70%), 7.962 validação (15%) e 7.962 teste (15%).
* **Formatos de entrada:** vetor `(batch_size, 12288)` para a MLP e tensor `(batch_size, 3, 64, 64)` para a CNN.

## Estrutura do Repositório

* `src/eda_preprocess.py` — análise exploratória, pré-processamento e `DataLoaders` estratificados.
* `src/model_mlp.py` — treinamento do zero da MLP baseline (`[1024, 512, 256]`, ~13,50M de parâmetros).
* `src/model_cnn.py` — treinamento do zero da CNN (`[32, 64, 128]` conv + densa `512`, ~4,80M de parâmetros).
* `src/evaluate.py` — avaliação comparativa no teste, métricas, matrizes de confusão e curvas.
* `results/` — tabelas comparativas, históricos, relatórios por classe e figuras.
* `report/` — relatório técnico em `.pdf`.

## Ambiente e Restrições

Utiliza exclusivamente Python padrão e `torch`, `numpy`, `pandas`, `scikit-learn`, `matplotlib` e `seaborn` (sem `PIL`, `torchvision` ou modelos pré-treinados).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Execução
```bash
python3 src/eda_preprocess.py
python3 src/model_mlp.py
python3 src/model_cnn.py
python3 src/evaluate.py
```
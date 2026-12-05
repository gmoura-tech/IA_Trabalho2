# Trabalho2 - Inteligência Artificial 

**Tema:** Aprendizado Profundo em Visão Computacional - Comparação entre **MLP (Baseline)** e **CNN** treinadas do zero no dataset **Pokémon Dataset 1000** (`noodulz/pokemon-dataset-1000`).

---

## 1. Dataset e Cenário Experimental
- **Cenário escolhido:** Cenário A — Visão Computacional (classificação de imagens).
- **Dataset:** [Kaggle — Pokémon Dataset 1000 (`noodulz/pokemon-dataset-1000`)](https://www.kaggle.com/datasets/noodulz/pokemon-dataset-1000).
- **Pré-processamento:** Inspeção de classes, distribuição, dimensões e qualidade das imagens; divisão em treino, validação e teste; redimensionamento; normalização dos pixels; e adequação dos tensores (vetor achatado/*flatten* para a MLP e tensor espacial para a CNN).

---

## 2. Arquiteturas Avaliadas (Treinadas do Zero)
1. **Baseline — Multilayer Perceptron (MLP):** achata a imagem em vetor unidimensional e aplica camadas densas, funções de ativação e regularização até a camada de saída.
2. **Modelo Especializado — Rede Neural Convolucional (CNN):** utiliza camadas convolucionais para explorar a localidade espacial e a estrutura bidimensional/canais das imagens, combinadas com camadas de agrupamento/normalização/dropout e densas finais.

---

## 4. Bibliotecas Permitidas e Ambiente
- **Linguagem:** Python `3.10+`
- **Framework de Deep Learning:** PyTorch
- **Manipulação de dados:** `numpy`, `pandas`
- **Métricas e utilitários:** `scikit-learn`
- **Visualização:** `matplotlib`, `seaborn`
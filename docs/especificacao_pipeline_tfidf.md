# Especificação de Design: Pipeline Padronizado TF-IDF e Avaliação por Métricas de Classificação

- **Data:** 2026-11-29
- **Status:** Validado com o usuário (pronto para implementação)
- **Escopo:** Padronização de protocolo de testes para modelos com TF-IDF, métricas de classificação multiclasse ordinal, harness unificado, execução via Google Colab e planejamento de issues.

---

## 1. Contexto e Motivação

### 1.1 Apontamentos do Professor
1. **Falta de Padronização nos Testes Anteriores:** Os experimentos prévios do projeto com TF-IDF foram implementados de maneira fragmentada (alguns modelos usaram parâmetros fixos, outros busca em 3 folds, alguns com holdout direto, outros com formatos de saída distintos). É indispensável definir e aplicar um **pipeline único e replicável** para todos os modelos.
2. **Inadequação de Métricas de Regressão para Estrelas:** O artigo de referência (*Rating Prediction in Brazilian Portuguese Reviews*) abordou a previsão de notas prioritariamente através de métricas de regressão ($MAE$, $RMSE$) e uma binarização de $AUC$. No entanto, prever estrelas de avaliações (1 a 5) constitui um problema de **classificação multiclasse ordinal**. O foco da avaliação deve ser migrado para métricas de classificação, que evidenciam o comportamento real do classificador em cada nível de satisfação.

### 1.2 Justificativa da Escolha da Base TF-IDF
A decisão de estruturar o pipeline sobre a representação TF-IDF — já gerada em `data/processed/` (41.171 avaliações de treino $\times$ 28.500 termos) — é pautada por viabilidade técnica e eficiência computacional comprovadas no histórico do projeto:
- **Viabilidade e Velocidade:** No protocolo com as 58 features manuais, a busca de hiperparâmetros do SVM demandou **7 horas e 36 minutos** (27.355 s), e modelos como XGBoost e Gradient Boosting sequer puderam concluir a busca completa de 300 iterações em máquinas locais por restrição de hardware. Em contrapartida, o SVM sobre TF-IDF treinou em apenas **10 minutos** (603 s) em 1 CPU.
- **Estabilidade:** Modelos lineares e baseados em árvores com TF-IDF demonstraram convergência estável e alta reprodutibilidade.
- **Objetivo Científico:** O foco **não** é uma cruzada para provar a superioridade do TF-IDF, mas sim utilizar um ambiente de treino viável e rápido para:
  1. Comparar o campeão do artigo (**XGBoost**) treinado com as 58 features contra o **XGBoost com TF-IDF**, mantendo as mesmas métricas do artigo ($MAE$, $RMSE$, $AUC$).
  2. Apresentar os resultados sob a ótica real de **métricas de classificação multiclasse**.

---

## 2. Modelos em Escopo

Os quatro modelos comparados na RQ1 do artigo serão reavaliados sobre o pipeline TF-IDF unificado:
1. **SVM (`LinearSVC` / `SVC` com kernel linear)**
2. **Random Forest (`RandomForestClassifier`)**
3. **Gradient Boosting (`GradientBoostingClassifier` ou `HistGradientBoostingClassifier`)**
4. **XGBoost (`XGBClassifier`)**

*Nota:* A **Regressão Logística** da Issue 7 (`results/metrics/baseline_logreg.json`) permanecerá isolada e servirá como baseline clássico de referência.

---

## 3. Protocolo Experimental Padronizado

O protocolo a ser repetido estritamente para os 4 modelos é composto por:

### 3.1 Dados de Entrada
- Treino: `data/processed/tfidf_train.npz` (matriz esparsa $41.171 \times 28.500$) e `data/processed/tfidf_train_y.npy` (labels 0..4).
- Teste Oficial: `data/processed/tfidf_test.npz` (matriz esparsa $10.292 \times 28.500$) e `data/processed/tfidf_test_y.npy` (labels 0..4).

### 3.2 Validação e Sintonia Interna (Treino)
- **Validação Cruzada Estratificada:** 5-fold `StratifiedKFold` sobre o conjunto de treino, estratificado pelo rótulo da estrela (`shuffle=True`, `random_state=42`).
- **Busca de Hiperparâmetros:** `RandomizedSearchCV` com semente fixa (`seed=42`).
- **Métrica Alvo de Otimização (Scoring):** `scoring="f1_macro"`.
  - *Justificativa:* Como a base possui 5 classes balanceadas, maximizar o `f1_macro` impede que o modelo favoreça notas mais fáceis e penaliza classificadores com baixa performance em notas intermediárias.

### 3.3 Avaliação Final no Teste Oficial
- O melhor estimador selecionado pelo CV é ajustado (`refit=True`) no conjunto de treino completo ($41.171$ amostras).
- A inferência é realizada no conjunto de teste oficial ($10.292$ amostras).
- Os artefatos de métricas, previsões fora-da-dobra e matriz de confusão são exportados de forma idêntica para todos os modelos.

---

## 4. Conjunto de Métricas Definidas

### 4.1 Métricas de Classificação (Visão Primária do Projeto)
1. **Acurácia Exata (`accuracy`):** Fração de acertos exatos do rating (baseline aleatório = $0{,}20$).
2. **F1-Score Macro (`f1_macro`):** Média não ponderada do F1 entre as 5 classes.
3. **F1-Score Ponderado (`f1_weighted`):** Média ponderada pelo suporte de cada classe no teste.
4. **Precisão e Revocação Macro (`precision_macro`, `recall_macro`).**
5. **Acurácia Adjacente ($\text{Acc}_{\pm 1}$ - Tolerância de 1 Estrela):**
   $$\text{Acc}_{\pm 1} = \frac{1}{N} \sum_{i=1}^N \mathbb{I}(|y^{(i)}_{\text{real}} - y^{(i)}_{\text{pred}}| \le 1)$$
   Mede a proporção em que o modelo acertou a nota exata ou errou por apenas 1 estrela, fundamental para problemas ordinais.
6. **Relatório de Classificação por Estrela (`classification_report`):** Precisão, Revocação e F1 para cada estrela individualmente (1, 2, 3, 4 e 5).
7. **Matriz de Confusão 5x5:**
   - Mapa de calor visual salvo em `results/figures/confusion_matrix_<modelo>_tfidf.png`.
   - Matriz numérica bruta e normalizada por linha salva no JSON de saída.

### 4.2 Métricas de Regressão e Comparação com Literatura (Visão Secundária)
- **MAE (Mean Absolute Error):** Calculado na escala original de 1 a 5 estrelas ($r = y + 1$).
- **RMSE (Root Mean Squared Error):** Calculado na escala original de 1 a 5 estrelas.
- **AUC Binarizada:** Ratings 4 e 5 como classe positiva (convenção do artigo original), para comparação direta com a Tabela 3.

---

## 5. Arquitetura de Software e Módulos

```text
src/
├── evaluation/
│   └── metrics.py            <- Estendido para computar classification metrics completas e adjacent_accuracy
└── models/
    └── tfidf_protocol.py     <- Harness unificado: TfidfModelSpec, 5-fold CV, refit, export de artefatos
scripts/
└── train_tfidf_model.py      <- CLI Runner único: --model {svm,random_forest,gradient_boosting,xgboost}
notebooks/
└── tfidf_models_colab.ipynb  <- Notebook Google Colab padronizado para execução completa dos 4 modelos
```

### 5.1 Especificação de `src/evaluation/metrics.py`
Funções a serem implementadas/estendidas:
- `compute_classification_metrics(y_true, y_pred) -> dict[str, Any]`:
  Calcula `accuracy`, `f1_macro`, `f1_weighted`, `precision_macro`, `recall_macro`, `adjacent_accuracy`, `report_per_class` e `confusion_matrix`.
- `compute_adjacent_accuracy(y_true, y_pred, tolerance=1) -> float`.
- `compute_all_metrics(y_true, y_pred) -> dict[str, Any]`:
  Unifica as métricas de classificação com as métricas de regressão ($MAE$, $RMSE$).

### 5.2 Especificação de `src/models/tfidf_protocol.py`
- Classe `TfidfModelSpec`:
  - `name: str`
  - `build_estimator: Callable[[int], BaseEstimator]`
  - `param_distributions: Mapping[str, Sequence[Any]]`
  - `n_iter: int`
- Dicionário de especificações registradas:
  - `SVM_TFIDF_SPEC`
  - `RANDOM_FOREST_TFIDF_SPEC`
  - `GRADIENT_BOOSTING_TFIDF_SPEC`
  - `XGBOOST_TFIDF_SPEC`
- Função principal `run_tfidf_protocol(spec: TfidfModelSpec, ...)`:
  - Carrega matrizes salvas em `data/processed/`.
  - Executa `RandomizedSearchCV` com 5 folds (`scoring="f1_macro"`).
  - Coleta métricas de cada fold em DataFrame (`results/metrics/<modelo>_tfidf_folds.csv`).
  - Executa avaliação no teste oficial (`results/metrics/<modelo>_tfidf.json`).
  - Plota e salva a matriz de confusão (`results/figures/confusion_matrix_<modelo>_tfidf.png`).
  - Compara automaticamente com o baseline `baseline_logreg.json`.

### 5.3 Especificação de `scripts/train_tfidf_model.py`
Interface de linha de comando:
```bash
python scripts/train_tfidf_model.py --model {svm,random_forest,gradient_boosting,xgboost} \
  --processed-dir data/processed \
  --output-dir results \
  --n-iter 15 \
  --n-jobs -1 \
  --seed 42
```

### 5.4 Especificação do Notebook Google Colab (`notebooks/tfidf_models_colab.ipynb`)
Estruturado para permitir aos membros do grupo rodar os modelos em instâncias Colab (CPU/GPU) com alta memória:
1. **Configuração de Ambiente:** Clone da branch, checkout, checagem de GPU/CPU, `pip install -r requirements.txt`.
2. **Dados:** Validação da existência dos arquivos em `data/processed/` (ou geração a partir do script da Issue 6 se ausentes).
3. **Execução de Modelos:**
   - Célula SVM + TF-IDF
   - Célula Random Forest + TF-IDF
   - Célula Gradient Boosting + TF-IDF
   - Célula XGBoost + TF-IDF
4. **Quadro Consolidado de Resultados:** Gera tabela comparativa (Markdown/DataFrame) de todos os modelos vs. Baseline vs. Tabela 3 do Artigo.
5. **Exportação de Artefatos:** Compactação automática dos arquivos gerados em `results/` para download e commit no Git.

---

## 6. Saídas e Artefatos Versionados

Para cada modelo `<modelo>` avaliado:
- `results/metrics/<modelo>_tfidf.json`: Hiperparâmetros encontrados, métricas completas de classificação no teste, MAE/RMSE, comparação com baseline LR e tempo de execução.
- `results/metrics/<modelo>_tfidf_folds.csv`: Métricas de cada um dos 5 folds de validação cruzada.
- `results/figures/confusion_matrix_<modelo>_tfidf.png`: Gráfico da matriz de confusão com mapa de calor.
- `docs/diferencas.md`: Seção dedicada consolidando a comparação entre o XGBoost do artigo (58 features) e o XGBoost (TF-IDF), além da tabela completa de métricas de classificação.

---

## 7. Mapeamento de Issues Remotas para o GitHub

O trabalho será decomposto em **7 issues claras e sequenciais** no GitHub:

1. **[TAREFA 16] - Implementar métricas completas de classificação e adjacent accuracy (`src/evaluation/metrics.py`)**
   - Implementar cálculo de acurácia adjacente ($\pm 1$), precisão, revocação e F1 macro/ponderado, com testes unitários em `tests/test_metrics.py`.
2. **[TAREFA 17] - Criar o harness de protocolo padronizado TF-IDF (`src/models/tfidf_protocol.py`)**
   - Criar `TfidfModelSpec`, orquestrador de 5-fold CV com `scoring="f1_macro"`, refit e exportação padronizada de métricas e figuras.
3. **[TAREFA 18] - Implementar o CLI runner e o notebook Google Colab (`train_tfidf_model.py` e `tfidf_models_colab.ipynb`)**
   - Disponibilizar ponto de entrada CLI unificado e caderno Colab pronto para execução com monitoramento e download de artefatos.
4. **[TAREFA 19] - Executar treinamento completo e avaliação do SVM com TF-IDF no Colab**
   - Rodar protocolo completo para SVM, gerar artefatos em `results/` e validar resultados de classificação.
5. **[TAREFA 20] - Executar treinamento completo e avaliação do Random Forest com TF-IDF no Colab**
   - Rodar protocolo completo para Random Forest, gerar artefatos em `results/` e validar resultados de classificação.
6. **[TAREFA 21] - Executar treinamento completo e avaliação do Gradient Boosting com TF-IDF no Colab**
   - Rodar protocolo completo para Gradient Boosting, gerar artefatos em `results/` e validar resultados de classificação.
7. **[TAREFA 22] - Executar treinamento completo do XGBoost com TF-IDF e consolidar comparação com o Artigo**
   - Rodar protocolo completo para XGBoost, gerar comparação XGBoost 58f vs. XGBoost TF-IDF, atualizar `docs/diferencas.md` e gerar tabela para os slides da apresentação final.

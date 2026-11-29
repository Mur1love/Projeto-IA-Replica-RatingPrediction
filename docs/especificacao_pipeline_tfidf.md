# Especificação de Design: Pipeline Padronizado TF-IDF e Avaliação por Métricas de Classificação

- **Data:** 2026-11-29
- **Status:** Validado e Aprovado (pronto para implementação)
- **Escopo:** Padronização do pipeline de testes para modelos com TF-IDF, métricas de classificação multiclasse ordinal, cadernos dedicados do Google Colab para cada modelo e planejamento de issues.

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

## 2. Modelos em Escopo e Considerações Críticas

Os quatro modelos comparados na RQ1 do artigo serão reavaliados sobre o pipeline TF-IDF unificado:
1. **XGBoost (`XGBClassifier`)**: Modelo campeão do artigo; foco principal da análise de replicação e comparação direta com a Tabela 3.
2. **SVM (`LinearSVC`)**: Otimizado para texto esparso de alta dimensão. A validação cruzada estratificada em 5 folds roda em minutos, garantindo que o SVM não seja avaliado com parâmetros arbitrários/fixos, mantendo a integridade metodológica da comparação.
3. **Random Forest (`RandomForestClassifier`)**: Configurado com restrições rigorosas (`max_features="sqrt"`, `max_depth`, `n_jobs=-1`) para prevenir esgotamento de memória (OOM) no ambiente Colab.
4. **Gradient Boosting (`HistGradientBoostingClassifier` ou `GradientBoostingClassifier` com amostragem/recursos)**: Deve usar otimização baseada em histograma ou restrições severas de profundidade para evitar travamento da sessão no Colab.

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
  - *Observação Crítica:* Otimizar para `f1_macro` (em vez de RMSE) pode alterar a distribuição de erro contínuo ($MAE$ e $RMSE$). Essa divergência faz parte da análise comparativa esperada entre classificação e regressão.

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
│   └── metrics.py                 <- Estendido para computar classification metrics completas e adjacent_accuracy
└── models/
    └── tfidf_protocol.py          <- Pipeline unificado: carregamento, 5-fold CV, refit, export de artefatos
scripts/
└── train_tfidf_model.py           <- CLI Runner: --model {xgboost,svm,random_forest,gradient_boosting}
notebooks/
├── xgboost_tfidf_colab.ipynb      <- Caderno Google Colab dedicado para XGBoost
├── svm_tfidf_colab.ipynb          <- Caderno Google Colab dedicado para SVM
├── random_forest_tfidf_colab.ipynb <- Caderno Google Colab dedicado para Random Forest
└── gradient_boosting_tfidf_colab.ipynb <- Caderno Google Colab dedicado para Gradient Boosting
```

### 5.1 Cadernos Dedicados no Google Colab
Cada modelo possui seu próprio caderno `.ipynb`. Isso proporciona:
- **Isolamento de memória:** Evita travamentos por esgotamento de RAM (OOM) no ambiente Colab.
- **Execução paralela:** Membros diferentes da equipe podem rodar modelos distintos simultaneamente.
- **Sem conflitos no Git:** Elimina conflitos de merge em arquivos JSON de notebooks.

Estrutura interna padrão de cada caderno:
1. Clone da branch e instalação de dependências (`pip install -r requirements.txt`).
2. Verificação dos dados em `data/processed/`.
3. Execução do treinamento via CLI ou chamada direta ao protocolo.
4. Exibição e interpretação das métricas (Classificação + Regressão).
5. Exibição da Matriz de Confusão e comparação com baseline/artigo.
6. Download e compactação dos artefatos de `results/`.

---

## 6. Saídas e Artefatos Versionados

Para cada modelo `<modelo>` avaliado:
- `results/metrics/<modelo>_tfidf.json`: Hiperparâmetros encontrados, métricas completas de classificação no teste, MAE/RMSE, comparação com baseline LR e tempo de execução.
- `results/metrics/<modelo>_tfidf_folds.csv`: Métricas de cada um dos 5 folds de validação cruzada.
- `results/figures/confusion_matrix_<modelo>_tfidf.png`: Gráfico da matriz de confusão com mapa de calor.
- `docs/diferencas.md`: Seção dedicada consolidando a comparação entre o XGBoost do artigo (58 features) e o XGBoost (TF-IDF), além da tabela completa de métricas de classificação.

---

## 7. Mapeamento de Issues para o GitHub

As issues serão criadas no GitHub seguindo uma estrutura simples, direta e modular:

1. **[TAREFA 16] - Organizar o pipeline de treino e avaliação com TF-IDF**
   - Implementar `src/models/tfidf_protocol.py` e `scripts/train_tfidf_model.py` com carregamento de matrizes, 5-fold CV estratificado com `scoring="f1_macro"`, refit e exportação de resultados.
2. **[TAREFA 17] - Implementar métricas de classificação e tolerância ordinal**
   - Implementar acurácia exata, F1-macro, F1-weighted, acurácia adjacente ($\text{Acc}_{\pm 1}$), precisão/recall por classe e matriz de confusão em `src/evaluation/metrics.py`, com testes unitários em `tests/test_metrics.py`.
3. **[TAREFA 18] - Treinar modelo XGBoost com TF-IDF no Google Colab**
   - Criar `notebooks/xgboost_tfidf_colab.ipynb`, rodar o treino completo no Colab, salvar artefatos e gerar a comparação direta contra a Tabela 3 do artigo.
4. **[TAREFA 19] - Treinar modelo SVM com TF-IDF no Google Colab**
   - Criar `notebooks/svm_tfidf_colab.ipynb`, rodar validação cruzada rápida com `LinearSVC` no Colab para garantir comparabilidade metodológica justa.
5. **[TAREFA 20] - Treinar modelo Random Forest com TF-IDF no Google Colab**
   - Criar `notebooks/random_forest_tfidf_colab.ipynb` com restrições adequadas de árvore (`max_features="sqrt"`), rodar treino completo e salvar artefatos.
6. **[TAREFA 21] - Treinar modelo Gradient Boosting com TF-IDF no Google Colab**
   - Criar `notebooks/gradient_boosting_tfidf_colab.ipynb` com otimização adequada para alta dimensão, rodar treino completo e salvar artefatos.
7. **[TAREFA 22] - Consolidar resultados e preparar análise para a apresentação final**
   - Consolidar as tabelas comparativas em `docs/diferencas.md` e gerar os resumos visuais para os slides (Tabela 3 vs XGBoost TF-IDF e métricas de classificação).

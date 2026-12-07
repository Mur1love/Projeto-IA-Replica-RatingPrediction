# Replica de Rating Prediction com Features Textuais

Projeto da disciplina de Inteligência Artificial dedicado à réplica do artigo *Rating Prediction in Brazilian Portuguese Reviews: An Approach Based on Textual Features*. O trabalho investiga a previsão de avaliações de produtos da Amazon Brasil, escritas em português brasileiro, utilizando características textuais e modelos tradicionais de aprendizado de máquina.

## Equipe

| Integrante | Conta no GitHub | Responsabilidade inicial |
| --- | --- | --- |
| Murilo | [`@Mur1love`](https://github.com/Mur1love) | Liderança e organização do projeto |
| David Carvalho | [`@DaviidCarvallho`](https://github.com/DaviidCarvallho) | Treinamento dos modelos, revisão de PRs e organização do projeto |
| Eduardo Araujo | [`@Duuduaraujo`](https://github.com/Duuduaraujo) | A definir |
| Enriko Martins | [`@EnrikoMartins`](https://github.com/EnrikoMartins) | A definir |
| João Pazzin | [`@joaoppazzin1`](https://github.com/joaoppazzin1) | A definir |

## Descrição do projeto

O objetivo deste projeto é reproduzir a metodologia e os experimentos apresentados no artigo de referência. A tarefa consiste em prever a nota, de 1 a 5 estrelas, atribuída por usuários da Amazon a partir apenas do texto das avaliações.

A réplica investiga a extração de características textuais e a aplicação de modelos de classificação, com atenção especial aos seguintes pontos:

- comparação entre SVM, Random Forest, Logistic Regression, Gradient Boosting e XGBoost;
- avaliação de diferentes grupos de características textuais, como características léxicas, sintáticas, estruturais e de classe gramatical;
- estudo de ablação para analisar a contribuição de cada grupo de características;
- seleção de características por meio de Recursive Feature Elimination (RFE);
- comparação do desempenho entre diferentes categorias de produtos.

As métricas principais serão MAE, RMSE e AUC, conforme o protocolo descrito no artigo. As decisões metodológicas, resultados obtidos e diferenças em relação ao trabalho original serão documentados neste repositório ao longo do desenvolvimento.

## Artigo replicado

O artigo utilizado como base está disponível localmente na raiz deste repositório:

- [`RatingPredictionInBrazilianPortugueseReviews.pdf`](RatingPredictionInBrazilianPortugueseReviews.pdf)

## Documentação

A documentação consolidada do projeto está em:

- [`docs/documentacao.md`](docs/documentacao.md): contexto, dados, features, arquitetura, pré-processamento, protocolo, algoritmos, métricas, resultados, diferenças e reprodução;
- [`docs/features.md`](docs/features.md): descrição detalhada das 58 features textuais;
- [`docs/diferencas.md`](docs/diferencas.md): decisões e diferenças em relação ao artigo;
- [`data/README.md`](data/README.md): origem, splits e preparação dos dados;
- [`results/metrics/README.md`](results/metrics/README.md): inventário dos resultados.

### Estado atual dos experimentos

| Experimento | Estado | Onde estão os resultados |
| --- | --- | --- |
| Baseline TF-IDF + Regressão Logística | Completo | `results/metrics/baseline_logreg*.json` |
| Normalização textual (7 variantes) | Completo | `results/metrics/normalization_comparison*.json` e `docs/diferencas.md` §2 |
| SVM com as 58 features (RQ1) | **Completo**; reproduz a Tabela 3 | `results/metrics/svm_rq1*.json` |
| Random Forest com as 58 features (RQ1) | Parcial: amostra de 5.000 linhas, 1 candidato | `results/metrics/random_forest_rq1*.json` e `docs/diferencas.md` §6 |
| XGBoost com as 58 features (RQ1) | Parcial: modo rápido (2.000 linhas) | `results/sample/` e `docs/diferencas.md` §4 |
| Gradient Boosting com as 58 features (RQ1) | Parcial: modo rápido (2.000 linhas) | `results/sample/` e `docs/diferencas.md` §5 |
| XGBoost + TF-IDF (Tarefa 18, Colab) | **Completo**: base completa, 10 candidatos, 5-fold CV, SHAP | `results/metrics/xgboost_tfidf.json` e `notebooks/xgboost_tfidf_colab.ipynb` |
| Random Forest + TF-IDF (Issue 20, Colab) | **Completo**: base completa, 27 candidatos, 5-fold CV | `results/metrics/random_forest_tfidf.json` e `docs/diferencas.md` §6.6 |
| SVM (LinearSVC) + TF-IDF (Tarefa 19, Colab) | **Completo**: base completa, 7 valores de `C`, 5-fold CV, SHAP (`LinearExplainer`) | `results/metrics/svm_tfidf.json` e `notebooks/svm_tfidf_colab.ipynb` |
| Gradient Boosting + TF-IDF (Issue 21, notebook Colab/local) | **Completo**: base completa, 100 candidatos (grid de 108), 5-fold CV | `results/metrics/gradient_boosting_tfidf.json` e `docs/diferencas.md` §5.6 |
| SHAP no Random Forest e no Gradient Boosting (TF-IDF) | **Completo**: `TreeExplainer`, 300 e 500 avaliações do teste | `results/metrics/shap_*_tfidf.json` e `docs/diferencas.md` §8 |
| Algoritmo Genético (DEAP) vs. GridSearchCV, LinearSVC + TF-IDF | **Completo**: base completa, mesmos 5 folds, grid de 56 candidatos, AG com 38 avaliações | `results/metrics/ga_vs_gridsearch_tfidf.json` e `docs/diferencas.md` §9 |
| PP2, PP3 e PP4 | Pendentes | — |

> **Importante:** apenas o SVM foi executado no protocolo completo do artigo (58 features, RQ1). Os números de Random Forest, XGBoost e Gradient Boosting com as 58 features não são comparáveis à Tabela 3. O Random Forest, o XGBoost e o Gradient Boosting também foram executados por completo no protocolo TF-IDF (Issues 20, 34 e 21), que é complementar e não equivale ao protocolo do artigo. Veja a consolidação em [`docs/diferencas.md`](docs/diferencas.md), seção 7, e em [`docs/documentacao.md`](docs/documentacao.md), seção 10.

## Estrutura do repositório

```text
.
├── .github/
│   ├── ISSUE_TEMPLATE/
│   │   └── task.md
│   └── pull_request_template.md
├── data/
│   ├── raw/                      # train.csv, test.csv, validation.csv (não versionados)
│   ├── processed/                # TF-IDF e artefatos gerados (não versionados)
│   └── README.md
├── docs/
│   ├── documentacao.md           # Documentação consolidada do projeto
│   ├── features.md               # As 58 features em detalhe
│   └── diferencas.md             # Decisões e diferenças em relação ao artigo
├── notebooks/
│   ├── auditoria_dados.ipynb
│   ├── baseline_logreg_colab.ipynb
│   ├── baseline_logreg_validation_colab.ipynb
│   ├── gradient_boosting_tfidf_colab.ipynb
│   ├── random_forest_tfidf_colab.ipynb
│   ├── shap_rf_gb_tfidf_colab.ipynb
│   └── xgboost_tfidf_colab.ipynb
├── results/
│   ├── figures/                  # Matrizes de confusão (PNG)
│   ├── metrics/                  # JSON/CSV versionados
│   └── sample/                   # Execuções rápidas (não versionado)
├── scripts/
│   ├── check_environment.py
│   ├── create_validation_split.py
│   ├── train_baseline.py
│   ├── train_baseline_validation.py
│   ├── compare_normalization.py
│   ├── train_article_model.py
│   ├── train_tfidf_model.py
│   ├── train_svm_tfidf.py
│   ├── train_random_forest_tfidf.py
│   ├── train_xgboost_tfidf.py
│   ├── train_gradient_boosting_tfidf.py
│   └── compare_ga_vs_gridsearch_tfidf.py
├── src/
│   ├── data/splitting.py
│   ├── preprocessing/{normalization,encoding,embedding}.py
│   ├── models/{article_protocol,baseline,svm,random_forest,xgboost,gradient_boosting,tfidf_protocol,genetic_search}.py
│   ├── evaluation/{metrics,plots,shap_linear,shap_utils,search_comparison}.py
│   └── utils/
├── tests/                        # Testes automatizados (pytest)
├── .coveragerc
├── .gitignore
├── pytest.ini
├── requirements.txt
├── run_baseline.py               # Pipeline fim a fim do baseline
├── README.md
└── RatingPredictionInBrazilianPortugueseReviews.pdf
```

### Finalidade dos diretórios

- `data/raw/`: datasets originais, sem alterações. Os arquivos de dados não devem ser versionados por padrão.
- `data/processed/`: dados gerados por limpeza, transformação ou preparação.
- `docs/`: documentação consolidada, descrição das 58 features e registro de diferenças.
- `notebooks/`: análises exploratórias, experimentos e registros de investigação em Jupyter.
- `scripts/`: utilitários executados diretamente, como verificação do ambiente e treinamento dos modelos.
- `src/data/`: código reutilizável de carregamento e manipulação inicial dos dados.
- `src/preprocessing/`: código reutilizável de pré-processamento, normalização, encoding e vetorização.
- `src/models/`: implementação e treinamento dos modelos, incluindo o protocolo compartilhado da RQ1.
- `src/evaluation/`: avaliação dos modelos e cálculo das métricas.
- `src/utils/`: funções auxiliares compartilhadas pelo projeto.
- `tests/`: testes automatizados do código produzido pela equipe.
- `results/figures/`: figuras e gráficos gerados pelos experimentos.
- `results/metrics/`: resultados das métricas gerados pelos experimentos.
- `results/sample/`: saídas de execuções rápidas (`--sample-n`), não versionadas.
- `.github/`: modelos para Issues e Pull Requests.

Os notebooks devem apoiar a exploração e a comunicação dos experimentos. O código reutilizável deve ser mantido em `src/` para evitar concentrar toda a implementação nos notebooks.

## Configuração do ambiente

O projeto requer **Python 3.12 ou mais recente** — piso exigido pelas versões travadas em `requirements.txt` (`numpy` e `scipy` exigem 3.12+). A instalação foi validada em **Linux com Python 3.14**; os comandos para Windows estão documentados abaixo, mas ainda não foram validados em uma máquina Windows.

As dependências têm as versões fixadas em `requirements.txt` para garantir um ambiente reproduzível entre os integrantes.

1. Clone o repositório e acesse sua pasta:

   ```bash
   git clone <URL_DO_REPOSITORIO>
   cd <NOME_DO_REPOSITORIO>
   ```

2. Crie um ambiente virtual:

   ```bash
   python -m venv .venv
   ```

3. Ative o ambiente virtual:

   No Linux ou macOS:

   ```bash
   source .venv/bin/activate
   ```

   No Windows (PowerShell):

   ```powershell
   .venv\Scripts\Activate.ps1
   ```

   Se o PowerShell bloquear a execução do script de ativação (política padrão em algumas máquinas), execute `Set-ExecutionPolicy -Scope Process RemoteSigned` antes de ativar, ou use o prompt do cmd: `.venv\Scripts\activate.bat`.

4. Instale as dependências:

   ```bash
   python -m pip install --upgrade pip
   python -m pip install -r requirements.txt
   ```

5. Verifique a instalação:

   ```bash
   python scripts/check_environment.py
   ```

   O comando importa todas as dependências principais e imprime as versões instaladas. Se algo estiver faltando, ele termina com código de saída diferente de zero.

### Decisão sobre dependências de NLP

O **nltk** permanece em `requirements.txt` para experimentos de NLP previstos (stopwords, stemmer RSLP e tokenização), mas **não é utilizado pela normalização atual**: `src/preprocessing/normalization.py` usa apenas a biblioteca padrão (`re` e `unicodedata`). Nenhum dado do nltk precisa ser baixado para reproduzir os resultados versionados. O **spacy** foi descartado por depender de um modelo de pipeline completo (`pt_core_news_sm`) baixado separadamente — mais pesado e mais um artefato a manter. As 58 features do artigo já vêm pré-calculadas nos CSVs; se a equipe for reextraí-las no futuro, a decisão sobre spaCy/Hunspell/SenticNet deve ser revista em uma issue própria.

## Organização dos dados

Os datasets originais devem ser armazenados em `data/raw/` e preservados sem modificações. Em `data/processed/` devem ser salvos somente os dados resultantes de limpeza, transformação ou preparação.

Datasets e artefatos gerados podem ser grandes ou conter informações que não devem ser publicadas. Por isso, o `.gitignore` impede o versionamento desses arquivos por padrão. A forma de obtenção dos dados e eventuais decisões de preparação devem ser documentadas em `data/README.md`.

## Executando o baseline

O script `run_baseline.py` (na raiz) reproduz o baseline **TF-IDF + Regressão Logística** de ponta a ponta, com um único comando, a partir de `data/raw/train.csv` e `data/raw/test.csv` (ver `data/README.md` para obtê-los). Com o ambiente virtual ativado, na raiz do repositório:

```bash
python run_baseline.py
```

O comando executa, em sequência:

1. **Normalização** do texto (`src/preprocessing/normalization.py`);
2. **Encoding** do rating, de 1..5 para 0..4 (`src/preprocessing/encoding.py`);
3. **Embedding** TF-IDF, com `fit` apenas no treino e `transform` no teste (`src/preprocessing/embedding.py`);
4. **Modelagem**: treino da Regressão Logística, avaliação no teste e comparação com o baseline trivial de classe majoritária (`src/models/baseline.py`, `src/evaluation/`).

Apenas as colunas `text` e `rating` são usadas; as 58 features dos CSVs não fazem parte do baseline.

### Execução rápida (para testes)

```bash
python run_baseline.py --sample-size 2000
```

Usa uma amostra estratificada por nota (2000 linhas de treino e 25% disso no teste) e termina em poucos segundos. As saídas levam o prefixo `baseline_sample` e ficam em `data/processed/sample/`, então **não sobrescrevem** os resultados da base completa. O valor mínimo aceito é 100.

### Argumentos

| Argumento | Padrão | Descrição |
| --- | --- | --- |
| `--train` | `data/raw/train.csv` | CSV de treino |
| `--test` | `data/raw/test.csv` | CSV de teste |
| `--processed-dir` | `data/processed` | Saída do TF-IDF, rótulos, vetorizador e modelo |
| `--metrics-dir` | `results/metrics` | Saída do JSON de métricas |
| `--figures-dir` | `results/figures` | Saída da matriz de confusão |
| `--seed` | `42` | Semente da amostragem e da Regressão Logística |
| `--sample-size` | *(base completa)* | Nº de linhas de treino na execução rápida |
| `--C` | `1.0` | Regularização da Regressão Logística |
| `--max-iter` | `1000` | Máximo de iterações da Regressão Logística |

Use `python run_baseline.py --help` para ver a lista completa.

### Saídas

Os nomes abaixo valem para a base completa; na execução rápida, `baseline` vira `baseline_sample`.

| Arquivo | Conteúdo |
| --- | --- |
| `results/metrics/baseline_metrics.json` | Configuração, tamanhos dos dados, métricas (acurácia, F1-macro, MAE, RMSE) da Regressão Logística e da classe majoritária, e tempo de cada etapa |
| `results/figures/baseline_confusion_matrix.png` | Matriz de confusão no teste (notas 1 a 5) |
| `data/processed/tfidf_train.npz`, `tfidf_test.npz` | Matrizes TF-IDF esparsas |
| `data/processed/tfidf_train_y.npy`, `tfidf_test_y.npy` | Rótulos (0..4) alinhados às matrizes |
| `data/processed/tfidf_vectorizer.joblib` | Vetorizador ajustado no treino |
| `data/processed/tfidf_stats.json` | Estatísticas do TF-IDF, parâmetros e versão do scikit-learn |
| `data/processed/baseline_lr.joblib` | Modelo de Regressão Logística treinado |
| `data/processed/baseline_test_pred.npy` | Previsões (labels 0..4) no teste |

MAE e RMSE são calculados na escala original de 1 a 5 estrelas. Todos esses arquivos são ignorados pelo Git (ver `.gitignore`).

### Reprodutibilidade

Com a mesma `--seed`, os mesmos CSVs e as mesmas versões das dependências (`requirements.txt`), duas execuções geram métricas idênticas. Trocar a semente altera a amostra da execução rápida e a inicialização da Regressão Logística.

## Protocolo do artigo: SVM com as 58 features (RQ1)

`scripts/train_article_model.py` replica o protocolo de avaliação do artigo (`code/train_model.py` do repositório original) para um classificador treinado com as **58 features textuais** dos CSVs (`str_*`, `pos_*`, `synt_*`, `lex_*`, `conc_*`, `twt_*`, `sbj_*`). `categoria`, `text` e `rating` nunca entram na matriz `X`; uma coluna inesperada (por exemplo, um índice ou `id`) interrompe a execução. Com o ambiente virtual ativado, na raiz do repositório:

```bash
python scripts/train_article_model.py --model svm --sample-n 2000   
python scripts/train_article_model.py --model svm                   
python scripts/train_svm_tfidf.py                                   
```

O protocolo, implementado em `src/models/article_protocol.py` e compartilhado pelos próximos modelos:

1. `train.csv` + `test.csv` concatenados, nessa ordem (**o teste participa da validação cruzada**, como no artigo); nenhuma linha é removida, nem as de `text` vazio;
2. 5 folds com `StratifiedKFold(shuffle=False)` estratificados por `categoria_rating`;
3. `RandomizedSearchCV` com `scoring="neg_root_mean_squared_error"` e `random_state=42` sobre esses folds;
4. refit do melhor estimador em cada fold e cálculo de MAE, RMSE (em estrelas), F1 macro, acurácia e AUC;
5. média, desvio-padrão e IC de 95% (t de Student) entre os folds;
6. complemento: treino em `train.csv` e avaliação em `test.csv` com os mesmos hiperparâmetros (holdout).

A AUC segue o artigo: classes 4 e 5 estrelas como positivas, calculada a partir das **predições binárias**. Como diagnóstico, `auc_scores` usa `decision_function`.

**Modo rápido**: `--sample-n 2000` usa uma amostra estratificada por `categoria_rating` que preserva a ordem das linhas. Levou cerca de 2 minutos em 1 CPU. As saídas vão para `results/sample/` (ignorado pelo Git), então **não sobrescrevem** os resultados completos.

**Execução completa**: é cara. O `SVC` sem padronização dos dados (como no artigo) cresce de forma superlinear com o número de linhas: ~8,5 s para treinar com 3.200 linhas em kernel linear, num núcleo. Na execução de referência (`--n-jobs -1`), a busca levou ≈ 7,6 h e a avaliação dos 5 folds e do holdout ≈ 16 min; o tempo depende do número de núcleos (o padrão, `-1`, usa todos).

| Argumento | Padrão | Descrição |
| --- | --- | --- |
| `--model` | *(obrigatório)* | Modelo a avaliar (`svm`) |
| `--n-iter` | `300` | Candidatos do `RandomizedSearchCV` |
| `--n-splits` | `5` | Folds estratificados |
| `--seed` | `42` | Semente da busca e da amostragem |
| `--sample-n` | *(base completa)* | Nº de linhas da execução rápida |
| `--output-dir` | `results/` (`results/sample/` com `--sample-n`) | Pasta de saída (`metrics/` e `figures/`) |
| `--shuffle` | desligado | Embaralha os folds (o artigo não embaralha; fica registrado no JSON) |
| `--n-jobs` | `-1` | Processos paralelos |
| `--train`, `--test` | `data/raw/*.csv` | CSVs de entrada |

**Atenção ao `n_iter`**: o grid do SVM tem só 2 × 2 × 4 = 16 combinações, então `n_iter=300` equivale a uma busca exaustiva de **16 candidatos**, também no artigo. O JSON registra `n_iter_requested` e `n_candidates_evaluated`.

Saídas (`<m>` = nome do modelo, `svm`):

| Arquivo | Conteúdo |
| --- | --- |
| `results/metrics/<m>_rq1.json` | Configuração, melhores parâmetros, média, desvio-padrão e IC 95% de cada métrica, e comparação com a Tabela 3 do artigo |
| `results/metrics/<m>_rq1_folds.csv` | Métricas de cada fold |
| `results/metrics/<m>_rq1_holdout.json` | Treino em `train.csv`, avaliação em `test.csv` |
| `results/figures/confusion_matrix_<m>.png` | Matriz de confusão agregada (predições fora-da-dobra dos 5 folds) |
| `results/metrics/svm_tfidf_svc.json` | SVM (`SVC` linear, `C=1,0`) sobre a matriz TF-IDF (Issue 6) e diferença para a Regressão Logística do baseline (o `svm_tfidf.json` é do `LinearSVC` da Tarefa 19) |

`scripts/train_svm_tfidf.py` treina o SVM (kernel linear, `C=1.0`, sem busca) sobre o TF-IDF no split oficial treino → teste e registra a diferença contra `baseline_logreg.json`. A comparação só é gravada na base completa. As decisões e diferenças em relação ao artigo estão em [`docs/diferencas.md`](docs/diferencas.md), seção 3.

**Adicionar outro modelo (TAREFAS 12 a 14)**: crie um `ModelSpec` (como `SVM_SPEC` em `src/models/svm.py`) com o estimador, o grid e a linha da Tabela 3, e registre-o em `MODELS` no script.

## Protocolo do artigo: Random Forest com as 58 features (RQ1)

O Random Forest (`RandomForestClassifier` de `src/models/random_forest.py`) usa o mesmo protocolo das seções anteriores. O grid da Tarefa 12 tem 8 dimensões — `n_estimators` (5) × `max_depth` (4) × `min_samples_split` (3) × `min_samples_leaf` (3) × `max_features` (4) × `class_weight` (3) × `max_leaf_nodes` (3) × `min_impurity_decrease` (3) = **19.440 combinações**. No artigo, `n_iter=300` e `random_state=None`; a réplica fixa `random_state=42` para reprodutibilidade.

```bash
python scripts/train_article_model.py --model random_forest --sample-n 2000   # modo rápido
python scripts/train_article_model.py --model random_forest                   # protocolo completo (não executado nesta etapa)
python scripts/train_random_forest_tfidf.py                                   # comparação com TF-IDF
```

**Estado da execução:** o artefato versionado `results/metrics/random_forest_rq1.json` é uma execução de **amostra de 5.000 linhas com 1 candidato**, gerada com scikit-learn 1.8.0; o `param_grid` registrado tem um único valor por hiperparâmetro e não corresponde ao grid do código. Ele **não é o protocolo completo** e seus números não são comparáveis à Tabela 3. A execução completa continua pendente. Números, limitações e comandos em [`docs/diferencas.md`](docs/diferencas.md), seção 6.

## Protocolo do artigo: XGBoost com as 58 features (RQ1)

O XGBoost foi o melhor modelo do artigo nas três métricas da Tabela 3 (MAE, RMSE e AUC) e o escolhido para as RQs seguintes. O mesmo protocolo da seção anterior se aplica; muda o estimador (`XGBClassifier` de `src/models/xgboost.py`) e o grid, extraído da Tarefa 14:

```bash
python scripts/train_article_model.py --model xgboost --sample-n 2000   # modo rápido
python scripts/train_article_model.py --model xgboost                   # protocolo completo
python scripts/train_xgboost_tfidf.py                                   # comparação com TF-IDF
```

| Argumento | Padrão | Descrição |
| --- | --- | --- |
| `--model` | *(obrigatório)* | `xgboost` |
| `--n-iter` | `300` | Candidatos do `RandomizedSearchCV` (no modo rápido use um valor menor, ex.: `--n-iter 20`) |

Os demais argumentos (`--n-splits`, `--seed`, `--sample-n`, `--output-dir`, `--shuffle`, `--n-jobs`, `--train`, `--test`) são iguais aos da seção SVM.

**Grid**: 9 dimensões — `n_estimators` (4 valores) × `learning_rate`, `max_depth`, `min_child_weight`, `gamma`, `subsample`, `colsample_bytree`, `reg_alpha`, `reg_lambda` (3 valores cada) = **26.244 combinações**, das quais `n_iter=300` sorteia 300 candidatos por fold. Cada fit de árvore `hist` é mais barato que um `SVC`, mas o corte total é maior que o do SVM (∼3 h estimadas de busca). **A entrega da TAREFA 14 usou o modo rápido** (limitação de hardware do notebook responsável); números, limitações e comando da execução completa em [`docs/diferencas.md`](docs/diferencas.md), seção 4.

Saídas (`<m>` = `xgboost`):

| Arquivo | Conteúdo |
| --- | --- |
| `results/metrics/<m>_rq1.json` | Configuração, melhores parâmetros, média, desvio-padrão e IC 95% de cada métrica, e comparação com a Tabela 3 |
| `results/metrics/<m>_rq1_folds.csv` | Métricas de cada fold |
| `results/metrics/<m>_rq1_holdout.json` | Treino em `train.csv`, avaliação em `test.csv` |
| `results/figures/confusion_matrix_<m>.png` | Matriz de confusão agregada (predições fora-da-dobra dos 5 folds) |
| `results/metrics/<m>_tfidf.json` | XGBoost sobre a matriz TF-IDF (Issue 6) e diferença para a Regressão Logística do baseline |

`scripts/train_xgboost_tfidf.py` reutiliza o TF-IDF da Issue 6 (`ensure_tfidf`), faz uma busca curta (`n_iter=8`, 3 folds, RMSE) só no treino e avalia no teste oficial; a comparação com `baseline_logreg.json` só se grava na base completa. As decisões e diferenças em relação ao artigo estão em [`docs/diferencas.md`](docs/diferencas.md), seção 4.

## Protocolo do artigo: Gradient Boosting com as 58 features (RQ1)

O Gradient Boosting (`GradientBoostingClassifier` de `src/models/gradient_boosting.py`) ficou entre os melhores modelos do artigo, próximo do XGBoost. O mesmo protocolo das seções anteriores se aplica; muda o estimador e o grid, extraído da Tarefa 13:

```bash
python scripts/train_article_model.py --model gradient_boosting --sample-n 2000   # modo rápido
python scripts/train_article_model.py --model gradient_boosting --n-iter 20       # completo, n_iter reduzido
python scripts/train_gradient_boosting_tfidf.py                                   # comparação com TF-IDF
```

| Argumento | Padrão | Descrição |
| --- | --- | --- |
| `--model` | *(obrigatório)* | `gradient_boosting` |
| `--n-iter` | `300` (`5` no modo rápido) | Candidatos do `RandomizedSearchCV` |

Os demais argumentos (`--n-splits`, `--seed`, `--sample-n`, `--output-dir`, `--shuffle`, `--n-jobs`, `--train`, `--test`) são iguais aos da seção SVM.

**Grid**: `n_estimators` (5 valores) × `learning_rate` (4) × `max_depth`, `min_samples_split` e `min_samples_leaf` (3 cada) × `max_features` (4) = **2160 combinações**. O padrão de `--n-iter` é 300, como no artigo, mas **essa execução não é prática em uma máquina comum**: cada candidato exige 5 ajustes, e uma combinação com `n_estimators=1000`, `max_depth=10` e `max_features=None` leva dezenas de minutos em 41 mil linhas. Para a execução completa, use um `--n-iter` menor e registre o valor em [`docs/diferencas.md`](docs/diferencas.md), seção 5. O modo rápido leva cerca de 2 a 3 minutos em 1 núcleo (menos com o `--n-jobs -1` padrão) e grava em `results/sample/`.

A AUC de diagnóstico (`auc_scores`) usa as **probabilidades** (P(4 estrelas) + P(5 estrelas)), não `decision_function`; veja a seção 5.2 de `docs/diferencas.md`.

**A entrega da TAREFA 13 usou o modo rápido** (`--sample-n 2000`, `n_iter=5`; TF-IDF também em `--sample-n 2000`): a execução completa não foi realizada nesta etapa, e os artefatos ficam em `results/sample/`, que **não é versionado**. Números, limitações e o comando da execução completa em [`docs/diferencas.md`](docs/diferencas.md), seção 5.

Saídas (`<m>` = `gradient_boosting`):

| Arquivo | Conteúdo |
| --- | --- |
| `results/metrics/<m>_rq1.json` | Configuração, melhores parâmetros, média, desvio-padrão e IC 95% de cada métrica, e comparação com a Tabela 3 |
| `results/metrics/<m>_rq1_folds.csv` | Métricas de cada fold |
| `results/metrics/<m>_rq1_holdout.json` | Treino em `train.csv`, avaliação em `test.csv` |
| `results/figures/confusion_matrix_<m>.png` | Matriz de confusão agregada (predições fora-da-dobra dos 5 folds) |
| `results/metrics/<m>_tfidf.json` | GBT sobre a matriz TF-IDF (Issue 6) e diferença para a Regressão Logística do baseline |

`scripts/train_gradient_boosting_tfidf.py` reutiliza o TF-IDF da Issue 6 (`ensure_tfidf`), faz uma busca curta (`--n-iter 6`, 3 folds, RMSE) só no treino e avalia no teste oficial; `--no-search` usa parâmetros fixos. A comparação com `baseline_logreg.json` só se grava na base completa. As decisões e diferenças em relação ao artigo estão em [`docs/diferencas.md`](docs/diferencas.md), seção 5.

## Protocolo padronizado com TF-IDF e notebook do Colab (Tarefa 18)

`scripts/train_tfidf_model.py` (`src/models/tfidf_protocol.py`) é o protocolo uniforme para treinar um modelo sobre a matriz TF-IDF da Issue 6: 5-fold CV estratificado no treino (F1-macro), `RandomizedSearchCV` com seed 42, refit no treino completo e avaliação única no teste oficial (`tfidf_test.npz`). Grava `results/metrics/<modelo>_tfidf_cv.json`.

```bash
python scripts/train_tfidf_model.py --model xgboost                 # base completa (~2–4 h)
python scripts/train_tfidf_model.py --model xgboost --sample-n 4000 # modo rápido
```

O grid do XGBoost (`XGB_GRID`) cobre `n_estimators`, `learning_rate`, `max_depth`, `subsample` e `colsample_bytree`, mais `reg_alpha` e `reg_lambda` (regularização L1/L2 para texto esparso) e `tree_method="hist"` fixado, conforme a Issue 34.

O notebook [`notebooks/xgboost_tfidf_colab.ipynb`](notebooks/xgboost_tfidf_colab.ipynb) executa a Tarefa 18 no Google Colab: sobe os 5 artefatos de `data/processed/` por upload (~14 MB), valida a fiação com um modo rápido (amostra de 4 mil linhas) e roda a busca completa com sintonia no treino e refit no teste oficial. Exporta:

| Arquivo | Conteúdo |
| --- | --- |
| `results/metrics/xgboost_tfidf.json` | Protocolo, melhores parâmetros, CV F1-macro, métricas do teste oficial, métricas de classificação (Acurácia, F1-macro, Acc±1) e comparação com a linha XGBoost da Tabela 3 (MAE 0.9499, RMSE 1.3721, AUC 0.7390) |
| `results/metrics/xgboost_tfidf_folds.csv` | Métricas de cada fold do CV (mesmos folds da sintonia) |
| `results/figures/confusion_matrix_xgboost_tfidf.png` | Matriz de confusão 5x5 no teste oficial |
| `results/figures/confusion_heatmap_xgboost_tfidf.png` | Mapa de calor 5x5 (valores brutos e % por recall) |
| `results/figures/shap_xgboost_tfidf_*.png` | Análise SHAP (`TreeExplainer`): |SHAP| médio global e por classe de estrelas, em amostra estratificada de 1.000 avaliações do teste, com termos mapeados por `tfidf_vectorizer.joblib` (`get_feature_names_out()`) |

O modelo ajustado (`xgboost_tfidf_best.joblib`) e o artefato SHAP (`shap_xgboost_tfidf_values.joblib`) ficam em `results/models/` para reuso e não são versionados — a última célula do notebook os baixa do Colab junto com os demais artefatos.

## Random Forest com TF-IDF no Colab (Issue 20)

O notebook [`notebooks/random_forest_tfidf_colab.ipynb`](notebooks/random_forest_tfidf_colab.ipynb) treina o Random Forest sobre a matriz TF-IDF da Issue 6 (`ensure_tfidf`, 28.500 colunas, `fit` só no treino). O protocolo é: 5-fold CV estratificado **só no treino** (F1 macro), `RandomizedSearchCV` com seed 42, refit do melhor modelo no treino completo e avaliação **única** no teste oficial. O Colab foi usado apenas como recurso de hardware (decisão da equipe); o notebook também roda localmente.

O grid tem restrições de memória: `n_estimators` ∈ {100, 200, 300}, `max_depth` ∈ {20, 30, 40} (profundidade sempre limitada), `min_samples_split` ∈ {2, 10, 20} e `max_features="sqrt"` fixo, com `n_jobs=-1` na busca. São 3 × 3 × 3 = **27 combinações**, e a execução avaliou as 27 (`n_iter=27`, busca exaustiva). O grid foi definido pela equipe: o artigo não tem grid de Random Forest para TF-IDF (a Tabela 3 usa as 58 features).

Resultado no teste oficial (10.292 linhas; 41.171 de treino; busca de ≈ 44 min no Colab com 2 CPUs). Melhores parâmetros: `n_estimators=300`, `max_depth=40`, `min_samples_split=10`, `max_features="sqrt"`; F1 macro médio no CV ≈ 0,434.

| Métrica | RF + TF-IDF | LR + TF-IDF (`baseline_logreg.json`) | Δ (RF − LR) |
| --- | ---: | ---: | ---: |
| Acurácia | 0,4489 | 0,4898 | −0,0409 |
| F1 macro | 0,4268 | 0,4862 | −0,0594 |
| MAE (estrelas) | 0,8649 | 0,6819 | +0,1830 |
| RMSE (estrelas) | 1,3337 | 1,0619 | +0,2718 |

Acurácia adjacente (Acc±1): 0,7978. AUC (predições binárias, 4–5 estrelas positivas): 0,7789.

Comparação com a linha **Random Forest da Tabela 3 do artigo** (58 features, média ± desvio entre 5 folds):

| Métrica | Artigo (Tabela 3) | RF + TF-IDF (teste oficial) | Δ (réplica − artigo) |
| --- | --- | ---: | ---: |
| MAE | 0,9717 ± 0,0077 | 0,8649 | −0,1068 |
| RMSE | 1,4001 ± 0,0087 | 1,3337 | −0,0664 |
| AUC | 0,7367 ± 0,0051 | 0,7789 | +0,0422 |

Essa comparação **não é direta**: as features (TF-IDF contra 58 features manuais), o protocolo (teste único contra média de 5 folds com o teste dentro da validação cruzada) e o critério da busca (F1 macro contra RMSE) são diferentes. Ela fica no JSON como `comparison_with_article_table3`, com o `comparison_note` explicando as ressalvas. Leitura e limitações em [`docs/diferencas.md`](docs/diferencas.md), seção 6.6.

Saídas:

| Arquivo | Conteúdo |
| --- | --- |
| `results/metrics/random_forest_tfidf.json` | Protocolo, grid, melhores parâmetros, métricas de CV e do teste (com `per_class`), comparações com a LR e com a Tabela 3, tempos e versões |
| `results/metrics/random_forest_tfidf_folds.csv` | Métricas e tempo de ajuste de cada fold |
| `results/figures/confusion_matrix_random_forest_tfidf.png` | Matriz de confusão 5x5 no teste oficial |

Para rodar (Colab ou local), abra o notebook e execute as células em ordem; `SAMPLE_N=2000` faz um teste rápido que grava em `results/sample/` (não versionado). O script `scripts/train_random_forest_tfidf.py` (3 folds, `n_iter=8`) é uma execução curta anterior e **não** é a entrega da Issue 20.

## SVM (LinearSVC) com TF-IDF no Colab (Tarefa 19, Issue 35)

O notebook [`notebooks/svm_tfidf_colab.ipynb`](notebooks/svm_tfidf_colab.ipynb) treina o `LinearSVC` sobre a matriz TF-IDF completa com o protocolo padronizado da Tarefa 16: 5-fold CV estratificado no treino (F1-macro), sintonia da regularização `C` com penalidade L2 (`LINEAR_SVC_GRID` em `src/models/tfidf_protocol.py`, 7 valores de 0,01 a 10, busca exaustiva), refit no treino completo e avaliação única no teste oficial. O treino foi executado no **Google Colab** (CPU, scikit-learn 1.6.1; busca + refit em ≈ 156 s); a mesma execução local (scikit-learn 1.9.1, 16 núcleos) levou ≈ 90 s e reproduziu as mesmas métricas. O `LINEAR_SVC_SPEC` não entra em `MODELS`, para não alterar o `svm` (`SVC`) das tarefas anteriores.

Resultado no teste oficial (10.292 linhas), melhor `C=0,1` (CV F1-macro 0,4810 ± 0,0024); Δ = SVM − LR:

| Métrica | SVM linear + TF-IDF | LR + TF-IDF (baseline) | Δ |
| --- | ---: | ---: | ---: |
| Acurácia | 0,4868 | 0,4898 | −0,0030 |
| F1 macro | 0,4760 | 0,4862 | −0,0101 |
| MAE (estrelas) | 0,7039 | 0,6819 | +0,0221 |
| RMSE (estrelas) | 1,0987 | 1,0619 | +0,0367 |

Acc±1 = 0,8593 e AUC = 0,8264. A Regressão Logística segue ligeiramente melhor; a diferença é pequena e vem de um único split e uma única semente. Contra a linha SVM da Tabela 3 (58 features: MAE 1,0431; RMSE 1,5085; AUC 0,7304) os números da réplica são melhores, mas **a comparação não é direta** (TF-IDF contra 58 features, teste único contra média de 5 folds, busca por F1 macro contra RMSE); o JSON registra isso em `comparison_note`.

O SHAP usa o `LinearExplainer` sobre o melhor `LinearSVC` já ajustado, em amostra estratificada de 1.000 avaliações do teste e *background* de 500 linhas estratificadas do treino (respeita o limite de RAM do Colab; use `SHAP_SAMPLE_N = 500` se faltar). O código fica em `src/evaluation/shap_linear.py`, e a célula confere a aditividade (soma dos SHAP + valor esperado = `decision_function`). Os termos de maior |SHAP| médio são "nao", "mas", "bom", "otimo" e "porem": negação e contraste pesam tanto quanto os adjetivos de polaridade.

| Arquivo | Conteúdo |
| --- | --- |
| `results/metrics/svm_tfidf.json` | Protocolo, grid, melhores parâmetros, CV F1-macro, métricas do teste oficial, classificação (Acurácia, F1-macro, Acc±1), comparação com a Regressão Logística e com a Tabela 3 |
| `results/metrics/svm_tfidf_folds.csv` | Métricas de cada fold do CV (mesmos folds da sintonia) |
| `results/figures/confusion_matrix_svm_tfidf.png`, `confusion_heatmap_svm_tfidf.png` | Matriz de confusão 5x5 e mapa de calor (valores brutos e % por recall) |
| `results/figures/shap_svm_tfidf_*.png` | |SHAP| médio global e por classe de estrelas, com termos de `tfidf_vectorizer.joblib` |

O modelo (`svm_tfidf_best.joblib`) e o artefato SHAP compacto (`shap_svm_tfidf_values.joblib`: |SHAP| médio por classe, termos principais e índices das amostras) ficam em `results/models/` e não são versionados. O resultado anterior do `SVC` com `C=1,0` fixo foi preservado em `results/metrics/svm_tfidf_svc.json`, e `scripts/train_svm_tfidf.py` passou a gravar nesse nome.

## Gradient Boosting com TF-IDF (Issue 21)

O notebook [`notebooks/gradient_boosting_tfidf_colab.ipynb`](notebooks/gradient_boosting_tfidf_colab.ipynb) treina o `GradientBoostingClassifier` sobre a matriz TF-IDF da Issue 6 (28.500 colunas, `fit` só no treino) com o protocolo padronizado: 5-fold CV estratificado **só no treino** (F1 macro), `RandomizedSearchCV` com seed 42, refit no treino completo e avaliação **única** no teste oficial. O notebook detecta se está no Colab ou em uma máquina local: no Colab clona o repositório e pede o upload dos CSVs; localmente usa a pasta atual e até 8 núcleos (`N_JOBS`).

**Estimador:** o `HistGradientBoostingClassifier` não aceita matriz esparsa (exige `.toarray()`; 41 mil × 28,5 mil em `float32` seriam ≈ 4,7 GB só no treino). Por isso usa-se o `GradientBoostingClassifier`, que lê a matriz CSR, com as restrições pedidas na issue: `max_depth` limitado, `subsample` < 1 e `max_features=0.05` (5% das colunas em cada divisão).

**Grid:** `n_estimators` ∈ {100, 200, 300, 500}, `learning_rate` ∈ {0,05; 0,1; 0,2}, `max_depth` ∈ {3, 5, 8}, `subsample` ∈ {0,5; 0,65; 0,8} e `max_features=0.05` fixo: 4 × 3 × 3 × 3 = **108 combinações**, das quais `n_iter=100` sorteia **100 candidatos** (o código original do artigo usa `n_iter=300`; o professor autorizou 100). O grid foi definido pela equipe: o artigo não tem grid de Gradient Boosting para TF-IDF (a Tabela 3 usa as 58 features).

Resultado no teste oficial (10.292 linhas; 41.171 de treino). Melhores parâmetros: `n_estimators=500`, `learning_rate=0,05`, `max_depth=8`, `subsample=0,5`; F1 macro médio no CV 0,4720 ± 0,0080.

| Métrica | GBT + TF-IDF | LR + TF-IDF (`baseline_logreg.json`) | Δ (GBT − LR) |
| --- | ---: | ---: | ---: |
| Acurácia | 0,4845 | 0,4898 | −0,0053 |
| F1 macro | 0,4816 | 0,4862 | −0,0046 |
| MAE (estrelas) | 0,7130 | 0,6819 | +0,0311 |
| RMSE (estrelas) | 1,1098 | 1,0619 | +0,0479 |

Acurácia adjacente (Acc±1): 0,8536. AUC (predições binárias, 4–5 estrelas positivas): 0,8119.

Comparação com a linha **Gradient Boosting da Tabela 3 do artigo** (58 features, média ± desvio entre 5 folds):

| Métrica | Artigo (Tabela 3) | GBT + TF-IDF (teste oficial) | Δ (réplica − artigo) |
| --- | --- | ---: | ---: |
| MAE | 0,9612 ± 0,0061 | 0,7130 | −0,2482 |
| RMSE | 1,3727 ± 0,0051 | 1,1098 | −0,2629 |
| AUC | 0,7318 ± 0,0058 | 0,8119 | +0,0801 |

Essa comparação **não é direta**: as features (TF-IDF contra 58 features manuais), o protocolo (teste único contra média de 5 folds com o teste dentro da validação cruzada) e o critério da busca (F1 macro contra RMSE) são diferentes. Ela fica no JSON como `comparison_with_article_table3`, com o `comparison_note`. Leitura, limitações e comportamento computacional em [`docs/diferencas.md`](docs/diferencas.md), seção 5.6.

Saídas:

| Arquivo | Conteúdo |
| --- | --- |
| `results/metrics/gradient_boosting_tfidf.json` | Protocolo, grid, melhores parâmetros, 5 melhores candidatos, métricas de CV e do teste (com `per_class`), comparações com a LR e com a Tabela 3, tempos e comportamento computacional |
| `results/metrics/gradient_boosting_tfidf_folds.csv` | Métricas e tempo de ajuste de cada fold |
| `results/figures/confusion_matrix_gradient_boosting_tfidf.png` | Matriz de confusão 5x5 no teste oficial |
| `results/models/gradient_boosting_tfidf_best.joblib` | Modelo ajustado (≈ 6 MB), para reuso (por exemplo, SHAP); **não é versionado** |

Para rodar, abra o notebook (Colab ou local) e execute as células em ordem. As variáveis de ambiente `SAMPLE_N` (amostra, grava em `results/sample/`), `N_ITER` e `N_JOBS` permitem um teste rápido. O script `scripts/train_gradient_boosting_tfidf.py` (busca curta, 3 folds) é uma execução anterior e grava o **mesmo** `gradient_boosting_tfidf.json`: não o execute depois do notebook, ou ele sobrescreve este resultado.

## SHAP no Random Forest e no Gradient Boosting com TF-IDF

O notebook [`notebooks/shap_rf_gb_tfidf_colab.ipynb`](notebooks/shap_rf_gb_tfidf_colab.ipynb) aplica SHAP (`TreeExplainer`) ao melhor Random Forest (Issue 20) e ao melhor Gradient Boosting (Issue 21) sobre a matriz TF-IDF da Issue 6, em amostra estratificada do teste oficial (`tfidf_test.npz`), com os termos mapeados por `tfidf_vectorizer.joblib` (`get_feature_names_out()`). Nenhuma busca de hiperparâmetros é refeita: o Gradient Boosting reaproveita `results/models/gradient_boosting_tfidf_best.joblib` (quando roda localmente e o arquivo existe) e o Random Forest é reajustado **uma vez** com os melhores parâmetros do `random_forest_tfidf.json`.

O `shap.TreeExplainer` (versão 0.54.1) não aceita o `GradientBoostingClassifier` **multiclasse**. Por isso o SHAP do Gradient Boosting é calculado árvore por árvore (`DecisionTreeRegressor`) e somado por classe, o que é exato porque o TreeSHAP é aditivo entre árvores (`shap_gradient_boosting` em `src/evaluation/shap_utils.py`). O notebook confere cada resultado: valor esperado + soma dos SHAP deve reproduzir a saída do modelo (`additivity_max_abs_error` no JSON).

| | Gradient Boosting | Random Forest |
| --- | --- | --- |
| Amostra do teste | 500 avaliações (100 por nota) | 300 avaliações (60 por nota) |
| Espaço dos valores SHAP | log-odds (`decision_function`) | probabilidade (`predict_proba`) |
| Erro máximo de aditividade | 5,33e-15 | 6,45e-09 |
| Modelo explicado | Modelo da Issue 21, reaproveitado (acurácia no teste 0,4845) | Reajustado localmente (acurácia 0,4496; Issue 20: 0,4489) |
| Tempo do SHAP | 323 s | 477 s |

Termos de maior |SHAP| médio (cinco primeiros; o JSON traz os 20 de cada classe):

| Nota | Gradient Boosting (log-odds) | Random Forest (probabilidade) |
| --- | --- | --- |
| Global | `nao`, `bom`, `mas`, `otimo`, `porem` | `nao`, `mas`, `bom`, `otimo`, `muito bom` |
| 1 estrela | `bom`, `nao`, `bem`, `mas`, `comprei` | `nao`, `bom`, `mas`, `bem`, `pessima` |
| 2 estrelas | `nao`, `bom`, `otimo`, `veio`, `muito bom` | `nao`, `bom`, `otimo`, `mas`, `muito bom` |
| 3 estrelas | `mas`, `porem`, `achei`, `pouco`, `recomendo` | `mas`, `porem`, `nao`, `um`, `otimo` |
| 4 estrelas | `nao`, `bom`, `otimo`, `mas`, `um pouco` | `bom`, `nao`, `mas`, `um pouco`, `um` |
| 5 estrelas | `nao`, `otimo`, `mas`, `excelente`, `muito bom` | `nao`, `mas`, `otimo`, `excelente`, `que` |

Os dois modelos concordam bastante: 8 dos 10 termos mais influentes no global coincidem (14 de 20), e os cinco termos citados para o SVM (`nao`, `mas`, `bom`, `otimo`, `porem`) estão entre os 10 principais dos dois. Para a nota 3, `mas` e `porem` lideram nos dois, coerente com avaliações que elogiam e ressalvam. **O |SHAP| mede quanto o termo pesa, não o sentido do efeito**, e as escalas dos dois modelos (log-odds contra probabilidade) não são comparáveis, só os rankings. Os acentos faltam (`nao`, `otimo`) porque o TF-IDF da Issue 6 remove acentos. Leitura, limitações e como reproduzir em [`docs/diferencas.md`](docs/diferencas.md), seção 8.

| Arquivo | Conteúdo |
| --- | --- |
| `results/figures/shap_<modelo>_tfidf_global_bar.png` | |SHAP| médio global (20 termos), `<modelo>` = `gradient_boosting` ou `random_forest` |
| `results/figures/shap_<modelo>_tfidf_classe_1.png` … `classe_5.png` | |SHAP| médio por nota de 1 a 5 estrelas |
| `results/metrics/shap_<modelo>_tfidf.json` | Amostra, espaço dos valores, erro de aditividade, parâmetros do modelo, 20 termos mais influentes (global e por classe), tempos e versões |
| `results/models/shap_<modelo>_tfidf_values.joblib` | Valores SHAP completos (`float32`) e nomes dos termos, para reuso; **não é versionado** |

Para rodar, instale o `shap` (`python -m pip install shap`; ele não está em `requirements.txt`; versão testada: 0.54.1) e execute as células do notebook em ordem. Variáveis de ambiente: `SMOKE=1` (teste rápido, grava em `results/sample/`), `SHAP_N_GB`, `SHAP_N_RF`, `N_JOBS`, `RUN_GB=0` e `RUN_RF=0` (desligam o respectivo modelo).

## Algoritmo Genético vs. GridSearchCV com TF-IDF

Atende à solicitação do professor de comparar um algoritmo de otimização bioinspirado com o `GridSearchCV`. Escolheu-se o **Algoritmo Genético (AG)** porque ele lida de forma nativa com espaços de hiperparâmetros mistos (contínuos em escala log e categóricos). O modelo foco é o `LinearSVC` (rápido o bastante para o grid exaustivo rodar de verdade) sobre a matriz TF-IDF da Issue 6 (28.500 colunas), com o protocolo padronizado: os **mesmos 5 folds** `StratifiedKFold(5, shuffle=True, random_state=42)` só no treino, `scoring="f1_macro"` e avaliação **única** no teste oficial.

O código está em `src/models/genetic_search.py` (AG com [DEAP](https://github.com/DEAP/deap), grid, busca aleatória e orquestração), `src/evaluation/search_comparison.py` (figuras) e `scripts/compare_ga_vs_gridsearch_tfidf.py` (execução). Os três métodos buscam no mesmo espaço:

| Hiperparâmetro | Espaço do AG | Grid (56 candidatos) |
| --- | --- | --- |
| `C` | contínuo, log-uniforme em [0,003; 3] | 0,003; 0,01; 0,03; 0,1; 0,3; 1; 3 |
| `tol` | contínuo, log-uniforme em [1e-4; 1e-3] | 1e-4; 1e-3 |
| `loss` | `hinge` ou `squared_hinge` | os dois |
| `class_weight` | `None` ou `"balanced"` | os dois |

O AG usa população de 10, 4 gerações além da inicial, seleção por torneio, cruzamento *blend* nos genes contínuos e troca de genes nos categóricos, mutação gaussiana, elitismo (1 indivíduo) e **cache**: um candidato já avaliado não é reavaliado, e só os candidatos novos contam como "avaliações de modelo" (1 avaliação = 1 candidato nos 5 folds = 5 ajustes). Como linha de base justa, o `RandomizedSearchCV` recebe o **mesmo número de avaliações do AG**. A referência da TAREFA 16 (`svm_tfidf.json`, 7 valores de `C`) entra como linha extra do CSV. O `C` máximo é 3 (e não 10 como na TAREFA 16) porque a perda `hinge` converge muito devagar com `C` grande em 28.500 colunas.

Resultado (base completa, 41.171 treino / 10.292 teste, `--n-jobs 6`, semente 42):

| Método | Avaliações | Tempo de busca | F1 macro (CV) | F1 macro (teste) | Acurácia | Acc±1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GridSearchCV | 56 | 225,0 s | 0,4810 ± 0,0024 | 0,4760 | 0,4868 | 0,8593 |
| Algoritmo Genético | 38 | 95,0 s | 0,4814 ± 0,0024 | 0,4791 | 0,4902 | 0,8600 |
| Busca aleatória (mesmo orçamento) | 38 | 99,2 s | 0,4818 ± 0,0026 | 0,4807 | 0,4924 | 0,8609 |
| Referência TAREFA 16 (só `C`) | 7 | 155,6 s (Colab) | 0,4810 ± 0,0024 | 0,4760 | 0,4868 | 0,8593 |

O AG usou 32% menos avaliações e 58% menos tempo que o grid, sem perder qualidade; a busca aleatória com o mesmo orçamento, porém, empatou com o AG. A análise de custo-benefício e as limitações estão em [`docs/diferencas.md`](docs/diferencas.md), seção 9.

| Arquivo | Conteúdo |
| --- | --- |
| `results/metrics/ga_vs_gridsearch_tfidf.json` | Protocolo, espaço, melhores parâmetros, CV e teste (F1 macro, acurácia, Acc±1, MAE, RMSE, AUC, Manhattan, Euclidiana), avaliações, tempos, histórico do AG e diferenças AG − grid |
| `results/metrics/ga_vs_gridsearch_tfidf.csv` | Uma linha por método (e a referência da TAREFA 16) |
| `results/metrics/ga_history_tfidf.csv` | Melhor e média do F1 macro (CV) por geração do AG |
| `results/figures/ga_vs_gridsearch_f1.png`, `ga_vs_gridsearch_cost.png`, `ga_convergence_tfidf.png` | Qualidade, custo (avaliações e tempo) e convergência do AG |

Para rodar (depois de `python -m pip install -r requirements.txt`, que inclui o `deap`; requer os artefatos TF-IDF de `data/processed/`):

```bash
python scripts/compare_ga_vs_gridsearch_tfidf.py --sample-n 2000 --n-jobs 6   # teste rápido (results/sample/, não versionado)
python scripts/compare_ga_vs_gridsearch_tfidf.py --n-jobs 6                    # base completa (≈ 7 min na máquina de referência)
```

Opções: `--pop-size`, `--generations`, `--seed`, `--no-random`, `--output-dir`. Os testes ficam em `tests/test_genetic_search.py` (os que usam o AG são pulados se o `deap` não estiver instalado).

## Experimento complementar: encoders de `categoria` no TF-IDF (Issue 41)

Para comparar TF-IDF puro com TF-IDF + OneHotEncoder, OrdinalEncoder e
TargetEncoder (LinearSVC, CV estratificada de 5 folds e F1 macro), execute:

```bash
python -m src.models.category_encoders_tfidf
```

O experimento valida o alinhamento da coluna `categoria` com as matrizes TF-IDF,
reaplicando o descarte de textos vazios do pré-processamento. O TargetEncoder é
ajustado dentro de cada fold para evitar data leakage. Resultados em
`results/metrics/category_encoder_tfidf.csv` e
`results/metrics/category_encoder_tfidf.json`; discussão em `docs/diferencas.md`,
seção 10. Este experimento é complementar e não modifica o protocolo principal
que mantém `categoria` fora de `X`.

## Consolidação para a apresentação final (Issue 38, Tarefa 24)

Para gerar as tabelas comparativas e a figura das matrizes de confusão lado a lado
(tudo a partir dos artefatos versionados, sem treinar modelos), execute:

```bash
python scripts/verify_baseline_acc_adjacent.py   # Acc±1 da LR do baseline (uma vez)
python scripts/consolidar_apresentacao.py        # tabelas .csv/.md + figura lado a lado
```

Saídas em `results/metrics/consolidacao_classificacao_tfidf.{csv,md}`,
`consolidacao_tabela3_xgboost.{csv,md}`, `consolidacao_tempos_treinamento.{csv,md}` e
`results/figures/confusion_matrices_lado_a_lado.png`. A análise (classificação ×
regressão, tempos, justificativa de não aplicar SMOTE e resumo dos comparativos) está
em `docs/diferencas.md`, seção 11, e o roteiro da apresentação em
`docs/roteiro_apresentacao.md`.

## Métricas de avaliação

O módulo `src/evaluation/metrics.py` reúne as métricas usadas em todos os modelos. Os rótulos são `0..4` (`encode_rating`); o erro em estrelas usa a escala 1 a 5.

| Função | O que calcula |
| --- | --- |
| `compute_metrics` | Acurácia, F1 macro, MAE e RMSE (usada pelo protocolo do artigo) |
| `compute_classification_metrics` | `accuracy`, `f1_macro`, `f1_weighted`, `precision_macro`, `recall_macro` e `per_class` (precisão, recall, F1 e suporte das estrelas 1 a 5) |
| `compute_adjacent_accuracy` | Acurácia adjacente Acc±k = P(\|y_real − y_pred\| ≤ k), com k = 1 por padrão |
| `compute_distance_metrics` | Distância de Manhattan (soma dos erros absolutos; dividida por n é o MAE) e Euclidiana (raiz da soma dos erros ao quadrado; dividida por √n é o RMSE), mais versões normalizadas em [0, 1] pelo pior caso (erro de 4 estrelas em todos os exemplos) |
| `compute_binary_auc` | AUC binarizada do artigo (4–5 estrelas contra 1–3) a partir das predições de classe |
| `compute_all_metrics` | Todas as anteriores juntas: MAE, RMSE e AUC binarizada junto com as métricas de classificação, a acurácia adjacente (`accuracy_adjacent`) e as distâncias |

O protocolo do artigo grava, além dos arquivos já descritos, `results/metrics/<modelo>_rq1_classification.json` (as métricas acima sobre as predições fora-da-dobra dos 5 folds agregadas, e não a média por fold) e `results/figures/confusion_heatmap_<modelo>.png`, um mapa de calor 5x5 com os valores brutos e, ao lado, os percentuais normalizados por recall (cada linha soma 100% e a diagonal é o recall de cada estrela). A função `save_confusion_heatmap` está em `src/evaluation/plots.py`.

## Testes automatizados

Os testes ficam em `tests/` e usam [pytest](https://docs.pytest.org/). Com o ambiente virtual ativado, na raiz do repositório:

```bash
python -m pytest
```

Para ver também a cobertura de `src/` (as linhas não cobertas aparecem na coluna `Missing`):

```bash
python -m pytest --cov --cov-fail-under=80
```

A configuração está em `pytest.ini` (pasta de testes) e `.coveragerc` (cobertura medida apenas sobre `src/`).

Cobertura por etapa do pipeline:

| Etapa | Arquivos de teste |
|---|---|
| Normalização | `test_normalization.py`, `test_normalizacao_casos_reais.py` |
| Label encoding | `test_encoding.py`, `test_encoding_dados_reais.py` |
| Embedding TF-IDF | `test_embedding.py`, `test_tfidf_reuso.py` |
| Métricas (classificação, acurácia adjacente, distâncias) e baseline | `test_metrics.py`, `test_metricas_valores_conhecidos.py`, `test_baseline.py` |
| Reprodutibilidade (seed fixa) | `test_reprodutibilidade.py`, `test_splitting.py` |
| Protocolo do artigo e SVM (RQ1) | `test_article_protocol.py`, `test_svm.py`, `test_train_article_model.py`, `test_article_protocol_dados_reais.py` |
| Random Forest (RQ1) | `test_random_forest.py` |
| XGBoost (RQ1) | `test_xgboost.py` |
| Gradient Boosting (RQ1) | `test_gradient_boosting.py` |
| Notebooks do Colab (baseline, XGBoost, Random Forest e Gradient Boosting com TF-IDF) | `test_colab_notebook.py`, `test_colab_validation_notebook.py`, `test_colab_xgboost_notebook.py`, `test_colab_svm_notebook.py`, `test_random_forest_tfidf_colab.py`, `test_gradient_boosting_tfidf_colab.py` |
| SHAP em modelos de árvore (utilitários e notebook) | `test_shap_utils.py`, `test_shap_tree_tfidf_notebook.py` |
| Algoritmo Genético (DEAP) vs. GridSearchCV | `test_genetic_search.py` |
| Encoders de `categoria` com TF-IDF (Issue 41) | `test_category_encoders_tfidf.py` |

Observações:

- Os testes `*_casos_reais`, `*_dados_reais`, `test_tfidf_reuso.py` e parte de `test_reprodutibilidade.py` leem uma amostra de `data/raw/train.csv`. Se o arquivo não existir na máquina, esses testes são **pulados** (`SKIPPED`), e os demais continuam rodando. Veja `data/README.md` para obter os CSVs.
- `test_train_baseline.py` executa o script do baseline e exige `data/raw/train.csv` e `data/raw/test.csv`.
- `test_article_protocol_dados_reais.py` é **pulado** sem `data/raw/train.csv` e `test.csv`; os demais testes do protocolo usam CSVs sintéticos e rodam em qualquer máquina.
- Antes de abrir um Pull Request, rode `python -m pytest`: todos os testes devem passar.

## Fluxo de desenvolvimento

O fluxo esperado é:

```text
Issue → Branch → Commits → Pull Request → Code Review → Approval → Merge
```

Regras do projeto:

1. Toda alteração de código deve estar associada a uma Issue.
2. Cada atividade deve ser desenvolvida em uma branch própria.
3. Não devem ser realizados commits diretamente na `main`.
4. Toda alteração deve entrar na `main` por meio de Pull Request.
5. O Pull Request deve estar associado à Issue correspondente. Quando o merge concluir a atividade, use `Closes #numero_da_issue` na descrição do PR.
6. O autor do Pull Request não pode aprovar o próprio PR.
7. Todo PR precisa de pelo menos uma aprovação de outro integrante da equipe antes do merge.
8. Cada integrante deve utilizar sua própria conta GitHub e realizar seus próprios commits.
9. O histórico do GitHub será utilizado para acompanhar a participação individual dos integrantes.

### Exemplo de início de uma atividade

Depois de criar ou escolher uma Issue, atualize a `main` local e crie uma branch com um nome descritivo:

```bash
git switch main
git pull
git switch -c issue-12-descricao-curta
```

Faça commits pequenos e claros. Ao concluir a atividade, envie a branch e abra um Pull Request utilizando o modelo do repositório.

## Referências

### Artigo principal

Marreira, E.; Oliveira, M.; Melo, T. *Rating Prediction in Brazilian Portuguese Reviews: An Approach Based on Textual Features*. Artigo disponibilizado neste repositório em [`RatingPredictionInBrazilianPortugueseReviews.pdf`](RatingPredictionInBrazilianPortugueseReviews.pdf).

### Repositório original

Marreira, E. *Rating Prediction with Textual Features*. Repositório utilizado como referência para a implementação e os experimentos: [github.com/emanuellemarreira/rating-prediction-with-textual-features](https://github.com/emanuellemarreira/rating-prediction-with-textual-features).

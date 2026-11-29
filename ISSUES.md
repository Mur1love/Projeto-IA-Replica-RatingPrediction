# Backlog inicial — Réplica do artigo Rating Prediction

Este documento reúne as primeiras issues para iniciar o desenvolvimento da réplica do artigo *Rating Prediction in Brazilian Portuguese Reviews: An Approach Based on Textual Features*.

Na revisão do backlog, foram adicionadas as TAREFAS 11–14 para replicar a comparação de modelos da RQ1 (SVM, Random Forest, Gradient Boosting e XGBoost). A documentação passou a ser a TAREFA 15, mantida como a última tarefa.

O escopo inicial segue a orientação do professor:

```text
Base CSV → Normalização do texto → Label Encoding → TF-IDF (embedding) → Regressão Logística → Avaliação
```

## Estado da base de dados

A base disponível são os CSVs do repositório original: `train.csv` (41.172 linhas) e `test.csv` (10.293 linhas), com 61 colunas cada:

- `categoria`: 10 categorias de produto;
- `text`: texto bruto do comentário;
- `rating`: nota de 1 a 5 (alvo);
- 58 features textuais do artigo: `str_*` (7), `pos_*` (19), `synt_*` (5), `lex_*` (10), `conc_*` (10), `twt_*` (5) e `sbj_*` (2).

**Já pronto (não precisa refazer):**

- Split oficial do artigo: 41.172 treino + 10.293 teste = 51.465 avaliações.
- Balanceamento das classes: aproximadamente 8.234 por rating no treino e 2.058 no teste.
- As 58 features textuais já extraídas.
- A coluna `categoria` com as 10 categorias do artigo.

**Falta fazer (escopo do pré-processamento):**

- Normalização leve do texto bruto da coluna `text`.
- Label encoding do `rating`.
- Vetorização TF-IDF da coluna `text`.
- Tratamento de 1 texto vazio em cada split.

**Não será usado neste escopo:** as 58 features e os JSONs brutos (`amazon_original_dataset.zip`). As features ficam reservadas para as etapas RQ2/RQ3.

## Entrega da semana — Pré-processamento

**Núcleo da entrega:** issues **3, 4, 5 e 6** (auditoria, normalização, label encoding e embedding TF-IDF).
**Pré-requisitos:** issues **1 e 2** (ambiente configurado e base CSV disponível).
**Extra para a semana que vem:** issue **7** — **Regressão Logística**, demonstrando o fluxo completo (normalização → encoding → embedding → modelagem).

Checklist da entrega:

- [ ] Issue 1 — Ambiente configurado e dependências instaladas
- [ ] Issue 2 — Base CSV disponível e documentada
- [ ] Issue 3 — Auditoria dos textos concluída
- [ ] Issue 4 — Normalização implementada e testada
- [ ] Issue 5 — Label encoding implementado e testado
- [ ] Issue 6 — Versão de embedding (TF-IDF) gerada e salva
- [ ] (Extra) Issue 7 — Regressão Logística executando com amostra pequena

**Como usar este arquivo:**

1. Crie cada issue no GitHub copiando os campos **Descrição** e **Critérios de conclusão**.
2. Use o template de Atividade (`.github/ISSUE_TEMPLATE/task.md`) e defina um responsável.
3. Crie a branch no padrão `issue-<numero>-<slug>`.
4. Ao concluir, abra o Pull Request usando `Closes #<numero>`.

## Resumo das issues

| Ordem | Issue | Entrega da semana | Depende de | Branch sugerida | Labels sugeridas |
| --- | --- | --- | --- | --- | --- |
| 1 | Configurar ambiente e dependências | Pré-requisito | — | `issue-1-ambiente` | `setup` |
| 2 | Obter, validar e documentar a base | Pré-requisito | 1 | `issue-2-base-dados` | `dados` |
| 3 | Auditoria e análise exploratória dos textos | **Núcleo** | 2 | `issue-3-auditoria` | `dados`, `análise` |
| 4 | Normalização de texto | **Núcleo** | 3 | `issue-4-normalizacao` | `preprocessamento` |
| 5 | Label encoding do rating | **Núcleo** | 2 | `issue-5-label-encoding` | `preprocessamento` |
| 6 | Vetorização TF-IDF (embedding) | **Núcleo** | 4, 5 | `issue-6-tfidf` | `preprocessamento` |
| 7 | Baseline com Regressão Logística | Extra: Regressão Logística | 6 | `issue-7-baseline` | `modelagem` |
| 8 | Pipeline reproduzível fim a fim | — | 7 | `issue-8-pipeline` | `modelagem`, `setup` |
| 9 | Comparar baseline com e sem normalização | — | 8 | `issue-9-normalizacao` | `experimento` |
| 10 | Testes automatizados | — | 4–7 | `issue-10-testes` | `testes` |
| 11 | Testar SVM com as 58 features (RQ1) | — | 6, 8 | `issue-22-svm` | `treinamento` |
| 12 | Testar Random Forest com as 58 features (RQ1) | — | 11 | `issue-23-random-forest` | `treinamento` |
| 13 | Testar Gradient Boosting com as 58 features (RQ1) | — | 11 | `issue-24-gradient-boosting` | `treinamento` |
| 14 | Testar XGBoost com as 58 features (RQ1) | — | 11 | `issue-25-xgboost` | `treinamento` |
| 15 | Documentar decisões e diferenças em relação ao artigo | — | 3 em diante, 11–14 | `issue-11-documentacao` | `documentação` |

> **Numeração:** a partir da TAREFA 11, o número da tarefa não coincide com o número da issue no GitHub, porque os Pull Requests #12–#21 consumiram a sequência. As TAREFAS 11–14 correspondem às issues **#22–#25**; a TAREFA 15 (documentação) continua na issue **#11**.

---

## Issue 1 — Configurar ambiente e dependências

> **Entrega da semana:** pré-requisito.

**Descrição:**
Preparar um ambiente reproduzível para o projeto, garantindo que todas as bibliotecas necessárias para normalização, vetorização e modelagem estejam instaladas com versões compatíveis.

**Tarefas:**

- [ ] Atualizar `requirements.txt` com as dependências do escopo inicial: `numpy`, `pandas`, `scikit-learn`, `scipy`, `matplotlib`, `jupyter` e `pytest`.
- [ ] Verificar a necessidade de `nltk` ou `spacy` para normalização.
- [ ] Validar a criação do ambiente virtual e a instalação em Linux e Windows, se possível.
- [ ] Registrar no `README.md` o comando exato para reproduzir o ambiente.

**Critérios de conclusão:**

- [ ] `pip install -r requirements.txt` executa sem erros.
- [ ] Um script simples importa todas as dependências principais com sucesso.
- [ ] As instruções de configuração estão atualizadas no `README.md`.

**Arquivos/artefatos:** `requirements.txt`, `README.md`.

---

## Issue 2 — Obter, validar e documentar a base de dados

> **Entrega da semana:** pré-requisito.

**Descrição:**
Disponibilizar os arquivos `train.csv` e `test.csv` em `data/raw/`, validar sua estrutura e documentar origem, licença e forma de obtenção em `data/README.md`. A coluna `categoria` já está presente, então não há pendência sobre a categoria do produto. Como os arquivos não são versionados por padrão, a documentação precisa explicar como obtê-los.

**Tarefas:**

- [ ] Armazenar `train.csv` e `test.csv` em `data/raw/` sem modificações.
- [ ] Documentar em `data/README.md`: origem, licença, forma de obtenção e estrutura das colunas.
- [ ] Confirmar a estrutura: `categoria`, `text`, `rating` e as 58 features do artigo.
- [ ] Registrar que os splits são os oficiais do artigo (41.172 + 10.293) e que as classes estão balanceadas.
- [ ] Registrar que as 58 features **não** serão usadas no escopo inicial (baseline TF-IDF).
- [ ] Confirmar que os CSVs não serão versionados no Git (já cobertos pelo `.gitignore`).

**Critérios de conclusão:**

- [ ] Base disponível localmente em `data/raw/`.
- [ ] `data/README.md` preenchido com origem, licença e instruções de obtenção.
- [ ] Estrutura dos CSVs validada e registrada na documentação.

**Arquivos/artefatos:** `data/raw/`, `data/README.md`.

---

## Issue 3 — Auditoria e análise exploratória dos textos

> **Entrega da semana:** núcleo do pré-processamento.

**Descrição:**
Investigar a qualidade dos textos antes de definir a normalização. O objetivo é decidir com base em evidências o que precisa ser tratado e registrar os problemas encontrados. A coluna `text` está em estado bruto, sem normalização.

**Tarefas:**

- [ ] Criar notebook em `notebooks/` com a análise exploratória.
- [ ] Verificar textos vazios (1 em cada split) e duplicatas por `text`.
- [ ] Confirmar o balanceamento da distribuição de `rating` e a distribuição por `categoria`.
- [ ] Analisar o comprimento dos textos e identificar casos extremos (muito curtos e muito longos).
- [ ] Verificar presença de HTML, URLs, emojis, emoticons e caracteres repetidos.
- [ ] Quantificar a inconsistência de acentos e abreviações (ex.: `não` vs `nao`, `vc`, `pq`, `eh`).
- [ ] Registrar exemplos reais de antes e depois das decisões de normalização.
- [ ] Fazer uma checagem rápida das 58 features: ausência de nulos e coerência com `rating` e `categoria`.

**Critérios de conclusão:**

- [ ] Notebook executável e versionado em `notebooks/`.
- [ ] Resumo com os problemas encontrados e a decisão sobre o que normalizar.
- [ ] Quantidade de vazios, duplicatas e distribuições documentadas.

**Arquivos/artefatos:** `notebooks/auditoria_dados.ipynb`.

---

## Issue 4 — Normalização de texto

> **Entrega da semana:** núcleo do pré-processamento.

**Descrição:**
Implementar o módulo de normalização dos textos conforme as decisões da auditoria. A normalização é o primeiro passo da pipeline antes do encoding e da vetorização. O escopo é leve, pois os textos já estão limpos de HTML e URLs na maioria dos casos.

**Tarefas:**

- [ ] Criar `src/preprocessing/normalization.py` com função pura `normalize(texto)`.
- [ ] Aplicar conversão para minúsculas e remoção de espaços extras.
- [ ] Tratar acentos de forma parametrizável (`strip_accent`), unificando casos como `não` e `nao`.
- [ ] Tratar pontuação, números e caracteres repetidos conforme decisão da equipe.
- [ ] Definir e implementar a expansão de abreviações comuns (`vc`, `pq`, `eh`, `q`, `tá`), se adotada.
- [ ] Tratar os textos vazios: remover as linhas ou preenchê-las, conforme decisão da equipe.
- [ ] Criar testes unitários em `tests/test_normalization.py` com exemplos reais da base.

**Critérios de conclusão:**

- [ ] Função `normalize` documentada e coberta por testes.
- [ ] Exemplos de antes e depois salvos no notebook da auditoria.
- [ ] Decisões de normalização registradas no documento de diferenças (Issue 11).

**Arquivos/artefatos:** `src/preprocessing/normalization.py`, `tests/test_normalization.py`.

---

## Issue 5 — Label encoding do rating

> **Entrega da semana:** núcleo do pré-processamento.

**Descrição:**
Converter o `rating` (1 a 5) em rótulos numéricos adequados para a modelagem, mantendo um mapeamento explícito e reversível. As classes já estão balanceadas nos CSVs.

**Tarefas:**

- [ ] Criar `src/preprocessing/encoding.py` com funções de codificação e decodificação.
- [ ] Mapear as classes de rating de forma explícita e documentada.
- [ ] Garantir a reversibilidade (`encode` seguido de `decode` retorna o valor original).
- [ ] Verificar se a coluna `categoria` também precisará de encoding em etapas futuras (RQ4).

**Critérios de conclusão:**

- [ ] Mapeamento documentado no código e no README ou no documento de decisões.
- [ ] Testes garantindo ida e volta corretas em `tests/test_encoding.py`.
- [ ] Distribuição das classes codificadas conferida com a distribuição original.

**Arquivos/artefatos:** `src/preprocessing/encoding.py`, `tests/test_encoding.py`.

---

## Issue 6 — Vetorização TF-IDF (embedding)

> **Entrega da semana:** núcleo do pré-processamento.

**Descrição:**
Gerar a versão embedada da base com TF-IDF a partir da coluna `text` normalizada. As 58 features do CSV **não** entram nesta etapa. O vetorizador deve ser ajustado apenas no conjunto de treino e reaproveitado no teste e na inferência, evitando vazamento de dados.

**Tarefas:**

- [ ] Criar `src/preprocessing/embedding.py` com a função de construção do `TfidfVectorizer`.
- [ ] Definir parâmetros iniciais: `lowercase`, `strip_accents`, `ngram_range`, `min_df`, `max_df` e `sublinear_tf`.
- [ ] Ajustar (`fit`) o vetorizador apenas em `train.csv` e transformar `test.csv`.
- [ ] Salvar a matriz TF-IDF e o vetorizador treinado em `data/processed/`.
- [ ] Registrar a dimensão do vocabulário e a esparsidade da matriz.
- [ ] Criar teste garantindo que o vetorizador pode ser reutilizado para transformar novos textos.

**Critérios de conclusão:**

- [ ] Matriz TF-IDF gerada e salva como versão de embedding da base.
- [ ] Vetorizador persistido e recarregável.
- [ ] Testes cobrindo reutilização e formato da saída.

**Arquivos/artefatos:** `src/preprocessing/embedding.py`, `tests/test_embedding.py`, `data/processed/`.

---

## Issue 7 — Baseline com Regressão Logística

> **Entrega da semana:** extra — Regressão Logística.

**Descrição:**
Treinar o primeiro modelo da réplica usando a pipeline completa: normalização, label encoding, TF-IDF e Regressão Logística. O objetivo é obter um resultado de referência (baseline) para comparar com os experimentos futuros e com o artigo.

**Tarefas:**

- [ ] Usar os splits oficiais do artigo: `train.csv` para treino e `test.csv` para teste.
- [ ] Se necessário, separar uma parte do treino para validação e ajuste de hiperparâmetros, sem tocar no teste.
- [ ] Treinar a Regressão Logística sobre a matriz TF-IDF do treino.
- [ ] Calcular métricas: acurácia, F1 macro, MAE e RMSE.
- [ ] Gerar a matriz de confusão e salvar em `results/figures/`.
- [ ] Salvar métricas e parâmetros em `results/metrics/`.
- [ ] Registrar o desempenho de um baseline trivial (classe majoritária) para referência.

**Critérios de conclusão:**

- [ ] Pipeline executa fim a fim sem erros e com seed fixa.
- [ ] Métricas salvas em `results/metrics/` e matriz de confusão em `results/figures/`.
- [ ] Resultados do baseline documentados com a configuração utilizada.

**Arquivos/artefatos:** `src/models/`, `src/evaluation/`, `results/`.

---

## Issue 8 — Pipeline reproduzível fim a fim

**Descrição:**
Criar um ponto de entrada único que executa as quatro etapas do professor sobre os CSVs e permite reproduzir o baseline com um único comando.

**Tarefas:**

- [ ] Criar script na raiz (ex.: `run_baseline.py`), seguindo o padrão do repositório de referência (`run-rq1.py` etc.).
- [ ] Parametrizar caminhos, seed e tamanho da amostra via argumentos de linha de comando.
- [ ] Permitir execução rápida com amostra reduzida para testes.
- [ ] Padronizar os artefatos de saída e seus nomes.
- [ ] Documentar o comando de execução no `README.md`.

**Critérios de conclusão:**

- [ ] Um único comando executa normalização, encoding, embedding e modelagem.
- [ ] Execução com amostra pequena funciona em poucos segundos.
- [ ] `README.md` contém o comando e a descrição das saídas.

**Arquivos/artefatos:** `run_baseline.py`, `README.md`.

---

## Issue 9 — Comparar baseline com e sem normalização

**Descrição:**
Executar o baseline duas vezes, com e sem normalização de texto, para medir o impacto da etapa e justificar as decisões com evidências.

**Tarefas:**

- [ ] Rodar o baseline com a base normalizada.
- [ ] Rodar o baseline com a base apenas com o tratamento padrão do TF-IDF.
- [ ] Comparar as métricas em uma tabela única.
- [ ] Registrar a decisão final sobre quais normalizações manter.

**Critérios de conclusão:**

- [ ] Tabela comparativa salva em `results/metrics/`.
- [ ] Decisão sobre a normalização registrada no documento de diferenças.
- [ ] Diferenças observadas discutidas em texto.

**Arquivos/artefatos:** `results/metrics/`, documento de diferenças.

---

## Issue 10 — Testes automatizados

**Descrição:**

**Tarefas:**

- [ ] Configurar `pytest` e a pasta `tests/`.
- [ ] Testar a normalização com casos reais da base.
- [ ] Testar ida e volta do label encoding.
- [ ] Testar a reutilização do vetorizador TF-IDF.
- [ ] Testar o cálculo das métricas com valores conhecidos.
- [ ] Testar a reprodutibilidade com seed fixa.

**Critérios de conclusão:**

- [ ] `pytest` executa todos os testes sem falhas.
- [ ] Cobertura mínima das funções críticas de `src/`.
- [ ] Comando de execução documentado no `README.md`.

**Arquivos/artefatos:** `tests/`, `README.md`.

---

## Issue 11 — Testar SVM com as 58 features textuais (RQ1)

> **TAREFA 11 no backlog; issue #22 no GitHub.**

**Descrição:**
Replicar a avaliação do SVM na RQ1 do artigo com as 58 features textuais. O artigo reporta SVM com MAE 1,0431 ± 0,0070, RMSE 1,5085 ± 0,0118 e AUC 0,7304 ± 0,0046 (Tabela 3). A Regressão Logística já está coberta pela issue #7 com TF-IDF; esta issue cobre o SVM no protocolo do artigo e cria o harness compartilhado para as TAREFAS 12–14.

**Protocolo:** 5 folds sobre `train.csv` + `test.csv`, estratificados por `categoria` + `rating` com `shuffle=False` como no código original; `RandomizedSearchCV` com `n_iter` configurável otimizando RMSE; métricas MAE, RMSE, F1 macro, acurácia e AUC por fold; média, desvio-padrão e IC de 95%; holdout `train.csv` → `test.csv` como leitura complementar. Usar as 58 features e manter todas as linhas, inclusive as de texto vazio.

**Tarefas:**

- [ ] Criar `src/models/article_protocol.py` e `scripts/train_article_model.py` (harness compartilhado).
- [ ] Implementar `src/models/svm.py` com `SVC` e o grid do artigo (`C`, `kernel`, `gamma`).
- [ ] Executar a busca e salvar métricas por fold e agregadas em `results/metrics/svm_rq1.json` e `svm_rq1_folds.csv`.
- [ ] Salvar a matriz de confusão em `results/figures/confusion_matrix_svm.png`.
- [ ] Comparar SVM/TF-IDF com o baseline LR (`baseline_logreg.json`).
- [ ] Adicionar testes e documentar a execução no `README.md`.

**Critérios de conclusão:**

- [ ] Execução completa com 5 folds e IC de 95%.
- [ ] Resultados comparados com a linha SVM da Tabela 3.
- [ ] Comparação SVM/TF-IDF com o baseline registrada.
- [ ] Testes passam e documentação atualizada.

**Arquivos/artefatos:** `src/models/article_protocol.py`, `src/models/svm.py`, `scripts/train_article_model.py`, `results/metrics/`, `results/figures/`, `tests/`.

---

## Issue 12 — Testar Random Forest com as 58 features textuais (RQ1)

> **TAREFA 12 no backlog; issue #23 no GitHub.**

**Descrição:**
Replicar a avaliação do Random Forest na RQ1 do artigo com as 58 features textuais. O artigo reporta RF com MAE 0,9717 ± 0,0077, RMSE 1,4001 ± 0,0087 e AUC 0,7367 ± 0,0051 (Tabela 3). Reutilizar o harness e o protocolo da TAREFA 11.

**Tarefas:**

- [ ] Implementar `src/models/random_forest.py` com `RandomForestClassifier` e o grid do artigo (`n_estimators`, `max_depth`, `min_samples_split`, `min_samples_leaf`, `max_features`, `class_weight`, `max_leaf_nodes`, `min_impurity_decrease`).
- [ ] Fixar `random_state=42` e registrar a diferença em relação ao script original, que usa `None`.
- [ ] Executar a busca com 5 folds e salvar `random_forest_rq1.json` e `random_forest_rq1_folds.csv`.
- [ ] Salvar a matriz de confusão em `results/figures/confusion_matrix_random_forest.png`.
- [ ] Comparar RF/TF-IDF com o baseline LR.
- [ ] Adicionar testes e documentar a execução no `README.md`.

**Critérios de conclusão:**

- [ ] Execução completa com 5 folds e IC de 95%.
- [ ] Resultados comparados com a linha Random Forest da Tabela 3.
- [ ] Comparação com TF-IDF registrada.
- [ ] Testes passam e documentação atualizada.

**Arquivos/artefatos:** `src/models/random_forest.py`, `scripts/train_article_model.py`, `results/metrics/`, `results/figures/`, `tests/`.

---

## Issue 13 — Testar Gradient Boosting com as 58 features textuais (RQ1)

> **TAREFA 13 no backlog; issue #24 no GitHub.**

**Descrição:**
Replicar a avaliação do Gradient Boosting Trees na RQ1 do artigo com as 58 features textuais. O artigo reporta GBT com MAE 0,9612 ± 0,0061, RMSE 1,3727 ± 0,0051 e AUC 0,7318 ± 0,0058 (Tabela 3). Reutilizar o harness e o protocolo da TAREFA 11.

**Tarefas:**

- [ ] Implementar `src/models/gradient_boosting.py` com `GradientBoostingClassifier` e o grid do artigo (`n_estimators`, `learning_rate`, `max_depth`, `min_samples_split`, `min_samples_leaf`, `max_features`).
- [ ] Executar a busca com 5 folds e salvar `gradient_boosting_rq1.json` e `gradient_boosting_rq1_folds.csv`.
- [ ] Salvar a matriz de confusão em `results/figures/confusion_matrix_gradient_boosting.png`.
- [ ] Comparar GBT/TF-IDF com o baseline LR.
- [ ] Adicionar testes e documentar a execução no `README.md`.

**Critérios de conclusão:**

- [ ] Execução completa com 5 folds e IC de 95%.
- [ ] Resultados comparados com a linha Gradient Boosting da Tabela 3.
- [ ] Comparação com TF-IDF registrada.
- [ ] Testes passam e documentação atualizada.

**Arquivos/artefatos:** `src/models/gradient_boosting.py`, `scripts/train_article_model.py`, `results/metrics/`, `results/figures/`, `tests/`.

---

## Issue 14 — Testar XGBoost com as 58 features textuais (RQ1)

> **TAREFA 14 no backlog; issue #25 no GitHub.**

**Descrição:**
Replicar a avaliação do XGBoost na RQ1 do artigo com as 58 features textuais. O artigo reporta XGB com MAE 0,9499 ± 0,0047, RMSE 1,3721 ± 0,0055 e AUC 0,7390 ± 0,0046 (Tabela 3); foi o melhor modelo e o escolhido para as etapas seguintes. Reutilizar o harness e o protocolo da TAREFA 11.

**Tarefas:**

- [ ] Adicionar `xgboost` ao `requirements.txt` com a versão utilizada.
- [ ] Implementar `src/models/xgboost.py` com `XGBClassifier` e o grid do artigo (`n_estimators`, `learning_rate`, `max_depth`, `min_child_weight`, `gamma`, `subsample`, `colsample_bytree`, `reg_alpha`, `reg_lambda`).
- [ ] Fixar `random_state=42` e `n_jobs=-1`; converter as predições para a escala 1..5 e registrar a diferença em relação ao código original, que usa labels 0..4.
- [ ] Executar a busca com 5 folds e salvar `xgboost_rq1.json` e `xgboost_rq1_folds.csv`.
- [ ] Salvar a matriz de confusão em `results/figures/confusion_matrix_xgboost.png`.
- [ ] Comparar XGB/TF-IDF com o baseline LR.
- [ ] Adicionar testes e documentar a execução no `README.md`.

**Critérios de conclusão:**

- [ ] `pip install -r requirements.txt` instala o XGBoost sem erros.
- [ ] Execução completa com 5 folds e IC de 95%.
- [ ] Resultados comparados com a linha XGBoost da Tabela 3.
- [ ] Comparação com TF-IDF registrada.
- [ ] Testes passam e documentação atualizada.

**Arquivos/artefatos:** `src/models/xgboost.py`, `scripts/train_article_model.py`, `requirements.txt`, `results/metrics/`, `results/figures/`, `tests/`.

---

## Issue 15 — Documentar decisões e diferenças em relação ao artigo

> **TAREFA 15 no backlog; issue #11 no GitHub. Última tarefa do backlog.**

**Descrição:**
Manter um registro contínuo das decisões metodológicas e das diferenças entre esta réplica e o artigo original. Essa issue é atualizada ao longo de todo o projeto, não apenas no final. Depende das TAREFAS 11–14, que cobrem a comparação de SVM, Random Forest, Gradient Boosting e XGBoost na RQ1. A Regressão Logística já foi coberta pela issue #7 com TF-IDF.

**Tarefas:**

- [ ] Criar seção ou arquivo de diferenças (ex.: `DIFFERENCES.md`).
- [ ] Registrar que a réplica usa os CSVs pré-processados do repositório original (splits oficiais e classes balanceadas).
- [ ] Registrar que o escopo inicial usa **TF-IDF** em vez das 58 features textuais do artigo.
- [ ] Registrar diferenças de pré-processamento em relação ao artigo.
- [ ] Registrar versões de bibliotecas e ambiente utilizados.
- [ ] Registrar as métricas obtidas e comparar com as do artigo, quando disponíveis.
- [ ] Anotar limitações encontradas.
- [ ] Consolidar a tabela da RQ1 com MAE, RMSE e AUC (média ± desvio-padrão e IC de 95%) para SVM, Random Forest, Gradient Boosting e XGBoost.
- [ ] Incluir a linha da Regressão Logística da Tabela 3 do artigo como referência e explicar que a LR não foi reexecutada com as 58 features nesta rodada; a LR da réplica usa TF-IDF (issue #7).
- [ ] Consolidar a comparação complementar entre as 58 features e o TF-IDF para cada modelo, incluindo o baseline LR + TF-IDF.
- [ ] Registrar as diferenças de protocolo em relação ao código original: validação cruzada sobre `train.csv` + `test.csv` versus holdout, AUC por predições binárias versus scores, labels 0..4 no XGB, `shuffle` dos folds, `random_state` do Random Forest e `n_iter` utilizado.
- [ ] Registrar que, no protocolo com as 58 features, as linhas com `text` vazio não foram removidas, ao contrário do baseline TF-IDF.

**Critérios de conclusão:**

- [ ] Documento de diferenças criado e versionado.
- [ ] Primeira comparação entre o baseline e os resultados do artigo registrada.
- [ ] Tabela da RQ1 com os quatro modelos e a referência da LR do artigo preenchida.
- [ ] Tabela comparativa TF-IDF versus 58 features preenchida.
- [ ] Diferenças de protocolo e limitações documentadas.
- [ ] Documento atualizado a cada experimento concluído.

**Arquivos/artefatos:** `DIFFERENCES.md` (ou seção no `README.md`), `results/metrics/`.

---

## Próximos passos

A comparação da RQ1 passou a fazer parte do backlog nas TAREFAS 11–14. Após a conclusão dessas issues, a réplica pode avançar para:

- grupos de features textuais e estudo de ablação (RQ2);
- seleção de features com RFE (RQ3);
- avaliação por categoria de produto (RQ4).

Como as 58 features já estão presentes nos CSVs, as etapas RQ2 e RQ3 podem reutilizá-las diretamente, sem refazer a extração de features. Essas etapas devem gerar novas issues, seguindo o mesmo formato deste documento.


---

## Issue 16 — Organizar o pipeline de treino e avaliação com TF-IDF

> **TAREFA 16 no backlog; issue #32 no GitHub.**

**Descrição:**
Padronizar o pipeline de execução e validação cruzada para modelos treinados sobre a representação TF-IDF gerada em `data/processed/` (`tfidf_train.npz` e `tfidf_test.npz`). A padronização atende à recomendação do professor de garantir um protocolo uniforme para todos os modelos com 5-fold CV estratificado e otimização por F1-macro.

**Tarefas:**

- [ ] Criar o módulo `src/models/tfidf_protocol.py` com carregamento automático das matrizes esparsas `.npz` e rótulos `.npy`.
- [ ] Implementar a validação cruzada com `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` estratificada pelo rótulo do rating no conjunto de treino.
- [ ] Integrar busca de hiperparâmetros via `RandomizedSearchCV` com métrica alvo `scoring="f1_macro"`.
- [ ] Implementar o refit automático do melhor modelo no treino completo e avaliação no split de teste oficial (`tfidf_test.npz`).
- [ ] Implementar o script CLI `scripts/train_tfidf_model.py` com suporte a `--model {xgboost,svm,random_forest,gradient_boosting}`, `--n-iter`, `--n-jobs` e `--seed`.
- [ ] Adicionar testes automatizados em `tests/` para o protocolo com amostra sintética/pequena.

**Critérios de conclusão:**

- [ ] `src/models/tfidf_protocol.py` e `scripts/train_tfidf_model.py` implementados e sem erros.
- [ ] Execução de teste passa pelo pipeline e gera saídas estruturadas.
- [ ] Testes unitários cobrindo o fluxo de carregamento e treino passando no pytest.

**Arquivos/artefatos:** `src/models/tfidf_protocol.py`, `scripts/train_tfidf_model.py`, `tests/test_tfidf_protocol.py`.

---

## Issue 17 — Implementar métricas de classificação e tolerância ordinal

> **TAREFA 17 no backlog; issue #33 no GitHub.**

**Descrição:**
Expandir o módulo de avaliação (`src/evaluation/metrics.py`) para contemplar a visão de classificação multiclasse requerida pelo professor para o problema de prever estrelas de avaliações (1 a 5), complementando as métricas de regressão (MAE, RMSE).

**Tarefas:**

- [ ] Implementar `compute_classification_metrics` em `src/evaluation/metrics.py` calculando:
  - Acurácia exata (`accuracy`).
  - F1-Score Macro (`f1_macro`) e F1-Score Ponderado (`f1_weighted`).
  - Precisão e Revocação macro (`precision_macro`, `recall_macro`).
  - Relatório detalhado por classe (métricas individuais para estrelas 1, 2, 3, 4 e 5).
- [ ] Implementar a métrica de Acurácia Adjacente com tolerância de 1 estrela (`compute_adjacent_accuracy` com tolerância de 1 estrela: $\text{Acc}_{\pm 1} = P(|y_{\text{real}} - y_{\text{pred}}| \le 1)$).
- [ ] Atualizar `src/evaluation/plots.py` para gerar a matriz de confusão 5x5 com mapa de calor (valores brutos e percentuais normalizados por recall).
- [ ] Manter MAE, RMSE e AUC binarizada calculados em conjunto como métricas de diagnóstico e comparabilidade com o artigo.
- [ ] Escrever testes unitários em `tests/test_metrics.py` validando os limites teóricos de todas as novas métricas.

**Critérios de conclusão:**

- [ ] Novas métricas calculadas corretamente e com tolerância numérica verificada.
- [ ] Testes em `tests/test_metrics.py` passando com 100% de sucesso.
- [ ] Matriz de confusão salva em formato legível e visualmente claro.

**Arquivos/artefatos:** `src/evaluation/metrics.py`, `src/evaluation/plots.py`, `tests/test_metrics.py`.

---

## Issue 18 — Treinar modelo XGBoost com TF-IDF no Google Colab

> **TAREFA 18 no backlog; issue #34 no GitHub.**

**Descrição:**
Treinar o modelo XGBoost (`XGBClassifier`) sobre a matriz TF-IDF completa utilizando o pipeline padronizado e um notebook dedicado do Google Colab. O XGBoost foi o modelo campeão da RQ1 no artigo original e é o foco principal da comparação científica (XGBoost 58 features vs. XGBoost TF-IDF).

**Tarefas:**

- [ ] Criar o notebook `notebooks/xgboost_tfidf_colab.ipynb` com instalação de dependências, checagem de GPU/CPU e carregamento dos dados TF-IDF.
- [ ] Configurar grid de hiperparâmetros para `XGBClassifier` adequado para texto esparso (`n_estimators`, `max_depth`, `learning_rate`, `subsample`, `colsample_bytree`, `reg_alpha`, `reg_lambda`, `tree_method="hist"`).
- [ ] Executar 5-fold CV com sintonia no treino e refit no teste oficial no Google Colab.
- [ ] Exportar `results/metrics/xgboost_tfidf.json`, `results/metrics/xgboost_tfidf_folds.csv` e `results/figures/confusion_matrix_xgboost_tfidf.png`.
- [ ] Calcular comparação direta contra a linha XGBoost da Tabela 3 do artigo (MAE, RMSE, AUC) e reportar as métricas de classificação (Acurácia, F1-macro, $\text{Acc}_{\pm 1}$).

**Critérios de conclusão:**

- [ ] Treinamento completo concluído no Colab e artefatos gerados.
- [ ] Arquivos de resultados versionados em `results/`.
- [ ] Comparação com a Tabela 3 do artigo registrada e documentada.

**Arquivos/artefatos:** `notebooks/xgboost_tfidf_colab.ipynb`, `results/metrics/xgboost_tfidf.json`, `results/metrics/xgboost_tfidf_folds.csv`, `results/figures/confusion_matrix_xgboost_tfidf.png`.

---

## Issue 19 — Treinar modelo SVM com TF-IDF no Google Colab

> **TAREFA 19 no backlog; issue #35 no GitHub.**

**Descrição:**
Executar o treinamento do modelo SVM sobre a base TF-IDF completa utilizando o mesmo protocolo padronizado de 5-fold CV no Google Colab. Utilizar `LinearSVC` para garantir execução rápida (poucos minutos) com sintonia de regularização ($C$), assegurando comparabilidade metodológica justa com os demais modelos.

**Tarefas:**

- [ ] Criar o notebook `notebooks/svm_tfidf_colab.ipynb`.
- [ ] Configurar o modelo `LinearSVC` com grid de busca sobre $C$ e regularização L2.
- [ ] Executar 5-fold CV com sintonia no treino e refit no teste oficial no Google Colab.
- [ ] Exportar `results/metrics/svm_tfidf.json`, `results/metrics/svm_tfidf_folds.csv` e `results/figures/confusion_matrix_svm_tfidf.png`.
- [ ] Avaliar desempenho de classificação (Acurácia, F1-macro, $\text{Acc}_{\pm 1}$) e comparar com o baseline de Regressão Logística.

**Critérios de conclusão:**

- [ ] Treinamento do SVM com validação cruzada concluído no Colab.
- [ ] Artefatos de métricas e matriz de confusão versionados em `results/`.
- [ ] Comparação justa com o baseline registrada.

**Arquivos/artefatos:** `notebooks/svm_tfidf_colab.ipynb`, `results/metrics/svm_tfidf.json`, `results/metrics/svm_tfidf_folds.csv`, `results/figures/confusion_matrix_svm_tfidf.png`.

---

## Issue 20 — Treinar modelo Random Forest com TF-IDF no Google Colab

> **TAREFA 20 no backlog; issue #36 no GitHub.**

**Descrição:**
Treinar o modelo Random Forest (`RandomForestClassifier`) sobre a matriz TF-IDF completa no Google Colab. A issue contempla salvaguardas explícitas de profundidade e número de atributos por divisão para prevenir esgotamento de memória RAM (OOM) no ambiente Colab diante das 28.500 dimensões do TF-IDF.

**Tarefas:**

- [ ] Criar o notebook `notebooks/random_forest_tfidf_colab.ipynb`.
- [ ] Definir grid de hiperparâmetros com restrições de árvore (`n_estimators`, `max_depth` limitado, `max_features="sqrt"`, `min_samples_split`, `n_jobs=-1`).
- [ ] Executar 5-fold CV com sintonia no treino e refit no teste oficial no Google Colab.
- [ ] Exportar `results/metrics/random_forest_tfidf.json`, `results/metrics/random_forest_tfidf_folds.csv` e `results/figures/confusion_matrix_random_forest_tfidf.png`.
- [ ] Avaliar métricas de classificação e tempo de processamento.

**Critérios de conclusão:**

- [ ] Execução no Colab sem travamento ou estouro de memória (OOM).
- [ ] Artefatos gerados e versionados em `results/`.
- [ ] Métricas salvas e comparadas com baseline.

**Arquivos/artefatos:** `notebooks/random_forest_tfidf_colab.ipynb`, `results/metrics/random_forest_tfidf.json`, `results/metrics/random_forest_tfidf_folds.csv`, `results/figures/confusion_matrix_random_forest_tfidf.png`.

---

## Issue 21 — Treinar modelo Gradient Boosting com TF-IDF no Google Colab

> **TAREFA 21 no backlog; issue #37 no GitHub.**

**Descrição:**
Treinar o modelo Gradient Boosting sobre a matriz TF-IDF completa no Google Colab, utilizando otimização por histograma (`HistGradientBoostingClassifier` ou restrições de profundidade e subsample) para viabilizar o processamento de 28.500 termos sem travamento da sessão.

**Tarefas:**

- [ ] Criar o notebook `notebooks/gradient_boosting_tfidf_colab.ipynb`.
- [ ] Configurar estimador com suporte eficiente a dados de alta dimensão (`learning_rate`, `max_iter`/`n_estimators`, `max_depth`, `subsample`).
- [ ] Executar 5-fold CV com sintonia no treino e refit no teste oficial no Google Colab.
- [ ] Exportar `results/metrics/gradient_boosting_tfidf.json`, `results/metrics/gradient_boosting_tfidf_folds.csv` e `results/figures/confusion_matrix_gradient_boosting_tfidf.png`.
- [ ] Avaliar métricas de classificação e documentar comportamento computacional.

**Critérios de conclusão:**

- [ ] Treinamento concluído com sucesso no Colab dentro dos limites de tempo e memória.
- [ ] Artefatos versionados em `results/`.
- [ ] Métricas de classificação e regressão consolidadas.

**Arquivos/artefatos:** `notebooks/gradient_boosting_tfidf_colab.ipynb`, `results/metrics/gradient_boosting_tfidf.json`, `results/metrics/gradient_boosting_tfidf_folds.csv`, `results/figures/confusion_matrix_gradient_boosting_tfidf.png`.

---

## Issue 22 — Consolidar resultados e preparar análise para a apresentação final

> **TAREFA 22 no backlog; issue #38 no GitHub.**

**Descrição:**
Consolidar todas as métricas dos modelos treinados com TF-IDF, atualizar a documentação em `docs/diferencas.md` e gerar as tabelas e gráficos comparativos prontos para os slides da apresentação final do projeto.

**Tarefas:**

- [ ] Criar tabela comparativa da Tabela 3 do Artigo vs. XGBoost TF-IDF (MAE, RMSE, AUC).
- [ ] Criar tabela comparativa de Classificação entre todos os modelos (Acurácia, F1-macro, $\text{Acc}_{\pm 1}$).
- [ ] Consolidar os gráficos das matrizes de confusão lado a lado para exibição em slide.
- [ ] Documentar em `docs/diferencas.md` a discussão analítica sobre o impacto de usar métricas de classificação vs. regressão e o tempo de treinamento.
- [ ] Preparar roteiro com os principais insights para a apresentação.

**Critérios de conclusão:**

- [ ] Tabelas comparativas completas e documentadas em `docs/diferencas.md`.
- [ ] Imagens e dados formatados para fácil inclusão nos slides.
- [ ] Documentação do repositório 100% atualizada.

**Arquivos/artefatos:** `docs/diferencas.md`, `results/metrics/`, `results/figures/`.

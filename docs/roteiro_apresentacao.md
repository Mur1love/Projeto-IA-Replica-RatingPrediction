# Roteiro da apresentação final — réplica de *Rating Prediction in Brazilian Portuguese Reviews*

Roteiro slide a slide com as mensagens-chave, os números prontos e o arquivo de cada
figura/tabela. Todos os números vêm dos artefatos versionados em `results/` e das tabelas
de consolidação (`results/metrics/consolidacao_*.md`); a análise completa está em
[`docs/diferencas.md`](diferencas.md) (seções indicadas em cada slide).

---

## Slide 1 — Título e contexto

- **Mensagem:** réplica do artigo *Rating Prediction in Brazilian Portuguese Reviews* (prever a nota 1–5 estrelas a partir do texto) com dois caminhos: o protocolo das **58 features manuais** do artigo e o **TF-IDF** que o artigo deixou como trabalho futuro.
- **O que mostrar:** título + os dois caminhos; base de 51.465 avaliações brasileiras (41.172 treino / 10.293 teste, 10 categorias).
- **Números:** 5 classes de nota; base já balanceada pelo *undersampling* do artigo (8.234/8.235 por nota no treino).

## Slide 2 — O que foi reproduzido e o que é extensão

- **Mensagem:** o SVM com as 58 features **reproduz o artigo** (Tabela 3); TF-IDF, métricas de classificação, SHAP, AG e encoders são **extensões** justificadas nos documentos.
- **O que mostrar:** tabela "Diferenças em relação ao artigo" resumida (`docs/diferencas.md`, seção 1).
- **Números:** SVM 58 features: MAE 1,0430 ± 0,0062 vs. artigo 1,0431 ± 0,0070 (RMSE idêntico; AUC difere só na 4ª casa: 0,7303 vs. 0,7304).

## Slide 3 — Protocolo padronizado (Tarefa 16) e métricas (Issue 33)

- **Mensagem:** um único protocolo para todos os modelos TF-IDF: 5-fold CV estratificado **só no treino** (F1 macro, seed 42), refit no treino completo e **uma única** avaliação no teste oficial (10.292 avaliações).
- **O que mostrar:** diagrama do protocolo; lista de métricas: acurácia, F1 macro, F1 weighted, **Acc±1** (tolerância ordinal), MAE, RMSE, AUC (4–5 estrelas), distâncias L1/L2, matriz 5×5.
- **Números:** 28.500 colunas TF-IDF (1–2-gramas, `min_df=5`, `max_df=0,95`, `sublinear_tf`); esparsidade 99,91%.

## Slide 4 — Resultado principal: classificação dos 5 modelos TF-IDF

- **Mensagem:** a **Regressão Logística linear vence em todas as métricas**; a ordinação é estável em acurácia, Acc±1, MAE e RMSE; todos ficam muito acima do azar.
- **O que mostrar:** `results/metrics/consolidacao_classificacao_tfidf.md` (seção 11.2).
- **Números:** LR 0,4898/0,4862/0,8702 (acurácia/F1/Acc±1); SVM 0,4868/0,4760/0,8593; GBT 0,4845/0,4816/0,8536; XGB 0,4763/0,4703/0,8519; RF 0,4489/0,4268/0,7978. Azar: acurácia 0,20; Acc±1 0,60; MAE 1,60.

## Slide 5 — Tabela 3 do artigo × XGBoost + TF-IDF

- **Mensagem:** com TF-IDF, o XGBoost fica **~0,21 estrela à frente do artigo** no MAE — evidência de que a representação (TF-IDF × 58 features) pesa mais que a escolha do algoritmo.
- **O que mostrar:** `results/metrics/consolidacao_tabela3_xgboost.md` (seção 11.1).
- **Números:** MAE 0,9499 ± 0,0047 → 0,7392 ± 0,0077; RMSE 1,3721 → 1,1480; AUC 0,7390 → 0,8088. **Ressalva obrigatória no slide:** protocolos diferentes (teste oficial único × CV com teste dentro; F1 × RMSE; 10 × 300 candidatos) — não é reprodução nem superação.

## Slide 6 — Matrizes de confusão lado a lado

- **Mensagem:** o erro típico é **de uma estrela**; as notas extremas são fáceis, as intermediárias são a dificuldade real; o RF empurra previsões para 5 estrelas.
- **O que mostrar:** `results/figures/confusion_matrices_lado_a_lado.png` (seção 11.3).
- **Números:** Acc±1 0,80–0,87 contra acurácias 0,45–0,49; F1 por classe (SVM): 1★ 0,588, 2★ 0,366, 3★ 0,348, 4★ 0,408, 5★ 0,670; RF prevê 3.332 avaliações como 5★ (2.059 reais); LR prevê 2.252.

## Slide 7 — Classificação vs. regressão: cada métrica responde a uma pergunta

- **Mensagem:** o artigo resume em MAE/RMSE + AUC; a réplica acrescenta acurácia/F1/**Acc±1**. As métricas contam a mesma história e **não mudam o ranking** — mudam a interpretação.
- **O que mostrar:** tabela do azar × modelos (seção 11.4): acurácia (acerto exato; azar 0,20), Acc±1 ("errou por quanto?" — leitura operacional; azar 0,60), MAE (erro médio; azar 1,60).
- **Números:** dummy majoritária: acurácia 0,19996, MAE 1,2002. F1 macro ≈ acurácia em todos (classes balanceadas). AUC do artigo olha só o extremo 4–5★ (por isso reordena pares vizinhos).

## Slide 8 — Tempo de treinamento: a representação também é decisão de custo

- **Mensagem:** **os tempos entre linhas não são comparáveis** (Colab 2 vCPU × local × `n_jobs` diferentes); a comparação controlada é a do AG (mesmo `--n-jobs`). E a representação muda o custo por ordens de magnitude.
- **O que mostrar:** `results/metrics/consolidacao_tempos_treinamento.md` (seção 11.4).
- **Números:** SVM 58 features: ≈ 7,6 h de busca × SVM linear TF-IDF: 155,6 s (busca exaustiva) — e o TF-IDF é melhor nas métricas; LR: 20,9 s (treino único) e é o melhor modelo; XGBoost TF-IDF: ≈ 4,8 h de busca (`n_jobs=2`); GBT ≈ 40 min; RF ≈ 44 min (Colab).

## Slide 9 — Por que NÃO aplicamos SMOTE

- **Mensagem:** o problema que o SMOTE resolve **não existe**: a base já vem balanceada (o artigo aplicou *undersampling* antes de distribuir os CSVs); e sintetizar vetores TF-IDF não representa texto real.
- **O que mostrar:** contagens do treino + as três evidências (seção 11.5).
- **Números (treino):** 1★ 8.234, 2★ 8.234, 3★ 8.235, 4★ 8.235, 5★ 8.234 → razão maior/menor ≈ 1,0001. Evidências: (1) dummy majoritária acerta 0,19996 ≈ 1/5; (2) F1 macro ≈ F1 weighted em todos os modelos que registram as duas (≤ 0,0001 de diferença; LR confirmada pela reexecução de verificação: 0,4850/0,4850); (3) todas as notas são aprendidas (F1 0,35–0,67) — a dificuldade das notas 2–4 é **semântica** (elogios e ressalvas na mesma avaliação), não de escassez. SMOTE interpolaría vetores de norma L2=1 com 99,91% de zeros e criaria "documentos" densos irreais; a alternativa idiomática (`class_weight="balanced"`) já foi testada no AG e empatou.

## Slide 10 — Algoritmo Genético vs. GridSearchCV (Tarefa 22)

- **Mensagem:** o AG (DEAP) entrega **qualidade equivalente ao grid com 58% menos tempo de busca**, mas **não supera uma busca aleatória do mesmo custo** — neste espaço plano, nem era para superar.
- **O que mostrar:** `results/figures/ga_vs_gridsearch_f1.png`, `ga_vs_gridsearch_cost.png`, `ga_convergence_tfidf.png` (seção 9).
- **Números:** LinearSVC + TF-IDF, mesmos 5 folds: CV F1 0,4814 (AG) × 0,4810 (grid); teste 0,4791 × 0,4760; 38 avaliações × 56; 95 s × 225 s. Busca aleatória (orçamento do AG): CV 0,4818, teste 0,4807. Convergência: geração 2 já atinge 0,4809.

## Slide 11 — Encoders para `categoria` (Tarefa 23)

- **Mensagem:** nenhuma codificação da categoria melhora o resultado além do ruído — o TF-IDF já captura o vocabulário de cada categoria; **`categoria` continua fora de `X`** no protocolo fiel ao artigo.
- **O que mostrar:** `results/metrics/category_encoder_tfidf.csv` (seção 10).
- **Números:** F1 macro no teste: TF-IDF puro 0,4760; +OneHot 0,4777; +Target 0,4761; +Ordinal 0,4757 (com `StandardScaler` no fold). Melhor Δ = +0,0017, abaixo do desvio entre folds (≈ 0,003). Todas escolheram `C=0,1`.

## Slide 12 — Interpretabilidade com SHAP (Tarefas 18, 19 e 25)

- **Mensagem:** quatro modelos (SVM linear, XGBoost, RF, GBT) contam **a mesma história**: negação (`nao`) e contraste (`mas`, `porem`) pesam tanto quanto os adjetivos; as notas extremas têm vocabulário próprio.
- **O que mostrar:** `results/figures/shap_svm_tfidf_global_bar.png` + `shap_xgboost_tfidf_global_bar.png` (e por classe, se houver tempo); seção 8/8.5.
- **Números:** global SVM: `nao` 0,049, `mas` 0,032, `bom` 0,022; global XGB: `nao` 0,235, `bom` 0,115, `mas` 0,101. Nota 3 liderada por `mas`/`porem` nos 4 modelos. **`bom` é o 1º da nota 1** (SVM 0,063; XGB 0,29) — leitura plausível: negação/contraste (`nao e bom`, `bom, mas...`), não verificada com sinal. Acentos faltam por causa do `strip_accents` do TF-IDF. |SHAP| mede peso, não sentido; escalas não comparáveis entre modelos.

## Slide 13 — Limitações e pendências

- **Mensagem:** resultados fortes no TF-IDF; a RQ1 com 58 features segue **incompleta** (só o SVM no protocolo completo).
- **O que mostrar:** lista curta (seção 7.6).
- **Números/texto:** duplicatas treino/teste (280 combinações, 351 ocorrências) podem inflar métricas; RF/XGB/GBT com 58 features em modo rápido/amostral; LR com 58 features pendente; comparativos sem teste estatístico; tempos de ambientes diferentes.

## Slide 14 — Conclusões

- **Mensagem:** (1) a réplica **reproduz o SVM do artigo** na Tabela 3; (2) **TF-IDF vence as 58 features** com folga (XGB: MAE −0,21) — a extensão "trabalho futuro" do artigo é a decisão certa; (3) **modelo linear simples é o melhor custo-benefício** (LR: 20,9 s e melhor acurácia); (4) o erro típico é **±1 estrela** e está nas notas intermediárias; (5) **SMOTE não se aplica** — classes já balanceadas e dificuldade semântica; (6) **AG = grid em qualidade, mais barato**, sem superar busca aleatória; (7) SHAP mostra **negação e contraste** como sinais centrais.
- **O que mostrar:** tabela-resumo `docs/diferencas.md`, seção 11.6.
- **Próximos passos:** completar a RQ1 (58 features nos demais modelos), Friedman/Nemenyi (PP1) e os per-por-categoria (PP2–PP4).

---

### Anexo — onde está cada artefato

| Artefato | Caminho |
| --- | --- |
| Tabela de classificação (5 modelos) | `results/metrics/consolidacao_classificacao_tfidf.{csv,md}` |
| Tabela 3 × XGBoost TF-IDF | `results/metrics/consolidacao_tabela3_xgboost.{csv,md}` |
| Tempos de treinamento | `results/metrics/consolidacao_tempos_treinamento.{csv,md}` |
| Matrizes de confusão lado a lado | `results/figures/confusion_matrices_lado_a_lado.png` |
| Acc±1 da LR (verificação) | `results/metrics/baseline_logreg_acc_adjacent.json` |
| AG × GridSearchCV | `results/metrics/ga_vs_gridsearch_tfidf.{json,csv}` + 3 figuras `ga_*.png` |
| Encoders de `categoria` | `results/metrics/category_encoder_tfidf.{csv,json}` |
| SHAP (figuras por modelo) | `results/figures/shap_{svm,xgboost,random_forest,gradient_boosting}_tfidf_*.png` |
| Regerar consolidação | `python scripts/consolidar_apresentacao.py` |

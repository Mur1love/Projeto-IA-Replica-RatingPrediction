# Diferenças em relação ao artigo e decisões da réplica

Este documento registra onde a réplica se afasta do artigo *Rating Prediction in Brazilian Portuguese Reviews* e por quê. Cada decisão deve apontar para uma evidência em `results/`. Novas diferenças devem ser acrescentadas à seção 1 conforme o projeto avança. A visão consolidada do projeto, com dados, features, arquitetura, resultados e reprodução, está em [`docs/documentacao.md`](documentacao.md).

## 1. Diferenças em relação ao artigo

| Tema | Artigo | Réplica (estado atual) | Observação |
| --- | --- | --- | --- |
| Representação do texto | 58 features manuais (POS, sintáticas, léxicas, concretude, estruturais, Twitter/X, miscelânea) | 58 features no protocolo da RQ1; **TF-IDF** (1–2-gramas) + Regressão Logística como baseline e comparação complementar | O artigo cita TF-IDF e Bag of Words apenas como *trabalho futuro* (Seção 5). O TF-IDF é um experimento próprio da réplica, não uma reprodução. |
| Normalização do texto | Não descreve nenhuma etapa de normalização | `normalize()` aplicada antes do TF-IDF | Avaliada na seção 2; decisão na seção 2.5. Não afeta o protocolo com as 58 features. |
| Métricas | MAE, RMSE e AUC | Pipeline TF-IDF padronizado (Tarefa 16): acurácia, F1 macro, F1 weighted, **Acc±1**, MAE, RMSE e AUC; protocolo das 58 features: MAE, RMSE, AUC, F1 macro e acurácia | Métricas de classificação e tolerância ordinal (Issue 33) aplicadas ao pipeline TF-IDF; a AUC do artigo também é registrada nos modelos TF-IDF. Discussão na seção 11.4. |
| Representação no SVM (RQ1) | 58 features manuais | SVM com as 58 features (seção 3) e, como comparação complementar, SVM sobre TF-IDF | O SVM com as 58 features é a reprodução do artigo; o SVM com TF-IDF é um experimento próprio. |
| Random Forest (RQ1) | 58 features, 5 folds, `n_iter=300`, `random_state=None` | Modelo e grid implementados; execução versionada é uma amostra de 5.000 linhas com 1 candidato e `random_state=42` | A execução completa do grid de 19.440 combinações **não** foi feita; os números não são comparáveis à Tabela 3. Seção 6. |
| Gradient Boosting (RQ1) | Grid de 2160 combinações, `n_iter=300` | Mesmo grid e protocolo; nesta etapa só o **modo rápido** foi executado (`--sample-n 2000`, `n_iter=5`) | Execução completa pendente; números não comparáveis. A versão com TF-IDF foi concluída na Issue 21 (seção 5.6). Seções 5.2 e 5.3. |
| XGBoost (RQ1) | 58 features, 5 folds, `n_iter=300` | Apenas modo rápido (`--sample-n 2000`, `n_iter=20`) | Execução completa interrompida por hardware; números não comparáveis. Seção 4. |
| Regressão Logística (RQ1) | LR com 58 features (linha da Tabela 3) | LR + **TF-IDF** no baseline; LR com 58 features não executada | A LR da réplica não é a LR do artigo e não deve ser comparada à Tabela 3. Seção 7.5. |
| TF-IDF × 58 features | Não existe no artigo (TF-IDF é trabalho futuro) | Comparação complementar para SVM (completa), RF e GBT (TF-IDF completo nas Issues 20 e 21; 58 features parcial) e XGB (modo rápido) | Experimento próprio; resultados indicativos, sem teste estatístico. Seção 7.3. |
| IC de 95% | IC calculado com a linha da média incluída (6 valores, 5 g.l.) | IC calculado só entre os 5 folds (5 valores, 4 g.l.) | O IC publicado é cerca de 24% mais estreito. Seção 3.3. |
| Duplicatas treino/teste | Não discutidas no artigo | 280 combinações (`categoria`, `text`, `rating`) aparecem nos dois splits (351 ocorrências) | Herdado do split oficial; mantido por fidelidade e pode inflar as métricas. Ver `data/README.md` e seção 7.4. |
| Interpretabilidade (SHAP) | Não consta no protocolo do artigo | SHAP com TF-IDF em amostra estratificada do teste oficial: `TreeExplainer` no Random Forest e no Gradient Boosting (seções 8.1–8.4), `TreeExplainer` no XGBoost e `LinearExplainer` no SVM linear (seção 8.5) | Extensão da réplica, pedida pela equipe; descreve os modelos, não é causal. Seção 8. |
| Busca de hiperparâmetros | `RandomizedSearchCV` (RMSE), 5 folds | Além do `RandomizedSearchCV`, comparação do **Algoritmo Genético (DEAP)** com o `GridSearchCV` no `LinearSVC` + TF-IDF, nos mesmos folds (F1 macro) | Extensão pedida pelo professor; não altera nenhum resultado das seções anteriores. Seção 9. |
| Uso da variável `categoria` | Não usa variáveis nominais no modelo | Experimento complementar combinando `categoria` à TF-IDF com OneHot, Ordinal e TargetEncoder (sempre com `LinearSVC`) | Nenhuma configuração supera o TF-IDF puro além do ruído; o protocolo do artigo (`categoria` fora de `X`) se mantém justificado. Seção 10. |
| Rebalanceamento (SMOTE) | *Undersampling* das classes majoritárias antes de distribuir a base | **SMOTE não aplicado**: o treino já é balanceado (8.234 avaliações nas notas 1, 2 e 5; 8.235 nas notas 3 e 4) e a sintetização de vetores TF-IDF esparsos não representa texto real | Justificativa empírica com evidências da base e dos resultados. Seção 11.5. |
| Status geral da RQ1 | Cinco modelos completos | Apenas o SVM com 58 features foi executado no protocolo completo do artigo | As demais linhas com 58 features são parciais; a RQ1 da réplica está **incompleta**. RF, XGBoost e GBT foram concluídos só no protocolo TF-IDF, complementar (seções 5.6 e 6.6). Seção 7. |

## 2. Normalização de texto: com e sem

### 2.1 Pergunta

A etapa de normalização (`src/preprocessing/normalization.py`) melhora o baseline TF-IDF + Regressão Logística? E, se houver efeito, quais de suas etapas contribuem?

### 2.2 Método

`scripts/compare_normalization.py` treina o mesmo modelo (TF-IDF com os parâmetros de `DEFAULT_PARAMS`, Regressão Logística com `C=1.0`, `seed=42`) em sete variantes que diferem **apenas** no pré-processamento do texto:

| Variante | O que faz |
| --- | --- |
| `sem_normalizacao` | Texto bruto. Só o tratamento padrão do `TfidfVectorizer` (`lowercase=True`, `strip_accents="unicode"`). **É a referência.** |
| `normalizacao_completa` | `normalize()` com os padrões do projeto (a usada no baseline atual). |
| `apenas_acentos` | Só remoção de acentos. |
| `apenas_repeticoes` | Só colapso de caracteres repetidos (`ameiii` → `ameii`). |
| `apenas_abreviacoes` | Só expansão de abreviações (`vc` → `você`). |
| `completa_sem_pontuacao` | Completa + pontuação trocada por espaço. |
| `completa_numero_token` | Completa + números trocados pelo token `NUM`. |

Cuidados para a comparação ser justa:

- **Mesmas linhas em todas as variantes.** Textos que ficam vazios após a normalização completa são removidos em todas, inclusive na bruta (41.171 linhas de treino e 10.292 de teste; 1 removida em cada, como no baseline).
- **Dois protocolos.** *Validação*: 80% do treino → 20% de validação (o split da Issue 7, que não toca no teste). *Teste*: treino completo → teste oficial. A decisão se apoia na validação; o teste só confirma.
- **Bootstrap pareado** (1.000 reamostragens, `seed=42`) no conjunto de avaliação: o mesmo sorteio de linhas é aplicado a todas as variantes, e o IC 95% da diferença em relação à referência indica se ela se distingue de zero. A coluna *Sig.* é "sim" quando o IC não contém zero. Os ICs completos estão nos arquivos `.json`.

### 2.3 Resultados

Δ = variante − `sem_normalizacao`. Para acurácia e F1, maior é melhor; para MAE e RMSE, menor é melhor.

**Validação (treino 80% = 32.936 → validação = 8.235)**: base da decisão.

| Variante | Acurácia | F1 macro | MAE | RMSE | Vocab. | Δ acurácia | Δ MAE | Sig. acc | Sig. MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `sem_normalizacao` | 0,4865 | 0,4830 | 0,7022 | 1,0914 | 23.330 | +0,0000 | +0,0000 | ref | ref |
| `normalizacao_completa` | 0,4866 | 0,4833 | 0,7001 | 1,0883 | 23.332 | +0,0001 | -0,0022 | não | não |
| `apenas_acentos` | 0,4865 | 0,4830 | 0,7022 | 1,0914 | 23.330 | +0,0000 | +0,0000 | não | não |
| `apenas_repeticoes` | 0,4860 | 0,4827 | 0,7013 | 1,0895 | 23.327 | -0,0005 | -0,0010 | não | não |
| `apenas_abreviacoes` | 0,4866 | 0,4832 | 0,6993 | 1,0865 | 23.335 | +0,0001 | -0,0029 | não | não |
| `completa_sem_pontuacao` | 0,4865 | 0,4831 | 0,7007 | 1,0891 | 23.332 | +0,0000 | -0,0016 | não | não |
| `completa_numero_token` | 0,4839 | 0,4804 | 0,7052 | 1,0948 | 23.304 | -0,0026 | +0,0029 | não | não |

**Teste oficial (treino = 41.171 → teste = 10.292)**: confirmação.

| Variante | Acurácia | F1 macro | MAE | RMSE | Vocab. | Δ acurácia | Δ MAE | Sig. acc | Sig. MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `sem_normalizacao` | 0,4903 | 0,4866 | 0,6824 | 1,0633 | 28.488 | +0,0000 | +0,0000 | ref | ref |
| `normalizacao_completa` | 0,4888 | 0,4851 | 0,6836 | 1,0639 | 28.500 | -0,0015 | +0,0013 | não | não |
| `apenas_acentos` | 0,4903 | 0,4866 | 0,6824 | 1,0633 | 28.488 | +0,0000 | +0,0000 | não | não |
| `apenas_repeticoes` | 0,4912 | 0,4875 | 0,6798 | 1,0602 | 28.487 | +0,0009 | -0,0025 | não | sim |
| `apenas_abreviacoes` | 0,4889 | 0,4854 | 0,6831 | 1,0627 | 28.501 | -0,0014 | +0,0007 | não | não |
| `completa_sem_pontuacao` | 0,4894 | 0,4857 | 0,6823 | 1,0623 | 28.500 | -0,0009 | -0,0001 | não | não |
| `completa_numero_token` | 0,4896 | 0,4857 | 0,6840 | 1,0661 | 28.450 | -0,0007 | +0,0017 | não | não |

Arquivos: `results/metrics/normalization_comparison_validation.{csv,json,md}` e `results/metrics/normalization_comparison.{csv,json,md}`.

### 2.4 Discussão

**A normalização não tem efeito mensurável neste baseline.** A maior diferença de acurácia em módulo é 0,0026 (validação) e 0,0015 (teste), e o IC 95% da diferença tem meia-largura de ≈0,002 a 0,003. Nenhuma diferença de acurácia ou F1 se distingue de zero em qualquer variante, em qualquer protocolo.

**O sinal da normalização completa muda de lado entre os protocolos** (Δ acurácia de +0,0001 na validação e −0,0015 no teste). Isso é o comportamento esperado de ruído, não de um efeito real.

**Variações desse tamanho também aparecem entre execuções do mesmo código.** O JSON versionado do baseline (`baseline_logreg.json`) registra acurácia de 0,4898 para a configuração equivalente à `normalizacao_completa`; reexecutada neste ambiente, a mesma configuração deu 0,4888. A causa não foi investigada (hipótese: diferenças numéricas do solver entre plataformas). O importante é que essa diferença, de ≈0,001, é do mesmo tamanho dos efeitos medidos acima. Por isso todas as variantes devem ser comparadas **na mesma execução**, como o script faz, e não contra números versionados em outra máquina.

**`apenas_acentos` é idêntico à referência**, em todas as métricas e no vocabulário (23.330 e 28.488 termos). A etapa altera 78,7% dos textos, mas o `TfidfVectorizer` já remove acentos internamente (`strip_accents="unicode"`), então ela é redundante.

**`completa_sem_pontuacao` não muda o vocabulário em relação à `normalizacao_completa`** (28.500 termos nos dois casos), apesar de alterar 91,9% dos textos. O `token_pattern` padrão do TF-IDF só reconhece sequências de 2+ caracteres alfanuméricos, então a pontuação já é ignorada. Além disso, a docstring de `normalize()` avisa que trocar pontuação por espaço desfaz emoticons.

**O único resultado "significativo" não se sustenta.** No teste, `apenas_repeticoes` reduz o MAE em 0,0025 com IC que exclui zero (e sem efeito significativo na acurácia). Na validação, a mesma variante dá ΔMAE = −0,0010 com IC que contém zero, e a acurácia cai 0,0005. Foram 12 comparações (6 variantes × acurácia e MAE) sem correção para múltiplos testes, o que torna esperado ≈0,6 falso positivo ao nível de 5%. Além disso, essa variante só se destacou ao olhar o teste, e a decisão não deve ser tomada nele. Tratamos como acaso.

**Por que o efeito é pequeno.** Provavelmente porque as etapas de fato tocam poucos textos: o colapso de repetições altera 7,8% dos textos de treino e a expansão de abreviações 3,9%; e o vocabulário muda menos de 0,1% (28.488 → 28.500 termos). Essa explicação é uma interpretação: não foi testada isoladamente.

**`completa_numero_token`** é a única variante com sinal consistentemente desfavorável: pior acurácia na validação (−0,0026, IC [−0,0058; +0,0007]) e sem ganho no teste. O IC contém zero, então também não é conclusivo, mas não há motivo para adotá-la.

### 2.5 Decisão

1. **Manter a normalização atual no baseline** (minúsculas, colapso de repetições, expansão de abreviações, espaços), sem alterar o código. Não há evidência de benefício nem de prejuízo; manter evita invalidar os resultados, notebooks e testes já versionados, e as etapas têm justificativa linguística. A escolha é por custo de mudança, **não por ganho medido**.
2. **Não ativar `strip_punctuation`**: não tem efeito sobre o TF-IDF e desfaz emoticons.
3. **Não ativar `number_token`**: sem benefício e com sinal desfavorável na validação.
4. **Considerar `strip_accent` redundante** com o TF-IDF. Pode permanecer no código (resultado idêntico), mas não deve ser citado como contribuição da normalização.
5. **Não investir mais tempo ajustando a normalização** para o TF-IDF: ela não é uma alavanca de desempenho neste modelo.
6. **Para as 58 features do artigo, extrair a partir do texto bruto**, nunca do normalizado. Várias dependem de informação que `normalize()` remove ou altera: letras maiúsculas (F48–F51), palavras alongadas (F52), emojis e emoticons (F55–F56), marcadores de pontuação (F28, F33) e palavras escritas corretamente (F58). Hoje as features vêm pré-calculadas nos CSVs, então não há risco imediato; o cuidado vale se a equipe as recalcular. Esta recomendação vem da leitura das definições das features na Tabela 2 do artigo e **não foi testada empiricamente**.

A alternativa de adotar `sem_normalizacao` como baseline (mais simples) é igualmente defensável pelos dados; a equipe deve confirmar a escolha na revisão do Pull Request.

### 2.6 Limitações

- Um único modelo (Regressão Logística) e uma única configuração de TF-IDF. O efeito pode ser diferente com outros classificadores ou representações, e as conclusões **não se estendem** ao pipeline com as 58 features.
- Uma única `seed` e um único split. O bootstrap mede a incerteza da amostra de avaliação, não a do treino.
- Duplicatas entre treino e teste (seção 1) podem atenuar diferenças entre variantes no teste.
- Sem correção para múltiplas comparações; os ICs são individuais.
- A coluna `tempo_s` dos CSVs muda a cada execução; as demais colunas são determinísticas dado o ambiente.

### 2.7 Como reproduzir

```bash
python scripts/compare_normalization.py --protocol validation   # decisão (não usa o teste)
python scripts/compare_normalization.py                         # confirmação no teste
python scripts/compare_normalization.py --sample-size 2000      # execução rápida
```

Cada execução completa leva poucos minutos. Requer `data/raw/train.csv` e `data/raw/test.csv` (ver `data/README.md`).

## 3. SVM com as 58 features (RQ1)

### 3.1 O que foi replicado

`scripts/train_article_model.py --model svm` aplica o protocolo de `code/train_model.py` e `code/RQ1/scripts/svm.py` do repositório original (detalhes no `README.md`):

| Item | Artigo | Réplica |
| --- | --- | --- |
| Dados | `train.csv` + `test.csv` concatenados (51.465 linhas) | Igual: **o teste participa da validação cruzada**, o que impede ler o resultado como desempenho em dados nunca vistos. |
| Features | 58 (`str_`, `pos_`, `synt_`, `lex_`, `conc_`, `twt_`, `sbj_`) | Igual; `categoria`, `text` e `rating` ficam fora. Uma coluna fora desse conjunto interrompe a execução. |
| Folds | `StratifiedKFold(5, shuffle=False)` por `categoria_rating` | Igual. Como não há embaralhamento, a ordem das linhas (treino, depois teste) define os folds. `--shuffle` existe, mas fica registrado no JSON. |
| Busca | `RandomizedSearchCV`, `n_iter=300`, RMSE, `random_state=42` | Igual. |
| Grid | `C` ∈ {0,01; 0,1}, `kernel` ∈ {linear, rbf}, `gamma` ∈ {scale, auto, 0,01, 0,1} | Igual. |
| Métricas | MAE, RMSE, AUC (classes 4–5 positivas, sobre predições binárias) | Igual, mais F1 macro, acurácia e uma AUC de diagnóstico por `decision_function`. |
| Linhas com `text` vazio | Mantidas | **Mantidas** (2 linhas, uma por split), porque as features já estão calculadas. O baseline TF-IDF as remove (41.171 e 10.292 linhas); por isso os dois experimentos não usam exatamente as mesmas linhas. |

### 3.2 Diferenças em relação ao artigo

1. **`n_iter=300` avalia 16 candidatos.** O grid tem 2 × 2 × 4 = 16 combinações; o scikit-learn limita a busca a elas e avisa. Vale para o artigo e para a réplica; o JSON registra `n_iter_requested` e `n_candidates_evaluated`. Além disso, `gamma` não afeta o kernel linear: os 8 candidatos lineares (2 valores de `C` × 4 de `gamma`) correspondem a apenas 2 ajustes distintos, e os outros 6 repetem trabalho. Mantivemos a busca como está, por fidelidade.
2. **Sem padronização das features, como no artigo.** As escalas diferem muito (por exemplo, `str_qtcharacters` chega a 4.930, enquanto outras ficam entre 0 e 1). Isso torna o SVM linear lento e provavelmente prejudica o kernel RBF. Não corrigimos para não nos afastarmos do protocolo; padronizar seria uma extensão a testar à parte.
3. **scikit-learn puro.** O código original chama `patch_sklearn()` do `scikit-learn-intelex` (Intel oneDAL), que acelera o `SVC` e pode produzir diferenças numéricas pequenas. A réplica usa o scikit-learn do `requirements.txt` (1.9.1).
4. **Rótulos 0..4.** O projeto usa `encode_rating` (0..4); o artigo usa 1..5 no SVM. O erro (MAE, RMSE) é calculado na escala original de 1 a 5 estrelas e a escolha de rótulos não altera o SVC, que só depende da ordem das classes.
5. **`refit=False` na busca.** O código original reajusta o melhor modelo em todos os dados ao final da busca, mas esse modelo nunca é usado (cada fold é treinado de novo). Omitimos esse treino, sem efeito nos resultados.
6. **Sem arredondamento por fold.** O artigo arredonda as métricas de cada fold a 4 casas antes de agregar; a réplica agrega com precisão total (diferença da ordem de 1e-5).

### 3.3 O IC de 95% do artigo é mais estreito que o IC correto

No código original, a linha da média é anexada ao DataFrame **antes** de calcular o erro-padrão e o intervalo. Assim, `stats.sem` e os graus de liberdade (`len(...) - 1`) passam a considerar 6 valores (os 5 folds mais a própria média), e não 5. Isso foi verificado contra `code/RQ1/results/SVC_results.csv`:

| Métrica | Média ± desvio (artigo) | IC publicado | IC entre os 5 folds (réplica) |
| --- | --- | --- | --- |
| MAE | 1,0431 ± 0,0070 | [1,0366; 1,0496] | [1,0345; 1,0517] |
| RMSE | 1,5085 ± 0,0118 | [1,4974; 1,5196] | [1,4939; 1,5232] |
| AUC | 0,7304 ± 0,0046 | [0,7261; 0,7347] | [0,7248; 0,7361] |

O IC publicado só é reproduzido incluindo a média como sexto valor com 5 graus de liberdade; sua meia-largura é cerca de 24% menor que a correta. **A média e o desvio-padrão não são afetados.** A réplica usa o IC correto (`t` com `n_folds − 1` graus de liberdade); a comparação com o artigo deve ser feita pela média e pelo desvio, não pelo IC. O teste `test_ic_reproduz_valores_do_artigo_por_fold` fixa esses valores.

### 3.4 Comparação complementar: SVM vs. Regressão Logística, ambos com TF-IDF

`scripts/train_svm_tfidf.py` treina o SVM sobre a matriz TF-IDF da Issue 6 (mesmo vetorizador, mesmo split oficial treino → teste do baseline). Os hiperparâmetros são **fixos e sem busca** (`kernel="linear"`, `C=1.0`), não ajustados no teste. Resultado no teste oficial (10.292 linhas); Δ = SVM − LR:

| Métrica | LR + TF-IDF (`baseline_logreg.json`) | SVM + TF-IDF (`svm_tfidf_svc.json`) | Δ (SVM − LR) |
| --- | ---: | ---: | ---: |
| Acurácia | 0,4898 | 0,4884 | −0,0014 |
| F1 macro | 0,4862 | 0,4849 | −0,0013 |
| MAE (estrelas) | 0,6819 | 0,6830 | +0,0011 |
| RMSE (estrelas) | 1,0619 | 1,0596 | −0,0023 |

O SVM (kernel linear, `C=1.0`) ficou **praticamente empatado** com a Regressão Logística: a maior diferença em módulo é 0,0023, e o sinal muda conforme a métrica (a LR é um pouco melhor em acurácia, F1 e MAE; o SVM, em RMSE). Diferenças desse tamanho são da mesma ordem da variação de ≈0,001 entre execuções do mesmo código em ambientes diferentes (seção 2.4), e não foi feito bootstrap, então **não há evidência de que um dos classificadores seja melhor** sobre este TF-IDF. O treino do SVM levou ≈10 min em 1 CPU. A AUC do SVM (predições binárias) foi 0,8261; o baseline LR não a registra.

Limitações: um único split e uma única configuração do SVM (sem busca de `C`); diferenças pequenas devem ser lidas com a ressalva da seção 2.4, de que a mesma configuração varia na ordem de 0,001 entre ambientes. Esta comparação **não** mede o efeito das 58 features, e sim de trocar o classificador mantendo o TF-IDF; para 58 features contra TF-IDF, veja a seção 3.5.

**Atualização (Tarefa 19, Issue 35):** a busca de `C` que faltava foi feita no Colab com o `LinearSVC` (`notebooks/svm_tfidf_colab.ipynb`, resultado em `svm_tfidf.json`, scikit-learn 1.6.1; a execução local com 1.9.1 deu as mesmas métricas): melhor `C=0,1`, acurácia 0,4868, F1 macro 0,4760, MAE 0,7039, RMSE 1,0987, ainda ligeiramente abaixo da LR. Os números desta seção (`svm_tfidf_svc.json`) são do `SVC` com `C=1,0` fixo e permanecem como registro histórico; o `LinearSVC` é outro estimador (perda *squared hinge*, intercepto regularizado), então as duas linhas não são intercambiáveis.

### 3.5 Resultado do protocolo completo com as 58 features

Execução completa: 51.465 linhas (41.172 de `train.csv` + 10.293 de `test.csv`), 5 folds, 16 candidatos avaliados (`n_iter=300` pedido), scikit-learn 1.9.1, `--n-jobs -1`. A busca levou ≈ 7,6 h e a avaliação dos 5 folds e do holdout ≈ 16 min (o tempo depende do número de núcleos). Os melhores hiperparâmetros foram `kernel=linear`, `gamma=scale`, `C=0.1`, **os mesmos do artigo**.

**Comparação com a Tabela 3 do artigo** (média ± desvio-padrão entre os 5 folds):

| Métrica | Artigo | Réplica | Δ da média | IC de 95% da réplica |
| --- | --- | --- | ---: | --- |
| MAE | 1,0431 ± 0,0070 | 1,0430 ± 0,0062 | −0,0001 | [1,0353; 1,0506] |
| RMSE | 1,5085 ± 0,0118 | 1,5085 ± 0,0112 | +0,00003 | [1,4947; 1,5224] |
| AUC | 0,7304 ± 0,0046 | 0,7303 ± 0,0047 | −0,0001 | [0,7246; 0,7361] |

Outras métricas da réplica (não constam na Tabela 3): F1 macro 0,3550 ± 0,0023, IC [0,3521; 0,3578]; acurácia 0,3796 ± 0,0020, IC [0,3771; 0,3821]; AUC por `decision_function` (diagnóstico) 0,8000 ± 0,0046, IC [0,7943; 0,8057].

Leitura:

- **A réplica reproduz o artigo.** As médias diferem em no máximo 0,00014 (no MAE), mais de 40 vezes menos que o desvio entre folds (≈ 0,006). O MAE de cada fold difere do publicado em no máximo 0,0014, e o fold 4 é o melhor nas duas execuções, o que indica folds construídos da mesma forma (`shuffle=False`).
- O desvio-padrão da réplica é um pouco menor que o do artigo (MAE 0,0062 contra 0,0070). A causa não foi isolada: a seção 3.2 (item 3) cita o `scikit-learn-intelex` como possível fonte de diferença numérica, e o artigo arredonda as métricas por fold antes de agregar.
- O IC da réplica é mais largo que o publicado (por exemplo, MAE [1,0353; 1,0506] contra [1,0366; 1,0496]) pelo motivo da seção 3.3: o artigo inclui a média no cálculo. Compare pela média e pelo desvio.
- A AUC do artigo (0,730) é a de predições binárias, um único ponto operacional; a AUC por scores contínuos é bem maior (0,800).
- `n_train=41172` e `n_test=10293` em cada fold de `svm_rq1_folds.csv` coincidem com os tamanhos de `train.csv` e `test.csv` porque 51.465 × 0,8 = 41.172. Não é o split oficial; o holdout abaixo é.

**Holdout** (treino em `train.csv`, avaliação em `test.csv`, mesmos hiperparâmetros): MAE 1,0476, RMSE 1,5160, F1 macro 0,3539, acurácia 0,3791, AUC 0,7295 (por scores: 0,7999). Fica dentro da faixa dos 5 folds em todas as métricas, o que sugere que o fato de o teste participar da validação cruzada (limitação da seção 3.1) pouco altera a estimativa.

**58 features vs. TF-IDF, no mesmo split oficial treino → teste:**

| Métrica | SVM, 58 features (holdout) | SVM + TF-IDF | LR + TF-IDF |
| --- | ---: | ---: | ---: |
| Acurácia | 0,3791 | 0,4884 | 0,4898 |
| F1 macro | 0,3539 | 0,4849 | 0,4862 |
| MAE (estrelas) | 1,0476 | 0,6830 | 0,6819 |
| RMSE (estrelas) | 1,5160 | 1,0596 | 1,0619 |
| AUC (predições binárias) | 0,7295 | 0,8261 | não registrada |

Com o mesmo classificador, o TF-IDF fica cerca de 0,36 estrela abaixo no MAE e cerca de 0,11 acima na acurácia. Ressalvas: o TF-IDF remove 1 linha de `text` vazio por split, o SVM com 58 features usa hiperparâmetros buscados e o com TF-IDF usa hiperparâmetros fixos (seção 3.4). Nenhuma delas deve explicar uma diferença dessa magnitude, mas a comparação não foi testada estatisticamente.

### 3.6 Como reproduzir

```bash
python scripts/train_article_model.py --model svm --sample-n 2000   # rápido, ~2 min em 1 CPU
python scripts/train_article_model.py --model svm                   # completo (≈ 8 h na execução de referência)
python scripts/train_svm_tfidf.py                                   # SVM + TF-IDF vs. LR
```

## 4. XGBoost com as 58 features (RQ1)

O XGBoost foi o melhor modelo do artigo nas três métricas da Tabela 3 (MAE 0,9499 ± 0,0047; RMSE 1,3721 ± 0,0055; AUC 0,7390 ± 0,0046) e o escolhido para as RQs seguintes; por isso a TAREFA 14 o replica. Nesta etapa a execução usou o **modo rápido documentado pela própria issue** (restrição de hardware da máquina responsável); o protocolo completo não rodou até o fim — contexto, números e comando de reprodução estão nas subseções 4.4 e 4.5.

### 4.1 O que foi replicado

`scripts/train_article_model.py --model xgboost` aplica o mesmo protocolo de `code/train_model.py` do repositório original (detalhes no `README.md`) ao `XGBClassifier`:

| Item | Artigo | Réplica |
| --- | --- | --- |
| Dados | `train.csv` + `test.csv` concatenados (51.465 linhas) | Igual: **o teste participa da validação cruzada**. |
| Features | 58 (`str_`, `pos_`, `synt_`, `lex_`, `conc_`, `twt_`, `sbj_`) | Igual; `categoria`, `text` e `rating` ficam fora; linhas com `text` vazio mantidas. |
| Folds | `StratifiedKFold(5, shuffle=False)` por `categoria_rating` | Igual. |
| Busca | `RandomizedSearchCV`, `n_iter=300`, RMSE, `random_state=42` | Igual. |
| Grid | 9 dimensões (TAREFA 14), 26.244 combinações | Igual (exatamente os valores da TAREFA; teste fixa o grid). |
| Métricas | MAE, RMSE, AUC (classes 4–5 positivas, sobre predições binárias) | Igual, mais F1 macro, acurácia e AUC de diagnóstico por `predict_proba`. |
| Holdout | treino em `train.csv`, avaliação em `test.csv` | Igual, com os mesmos hiperparâmetros. |

### 4.2 Diferenças em relação ao artigo

1. **Rótulos 0..4 vs. 1..5.** O projeto usa `encode_rating` (labels 0..4) e converte para a escala de 1 a 5 estrelas somente no cálculo de MAE/RMSE (`compute_metrics`). O código original do XGB também treina com ratings 0..4 e converte as predições para 1..5 na agregação; a semântica do erro é a mesma (nota registrada na TAREFA 14). A diferença não altera o modelo: `XGBClassifier` ordena as classes e a numeração é apenas nominal.
2. **Versão da biblioteca.** A réplica fixa `xgboost==3.4.1` (`requirements.txt`); a versão usada pelo código original não é informada. Pequenas diferenças numéricas são possíveis (mesma ressalva do `scikit-learn-intelex`, seção 3.2).
3. **Paralelismo.** `random_state=42` fixo no estimador e `n_jobs=-1` no nível externo (CLI), com o estimador em `n_jobs=1` para que a busca e o refit por fold controlem o paralelismo — decisão igual à do Random Forest aprovado (reprodutibilidade por seed; o `n_jobs` não afeta o resultado).
4. **Sem padronização das features, como no artigo** (mesma justificativa da seção 3.2, item 2).
5. **`refit=False` na busca** e **IC de 95% com `n_folds − 1` graus de liberdade**, pelos mesmos motivos das seções 3.2 (item 5) e 3.3 — compare-se com o artigo pela média e pelo desvio.
6. **Melhores hiperparâmetros do artigo não informados** (`ARTICLE_BEST_PARAMS` vazio), igual ao caso do Random Forest.

### 4.3 Comparação complementar: representações sobre TF-IDF (modo rápido)

Nesta entrega também a comparação TF-IDF rodou em **modo rápido** (`--sample-n 2000`; 6:22 em 1 núcleo), e por isso **não há comparação com o baseline LR**: em `run_xgboost_tfidf` a comparação com `baseline_logreg.json` só é gravada na base completa (memória de `results/sample/` não é versionada).

O que é possível comparar no cenário rápido é o XGBoost nas duas representações — **ambas medidas no holdout** (treino no `train.csv` da amostra, avaliação no `test.csv` da amostra; treino ligeiramente diferente: 1.587 linhas no protocolo de 58 features contra 2.000 no TF-IDF):

| Métrica | XGBoost, 58 features (holdout: treino 1.587 → teste 413) | XGBoost + TF-IDF (holdout: 2.000 → 500) |
| --- | ---: | ---: |
| Acurácia | 0,3075 | 0,3740 |
| F1 macro | 0,3005 | 0,3734 |
| MAE (estrelas) | 1,0508 | 0,9420 |
| RMSE (estrelas) | 1,4159 | 1,3409 |
| AUC (predições binárias) | 0,7518 | 0,7267 |

**Leitura, com ressalvas:** no modo rápido, TF-IDF vence em MAE (−0,11 estrela), RMSE, acurácia e F1; a AUC binária vai para as 58 features. A direção é a mesma que a comparação completa do SVM (seção 3.5), em que TF-IDF trouxe ganhos claros — mas aqui os tamanhos de treino divergem e nada foi testado estatisticamente, então o resultado é **indicativo**, não conclusivo. Na base completa vale rodar `python scripts/train_xgboost_tfidf.py` (a comparação com a LR é gravada só nesse caso).

### 4.4 Resultado do protocolo em modo rápido (execução deste repositório)

**A execução completa não foi concluída nesta etapa.** Foi iniciada no notebook do responsável e interrompida ~40 min depois, por restrição de hardware (notebook portátil em uso, ventilação insuficiente para 9–10 núcleos sustentados por horas; ver seção 4.5). Nenhum artefato parcial foi gravado (a busca só grava ao fim). A entrega desta tarefa usa, portanto, o **modo rápido documentado pela própria issue**: `--sample-n 2000` com `n_iter` reduzido — o critério de conclusão da issue "execução completa com os 5 folds e o `n_iter` documentado" **não é atendido** e fica registrado aqui para a TAREFA 15 e para quem retomar.

Melhores hiperparâmetros encontrados no modo rápido (`RandomizedSearchCV`, 20 candidatos × 5 folds, ≈1.600 linhas de treino por fold e 1.587/413 no holdout; `seed=42`): `n_estimators=300`, `max_depth=10`, `learning_rate=0.1`, `subsample=1.0`, `colsample_bytree=0.4`, `gamma=0.0`, `reg_alpha=0.1`, `reg_lambda=1`, `min_child_weight=1`. Para efeito de escala: no modo rápido a busca amostra só 20 dos 26.244 candidatos do grid (≈0,08% do espaço), os folds cortam 2.000 linhas e existe uma única semente de amostragem (`seed=42`); a execução completa avaliará 300 candidatos sobre a base inteira e pode ordenar os hiperparâmetros de forma diferente.

**Comparação com a Tabela 3 do artigo** — os números não devem ser lidos como reprodução:

| Métrica | Artigo (Tabela 3) | Réplica *modo rápido* | Δ da média |
| --- | --- | --- | ---: |
| MAE | 0,9499 ± 0,0047 | 1,0215 ± 0,0327 | +0,0716 |
| RMSE | 1,3721 ± 0,0055 | 1,4337 ± 0,0490 | +0,0616 |
| AUC | 0,7390 ± 0,0046 | 0,7204 ± 0,0306 | −0,0186 |

Outras métricas do modo rápido (não constam na Tabela 3): F1 macro 0,3485 ± 0,0178; acurácia 0,3535 ± 0,0153. **Holdout do modo rápido** (treino 1.587 → teste 413, com os hiperparâmetros da busca): MAE 1,0508; RMSE 1,4159; AUC 0,7518.

**Leitura:**

- **O desvio-padrão entre folds no modo rápido (≈0,03–0,05) é 7–9× o do artigo (≈0,005)** — é o esperado com 1/26 dos dados por treino (1.587 contra ≈41.172). Toda diferença em relação à Tabela 3 está dentro do intervalo de confiança do modo rápido; isto não replica nem refuta o artigo.
- MAE e RMSE pioraram de modo consistente (≈ +0,06–0,07 estrelas), direção coerente com menos dados; a AUC caiu apenas −0,019.
- A AUC acima é a do artigo (predições binárias); a AUC de diagnóstico por `predict_proba` e as métricas de cada fold estão nos JSON do modo rápido.

Artefatos do modo rápido (não versionados): `results/sample/metrics/xgboost_rq1.json`, `xgboost_rq1_folds.csv`, `xgboost_rq1_holdout.json`, `xgboost_tfidf.json` e `../figures/confusion_matrix_xgboost.png`.

### 4.5 Como reproduzir

```bash
python scripts/train_article_model.py --model xgboost --sample-n 2000 --n-iter 20 --output-dir results/sample
# modo rápido usado nesta etapa: 33 s em ~9 núcleos
python scripts/train_xgboost_tfidf.py --sample-n 2000 --output-dir results/sample
# TF-IDF em modo rápido: 6:22 em 1 núcleo

# Execução completa (protocolo do artigo; NÃO executada integralmente nesta etapa):
python scripts/train_article_model.py --model xgboost        # ≈ 3 h de busca (estimada) + ~2 min de avaliação
python scripts/train_xgboost_tfidf.py                        # comparação com a reg logística, só na base completa
```

Observação: a estimativa de ≈3 h da execução completa vem do ritmo observado nos ~40 min em que ela aqui rodou (≈19% dos ≈1.500 fits totais da busca — 300 candidatos × 5 folds — em 9–10 núcleos), não de 1.500 fits concluídos. Para a execução futura até o fim: as linhas de whitelist do `.gitignore` (acrescentadas neste branch) já permitem versionar `results/metrics/xgboost_*`; o modo rápido grava em `results/sample/`, então o comando completo (sem `--sample-n`) sobrescreve apenas os artefatos válidos de `results/metrics/`.

### 4.6 XGBoost + TF-IDF: execução completa (Issue 34)

`notebooks/xgboost_tfidf_colab.ipynb` (Tarefa 18) executa o **protocolo padronizado da Tarefa 16** sobre o `XGBClassifier` com TF-IDF: 5 folds estratificados no treino (`StratifiedKFold(5, shuffle=True, random_state=42)`, `scoring="f1_macro"`), `RandomizedSearchCV` com 10 candidatos sobre o grid de 648 combinações (`XGB_GRID`: 3 × 3 × 2 × 2 × 2 × 3 × 3, com `reg_alpha`/`reg_lambda` e `tree_method="hist"`), refit no treino completo e avaliação única no teste oficial (41.171 → 10.292; 28.500 colunas). A busca foi concluída localmente (`xgboost_tfidf_cv.json`, via `scripts/train_tfidf_model.py --model xgboost`) e o restante do pipeline (refit, folds, teste, figuras e SHAP) foi gerado por `scripts/generate_xgboost_tfidf_artifacts.py`, equivalente às células 5–6 do notebook.

| Item | Valor |
| --- | --- |
| Melhores parâmetros | `n_estimators=300`, `learning_rate=0,2`, `max_depth=10`, `subsample=1,0`, `colsample_bytree=1,0`, `reg_alpha=0`, `reg_lambda=2`, `tree_method="hist"` |
| F1 macro no CV | 0,4697 ± 0,0040 |
| Ambiente | local, `n_jobs=2` (CPU), xgboost 3.4.1, seed 42 |
| Tempo da busca + refit | 17.287 s (≈ 4,8 h); folds + artefatos 4.183 s (≈ 1,2 h) |

Métricas no teste oficial: acurácia 0,4763; F1 macro 0,4703; Acc±1 0,8519; MAE 0,7344; RMSE 1,1447; AUC (predições binárias) 0,8117; AUC por probabilidades 0,9005. Média ± desvio entre os 5 folds: MAE 0,7392 ± 0,0077; RMSE 1,1480 ± 0,0128; AUC 0,8088 ± 0,0037.

**Contra a linha XGBoost da Tabela 3** (MAE 0,9499 ± 0,0047; RMSE 1,3721 ± 0,0055; AUC 0,7390 ± 0,0046): MAE −0,2107, RMSE −0,2241 e AUC +0,0698 (folds da réplica). **Não é reprodução nem superação do artigo**: diferem a representação (TF-IDF contra 58 features), o protocolo (teste oficial único contra a média de 5 folds com o teste dentro da validação cruzada), o critério da busca (F1 macro contra RMSE) e o número de candidatos (10 contra 300). A tabela consolidada para a apresentação está na seção 11.1.

**Contra a Regressão Logística + TF-IDF** (`baseline_logreg.json`): acurácia −0,0135, F1 macro −0,0159, MAE +0,0525 e RMSE +0,0828 — o XGBoost fica **abaixo** do baseline linear, como o GBT e o SVM linear (seções 5.6 e 3.4). O SHAP do modelo está na seção 8.5.

Leitura e limitações:

- A busca levou ≈ 4,8 h com `n_jobs=2` (restrição da máquina responsável); em CPU livre o mesmo protocolo escala melhor, e com GPU o notebook prevê aceleração de 5–10×.
- 10 candidatos de um grid de 648 (≈ 1,5% do espaço): a busca é indicativa, como no modo rápido da seção 4.4, mas agora com a base completa e o teste intocado.
- Uma única semente e um único split, sem teste estatístico; duplicatas entre treino e teste (seção 7.4) permanecem.

Artefatos: `results/metrics/xgboost_tfidf.json`, `results/metrics/xgboost_tfidf_folds.csv`, `results/figures/confusion_matrix_xgboost_tfidf.png`, `results/figures/confusion_heatmap_xgboost_tfidf.png`, `results/figures/shap_xgboost_tfidf_*.png` e, sem versionar, `results/models/xgboost_tfidf_best.joblib`.

Como reproduzir: abrir o notebook e executar as células em ordem (Colab ou local); localmente, `python scripts/train_tfidf_model.py --model xgboost` (busca) e `python scripts/generate_xgboost_tfidf_artifacts.py` (restante, ≈ 1 h).

## 5. Gradient Boosting com as 58 features (RQ1)

O Gradient Boosting (GBT) ficou entre os melhores modelos do artigo, com desempenho estatisticamente próximo do XGBoost (Tabela 3: MAE 0,9612 ± 0,0061; RMSE 1,3727 ± 0,0051; AUC 0,7318 ± 0,0058); por isso a TAREFA 13 o replica com o mesmo harness do SVM, do Random Forest e do XGBoost. Nesta etapa a execução usou o **modo rápido documentado** (seção 5.3), como na seção 4 do XGBoost; a execução completa não foi realizada.

### 5.1 O que foi replicado

`scripts/train_article_model.py --model gradient_boosting` aplica o protocolo da seção 3 ao `GradientBoostingClassifier`:

| Item | Artigo | Réplica |
| --- | --- | --- |
| Dados | `train.csv` + `test.csv` concatenados (51.465 linhas) | Igual: **o teste participa da validação cruzada**. |
| Features | 58 (`str_`, `pos_`, `synt_`, `lex_`, `conc_`, `twt_`, `sbj_`) | Igual; `categoria`, `text` e `rating` ficam fora; linhas com `text` vazio mantidas. |
| Folds | `StratifiedKFold(5, shuffle=False)` por `categoria_rating` | Igual. |
| Busca | `RandomizedSearchCV`, `n_iter=300`, RMSE, `random_state=42` | Igual no padrão; `--n-iter` é configurável (ver 5.2, item 1). |
| Grid | `n_estimators` ∈ {100, 200, 300, 500, 1000}, `learning_rate` ∈ {0,001; 0,01; 0,05; 0,1}, `max_depth` ∈ {3, 5, 10}, `min_samples_split` ∈ {5, 10, 15}, `min_samples_leaf` ∈ {1, 2, 4}, `max_features` ∈ {sqrt, log2, 0,5, None} | Igual: 5 × 4 × 3 × 3 × 3 × 4 = **2160 combinações** (o teste fixa o grid). |
| Métricas | MAE, RMSE, AUC (classes 4–5 positivas, sobre predições binárias) | Igual, mais F1 macro, acurácia e AUC de diagnóstico por probabilidades. |
| Holdout | treino em `train.csv`, avaliação em `test.csv` | Igual, com os mesmos hiperparâmetros. |

### 5.2 Diferenças em relação ao artigo

1. **`n_iter` menor.** O grid tem 2160 combinações e o artigo sorteou 300. Cada candidato exige 5 ajustes (um por fold), e o GBT cresce uma árvore por classe a cada iteração de boosting. Em uma medição exploratória (1 núcleo, 8 mil linhas, não versionada), uma combinação leve (`max_depth=3`, `max_features="sqrt"`, 100 árvores) levou ≈ 3 s e uma pesada (`max_depth=10`, `max_features=None`, 100 árvores) ≈ 61 s; extrapolando para 41 mil linhas e 1000 árvores, uma única combinação pesada passa de 40 minutos. Por isso `--n-iter` é configurável (padrão 300, como no artigo) e a execução usa um valor menor. O valor usado fica registrado na seção 5.3 e nos campos `n_iter_requested` e `n_candidates_evaluated` do JSON. Com poucos candidatos, a busca pode não alcançar a região do grid encontrada pelo artigo, e as médias podem ficar um pouco piores que as publicadas.
2. **Modo rápido com `n_iter=5`.** Com `--sample-n`, o padrão do GBT é 5 candidatos (o Random Forest usa 10; o SVM mantém 300 porque seu grid só tem 16 combinações). Os números do modo rápido não são comparáveis ao artigo.
3. **AUC de diagnóstico por probabilidades.** O harness prefere `decision_function` a `predict_proba`, e o GBT multiclasse tem as duas: a primeira devolve log-odds por classe. A TAREFA pede a AUC com probabilidades (P(4 estrelas) + P(5 estrelas)). Para isso o estimador é `GradientBoostingProbaScores`, uma subclasse que declara `diagnostic_from_proba = True`, e `diagnostic_scores` (`src/models/article_protocol.py`) passou a respeitar esse atributo. As previsões são idênticas às do `GradientBoostingClassifier` padrão, então MAE, RMSE, F1, acurácia e a AUC do artigo (predições binárias) não mudam. SVM, Random Forest e XGBoost não declaram o atributo e se comportam como antes (coberto por `tests/test_gradient_boosting.py`).
4. **Sem padronização das features, como no artigo** (mesma justificativa da seção 3.2, item 2).
5. **`refit=False` na busca** e **IC de 95% com `n_folds − 1` graus de liberdade**, pelos mesmos motivos das seções 3.2 (item 5) e 3.3: compare-se com o artigo pela média e pelo desvio.
6. **Melhores hiperparâmetros do artigo não informados** (`ARTICLE_BEST_PARAMS` vazio), igual ao Random Forest e ao XGBoost.

### 5.3 Resultado do protocolo em modo rápido (execução deste repositório)

**A execução completa não foi realizada nesta etapa.** Os resultados abaixo vêm do **modo rápido** do protocolo (`--sample-n 2000`, `n_iter=5`), o mesmo critério adotado para o XGBoost (seção 4.4). O motivo é o custo de tempo: cada candidato do grid completo exige 5 ajustes em ≈ 41 mil linhas, e uma única combinação pesada leva dezenas de minutos (seção 5.2, item 1). Os números **não devem ser lidos como reprodução da Tabela 3**.

Melhores hiperparâmetros encontrados no modo rápido (`RandomizedSearchCV`, 5 candidatos × 5 folds, ≈ 1.600 linhas de treino por fold e 1.587/413 no holdout; `seed=42`): `n_estimators=100`, `max_depth=5`, `learning_rate=0.01`, `min_samples_split=10`, `min_samples_leaf=1`, `max_features=None`. Uma taxa de aprendizado de 0,01 com apenas 100 árvores é uma configuração de pouco ajuste: reflete a amostra minúscula e o sorteio de poucos candidatos, e **não é uma conclusão sobre os melhores hiperparâmetros**.

**Comparação com a Tabela 3 do artigo** (média ± desvio-padrão entre os 5 folds):

| Métrica | Artigo (Tabela 3) | Réplica *modo rápido* | Δ da média |
| --- | --- | --- | ---: |
| MAE | 0,9612 ± 0,0061 | 1,0400 ± 0,0549 | +0,0788 |
| RMSE | 1,3727 ± 0,0051 | 1,4527 ± 0,0584 | +0,0800 |
| AUC | 0,7318 ± 0,0058 | 0,7072 ± 0,0133 | −0,0246 |

IC de 95% do modo rápido: MAE [0,9718; 1,1082], RMSE [1,3801; 1,5252], AUC [0,6907; 0,7237]. **Holdout do modo rápido** (treino 1.587 → teste 413, com os hiperparâmetros da busca): MAE 1,0726; RMSE 1,4901; AUC 0,7422. A acurácia, o F1 macro e a AUC de diagnóstico por probabilidades (`auc_scores`) de cada fold estão nos JSON do modo rápido.

**Leitura:**

- **O desvio-padrão entre folds no modo rápido é muito maior que o do artigo**: 9 vezes no MAE, 11 vezes no RMSE e 2,3 vezes na AUC. É o esperado com cerca de 1/26 dos dados por treino.
- **As médias do artigo ficam um pouco fora do IC de 95% do modo rápido nas três métricas** (por exemplo, MAE 0,9612 contra um limite inferior de 0,9718). Isso é diferente do XGBoost, em que as diferenças couberam no IC. A direção é coerente com treinar em muito menos dados e com apenas 5 candidatos (a busca pode não ter chegado à região do grid encontrada pelo artigo); não indica erro no protocolo, mas também não permite afirmar equivalência com o artigo.
- O holdout tem AUC (0,7422) acima da média dos folds (0,7072), mas é uma única divisão com 413 linhas de teste; não deve ser comparado com a média dos folds.

Artefatos esperados do modo rápido (não versionados; gerados na máquina do responsável): `results/sample/metrics/gradient_boosting_rq1.json`, `gradient_boosting_rq1_folds.csv`, `gradient_boosting_rq1_holdout.json`, `gradient_boosting_tfidf.json` e `results/sample/figures/confusion_matrix_gradient_boosting.png`.

### 5.4 Comparação complementar: GBT com TF-IDF (modo rápido)

`scripts/train_gradient_boosting_tfidf.py` treina o GBT sobre a matriz TF-IDF da Issue 6 (mesmo vetorizador e mesmo split oficial treino → teste do baseline). Os hiperparâmetros vêm de uma **busca curta feita só no `train.csv`** (`RandomizedSearchCV`, 6 candidatos, 3 folds, RMSE, grid reduzido em `TFIDF_GBT_GRID`); o teste só é usado na avaliação final. O grid é menor que o do artigo porque o TF-IDF tem ≈ 28 mil colunas esparsas, e `max_features=None` com árvores profundas seria impraticável. A opção `--no-search` usa parâmetros fixos (100 árvores, profundidade 3, `max_features="sqrt"`); em um teste exploratório, com validação interna de 20% do treino (não versionado), essa configuração ficou claramente subajustada (RMSE ≈ 1,41, contra ≈ 1,18 com 300 árvores de profundidade 5), e por isso a busca é o padrão.

Esta entrega rodou em **modo rápido** (`--sample-n 2000`, 36,0 s com `--n-jobs -1`; 2.000 linhas de treino, 500 de teste, 28.500 colunas) e, por isso, **não há comparação com o baseline LR**: a comparação com `baseline_logreg.json` só é gravada na base completa. Melhores hiperparâmetros da busca curta: `n_estimators=200`, `max_depth=8`, `learning_rate=0.1`, `max_features=0.05`. Métricas no teste da amostra: acurácia 0,3860; F1 macro 0,3839; MAE 0,9260; RMSE 1,3364; AUC (artigo) 0,7333; AUC por probabilidades 0,8316.

O que é possível comparar no cenário rápido é o GBT nas duas representações, **ambas medidas no holdout** (treinos de tamanhos ligeiramente diferentes: 1.587 linhas nas 58 features contra 2.000 no TF-IDF):

| Métrica | GBT, 58 features (treino 1.587 → teste 413) | GBT + TF-IDF (treino 2.000 → teste 500) |
| --- | ---: | ---: |
| MAE (estrelas) | 1,0726 | 0,9260 |
| RMSE (estrelas) | 1,4901 | 1,3364 |
| AUC (predições binárias) | 0,7422 | 0,7333 |

**Leitura, com ressalvas:** no modo rápido, o TF-IDF vence em MAE e RMSE (cerca de −0,15 estrela em ambos) e a AUC binária vai para as 58 features (+0,009). É a mesma direção observada para o XGBoost no modo rápido (seção 4.3). Mas são uma única divisão por representação, com 413 e 500 linhas de teste, treinos de tamanhos diferentes e sem teste estatístico; trate como indício, não como conclusão. A AUC por probabilidades (0,8316) é um diagnóstico diferente da AUC do artigo e não se compara com a Tabela 3.

**A comparação com a Regressão Logística (TAREFA 15) não foi realizada nesta etapa**; ela exige a execução na base completa (seção 5.5); essa execução foi feita na Issue 21 (seção 5.6). Ressalvas a registrar junto dos números dessa execução: o TF-IDF remove 1 linha de `text` vazio por split, enquanto o GBT com 58 features usa todas; a busca do GBT é curta; e não há teste estatístico da diferença.

### 5.5 Como reproduzir

```bash
python scripts/train_article_model.py --model gradient_boosting --sample-n 2000   # modo rápido (n_iter=5), usado nesta etapa
python scripts/train_gradient_boosting_tfidf.py --sample-n 2000                   # TF-IDF em modo rápido: 36 s

# Execução completa (protocolo do artigo; NÃO executada nesta etapa):
python scripts/train_article_model.py --model gradient_boosting --n-iter 20       # n_iter reduzido
python scripts/train_gradient_boosting_tfidf.py                                   # comparação com a regressão logística, só na base completa
```

Observação: a duração da execução completa depende do `--n-iter` e dos núcleos. Uma estimativa grosseira, por extrapolação de medições em 1.600 e 8 mil linhas (não de uma execução completa), é da ordem de 20 minutos por candidato em 1 núcleo; divida pelo número de núcleos e some o reajuste por fold e o holdout.

### 5.6 GBT + TF-IDF: execução completa (Issue 21)

`notebooks/gradient_boosting_tfidf_colab.ipynb` executa o `GradientBoostingClassifier` sobre a matriz TF-IDF da Issue 6 (28.500 colunas, `fit` só no treino), com o protocolo: 5-fold CV estratificado só no treino (F1 macro), `RandomizedSearchCV` (seed 42), refit no treino completo e avaliação única no teste oficial (41.171 → 10.292 linhas). Substitui a execução curta da seção 5.4 e realiza a comparação com a Regressão Logística que ficou pendente lá.

| Item | Valor |
| --- | --- |
| Estimador | `GradientBoostingClassifier` sobre matriz CSR. O `HistGradientBoostingClassifier` foi descartado porque exige matriz densa (≈ 4,7 GB só no treino) |
| Grid | `n_estimators` ∈ {100, 200, 300, 500}; `learning_rate` ∈ {0,05; 0,1; 0,2}; `max_depth` ∈ {3, 5, 8}; `subsample` ∈ {0,5; 0,65; 0,8}; `max_features=0.05` (4 × 3 × 3 × 3 = 108 combinações) |
| Candidatos | 100 (`n_iter_requested=100`, `grid_size=108`); o artigo usa `n_iter=300`, e o professor autorizou 100 |
| Melhores parâmetros | `n_estimators=500`, `learning_rate=0,05`, `max_depth=8`, `subsample=0,5`, `max_features=0.05` |
| F1 macro no CV | 0,4720 ± 0,0080 |
| Ambiente | Execução **local** (CPU de 16 threads, `n_jobs=8`), Python 3.14.7, scikit-learn 1.9.1 |
| Tempo da busca + refit | 2.408 s (≈ 40 min), sendo 79 s do refit final |

Por que `max_features=0.05`: em uma divisão interna do treino (80/20, sem usar o teste), com 150 iterações, `learning_rate=0,1` e `subsample=0,8`, a F1 macro foi 0,462 (profundidade 5) e 0,463 (profundidade 8) com 5% das colunas, contra 0,447 e 0,460 com `sqrt`; com 15% das colunas ficou pior (0,458) e bem mais lento. É uma verificação exploratória de uma única divisão.

Métricas no teste oficial: acurácia 0,4845; F1 macro 0,4816; MAE 0,7130; RMSE 1,1098; Acc±1 0,8536; AUC (predições binárias) 0,8119. Por classe, o F1 é maior nas notas extremas (1 estrela: 0,564; 5 estrelas: 0,664) e menor nas intermediárias (2: 0,379; 3: 0,382; 4: 0,419), como nos demais modelos.

**Contra a Regressão Logística + TF-IDF** (`baseline_logreg.json`): acurácia −0,0053, F1 macro −0,0046, MAE +0,0311 e RMSE +0,0479. O GBT fica **ligeiramente abaixo** da LR, uma diferença pequena. Para referência, o XGBoost + TF-IDF (`xgboost_tfidf.json`, Issue 34) teve acurácia 0,4763, F1 macro 0,4703, MAE 0,7344 e RMSE 1,1447, ou seja, o GBT ficou acima dele em todas essas métricas.

**Contra a linha Gradient Boosting da Tabela 3** (MAE 0,9612 ± 0,0061; RMSE 1,3727 ± 0,0051; AUC 0,7318 ± 0,0058): MAE −0,2482, RMSE −0,2629 e AUC +0,0801, ou seja, números melhores que os do artigo. **Isso não é reprodução nem superação do artigo.** Diferem a representação (TF-IDF contra 58 features), o protocolo (um teste único contra a média de 5 folds com o teste dentro da validação cruzada), o critério da busca (F1 macro contra RMSE) e o grid. O JSON registra a comparação em `comparison_with_article_table3`.

**Comportamento computacional** (registrado em `computational` e `timing_seconds` do JSON):

- 500 ajustes na busca (100 candidatos × 5 folds); tempo médio de ajuste por candidato de 6,8 s a 116,9 s (mediana 29,8 s); os 5 ajustes por fold com os melhores parâmetros somaram 314 s.
- Pico de memória do processo principal de 262 MB (os workers da busca não entram nessa medida). A matriz de treino esparsa ocupa 12,7 MB (1.044.876 valores não nulos), contra ≈ 4,69 GB se fosse densa em `float32`.
- O tempo no Colab não foi medido; uma estimativa grosseira (2 CPUs) é de 2 a 3 h, e a execução local foi preferida pelo tempo.

Leitura e limitações:

- **O melhor candidato está no limite do grid em quatro parâmetros:** `n_estimators` no máximo (500), `learning_rate` no mínimo (0,05), `max_depth` no máximo (8) e `subsample` no mínimo (0,5). Valores além desses podem render um pouco mais; não foram testados.
- Os 5 melhores candidatos ficam entre 0,4698 e 0,4720 de F1 macro, uma diferença menor que o desvio entre folds (≈ 0,007), então a escolha entre eles não é conclusiva.
- O grid e o número de candidatos foram definidos pela equipe, com restrições de tempo e memória. Foram 100 candidatos de um grid de 108, e não os 300 do código original.
- Uma única semente e um único split, sem teste estatístico. As duplicatas entre treino e teste (seção 7.4) permanecem.
- A execução foi local e a issue pede Colab; o notebook detecta o ambiente e roda nos dois.
- O script `scripts/train_gradient_boosting_tfidf.py` grava o mesmo `gradient_boosting_tfidf.json`: executá-lo depois do notebook sobrescreve este resultado.

Como reproduzir: abrir o notebook (Colab ou local) e executar as células em ordem; `SAMPLE_N=2000` faz um teste rápido e grava em `results/sample/`. Artefatos: `results/metrics/gradient_boosting_tfidf.json`, `results/metrics/gradient_boosting_tfidf_folds.csv`, `results/figures/confusion_matrix_gradient_boosting_tfidf.png` e, sem versionar, `results/models/gradient_boosting_tfidf_best.joblib` (≈ 6 MB, para reuso, por exemplo SHAP).

## 6. Random Forest com as 58 features (RQ1)

### 6.1 O que foi implementado

`src/models/random_forest.py` define `RANDOM_FOREST_SPEC` com `RandomForestClassifier` e o grid da TAREFA 12:

| Item | Artigo | Réplica |
| --- | --- | --- |
| Dados | `train.csv` + `test.csv` concatenados | Igual; textos vazios mantidos |
| Folds | 5 folds estratificados por `categoria_rating`, `shuffle=False` | Igual |
| Busca | `RandomizedSearchCV`, 300 candidatos, RMSE | Igual no código; a execução versionada usou 1 candidato |
| Grid | 8 dimensões (`n_estimators`, `max_depth`, `min_samples_split`, `min_samples_leaf`, `max_features`, `class_weight`, `max_leaf_nodes`, `min_impurity_decrease`) | **19.440 combinações** |
| `random_state` | `None` no script original | `42`, para reprodutibilidade |
| Melhores parâmetros do artigo | Não informados | `ARTICLE_BEST_PARAMS` vazio |
| Métricas | MAE, RMSE, AUC | Igual + F1 macro, acurácia e AUC por scores |
| Holdout | — | Treino em `train.csv`, avaliação em `test.csv` |

### 6.2 Estado da execução

O artefato versionado `results/metrics/random_forest_rq1.json` **não é a execução completa do protocolo**. Ele registra:

- `sample_n=5000`, `n_rows=5000`, `n_train_csv_rows=4034`, `n_test_csv_rows=966`;
- `n_iter_requested=1`, `n_candidates_evaluated=1`;
- um `param_grid` com **um único valor por hiperparâmetro**, que não corresponde ao grid de 19.440 combinações do código;
- scikit-learn **1.8.0**.

O CSV de folds (`random_forest_rq1_folds.csv`) mostra `n_train=4000` e `n_test=1000` por fold, consistente com uma validação cruzada de 5 folds sobre as 5.000 linhas da amostra. O comando exato que gerou o artefato não está registrado. **A execução completa do Random Forest continua pendente.**

### 6.3 Números da amostra (não comparáveis à Tabela 3)

| Métrica | Média ± desvio | IC 95% |
| --- | --- | --- |
| MAE | 1,0784 ± 0,0200 | [1,0536; 1,1032] |
| RMSE | 1,5165 ± 0,0296 | [1,4797; 1,5532] |
| AUC | 0,7168 ± 0,0110 | [0,7032; 0,7304] |
| Acurácia | 0,3532 ± 0,0122 | [0,3381; 0,3683] |
| F1 macro | 0,3300 ± 0,0157 | [0,3105; 0,3495] |
| AUC por scores | 0,7925 ± 0,0101 | [0,7800; 0,8050] |

**Holdout da amostra** (4.034 → 966): MAE 1,1087; RMSE 1,5407; F1 macro 0,3131; acurácia 0,3375; AUC 0,7150; AUC por scores 0,7867.

**Tempos da amostra:** busca 0,22 s; avaliação 0,28 s. Não representam o custo do protocolo completo.

**RF + TF-IDF (amostra de 5.000):** `results/metrics/random_forest_tfidf.json` registra MAE 0,8088; RMSE 1,2487; F1 macro 0,4458; acurácia 0,4568; AUC 0,7867; AUC por scores 0,8647; 28.500 features; `n_iter=1`; 8,96 s; scikit-learn 1.8.0; `comparison_with_baseline=null` porque o modo rápido não grava a comparação. **Esse artefato foi substituído pela execução completa da seção 6.6.**

### 6.4 Como reproduzir

```bash
python scripts/train_article_model.py --model random_forest                      # protocolo completo (grid de 19.440; não executado nesta etapa)
python scripts/train_article_model.py --model random_forest --sample-n 2000      # modo rápido (n_iter padrão 10)
python scripts/train_random_forest_tfidf.py                                      # TF-IDF na base completa
python scripts/train_random_forest_tfidf.py --sample-n 2000                      # TF-IDF rápido
```

### 6.5 Limitações

- Só a amostra de 5.000 foi versionada; o grid completo e os 300 candidatos não foram executados.
- O artefato foi gerado com scikit-learn 1.8.0, diferente dos demais (1.9.1).
- O `param_grid` do JSON não corresponde ao grid do código; trate os números como smoke test, não como protocolo.
- O TF-IDF remove 1 linha de `text` vazio por split; o RF com 58 features mantém todas.

### 6.6 RF + TF-IDF: execução completa (Issue 20)

`notebooks/random_forest_tfidf_colab.ipynb` executa o Random Forest sobre a matriz TF-IDF da Issue 6 (28.500 colunas, `fit` só no treino), com o protocolo: 5-fold CV estratificado só no treino (F1 macro), `RandomizedSearchCV` (seed 42), refit no treino completo e avaliação única no teste oficial (41.171 → 10.292 linhas). Substitui o artefato de amostra descrito na seção 6.3.

| Item | Valor |
| --- | --- |
| Grid | `n_estimators` ∈ {100, 200, 300}; `max_depth` ∈ {20, 30, 40}; `min_samples_split` ∈ {2, 10, 20}; `max_features="sqrt"` (3 × 3 × 3 = 27 combinações) |
| Candidatos avaliados | 27 (`n_iter=27`: busca exaustiva do grid) |
| Melhores parâmetros | `n_estimators=300`, `max_depth=40`, `min_samples_split=10`, `max_features="sqrt"` |
| F1 macro no CV | ≈ 0,434 |
| Tempo da busca + refit | 2.631 s (≈ 44 min), Colab com 2 CPUs |
| Ambiente | scikit-learn 1.6.1 (Colab); os demais artefatos usam 1.9.1 |

Métricas no teste oficial: acurácia 0,4489; F1 macro 0,4268; MAE 0,8649; RMSE 1,3337; Acc±1 0,7978; AUC (predições binárias) 0,7789.

**Contra a Regressão Logística + TF-IDF** (`baseline_logreg.json`): o RF fica abaixo em acurácia (−0,0409) e F1 macro (−0,0594) e erra mais em estrelas (MAE +0,1830; RMSE +0,2718).

**Contra a linha Random Forest da Tabela 3** (MAE 0,9717 ± 0,0077; RMSE 1,4001 ± 0,0087; AUC 0,7367 ± 0,0051): MAE −0,1068, RMSE −0,0664 e AUC +0,0422, ou seja, números melhores que os do artigo. **Isso não é reprodução nem superação do artigo.** Diferem a representação (TF-IDF contra 58 features), o protocolo (um teste único contra a média de 5 folds com o teste dentro da validação cruzada), o critério da busca (F1 macro contra RMSE) e o tamanho do grid. O JSON registra a comparação em `comparison_with_article_table3`.

Leitura e limitações:

- Como nos demais modelos, o TF-IDF supera as 58 features em MAE (seção 7.3), mas o RF não supera a Regressão Logística no mesmo TF-IDF. Uma explicação provável, **não testada**, é que florestas de árvores aproveitam mal uma matriz esparsa de 28.500 colunas.
- **O melhor candidato está no limite do grid** (`n_estimators=300`, `max_depth=40`). Valores maiores podem render um pouco mais; não foram testados.
- O grid e o número de candidatos foram definidos pela equipe, com restrições de memória (profundidade limitada, `max_features="sqrt"`). O artigo não tem grid de Random Forest para TF-IDF.
- Uma única semente e um único split, sem teste estatístico. As duplicatas entre treino e teste (seção 7.4) permanecem.
- O Colab usou scikit-learn 1.6.1 e o restante do projeto usa 1.9.1; pequenas diferenças numéricas são possíveis.
- O Colab foi usado apenas como recurso de hardware; o notebook roda igualmente em uma máquina local.

Como reproduzir: abrir o notebook (Colab ou local) e executar as células em ordem; `SAMPLE_N=2000` faz um teste rápido e grava em `results/sample/`. Artefatos: `results/metrics/random_forest_tfidf.json`, `results/metrics/random_forest_tfidf_folds.csv` e `results/figures/confusion_matrix_random_forest_tfidf.png`.

## 7. Consolidação da RQ1, TF-IDF × 58 features e pendências

### 7.1 Tabela consolidada da RQ1

Média ± desvio-padrão entre os 5 folds. **Apenas o SVM é comparável à Tabela 3.** Random Forest, XGBoost e Gradient Boosting têm execução completa só no protocolo TF-IDF, complementar e fora desta tabela (seções 5.6 e 6.6 e README).

| Modelo | Execução | MAE | RMSE | AUC | Acurácia | F1 macro |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| SVM | Completa (51.465 linhas) | 1,0430 ± 0,0062 | 1,5085 ± 0,0112 | 0,7303 ± 0,0047 | 0,3796 ± 0,0020 | 0,3550 ± 0,0023 |
| Random Forest | Amostra 5.000, 1 candidato | 1,0784 ± 0,0200 | 1,5165 ± 0,0296 | 0,7168 ± 0,0110 | 0,3532 ± 0,0122 | 0,3300 ± 0,0157 |
| XGBoost | Modo rápido 2.000, 20 candidatos | 1,0215 ± 0,0327 | 1,4337 ± 0,0490 | 0,7204 ± 0,0306 | 0,3535 ± 0,0153 | 0,3485 ± 0,0178 |
| Gradient Boosting | Modo rápido 2.000, 5 candidatos | 1,0400 ± 0,0549 | 1,4527 ± 0,0584 | 0,7072 ± 0,0133 | n/d | n/d |
| Regressão Logística (artigo) | **Não executada** | 1,0149 ± 0,0043 | 1,4691 ± 0,0042 | 0,7328 ± 0,0064 | — | — |

Referência do artigo (Tabela 3): GBT 0,9612 / 1,3727 / 0,7318; LR 1,0149 / 1,4691 / 0,7328; RF 0,9717 / 1,4001 / 0,7367; XGB 0,9499 / 1,3721 / 0,7390; SVM 1,0431 / 1,5085 / 0,7304.

**Conclusão:** o SVM reproduz o artigo; RF, XGB e GBT estão parciais; a LR com 58 features não foi executada. A RQ1 da réplica está incompleta e não permite ranking estatístico. As execuções completas de RF, XGBoost e GBT com TF-IDF não mudam isso, porque não usam as 58 features nem o protocolo do artigo.

### 7.2 Holdout complementar

| Modelo | Representação | Treino → teste | MAE | RMSE | AUC |
| --- | --- | ---: | ---: | ---: | ---: |
| LR | TF-IDF | 41.171 → 10.292 | 0,6819 | 1,0619 | n/d |
| SVM | 58 features | 41.172 → 10.293 | 1,0476 | 1,5160 | 0,7295 |
| SVM | TF-IDF | 41.171 → 10.292 | 0,6830 | 1,0596 | 0,8261 |
| Random Forest | 58 features | 4.034 → 966 | 1,1087 | 1,5407 | 0,7150 |
| Random Forest | TF-IDF | 41.171 → 10.292 | 0,8649 | 1,3337 | 0,7789 |
| XGBoost | 58 features | 1.587 → 413 | 1,0508 | 1,4159 | 0,7518 |
| XGBoost | TF-IDF | 41.171 → 10.292 | 0,7344 | 1,1447 | 0,8117 |
| Gradient Boosting | 58 features | 1.587 → 413 | 1,0726 | 1,4901 | 0,7422 |
| Gradient Boosting | TF-IDF | 41.171 → 10.292 | 0,7130 | 1,1098 | 0,8119 |

Os holdouts de RF/XGB/GBT com 58 features são recortes das amostras; LR, SVM, e os TF-IDF do RF (Issue 20, seção 6.6), do XGBoost (Issue 34, seção 4.6) e do GBT (Issue 21, seção 5.6) usam a base completa. A AUC do baseline LR não foi registrada.

### 7.3 TF-IDF × 58 features

| Modelo | MAE 58 features | MAE TF-IDF | Δ (TF-IDF − 58) | Status |
| --- | ---: | ---: | ---: | --- |
| SVM | 1,0476 | 0,6830 | −0,3646 | Completo, mesmo split oficial |
| Random Forest | 1,1087 | 0,8649 | −0,2438 | TF-IDF completo (Issue 20); 58 features amostral, treinos diferentes |
| XGBoost | 1,0508 | 0,7344 | −0,3164 | TF-IDF completo (Issue 34); 58 features em modo rápido, treinos muito diferentes |
| Gradient Boosting | 1,0726 | 0,7130 | −0,3596 | TF-IDF completo (Issue 21); 58 features em modo rápido, treinos diferentes |

Em todas as comparações disponíveis, o TF-IDF teve MAE menor. A diferença é grande no SVM completo e menor nos modos rápidos. Ressalvas: o TF-IDF remove 1 linha vazia por split; o SVM com 58 features usa hiperparâmetros buscados e o com TF-IDF usa parâmetros fixos; os modos rápidos usam amostras e treinos de tamanhos diferentes; não há teste estatístico. A comparação é **indicativa**, não conclusiva, e não mede o efeito das 58 features no protocolo completo dos demais modelos.

A **LR + TF-IDF** do baseline (MAE 0,6819; RMSE 1,0619; acurácia 0,4898; F1 macro 0,4862 no teste oficial) não tem contraparte com 58 features nesta etapa, porque a LR do artigo não foi reexecutada. Por isso ela não entra na tabela acima; serve como referência do baseline TF-IDF e não deve ser comparada à linha Logistic Regression da Tabela 3.

### 7.4 Decisão sobre as duplicatas

As 280 combinações distintas (351 ocorrências) de (`categoria`, `text`, `rating`) entre treino e teste foram **mantidas**. Remover duplicatas mudaria a base do artigo e invalidaria a comparação direta; o artigo não discute o problema. A limitação fica registrada: o modelo pode ter visto no treino exemplos do teste, o que tende a **inflar** as métricas. O mesmo vale para as duplicatas dentro de cada split (949 linhas repetidas no treino e 104 no teste, além da primeira ocorrência), que não foram tratadas.

### 7.5 LR do artigo × LR da réplica

A linha da Tabela 3 é **Logistic Regression com as 58 features** (MAE 1,0149 ± 0,0043; RMSE 1,4691 ± 0,0042; AUC 0,7328 ± 0,0064). A LR da réplica usa **TF-IDF** e tem MAE 0,6819, RMSE 1,0619, acurácia 0,4898 e F1 macro 0,4862 no teste oficial. São experimentos diferentes: a LR da réplica **não** reproduz a linha da Tabela 3 e não deve ser comparada a ela. A LR com 58 features continua pendente.

### 7.6 Pendências para completar a RQ1

1. Executar Random Forest no protocolo completo (grid de 19.440, `n_iter=300`).
2. Executar XGBoost no protocolo completo (grid de 26.244, `n_iter=300`).
3. Executar Gradient Boosting no protocolo completo (grid de 2.160, `n_iter` documentado).
4. Executar a LR com as 58 features para completar a Tabela 3.
5. Executar as comparações TF-IDF + XGB na base completa (o RF foi concluído na Issue 20, seção 6.6, e o GBT na Issue 21, seção 5.6).
6. Rodar Friedman/Nemenyi para a PP1.
7. Executar PP2 (grupos), PP3 (ablation/RFE) e PP4 (por categoria).

Enquanto esses itens não forem concluídos, os números de modo rápido/amostrais devem ser lidos apenas como diagnóstico interno, nunca como reprodução do artigo.

## 8. SHAP no Random Forest e no Gradient Boosting com TF-IDF

### 8.1 O que foi feito

`notebooks/shap_rf_gb_tfidf_colab.ipynb` aplica SHAP (`TreeExplainer`, `shap` 0.54.1) ao melhor Random Forest (Issue 20, seção 6.6) e ao melhor Gradient Boosting (Issue 21, seção 5.6) com TF-IDF, em amostra estratificada pela nota do teste oficial (`tfidf_test.npz`; seed 42), mapeando os termos com `get_feature_names_out()` de `tfidf_vectorizer.joblib`. É uma extensão da réplica: o SHAP não faz parte do protocolo do artigo e não altera nenhum resultado das seções anteriores.

| Item | Gradient Boosting | Random Forest |
| --- | --- | --- |
| Parâmetros | os do JSON da Issue 21 (`n_estimators=500`, `learning_rate=0,05`, `max_depth=8`, `subsample=0,5`, `max_features=0.05`) | os do JSON da Issue 20 (`n_estimators=300`, `max_depth=40`, `min_samples_split=10`, `max_features="sqrt"`) |
| Modelo explicado | modelo salvo da Issue 21, reaproveitado (acurácia no teste 0,4845, igual à do JSON) | reajustado **uma vez** no treino completo, sem busca (4.1 s com 6 núcleos); acurácia no teste 0,4496 |
| Amostra | 500 avaliações (100 por nota) | 300 avaliações (60 por nota) |
| Método | `TreeExplainer` por árvore, somado por classe | `TreeExplainer` direto |
| Espaço dos valores | log-odds | probabilidade |
| Erro máximo de aditividade | 5,33e-15 | 6,45e-09 |
| Tempo do SHAP | 323 s | 477 s |
| Ambiente | Python 3.14.7, scikit-learn 1.9.1, `shap` 0.54.1 (execução local) | idem |

**Por que o Gradient Boosting é calculado por árvore.** O `shap.TreeExplainer` rejeita o `GradientBoostingClassifier` multiclasse (`only supported for binary classification`). O escore bruto da classe k é `init_k + taxa × Σ_i árvore_(i,k)(x)` e o TreeSHAP de caminho é aditivo entre árvores, então o SHAP da classe k é a soma dos SHAP de cada `DecisionTreeRegressor` (que o `shap` aceita), vezes a taxa de aprendizado. São 2.500 árvores (500 × 5 classes). O valor esperado soma o escore inicial e os valores esperados das árvores. A conferência (valor esperado + soma dos SHAP contra `decision_function`) fechou com erro da ordem de 1e-15; um teste (`test_shap_gradient_boosting_soma_arvores_e_reproduz_decision_function`) fixa essa propriedade.

### 8.2 Resultados

Termos de maior |SHAP| médio (cinco primeiros; os 20 de cada classe estão em `results/metrics/shap_<modelo>_tfidf.json`):

| Nota | Gradient Boosting (log-odds) | Random Forest (probabilidade) |
| --- | --- | --- |
| Global | `nao`, `bom`, `mas`, `otimo`, `porem` | `nao`, `mas`, `bom`, `otimo`, `muito bom` |
| 1 estrela | `bom`, `nao`, `bem`, `mas`, `comprei` | `nao`, `bom`, `mas`, `bem`, `pessima` |
| 2 estrelas | `nao`, `bom`, `otimo`, `veio`, `muito bom` | `nao`, `bom`, `otimo`, `mas`, `muito bom` |
| 3 estrelas | `mas`, `porem`, `achei`, `pouco`, `recomendo` | `mas`, `porem`, `nao`, `um`, `otimo` |
| 4 estrelas | `nao`, `bom`, `otimo`, `mas`, `um pouco` | `bom`, `nao`, `mas`, `um pouco`, `um` |
| 5 estrelas | `nao`, `otimo`, `mas`, `excelente`, `muito bom` | `nao`, `mas`, `otimo`, `excelente`, `que` |

Os dois modelos concordam bastante: **8 dos 10 termos mais influentes no global coincidem** (14 de 20), e os cinco termos citados para o SVM no README (`nao`, `mas`, `bom`, `otimo`, `porem`) estão entre os 10 principais dos dois. Por nota (10 principais), a coincidência vai de 6 (nota 3) a 8 (notas 1 e 5).

### 8.3 Leitura e limitações

- **Negação e contraste pesam tanto quanto os adjetivos.** `nao` é o termo de maior |SHAP| médio nos dois modelos (0,199 no Gradient Boosting, 0,0085 no Random Forest), e `mas` e `porem` lideram a nota 3 nos dois. É coerente com avaliações intermediárias que elogiam e ressalvam, mas é uma leitura, não um teste.
- **Os extremos têm vocabulário próprio.** Na nota 5, `otimo`, `excelente`, `muito bom` e `perfeito` aparecem nos dois; no Gradient Boosting também `super`, `amei`, `incrivel` e `maravilhoso`. Na nota 1 aparecem `pessima` e `pessimo` nos dois, e `horrivel` e `nao recomendo` no Gradient Boosting (`pessima qualidade` e `nao recomendo` no Random Forest).
- **O |SHAP| médio mede quanto o termo pesa, não o sentido.** Um termo de |SHAP| alto pode empurrar para nota alta ou baixa, e o mesmo termo pesa em várias notas. `bom` é o termo de maior peso na nota 1 do Gradient Boosting (e `bem`, o terceiro); uma explicação plausível é a negação (`nao e bom`), mas **não foi verificada** (seria preciso olhar os valores com sinal ou os exemplos). `veio` aparece entre os 10 principais dos dois modelos, e o contexto em que isso ocorre também não foi investigado.
- **O Random Forest dá mais peso a palavras funcionais** (`um`, `que`, `com`, `de` entre os 20 do global, contra `que` e `com` no Gradient Boosting). Não foi investigado o motivo.
- **As escalas não são comparáveis.** Os valores do Gradient Boosting estão em log-odds e os do Random Forest em probabilidade; compare só os rankings.
- **Os acentos faltam** (`nao`, `otimo`, `porem`) porque o TF-IDF da Issue 6 remove acentos (`strip_accents="unicode"`); não é um defeito do SHAP.
- **As amostras diferem** (500 contra 300 avaliações, sorteadas separadamente), há uma única semente e nenhuma medida de estabilidade dos rankings; os termos de peso baixo (fim do top 20) podem mudar com outra amostra.
- **O Random Forest explicado não é exatamente o da Issue 20**: foi reajustado aqui com scikit-learn 1.9.1, enquanto o da Issue 20 foi treinado no Colab com 1.6.1. A acurácia no teste difere em 0,0007 (0,4496 contra 0,4489), então os modelos são equivalentes na prática, mas não idênticos. O Gradient Boosting é o mesmo da Issue 21.
- SHAP explica o que **o modelo** usa, não a causa da nota. Os dois modelos ficam abaixo da Regressão Logística (seções 5.6 e 6.6); as explicações descrevem esses modelos, não o melhor classificador do projeto.
- O `shap` não está em `requirements.txt`; o notebook o instala no Colab e, localmente, ele precisa ser instalado à parte (`python -m pip install shap`).

### 8.4 Como reproduzir

```bash
python -m pip install shap
# abrir notebooks/shap_rf_gb_tfidf_colab.ipynb e executar as células em ordem;
# para rodar em linha de comando, copie as células de código para um .py e use, por exemplo:
SMOKE=1 python script_extraido.py   # teste rápido (grava em results/sample/)
RUN_RF=0 python script_extraido.py  # só o Gradient Boosting
```

Variáveis de ambiente: `SMOKE=1` (modelos minúsculos, 50 avaliações, grava em `results/sample/`), `SHAP_N_GB` (padrão 500), `SHAP_N_RF` (padrão 300), `N_JOBS`, `RUN_GB=0` e `RUN_RF=0`. Requer os 5 artefatos de `data/processed/` (`python run_baseline.py` os gera). Na execução de referência, o SHAP do Gradient Boosting levou 5.4 min e o do Random Forest 7.9 min, mais o reajuste do Random Forest. Artefatos: `results/figures/shap_<modelo>_tfidf_global_bar.png` e `shap_<modelo>_tfidf_classe_1.png` a `classe_5.png`, `results/metrics/shap_<modelo>_tfidf.json` e, sem versionar, `results/models/shap_<modelo>_tfidf_values.joblib`.

### 8.5 SHAP no SVM linear e no XGBoost (Tarefas 18 e 19)

Os notebooks da Tarefa 19 (`notebooks/svm_tfidf_colab.ipynb`) e da Tarefa 18 (`notebooks/xgboost_tfidf_colab.ipynb`) também aplicam SHAP, sobre os **melhores modelos já ajustados** de cada execução completa com TF-IDF (seção 3.4 para o `LinearSVC` e seção 4.6 para o XGBoost). A amostra é estratificada pela nota no teste oficial (seed 42) e os termos vêm de `get_feature_names_out()` do vetorizador da Issue 6.

| Item | SVM linear (`LinearExplainer`) | XGBoost (`TreeExplainer`) |
| --- | --- | --- |
| Modelo explicado | melhor `LinearSVC` da busca (`C=0,1`, seção 3.4) | melhor `XGBClassifier` da busca (seção 4.6) |
| Amostra | 1.000 avaliações (200 por nota, estratificadas) do teste oficial | 1.000 avaliações estratificadas do teste oficial |
| Background | 500 linhas do treino (`SHAP_BACKGROUND_N`) | — (TreeExplainer não usa background) |
| Espaço dos valores | margem (`decision_function`) | margem do ensemble |
| Aditividade | conferida no notebook: soma(SHAP) + valor esperado == `decision_function` (atol 1e-3) | — |
| Saídas | `shap_svm_tfidf_global_bar.png` e `classe_1..5` | `shap_xgboost_tfidf_global_bar.png` e `classe_1..5` |

Termos de maior |SHAP| médio (cinco primeiros de cada barra; os 20 estão nas figuras):

| Nota | SVM linear | XGBoost |
| --- | --- | --- |
| Global | `nao`, `mas`, `bom`, `otimo`, `porem` | `nao`, `bom`, `mas`, `otimo`, `veio` |
| 1 estrela | `bom`, `nao`, `mas`, `otimo`, `bem` | `bom`, `nao`, `otimo`, `bem`, `mas` |
| 2 estrelas | `nao`, `otimo`, `muito bom`, `gostei`, `excelente` | `nao`, `otimo`, `bom`, `excelente`, `muito bom` |
| 3 estrelas | `mas`, `porem`, `muito bom`, `produto`, `recomendo` | `mas`, `porem`, `otimo`, `recomendo`, `muito bom` |
| 4 estrelas | `nao`, `mas`, `bom`, `muito`, `gostei` | `nao`, `bom`, `mas`, `um pouco`, `gostei` |
| 5 estrelas | `nao`, `mas`, `otimo`, `porem`, `muito bom` | `nao`, `mas`, `veio`, `porem`, `otimo` |

Leitura e limitações:

- **Os quatro modelos explicados (SVM, XGBoost, RF e GBT) contam a mesma história.** `nao` é o termo de maior |SHAP| médio no global dos quatro; `mas` e `porem` lideram a nota 3 nos quatro; as notas extremas têm vocabulário próprio (`otimo`, `excelente`, `muito bom`, `perfeito` na nota 5; `pessimo`, `pessima`, `ruim` na nota 1). É a leitura de §8.3, agora corroborada em dois modelos a mais.
- **`bom` é o termo de maior peso na nota 1 do SVM e do XGBoost** (0,063 e 0,29), como no Gradient Boosting (§8.3). A explicação plausível continua sendo a negação (`nao e bom`) e o contraste (`bom, mas...`), mas **não foi verificada** com valores com sinal ou nos exemplos.
- **`veio` aparece no top 5 global do XGBoost** (e é o 3º na nota 5), repetindo o padrão do RF e do GBT; o contexto em que ocorre não foi investigado.
- **O |SHAP| médio mede quanto o termo pesa, não o sentido**; e as escalas não são comparáveis entre modelos (margem do `LinearSVC`, margem do ensemble, log-odds do GBT, probabilidade do RF). Compare apenas rankings, e só dentro do mesmo modelo.
- Os acentos faltam (`nao`, `otimo`) porque o TF-IDF remove acentos (`strip_accents="unicode"`); não é defeito do SHAP.
- **Uma única amostra (seed 42) e nenhum teste de estabilidade**; termos de peso baixo no fim do top 20 podem mudar com outra amostra. Os valores SHAP não são versionados (ficam em `results/models/shap_*_values.joblib`); a evidência versionada são as figuras.
- SHAP explica o que **o modelo** usa, não a causa da nota — e os modelos explicados não são o melhor classificador do projeto (a LR, que não recebeu SHAP, fica à frente em todas as métricas de classificação).

Como reproduzir: células 6 dos dois notebooks (no Colab ou local). Para o XGBoost localmente, `python scripts/generate_xgboost_tfidf_artifacts.py` refaz o SHAP junto do restante (≈ 1 h); para o SVM, `src/evaluation/shap_linear.py` expõe `linear_shap_values` e `save_shap_bars`.

## 9. Algoritmo Genético vs. GridSearchCV com TF-IDF

### 9.1 Pergunta e método

Um algoritmo de otimização bioinspirado (o professor sugeriu PSO ou Algoritmo Genético) encontra hiperparâmetros tão bons quanto o `GridSearchCV`, gastando menos? Escolheu-se o **Algoritmo Genético (AG)**, que lida de forma nativa com espaços mistos (contínuos e categóricos). O modelo foco é o `LinearSVC` sobre a matriz TF-IDF da Issue 6 (28.500 colunas): é rápido o bastante para o grid ser exaustivo de verdade. Todos os métodos usam os mesmos 5 folds (`StratifiedKFold(5, shuffle=True, random_state=42)`), `scoring="f1_macro"`, refit do melhor modelo no treino completo e **uma única** avaliação no teste oficial. Espaço de busca, parâmetros do AG e comandos estão no `README.md` (seção "Algoritmo Genético vs. GridSearchCV com TF-IDF"). O código está em `src/models/genetic_search.py`.

Definições: "avaliação de modelo" = um candidato de hiperparâmetros nos 5 folds (5 ajustes); no AG só contam candidatos **novos** (o cache evita reavaliar). O `RandomizedSearchCV` recebe exatamente o número de avaliações do AG (38), como linha de base justa.

### 9.2 Resultado (base completa, semente 42, `--n-jobs 6`, scikit-learn 1.9.1, DEAP 1.4)

| Método | Avaliações (ajustes) | Tempo de busca | CV F1 macro | Teste F1 macro | Acurácia | Acc±1 | MAE | RMSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GridSearchCV | 56 (280) | 225,0 s | 0,4810 ± 0,0024 | 0,4760 | 0,4868 | 0,8593 | 0,7039 | 1,0987 |
| Algoritmo Genético | 38 (190) | 95,0 s | 0,4814 ± 0,0024 | 0,4791 | 0,4902 | 0,8600 | 0,6998 | 1,0961 |
| Busca aleatória (mesmo orçamento) | 38 (190) | 99,2 s | 0,4818 ± 0,0026 | 0,4807 | 0,4924 | 0,8609 | 0,6976 | 1,0967 |
| Referência TAREFA 16 (só `C`; Colab) | 7 (35) | 155,6 s* | 0,4810 ± 0,0024 | 0,4760 | 0,4868 | 0,8593 | 0,7039 | 1,0987 |

\* Tempo medido em outro ambiente (Colab), com outro grid: serve de referência, não de comparação de tempo.

Melhores parâmetros: grid `C=0,1`, `squared_hinge`, `class_weight="balanced"`, `tol=1e-4`; AG `C=0,08255`, `squared_hinge`, `class_weight=None`, `tol=4,06e-4`; busca aleatória `C=0,0700`, `squared_hinge`, `class_weight=None`, `tol=1,58e-4`. As figuras `results/figures/ga_vs_gridsearch_f1.png`, `ga_vs_gridsearch_cost.png` e `ga_convergence_tfidf.png` resumem qualidade, custo e convergência.

### 9.3 Análise de custo-benefício

- **Custo:** o AG usou 38 das 50 avaliações nominais (o cache evitou 12 repetidas) e **32% menos avaliações** que o grid (38 contra 56); o tempo de busca caiu **58%** (95 s contra 225 s, 2,4 vezes mais rápido). O tempo por avaliação também foi menor (2,5 s contra 4,0 s), provavelmente porque o grid inclui candidatos lentos (`hinge` com `C` grande) que o AG visitou menos (não medimos o tempo por candidato).
- **Qualidade:** o AG ficou ligeiramente à frente do grid (CV +0,0005; teste: F1 macro +0,0031, acurácia +0,0034, Acc±1 +0,0007, MAE −0,0042, RMSE −0,0025). Essas diferenças são **menores que o desvio entre folds** (0,0024) e que o erro-padrão da acurácia em 10.292 exemplos (≈ 0,005); não fizemos teste de significância. A leitura segura é "qualidade equivalente".
- **O AG não foi melhor que a busca aleatória:** com o mesmo orçamento, a busca aleatória empatou ou superou o AG (CV 0,4818 contra 0,4814; teste F1 0,4807 contra 0,4791). O ganho observado sobre o grid vem de **buscar `C` num contínuo** (os melhores `C`, 0,07 a 0,08, ficam entre os pontos 0,03 e 0,1 do grid) e de gastar menos candidatos, não de a seleção evolutiva ser mais esperta.
- **O espaço é plano perto do ótimo:** a TAREFA 16, com 7 candidatos (só `C`), já atingiu CV 0,4810, o mesmo do grid de 56. Os 49 candidatos extras (`tol`, `loss`, `class_weight`) não melhoraram a validação, e o teste do grid ficou idêntico ao da TAREFA 16 (F1 0,4760).
- **Convergência:** o melhor F1 de CV do AG passou de 0,4677 (geração 0) para 0,4809 na geração 2 (27 avaliações acumuladas) e 0,4814 na 3; a média da população subiu de 0,449 para 0,478, ou seja, a população convergiu para a região do ótimo (`C` ≈ 0,1), e as novas avaliações caíram de 10 para 5 a 6 por geração.

**Conclusão para a apresentação:** neste problema (4 hiperparâmetros, ótimo largo) o AG entrega a mesma qualidade do grid com cerca de 1/3 menos avaliações e menos da metade do tempo, mas **não supera uma busca aleatória do mesmo custo**. Uma busca aleatória ou a de 7 candidatos da TAREFA 16 já seria suficiente aqui. A vantagem do AG deve aparecer em espaços maiores, com mais hiperparâmetros e avaliações caras (por exemplo, XGBoost), onde um grid exaustivo é inviável.

### 9.4 Limitações

- **Uma execução, uma semente (42) e uma configuração do AG** (população 10, 4 gerações). Não medimos a variância do AG entre sementes; `--seed` permite repetir (a semente muda o AG, a busca aleatória e o estimador, mas não os folds, que seguem fixos em `random_state=42`).
- **Tempos dependem da máquina e do paralelismo** (`n_jobs=6`, Ryzen 7 5700X). O AG avalia uma geração por vez, e isso reduz o paralelismo nas gerações finais, com poucos candidatos novos; a comparação de tempo usa a mesma granularidade de paralelismo (candidato × fold) nos três métodos.
- **O CV favorece quem busca no contínuo:** AG e busca aleatória escolhem o melhor entre candidatos que o grid nunca testa, então o CV deles é um pouco otimista; o teste oficial (uma só avaliação por método) é a leitura sem esse viés, e nele as diferenças continuam pequenas.
- O espaço do grid (56 pontos) é pequeno de propósito, para o `GridSearchCV` rodar completo; o `C` vai só até 3 (a TAREFA 19 usou até 10).
- As conclusões valem para o `LinearSVC` com TF-IDF e não se estendem automaticamente a outros modelos.

### 9.5 Como reproduzir

```bash
python -m pip install -r requirements.txt     # inclui o deap
python scripts/compare_ga_vs_gridsearch_tfidf.py --n-jobs 6
```

Arquivos gerados: `results/metrics/ga_vs_gridsearch_tfidf.json`, `ga_vs_gridsearch_tfidf.csv`, `ga_history_tfidf.csv` e as 3 figuras em `results/figures/`. Testes: `python -m pytest tests/test_genetic_search.py`.

## 10. Encoders para a variável nominal `categoria` no pipeline TF-IDF (Issue 41)

Experimento complementar (não altera o protocolo fiel ao artigo). No protocolo principal, `categoria` permanece fora de `X`. Esta análise adicional verifica se incorporar essa informação nominal melhora a classificação de avaliações. São comparadas quatro entradas: TF-IDF puro, TF-IDF + `OneHotEncoder`, TF-IDF + `OrdinalEncoder` e TF-IDF + `TargetEncoder`. Código em `src/models/category_encoders_tfidf.py`; testes em `tests/test_category_encoders_tfidf.py`.

### 10.1 Protocolo

- A coluna `categoria` é lida separadamente de `train.csv` e `test.csv`. Para reproduzir o alinhamento dos artefatos TF-IDF, aplica-se a mesma chamada `normalize_dataframe(..., text_col="text", empty="drop")` usada em `src/preprocessing/embedding.py`, com os kwargs registrados em `data/processed/tfidf_stats.json` (nesta execução, os padrões). O programa interrompe a execução se a quantidade de categorias não coincidir com as linhas de `tfidf_train.npz` ou `tfidf_test.npz`.
- O classificador é `LinearSVC`, igual em todas as configurações. A busca compara os valores de `C` definidos em `LINEAR_SVC_GRID` (7 candidatos), usando `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` e `scoring="f1_macro"`. O melhor `C` é escolhido pela média dos cinco folds (empate é resolvido pelo menor `C`).
- Em cada fold, os encoders são ajustados somente com as categorias do conjunto de treino daquele fold. O `TargetEncoder` usa `fit_transform` no treino do fold (com cross-fitting interno semeado — `StratifiedKFold(5, shuffle=True, random_state=42)`, a mesma semente do protocolo, pois sem isso o resultado não seria reprodutível) e `transform` na validação. Após selecionar `C`, o modelo é reajustado no treino completo e avaliado **uma única vez** no teste oficial.
- São exportadas `accuracy`, `f1_macro`, `f1_weighted` e `Acc±1`, além do F1 macro médio/desvio da validação cruzada e do melhor `C`.

### 10.2 Escala e interpretação dos encoders

A TF-IDF é normalizada por documento com norma L2 igual a 1. As colunas do `OneHotEncoder` são binárias e esparsas; sua concatenação aumenta a dimensão sem introduzir uma ordem entre categorias. O `OrdinalEncoder`, por outro lado, atribui números inteiros às categorias nominais. Esses números não representam uma ordem real entre `auto`, `baby`, `games` etc.; por isso, além da limitação semântica, a amplitude numérica poderia dar peso desproporcional à categoria em um classificador sensível à escala, como `LinearSVC`. Neste experimento, a coluna ordinal é padronizada com `StandardScaler`, ajustado exclusivamente no treino de cada fold (e novamente no treino completo para o teste). A padronização controla a amplitude, mas não elimina a artificialidade da ordem ordinal. O resultado deve ser interpretado com essa ressalva.

O `TargetEncoder` representa cada categoria por estatísticas relacionadas ao rótulo. Por isso é particularmente importante não ajustar o encoder antes da validação cruzada: isso permitiria que os rótulos das observações de validação influenciassem as features usadas para avaliá-las. A implementação mantém o ajuste dentro de cada fold e usa cross-fitting também para gerar as features do treino, reduzindo o risco de sobreajuste por codificação.

### 10.3 Execução e resultados (base completa, semente 42, scikit-learn 1.9.1)

Com os CSVs originais em `data/raw/` e os artefatos TF-IDF gerados em `data/processed/`, executar na raiz do repositório:

```bash
python -m src.models.category_encoders_tfidf
```

| Entrada | Colunas extras | Tempo (CV + teste) | CV F1 macro | Teste F1 macro | Acurácia | F1 weighted | Acc±1 | Melhor `C` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TF-IDF puro (baseline) | 0 | 140,4 s | 0,4810 ± 0,0026 | 0,4760 | 0,4868 | 0,4761 | 0,8593 | 0,1 |
| TF-IDF + OneHotEncoder | +10 | 305,6 s | 0,4819 ± 0,0033 | 0,4777 | 0,4882 | 0,4778 | 0,8591 | 0,1 |
| TF-IDF + OrdinalEncoder | +1 | 129,0 s | 0,4809 ± 0,0031 | 0,4757 | 0,4864 | 0,4757 | 0,8586 | 0,1 |
| TF-IDF + TargetEncoder | +5 | 171,0 s | 0,4809 ± 0,0026 | 0,4761 | 0,4868 | 0,4761 | 0,8594 | 0,1 |

A linha "TF-IDF puro" reproduz a referência da TAREFA 16 (seção 9.2, última linha: CV 0,4810 ± 0,0024; teste F1 macro 0,4760, acurácia 0,4868, Acc±1 0,8593 — lá com scikit-learn 1.6.1 no Colab, aqui 1.9.1 local), o que valida o alinhamento das amostras e o protocolo do experimento.

Leitura dos resultados:

- **Nenhum encoder melhora o resultado de forma relevante.** A melhor diferença de F1 macro no teste é do OneHot (+0,0017 sobre o baseline), abaixo do desvio entre folds (≈ 0,003) e do erro-padrão da acurácia em 10.292 exemplos (≈ 0,005); não fizemos teste de significância. A leitura segura é "equivalente ao baseline".
- **Todas as entradas escolheram `C=0,1`**, o mesmo valor da TAREFA 16.
- **O OneHot é cerca de 2 vezes mais lento** na busca (305,6 s contra 140,4 s) — custo que não se traduz em ganho de métrica.
- **O Ordinal ficou ligeiramente abaixo do baseline** (−0,0004 de F1 macro), coerente com a ressalva de escala da seção 10.2: mesmo padronizada, a codificação ordinal é artificial para uma variável nominal.
- **O TargetEncoder fica no empate técnico** com o baseline (+0,0001 de F1 macro; +0,0001 de Acc±1). Com 10 categorias e ~41 mil exemplos, o TF-IDF já captura o vocabulário característico de cada categoria, o que explica o pouco ganho adicional da informação nominal.
- A coluna `categoria` continua excluída dos experimentos principais e do protocolo fiel ao artigo; este experimento apenas mostra que incorporá-la não muda a conclusão.

Arquivos gerados: `results/metrics/category_encoder_tfidf.csv` e `category_encoder_tfidf.json`. Testes: `python -m pytest tests/test_category_encoders_tfidf.py`.

## 11. Consolidação para a apresentação final (Issue 38)

Esta seção reúne, em formato de slide, os números dos modelos treinados com TF-IDF e dos experimentos adicionais. As tabelas e a figura são geradas por `scripts/consolidar_apresentacao.py` a partir dos artefatos versionados (nenhum número é digitado à mão): `results/metrics/consolidacao_classificacao_tfidf.{csv,md}`, `consolidacao_tabela3_xgboost.{csv,md}`, `consolidacao_tempos_treinamento.{csv,md}` e `results/figures/confusion_matrices_lado_a_lado.png`. O roteiro slide a slide está em [`docs/roteiro_apresentacao.md`](roteiro_apresentacao.md).

### 11.1 Tabela 3 do artigo × XGBoost + TF-IDF (MAE, RMSE, AUC)

| Métrica | Artigo (Tabela 3, 58 features) | XGBoost + TF-IDF (5 folds) | XGBoost + TF-IDF (teste oficial) | Δ (folds − artigo) |
| --- | ---: | ---: | ---: | ---: |
| MAE (estrelas) | 0,9499 ± 0,0047 | 0,7392 ± 0,0077 | 0,7344 | −0,2107 |
| RMSE (estrelas) | 1,3721 ± 0,0055 | 1,1480 ± 0,0128 | 1,1447 | −0,2241 |
| AUC | 0,7390 ± 0,0046 | 0,8088 ± 0,0037 | 0,8117 | +0,0698 |

O TF-IDF fica ~0,21–0,22 estrela à frente no erro e +0,07 na AUC. **Não é reprodução nem superação do artigo**: diferem a representação (TF-IDF contra 58 features), o protocolo (teste oficial único contra a média de 5 folds com o teste dentro da validação cruzada), o critério da busca (F1 macro contra RMSE) e o número de candidatos (10 contra 300). Detalhes da execução na seção 4.6; a mesma direção aparece nos demais modelos (seção 7.3).

### 11.2 Classificação: todos os modelos TF-IDF no teste oficial (10.292 avaliações)

| Modelo | Acurácia | F1 macro | Acc±1 | F1 weighted | MAE (estrelas) | RMSE (estrelas) | AUC (4–5 estrelas) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Regressão Logística + TF-IDF (baseline) | 0,4898 | 0,4862 | 0,8702 | n/d | 0,6819 | 1,0619 | n/d |
| SVM linear (LinearSVC) + TF-IDF | 0,4868 | 0,4760 | 0,8593 | 0,4761 | 0,7039 | 1,0987 | 0,8264 |
| Gradient Boosting + TF-IDF | 0,4845 | 0,4816 | 0,8536 | 0,4816 | 0,7130 | 1,1098 | 0,8119 |
| XGBoost + TF-IDF | 0,4763 | 0,4703 | 0,8519 | 0,4704 | 0,7344 | 1,1447 | 0,8117 |
| Random Forest + TF-IDF | 0,4489 | 0,4268 | 0,7978 | 0,4268 | 0,8649 | 1,3337 | 0,7789 |

Fontes: `baseline_logreg.json`, `svm_tfidf.json` (LinearSVC, Tarefa 19), `gradient_boosting_tfidf.json` (Issue 21), `xgboost_tfidf.json` (Issue 34), `random_forest_tfidf.json` (Issue 20). O Acc±1 da LR é o da matriz de confusão versionada da Issue 7 (8.956/10.292 = 0,8702; a reexecução de verificação, com a mesma configuração, deu 0,8699 — `baseline_logreg_acc_adjacent.json`). A LR não registra AUC nem F1 weighted (JSON da Issue 7).

Leitura:

- **A ordinação é estável nas quatro métricas principais** (acurácia, Acc±1, MAE e RMSE: LR > SVM > GBT > XGBoost > RF). Só o F1 macro inverte o par SVM × GBT (+0,0056 para o GBT) e a AUC coloca o SVM à frente — reordenações de pares vizinhos, por margens pequenas.
- **O baseline linear segue sendo o melhor modelo do projeto em todas as métricas de classificação e de erro** — nenhum modelo de árvore superou a LR sobre o mesmo TF-IDF.
- **O Acc±1 (0,80–0,87 contra acurácias de 0,45–0,49) mostra que o erro típico é de uma estrela**, e a matriz de confusão (11.3) mostra onde ele se concentra.
- **O Random Forest superprevê 5 estrelas**: 3.332 avaliações preditas contra 2.059 reais (matriz versionada); a LR prevê 2.252 e o GBT 2.231. É o mesmo modelo que tem a pior F1 da nota 2 (0,317), concentrando os erros nas notas intermediárias.

### 11.3 Matrizes de confusão lado a lado (slide)

`results/figures/confusion_matrices_lado_a_lado.png` monta as cinco matrizes do teste oficial (mesmas células dos JSON versionados — a diagonal de cada uma reproduz a acurácia da seção 11.2). Leitura para o slide: a massa dos erros fica nas células vizinhas da diagonal (Acc±1 0,80–0,87); as notas extremas são as mais fáceis (F1 de 0,56–0,67) e as intermediárias as mais difíceis (F1 de 0,32–0,42), coerente com o SHAP da seção 8.5 (`mas`/`porem` lideram a nota 3).

### 11.4 Métricas de classificação vs. regressão e tempo de treinamento

**Métricas.** O artigo resume o desempenho em MAE e RMSE (erro em estrelas, tratando a nota como quantidade) e AUC binária (4–5 estrelas positivas, a partir de predições). A réplica soma (Issue 33) as métricas de classificação — acurácia, F1 macro, F1 weighted — e a **tolerância ordinal Acc±1**, além das distâncias L1/L2 e do heatmap 5×5. Os números desta seção mostram que os dois grupos contam a mesma história, com interpretações diferentes:

| Referência (azar) | Valor esperado | Modelos da réplica |
| --- | ---: | ---: |
| Acurácia: acerto exato entre 5 classes balanceadas | 0,2000 | 0,4489–0,4898 |
| Acc±1: janela de ±1 estrela (3 das 5 classes) | 0,6000 | 0,7978–0,8702 |
| MAE: |Δ| média entre notas aleatórias uniformes | 1,6000 | 0,6819–0,8649 |

- **Cada métrica responde a uma pergunta.** Acurácia: "acerta a nota exata?" (difícil, azar 0,2). Acc±1: "errou por quanto?" — a medida com leitura operacional direta para recomendação (errou uma estrela). MAE/RMSE: "qual o erro médio em estrelas?" — o resumo do artigo, mantido para comparabilidade. F1 macro: "o desempenho é uniforme entre classes?" — aqui quase igual à acurácia (ex.: SVM 0,4760 contra 0,4868) porque as classes são balanceadas (11.5); com desequilíbrio as duas se separariam.
- **A AUC do artigo é a mais "estreita" das métricas**: olha só o extremo positivo (P(4)+P(5) binarizado), um único ponto operacional. Por isso reordena pares vizinhos (SVM à frente do GBT) e convive com valores por scores contínuos bem maiores (ex.: XGBoost 0,9005 por probabilidades contra 0,8117 binária).
- **Para o slide: apresentar acurácia + Acc±1 + MAE juntos e a matriz de confusão ao lado** — acerto exato, erro tolerável e erro médio, com a distribuição real dos erros.

**Tempos de treinamento** (`consolidacao_tempos_treinamento.{csv,md}`; busca = `RandomizedSearchCV` + refit no treino completo, folds = reajuste do melhor modelo por fold):

| Modelo | Ambiente | Busca + refit | Folds + artefatos | Observação |
| --- | --- | ---: | ---: | --- |
| Regressão Logística (baseline) | local (verificação da Tarefa 24) | 20,9 s | n/d | treino único, sem busca |
| SVM linear (LinearSVC) | Colab | 155,6 s | n/d | busca exaustiva (7 candidatos) |
| Gradient Boosting | local (16 threads, `n_jobs=8`) | 2.407,8 s (≈ 40 min) | 314,3 s | 100 candidatos |
| XGBoost | local (`n_jobs=2`) | 17.287 s (≈ 4,8 h) | 4.183 s (≈ 1,2 h) | 10 candidatos |
| Random Forest | Colab (2 vCPU) | 2.631,1 s (≈ 44 min) | 181,1 s | 27 candidatos |

- **Os tempos NÃO são comparáveis entre linhas** (Colab de 2 vCPU, local com 8–16 threads, XGBoost com `n_jobs=2` por restrição de hardware). A única comparação de tempo controlada do projeto está na seção 9: AG (95 s) contra GridSearchCV (225 s) contra busca aleatória (99 s), com o mesmo `--n-jobs 6` e o mesmo protocolo.
- **A representação também é uma decisão de custo.** O SVM com as 58 features levou ≈ 7,6 h de busca no protocolo do artigo (seção 3.5); o SVM linear sobre TF-IDF, com busca exaustiva, levou 155,6 s — três ordens de magnitude — e ficou melhor em todas as métricas (seção 3.5).
- **O modelo mais barato é o melhor do projeto**: a LR (20,9 s, treino único) encabeça a seção 11.2. Para este problema (28.500 colunas esparsas, ~41 mil documentos), representação linear + modelo linear é o melhor custo-benefício; os ensembles de árvores pagam o preço da dimensionalidade sem ganho de métrica.

### 11.5 Justificativa empírica da não aplicação de SMOTE

**O problema que o SMOTE resolve não existe nesta base.** SMOTE ("Synthetic Minority Over-sampling Technique") gera exemplos sintéticos das classes minoritárias por interpolação entre vizinhos. No `train.csv`, as classes já vêm balanceadas — o artigo aplica o *undersampling* antes de distribuir a base (seção 2.6) — e a distribuição é praticamente uniforme:

| Nota (treino, `train.csv`) | 1 estrela | 2 estrelas | 3 estrelas | 4 estrelas | 5 estrelas |
| --- | ---: | ---: | ---: | ---: | ---: |
| Avaliações | 8.234 | 8.234 | 8.235 | 8.235 | 8.234 |

(41.172 linhas no CSV; o pipeline TF-IDF remove 1 texto vazio → 41.171. No teste: 2.059/2.059/2.058/2.058/2.059.) A razão entre a classe maior e a menor é 8.235/8.234 ≈ 1,0001 — não há minoria a sintetizar.

Evidências nos resultados versionados:

- **O classificador "majoritária" acerta 0,19996** (≈ 1/5; MAE 1,2002 — `baseline_logreg.json`): nenhum ganho vindo de uma classe dominante, que é o sintoma que o SMOTE combate.
- **F1 macro ≈ F1 weighted nos modelos que registram as duas métricas** (diferença ≤ 0,0001: SVM 0,4760/0,4761; GBT 0,4816/0,4816; XGBoost 0,4703/0,4704; RF 0,4268/0,4268; na LR, o JSON da Issue 7 não registra F1 weighted — a reexecução de verificação dá 0,4850/0,4850, em `baseline_logreg_acc_adjacent.json`). Com desequilíbrio real, a média por classe e a média por exemplo divergem; aqui não divergem.
- **Todas as notas são aprendidas** (F1 por classe do SVM: 0,588/0,366/0,348/0,408/0,670). A dificuldade está nas notas intermediárias, cujo vocabulário se sobrepõe — elogios e ressalvas na mesma avaliação (`mas`/`porem` lideram a nota 3 no SHAP, seção 8.5) —, que é uma dificuldade **semântica**, não de escassez de exemplos. Reamostrar as notas 2–4 não criaria informação que separe essas avaliações.

**Por que SMOTE seria inadequado aqui mesmo se houvesse desequilíbrio.** A matriz TF-IDF tem norma L2 = 1 por documento e esparsidade de 99,91% (≈ 25 termos não nulos por documento; `data/processed/tfidf_stats.json`). Interpolar linearmente dois desses vetores produz um vetor denso-cheio de termos misturados que não corresponde a nenhuma avaliação real — sintetiza coocorrências artificiais, degrada a esparsidade (e o custo) e pode poluir o vocabulário efetivo. Para desequilíbrio em texto esparso, as alternativas idiomáticas são pesos de classe (`class_weight="balanced"`, já avaliado na busca da seção 9.2 sem efeito mensurável — o melhor candidato do grid o usa e empatou com a configuração sem ele) ou o próprio *undersampling* do artigo, desnecessário porque a base já vem balanceada.

**Decisão: não aplicar SMOTE**, com esta justificativa registrada no roteiro da apresentação. A limitação real da base (duplicatas treino/teste, seção 7.4) é outro problema e continua registrada.

### 11.6 Resumo dos comparativos para a apresentação

| Experimento | Comparação | Resultado-chave | Conclusão | Seção |
| --- | --- | --- | --- | --- |
| Tabela 3 × TF-IDF | XGBoost 58 features × XGBoost + TF-IDF | MAE 0,9499 → 0,7392; RMSE 1,3721 → 1,1480; AUC 0,7390 → 0,8088 | TF-IDF à frente com folga, com ressalvas de protocolo | 11.1 |
| Classificação | 5 modelos TF-IDF no teste oficial | LR 0,4898/0,8702 (acc/Acc±1) lidera; RF 0,4489/0,7978 em último | Linear + TF-IDF é o melhor custo-benefício | 11.2 |
| Matrizes de confusão | 5 modelos, lado a lado | Erros concentram-se em ±1 estrela; RF superprevê 5★ (3.332/2.059) | Notas intermediárias são a dificuldade real | 11.3 |
| Métricas | Classificação × regressão + tempos | Acurácia/Acc±1/MAE contam a mesma história; LR é o modelo mais barato e o melhor | Métrica não muda o ranking; muda a leitura | 11.4 |
| SMOTE | Aplicar ou não | Classes já balanceadas (8.234/8.235); F1 macro ≈ weighted | Não aplicar; justificativa empírica registrada | 11.5 |
| AG × GridSearchCV | LinearSVC + TF-IDF, mesmos folds | CV 0,4814 × 0,4810; busca 95 s × 225 s | Qualidade equivalente com 58% menos tempo; não supera busca aleatória | 9 |
| Encoders de `categoria` | OneHot, Ordinal, Target × TF-IDF puro | Melhor Δ F1 macro +0,0017 (OneHot), abaixo do ruído | Equivalente; `categoria` segue fora de `X` | 10 |
| SHAP (4 modelos) | SVM linear, XGBoost, RF, GBT | `nao`/`mas`/`bom`/`otimo` dominam; nota 3 = `mas`/`porem` | Negação e contraste pesam tanto quanto os adjetivos | 8, 8.5 |

### 11.7 Como reproduzir

```bash
python scripts/verify_baseline_acc_adjacent.py   # Acc±1 da LR + validação da matriz versionada (~1 min)
python scripts/consolidar_apresentacao.py        # tabelas + figura lado a lado (lê results/; não treina)
python -m pytest tests/test_consolidar_apresentacao.py tests/test_verify_baseline_acc_adjacent.py
```

A figura das matrizes exige os cinco PNGs em `results/figures/` (todos versionados). Os números citados nesta seção vêm dos JSON/CSV versionados em `results/metrics/`; nenhum treino foi executado para esta consolidação, exceto a reexecução de verificação da LR.

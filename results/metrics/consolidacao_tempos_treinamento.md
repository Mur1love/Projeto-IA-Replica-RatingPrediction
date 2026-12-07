# Tempos de treinamento — modelos TF-IDF

| Modelo | Ambiente | Busca + refit | Folds + artefatos | Observação |
| --- | ---: | ---: | ---: | ---: |
| Regressão Logística + TF-IDF (baseline) | local (verificação desta tarefa) | 20,9 s | n/d | treino único, sem busca |
| SVM linear (LinearSVC) + TF-IDF | Colab | 155,6 s | n/d | busca exaustiva (7 candidatos) |
| Gradient Boosting + TF-IDF | local | 2.407,8 s | 314,3 s |  |
| XGBoost + TF-IDF | local | 17.287 s (≈ 4,8 h) | 4.183 s (≈ 1,2 h) |  |
| Random Forest + TF-IDF | Colab | 2.631,1 s | 181,1 s |  |

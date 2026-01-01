🎯 Objetivo do exemplo

Demonstrar como o PCA (Principal Component Analysis) pode:

Reduzir dados correlacionados

Diminuir a dimensionalidade

Impactar (positiva ou negativamente) o desempenho de um modelo de Machine Learning

Vamos comparar:

Modelo SEM PCA

Modelo COM PCA


📊 Dataset escolhido

Usaremos o Breast Cancer Wisconsin Dataset, porque:

Possui atributos fortemente correlacionados

É padrão acadêmico

Evita distrações com pré-processamento complexo


🧠 Modelo de Machine Learning

👉 Logistic Regression, pois:

É sensível à multicolinearidade

Deixa o efeito do PCA bem evidente


🧪 Métricas analisadas

Accuracy

Precision

Recall

F1-score


📈 Interpretação esperada dos resultados

🔍 Redução de dimensionalidade

Dataset original: 30 atributos

Após PCA (95% da variância): ~10 a 12 componentes

👉 Forte evidência de correlação entre atributos originais


📊 Comparação típica de desempenho

Modelo	Accuracy	Observação
Sem PCA	~0.97	Modelo completo, mas com multicolinearidade
Com PCA	~0.96–0.97	Desempenho semelhante, com menos atributos

⚠️ Pequena perda de acurácia pode ocorrer — mas com ganho de simplicidade e robustez


🧠 Análise conceitual (nível professor 👨‍🏫)

✔️ Vantagens do PCA

Remove multicolinearidade

Reduz dimensionalidade

Acelera treinamento

Ajuda modelos lineares (Regressão, SVM)


❌ Desvantagens

Perda de interpretabilidade

Componentes não têm significado direto

Pode prejudicar modelos baseados em árvores (Random Forest, XGBoost)


📌 Quando usar PCA?

✅ Regressão Linear / Logística
✅ SVM
✅ KNN
✅ Dados com alta correlação

❌ Árvores de decisão
❌ Random Forest
❌ Modelos que não sofrem com multicolinearidade


🎓 Sugestão didática (se quiser usar em aula)

Você pode:

Mostrar a matriz de correlação antes

Comparar tempo de treinamento

Plotar a variância acumulada do PCA

Pedir aos alunos para testar outros modelos
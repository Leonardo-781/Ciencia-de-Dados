# Trabalho de Ciência de Dados - Análise de Crédito

## 📋 Descrição do Projeto

Este projeto realiza análise completa de dados de crédito incluindo:
- **Pré-processamento** de dados
- **Classificação** usando K-NN e Árvore de Decisão
- **Clusterização** usando K-Means e DBSCAN

## 📂 Estrutura dos Dados

### Bases de Entrada (coloque os arquivos CSV nesta pasta):

1. **Emprestimos.csv** - Base principal com dados demográficos
2. **Serasa.csv** - Histórico do cliente em outras instituições
3. **Empréstimos_passados.csv** - Histórico interno do cliente

### Campo TARGET:
- **0 (Aprovado/Saudável)**: Cliente sem dificuldades de pagamento
- **1 (Reprovado/Risco)**: Cliente com dificuldades de pagamento

## 🚀 Como Executar

### 1. Pré-requisitos

```bash
pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn
```

### 2. Preparar os Dados

Coloque os três arquivos CSV na pasta do projeto:
- Emprestimos.csv
- Serasa.csv  
- Empréstimos_passados.csv

### 3. Executar a Análise

```bash
python analise_completa.py
```

## 📊 Outputs Gerados

### Bases de Dados:
1. `base_integrada_bruta.csv` - Dados integrados antes do pré-processamento
2. `base_preprocessada.csv` - Dados após pré-processamento
3. `base_com_metrica.csv` - Base com métrica calculada
4. `base_final_com_clusters.csv` - Base final com resultados de clustering

### Visualizações:
1. `matriz_confusao_knn.png` - Matriz de confusão K-NN
2. `matriz_confusao_arvore.png` - Matriz de confusão Árvore de Decisão
3. `importancia_features.png` - Importância das features
4. `clusters_kmeans.png` - Visualização dos clusters K-Means
5. `clusters_dbscan.png` - Visualização dos clusters DBSCAN
6. `comparacao_modelos.png` - Comparação geral dos modelos

## 📝 Etapas do Processamento

### 1. Pré-processamento
- ✅ Carregamento das três bases
- ✅ Seleção de campos relevantes
- ✅ Agregação de dados do Serasa (quantidade empréstimos, dívida atrasada, etc.)
- ✅ Agregação de dados de Empréstimos Passados (taxa rejeição, comparação solicitado vs aprovado)
- ✅ Integração das bases usando SK_ID_CURR
- ✅ Tratamento de valores nulos (mediana para numéricos, moda para categóricos)
- ✅ Encoding de variáveis categóricas
- ✅ Normalização dos dados
- ✅ Balanceamento com SMOTE

### 2. Métrica Customizada
- ✅ Seleção de 10 campos relevantes
- ✅ Aplicação de pesos conforme importância
- ✅ Cálculo do score final
- ✅ Validação com Estatística de Hopkins

### 3. Classificação

#### K-Nearest Neighbors (K-NN)
- ✅ Teste de diferentes valores de K (3, 5, 7, 9, 11, 15)
- ✅ Validação cruzada para seleção do melhor K
- ✅ Métricas: Acurácia, Precisão, Recall, F1-Score
- ✅ Matriz de confusão

#### Árvore de Decisão
- ✅ Teste de diferentes profundidades
- ✅ Validação cruzada
- ✅ Análise de importância das features
- ✅ Métricas completas
- ✅ Matriz de confusão

### 4. Clusterização

#### K-Means
- ✅ Configurado para 2 clusters
- ✅ Silhouette Score
- ✅ Análise dos perfis de cada cluster
- ✅ Visualização PCA 2D

#### DBSCAN
- ✅ Ajuste automático de parâmetros
- ✅ Forçado para 2 grupos
- ✅ Tratamento de pontos de ruído
- ✅ Silhouette Score
- ✅ Análise dos perfis
- ✅ Visualização PCA 2D

## 📈 Campos Selecionados

### Campos Obrigatórios (Empréstimos):
- SK_ID_CURR (ID)
- TARGET (Variável alvo)
- AMT_INCOME_TOTAL (Renda)
- AMT_CREDIT (Valor do crédito)
- NAME_EDUCATION_TYPE (Escolaridade)
- DAYS_BIRTH (Idade em dias)

### Campos Adicionais (Empréstimos):
- CODE_GENDER (Gênero)
- FLAG_OWN_CAR (Possui carro)
- FLAG_OWN_REALTY (Possui imóvel)
- CNT_CHILDREN (Número de filhos)
- NAME_INCOME_TYPE (Tipo de renda)
- NAME_FAMILY_STATUS (Estado civil)
- OCCUPATION_TYPE (Ocupação)
- EXT_SOURCE_1, 2, 3 (Scores externos)

### Campos Agregados (Serasa):
- Qtde_emprestimos_serasa
- Divida_atrasada_serasa
- Creditos_ativos_serasa
- Media_dias_credito_serasa
- Max_dias_atraso_serasa
- Total_credito_serasa
- Total_divida_serasa

### Campos Agregados (Empréstimos Passados):
- Qtde_tentativas_credito
- Taxa_rejeicao
- Razao_aprovado_solicitado
- Finalidade_mais_comum
- Categoria_bens_mais_comum

## 🎯 Métricas de Avaliação

### Classificação:
- Acurácia
- Precisão
- Recall
- F1-Score
- Matriz de Confusão

### Clusterização:
- Silhouette Score
- Distribuição dos clusters
- Perfil de cada cluster (taxa inadimplência, renda média, crédito médio)

---

## 🎬 Roteiro para Vídeo de Apresentação

1. **Introdução** (1-2 min)
   - Contexto do problema
   - Objetivos do trabalho

2. **Dados** (2-3 min)
   - Apresentação das 3 bases
   - Campos selecionados
   - Distribuição do TARGET

3. **Pré-processamento** (3-4 min)
   - Agregações realizadas
   - Tratamento de valores nulos
   - Balanceamento dos dados
   - Base final

4. **Classificação** (3-4 min)
   - Resultados K-NN
   - Resultados Árvore de Decisão
   - Comparação dos modelos
   - Features mais importantes

5. **Clusterização** (2-3 min)
   - Resultados K-Means
   - Resultados DBSCAN
   - Perfil dos clusters encontrados

6. **Conclusões** (1-2 min)
   - Principais insights
   - Próximos passos

## 💡 Dicas para Apresentação

1. **Backup**: Mantenha cópias dos códigos que funcionaram
2. **Vídeo**: Revise qualidade de imagem e som
3. **Linguagem**: Use linguagem impessoal
4. **Reprodutibilidade**: O relatório deve permitir repetir todo o trabalho

## 📚 Referências

- Scikit-learn Documentation: https://scikit-learn.org/
- Imbalanced-learn Documentation: https://imbalanced-learn.org/
- Pandas Documentation: https://pandas.pydata.org/


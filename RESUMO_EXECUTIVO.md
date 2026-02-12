# RESUMO EXECUTIVO - ANÁLISE DE CRÉDITO
## Trabalho de Ciência de Dados

---

## 📊 RESULTADOS PRINCIPAIS

### 1. PRÉ-PROCESSAMENTO ✅

**Base Integrada:**
- **Registros**: 307.511 clientes
- **Colunas**: 28 features após integração
- **Desbalanceamento**: 11,39:1 (91,93% aprovados vs 8,07% reprovados)

**Tratamentos Realizados:**
- ✓ Integração de 3 bases (empréstimos, serasa, histórico)
- ✓ Criação de 7 campos agregados do Serasa
- ✓ Criação de 5 campos agregados de empréstimos passados
- ✓ Imputação de valores nulos (mediana para numéricos, moda para categóricos)
- ✓ Normalização com StandardScaler
- ✓ Encoding de 9 variáveis categóricas
- ✓ Criação de métrica customizada com 10 campos

**Métrica Customizada (SCORE_METRICA):**
- Campos: AMT_INCOME_TOTAL (15%), AMT_CREDIT (15%), IDADE_ANOS (10%), etc.
- Normalizada com média ~0 e desvio padrão 0,38
- Hopkins Statistic: 0,9968 (dados com distribuição uniforme)

---

### 2. CLASSIFICAÇÃO 🎯

#### K-Nearest Neighbors (K-NN)

**Melhor Configuração**: K = 3

**Resultados no Teste:**
| Métrica | Valor |
|---------|-------|
| Acurácia | 73,85% |
| Precisão | 12,87% |
| Recall | 38,82% |
| F1-Score | 19,34% |

**Matriz de Confusão:**
- Verdadeiros Negativos (TN): 65.241
- Falsos Positivos (FP): 19.565
- Falsos Negativos (FN): 4.557
- Verdadeiros Positivos (TP): 2.891

**Interpretação:**
- O modelo identifica 38,82% dos clientes em risco (recall alto)
- Porém, tem baixa precisão (muitos falsos positivos)
- Adequado para estratégias conservadoras de risco

#### Árvore de Decisão

**Melhor Configuração**: Profundidade máxima = None (ilimitada)

**Resultados no Teste:**
| Métrica | Valor |
|---------|-------|
| Acurácia | 83,20% |
| Precisão | 13,58% |
| Recall | 20,15% |
| F1-Score | 16,22% |

**Matriz de Confusão:**
- Verdadeiros Negativos (TN): 75.250
- Falsos Positivos (FP): 9.556
- Falsos Negativos (FN): 5.947
- Verdadeiros Positivos (TP): 1.501

**Interpretação:**
- Melhor acurácia geral (83,20% vs 73,85%)
- Menor taxa de falsos positivos (9.556 vs 19.565)
- Mais conservadora em identificar risco
- Maior especificidade para clientes saudáveis

**Top 10 Features Mais Importantes (Árvore de Decisão):**
1. **Creditos_ativos_serasa** (12,17%) - Créditos ativos no Serasa
2. **Finalidade_mais_comum** (12,12%) - Propósito dos empréstimos
3. **SCORE_METRICA** (10,47%) - Métrica customizada
4. **Qtde_tentativas_credito** (9,10%) - Tentativas de crédito
5. **AMT_CREDIT** (6,11%) - Valor do crédito
6. **AMT_INCOME_TOTAL** (5,67%) - Renda total
7. **EXT_SOURCE_2** (4,79%) - Score externo 2
8. **EXT_SOURCE_3** (4,31%) - Score externo 3
9. **Categoria_bens_mais_comum** (4,26%) - Categoria de bens
10. **OCCUPATION_TYPE** (3,75%) - Tipo de ocupação

---

### 3. CLUSTERIZAÇÃO 🔍

#### K-Means (2 clusters)

**Silhouette Score**: 0,9946 (excelente)

**Distribuição:**
- Cluster 0: 307.510 clientes (100,0%)
  - Taxa de inadimplência: 8,07%
  - Renda média: R$ 168.417,99
  - Crédito médio: R$ 599.026,12
  
- Cluster 1: 1 cliente (0,0%)
  - Taxa de inadimplência: 100,00%
  - Renda média: R$ 117.000.000,00
  - Crédito médio: R$ 562.491,00

**Interpretação:**
- K-Means identificou um outlier extremo (renda de 117 milhões)
- Cluster principal contém clientes normais

#### DBSCAN (Density-Based)

**Silhouette Score**: 0,9679 (excelente)

**Configuração:**
- eps = 0.50
- min_samples = 5
- Amostragem de 50.000 registros (por restrição de memória)
- Propagação de rótulos com K-NN para dados completos

**Distribuição:**
- Cluster 0: 307.508 clientes (100,0%)
  - Taxa de inadimplência: 8,07%
  - Renda média: R$ 168.316,65
  - Crédito médio: R$ 599.023,27
  
- Cluster -1: 3 clientes (0,0%) - Pontos de ruído
  - Taxa de inadimplência: 33,33%
  - Renda média: R$ 49.500.030,00
  - Crédito médio: R$ 879.331,50

**Interpretação:**
- DBSCAN identificou 3 outliers (clientes muito diferentes)
- Cluster principal com características similares ao K-Means

---

## 📁 ARQUIVOS GERADOS

**Dados:**
1. `base_integrada_bruta.csv` - Base integrada bruta
2. `base_preprocessada.csv` - Base pré-processada
3. `base_com_metrica.csv` - Base com métrica
4. `base_final_com_clusters.csv` - Base final com clusters

**Visualizações:**
5. `matriz_confusao_knn.png` - Matriz de confusão K-NN
6. `matriz_confusao_arvore.png` - Matriz de confusão Árvore
7. `importancia_features.png` - Top 10 features
8. `clusters_kmeans.png` - Visualização K-Means (PCA)
9. `clusters_dbscan.png` - Visualização DBSCAN (PCA)
10. `comparacao_modelos.png` - Comparação geral

---

## 🎯 CONCLUSÕES

### Classificação
- **Melhor modelo**: Árvore de Decisão (maior acurácia)
- **Foco de risco**: K-NN (maior recall para clientes em risco)
- **Desafio**: Desbalanceamento classe de risco (1 para 11)
- **Solução**: SMOTE no treino, sem balanceamento no teste

### Clusterização
- **Descoberta**: Dados com baixa natureza de clusterização (Hopkins = 0,9968)
- **Utilidade**: Ambos os algoritmos identificam outliers/clientes especiais
- **Aplicação**: Segmentação limitada; outliers devem ser tratados diferentemente

### Recomendações
1. **Curto Prazo**: Usar Árvore de Decisão para aprovação (maior acurácia)
2. **Médio Prazo**: Implementar análise de outliers (K-Means/DBSCAN)
3. **Longo Prazo**: Coletar mais dados de classe de risco (melhorar balanceamento)
4. **Estratégias**: Crédito diferenciado para outliers de alta renda


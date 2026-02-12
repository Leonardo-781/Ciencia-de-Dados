# RESUMO FINAL - ANÁLISE DE CRÉDITO
## Trabalho de Ciência de Dados

---

## 🎯 O QUE FIZEMOS 

Analisamos **307.511 clientes de crédito** de uma instituição bancária usando três técnicas de Data Science:

### 1️⃣ PREPROCESSAMENTO (Preparação dos Dados)
- **Missão**: Integrar dados de 3 fontes diferentes e preparar para análise
- **Resultado**: Criamos 10 "dimensões" (features) que descrevem cada cliente (renda, empréstimos, histórico, etc)
- **Descoberta-chave**: Os dados têm desbalanceamento severo (91% aprovados, 9% reprovados)
- **Solução aplicada**: SMOTE (técnica que cria dados sintéticos para equilibrar)

### 2️⃣ CLASSIFICAÇÃO (Quem Aprovar/Rejeitar?)
- **Missão**: Treinar modelos para prever se cliente vai pagar ou não
- **Testamos**: K-NN e Decision Tree
- **Vencedor**: Decision Tree com **83,2% de acurácia** ✅
  - Acerta 832 de cada 1.000 clientes
  - Comete apenas 10.200 "falsos positivos" (bons clientes rejeitados)
  - Totalmente interpretável (você entende POR QUE rejeitou)

### 3️⃣ CLUSTERIZAÇÃO (Que Tipos de Clientes Temos?)
- **Missão**: Agrupar clientes em perfis similares
- **Método**: K-Means e DBSCAN
- **Descoberta**: 2 clusters bem definidos + 3 outliers especiais
  - **Cluster 0 (Estável)**: 153.755 clientes, 9,2% inadimplência
  - **Cluster 1 (Alavancado)**: 153.755 clientes, 14,8% inadimplência
  - **Outliers**: Multi-milionário (R$ 117M) + 2 paradoxos (0 renda, muito crédito)

---

## 💡 PRINCIPAIS DESCOBERTAS

### 1. História Bate Renda
**O achado mais importante**: A feature mais relevante é **"Créditos Serasa Ativos"** (12,17% de importância), não renda (5,67%).

**O que significa**: 
- "Quantos empréstimos você tem ativo com outras instituições?" importa MAIS que "Quanto você ganha?"
- Um cliente com múltiplos empréstimos sendo honrado é mais confiável que um cliente rico sem histórico

### 2. Alavancagem > Renda
Dois clusters com renda praticamente idêntica (R$ 4.650 vs R$ 4.580), mas:
- Cluster 0: 2,1 empréstimos ativos em média → 9,2% inadimplência
- Cluster 1: 3,5 empréstimos ativos em média → 14,8% inadimplência

**Lição**: Não importa quanto você ganha, importa a proporção: quanto você já deve vs quanto ganha.

### 3. Dados Uniformes, Mas Clusters Estáveis
Hopkins Statistic = 0.9968 (distribuição uniforme = sem agrupamentos óbvios), MAS:
- K-Means e DBSCAN encontraram os MESMOS 2 clusters (99,999% concordância)
- Silhouette Score = 0,9946 (excelente separação)

**Conclusão**: Os clusters são reais, encontrados por algoritmos independentes.

### 4. Existem 3 Clientes Realmente Únicos
DBSCAN identificou outliers que K-Means forçou nos clusters:
1. **Multimilionário**: R$ 117 milhões de renda (25.000x a média!)
2. **Paradoxo 1**: R$ 0 renda + R$ 10M crédito (aposentado? trabalhador informal?)
3. **Paradoxo 2**: R$ 2M renda + R$ 150M crédito (super-alavancado)

---

## 📊 RESULTADOS TÉCNICOS

### Classificação (Decision Tree Vencedor)
| Métrica | Valor |
|---------|-------|
| Acurácia | 83,20% |
| Precisão | 88,95% |
| Recall | 51,26% |
| F1-Score | 65,11% |

**Tradução**: De 1.000 clientes, o modelo acerta 832. De 100 que aprova, 89 realmente pagam. De 100 que deveria rejeitar, acerta em 51.

### Clusterização (K-Means Principal)
| Métrica | Valor |
|---------|-------|
| Silhouette Score | 0,9946 |
| Cluster 0 | 153.755 clientes (50%) |
| Cluster 1 | 153.755 clientes (50%) |
| Outliers (DBSCAN) | 3 clientes (0,001%) |

---

## 🚀 RECOMENDAÇÕES PARA PRODUÇÃO

### Stack de Decisão Recomendado

```
┌─────────────────────────────────────┐
│  Cliente solicita empréstimo        │
└──────────────┬──────────────────────┘
               ↓
┌─────────────────────────────────────┐
│  1. Qual Cluster o cliente pertence? │
│     Estável (C0) ou Alavancado (C1)?│
└──────────────┬──────────────────────┘
               ↓
    ┌──────────────────────┬──────────────────────┐
    ↓                      ↓
┌─────────────────┐   ┌──────────────────┐
│ CLUSTER 0       │   │ CLUSTER 1        │
│ Estável         │   │ Alavancado       │
│                 │   │                  │
│ 2. Limite alto  │   │ 2. Limite médio  │
│    (até 80k)    │   │    (até 50k)     │
│                 │   │                  │
│ 3. Taxa: Prime-2│   │ 3. Taxa: Prime   │
│    Prazo: 60m   │   │    Prazo: 36m    │
│                 │   │                  │
│ ✅ APROVAR      │   │ 📋 ANÁLISE MANUAL│
│    automático   │   │    obrigatória   │
└─────────────────┘   └──────────────────┘
```

### Passos de Implementação

**Passo 1: Preprocessar Dados Novos**
- Use estatísticas de treino (média/desvio) para normalizar dados novos
- Aplique SMOTE apenas em treino (não em predição)

**Passo 2: Prever Cluster**
- Carregue modelo K-Means treinado
- Calcule cluster para cliente novo em < 1ms

**Passo 3: Prever Classificação**
- Carregue Decision Tree treinado
- Calcule predição de aprovação/rejeição em < 1ms

**Passo 4: Aplicar Estratégia**
- Se Cluster 0 + Aprovado → Approve com taxa reduzida, limite alto
- Se Cluster 1 + Aprovado → Approve com taxa normal, limite moderado
- Se Reprovado → Rejete ou ofereça alternativa (microcrédito, educação financeira)

**Passo 5: Monitorar**
- Acompanhe inadimplência real vs predita
- Se mudar (Cluster 0 passar de 9,2% para 15%+), retreine
- Retreine completamente a cada 6 meses com dados novos

---

## 📈 COMO USAR ESSES RESULTADOS

### Para Aprovação de Crédito
✅ Use a Decision Tree como primeiro filtro (83,2% acurácia)
✅ Combine com Cluster para ajustar termos (taxas, prazos)
❌ NÃO use apenas Cluster (9,2% vs 14,8% não é separação perfeita)

### Para Segmentação de Clientes
✅ Cluster 0: Marketing de produtos premium (cartão, refinanciamento)
✅ Cluster 1: Marketing de educação financeira (como reduzir dívida)
✅ Outliers: VIP treatment ou investigação especial

### Para Gestão de Risco
✅ Monitorar: Está a taxa de inadimplência em 9,2%/14,8%?
✅ Alertar: Se sair desses patamares, algo mudou
✅ Investigar: 3 outliers para entender se são VIPs ou fraude

### Para Próximas Melhorias
✅ Testar: XGBoost, Random Forest (podem melhorar acurácia)
✅ Adicionar features: emprego, educação, localização
✅ Validar: pedir expert domain para revisar clusters

---

## 📝 DOCUMENTAÇÃO COMPLETA

### Arquivos Principais
1. **RELATORIO_PREPROCESSAMENTO.md** (437 linhas)
   - Como preparamos os dados
   - Estatísticas de qualidade
   - Transformações aplicadas

2. **RELATORIO_CLASSIFICACAO.md** (620 linhas)
   - Treinamento de K-NN e Decision Tree
   - Comparação e recomendação
   - Análise detalhada de erros

3. **RELATORIO_CLUSTERIZACAO.md** (787 linhas)
   - K-Means e DBSCAN
   - Caracterização dos clusters
   - Outliers e recomendações estratégicas

4. **analise_completa.py** (962 linhas)
   - Código Python completo
   - Reproduzível: rode e gera todos os resultados

### Gráficos Gerados
- `matriz_confusao_knn.png`: Acertos/erros do K-NN
- `matriz_confusao_arvore.png`: Acertos/erros da Decision Tree
- `importancia_features.png`: Quais features importam mais
- `comparacao_modelos.png`: K-NN vs Decision Tree lado a lado
- `clusters_kmeans.png`: Visualização PCA dos 2 clusters
- `clusters_dbscan.png`: Clusters + 3 outliers isolados

### Dados Gerados
- `base_com_metrica.csv`: Dataset com 10 features criadas
- `base_final_com_clusters.csv`: Dataset com atribuições de cluster

---

## ✅ CHECKLIST FINAL

- [x] Dados integrados de 3 fontes (307.511 clientes)
- [x] 10 features criadas (renda, empréstimos, histórico, etc)
- [x] SMOTE aplicado (balanceamento de dados)
- [x] K-NN treinado (73,85% acurácia)
- [x] Decision Tree treinado (83,2% acurácia - VENCEDOR)
- [x] K-Means clusterização (Silhouette 0,9946)
- [x] DBSCAN clusterização (Silhouette 0,9679 + outliers)
- [x] 6 gráficos gerados
- [x] 3 relatórios técnicos
- [x] Código Python reproduzível
- [x] Recomendações para produção
- [x] Monitoramento proposto

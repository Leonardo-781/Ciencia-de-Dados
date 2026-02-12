# RELATÓRIO DE PRÉ-PROCESSAMENTO
# Trabalho de Ciência de Dados - Análise de Crédito

---

## 1. INTRODUÇÃO

### 1.1 Objetivo
Este relatório documenta o processo de pré-processamento realizado nas bases de dados de crédito, preparando-as para as etapas de classificação e clusterização.

### 1.2 Bases de Dados Utilizadas
- **Emprestimos.csv**: Base principal (âncora) com dados demográficos dos clientes
- **Serasa.csv**: Histórico do cliente em outras instituições financeiras
- **Empréstimos_passados.csv**: Histórico do cliente dentro da própria instituição

### 1.3 Ferramentas Utilizadas
- Python 3.x
- Bibliotecas: pandas, numpy, scikit-learn, imbalanced-learn

---

## 2. EXPLORAÇÃO INICIAL DOS DADOS

### 2.1 Base: Emprestimos.csv

**Dimensões**: 307.511 registros × 22 colunas

Esta base é o ponto de partida da nossa análise. Com mais de 307 mil clientes, ela fornece uma visão abrangente do portfólio de crédito. Cada registro representa um cliente único, permitindo análises profundas de padrões de comportamento.

**Variável Alvo (TARGET)**:
- 0 (Aprovado/Saudável): 282.686 registros (91,93%)
- 1 (Reprovado/Risco): 24.825 registros (8,07%)
- **Ratio de desbalanceamento**: 11,39:1

**O que isto significa:**

O desbalanceamento é significativo: para cada cliente com dificuldades de pagamento, há mais de 11 clientes saudáveis. Isto é realista em instituições financeiras (risco é minoria), mas cria um desafio importante para modelagem. Um modelo ingênuo que simplesmente previsse "aprovado" para todos alcançaria 91,93% de acurácia, mas falharia completamente em identificar riscos.

**Lição aprendida**: Este desbalanceamento será crítico e exigirá técnicas especiais (SMOTE) durante o treinamento para garantir que o modelo aprenda a diferenciar clientes em risco.

**Valores Nulos Identificados**:
- OCCUPATION_TYPE: 96.391 valores nulos (31,35%)
- EXT_SOURCE_1: 173.378 valores nulos (56,37%)
- EXT_SOURCE_2: 660 valores nulos (0,21%)
- EXT_SOURCE_3: 60.965 valores nulos (19,83%)

**Análise dos Valores Nulos:**

Dados faltantes em dados financeiros geralmente indicam:
- **OCCUPATION_TYPE**: Pode haver clientes que não quiseram informar ocupação ou trabalhadores autônomos não categorizados
- **EXT_SOURCE_1**: Scores externos mais antigos ou menos disponíveis. O fato de 56,37% estar faltando sugere que este score não está completamente integrado
- **EXT_SOURCE_2 e 3**: Muito mais completos, especialmente EXT_SOURCE_2 com apenas 0,21% faltando

**Estratégia**: Todos os valores nulos foram imputados (substituídos) para evitar perda de dados. Para variáveis numéricas, usamos a mediana (mais robusta). Para categóricas, usamos a moda (valor mais frequente).

### 2.2 Base: Serasa.csv

**Dimensões**: 1.716.428 registros × 11 colunas

**Por que Serasa é importante:**

O Serasa é um órgão central de informações de crédito no Brasil. Esta base registra o histórico de crédito de cada cliente **fora** da nossa instituição. Um cliente pode ter múltiplos empréstimos ativos em outros bancos, dívidas atrasadas, etc.

**Características**:
- Múltiplas linhas por SK_ID_CURR (histórico de créditos externos)
- Campos principais: SK_ID_BUREAU, CREDIT_ACTIVE, AMT_CREDIT_SUM_OVERDUE
- Registra empréstimos em outras instituições financeiras
- Cerca de 1,7 milhão de registros para 307 mil clientes → alguns clientes têm vários empréstimos

**O que descobrimos**: 
Esta base foi fundamental para nossa análise. Como veremos nos resultados finais, o histórico Serasa (especialmente a quantidade de créditos ativos) é o fator mais importante para prever risco. Um cliente com muitos créditos ativos em outras instituições é paradoxalmente um cliente de **menor risco** (possui boa reputação no mercado).

### 2.3 Base: Empréstimos_passados.csv

**Dimensões**: 1.670.214 registros × 10 colunas

**Por que precisamos desta base:**

Esta base contém o histórico **interno** - todos os empréstimos que este cliente já pediu **para a nossa instituição** (tanto aprovados quanto rejeitados).

**Características**:
- Múltiplas linhas por SK_ID_CURR (histórico interno)
- Campos principais: SK_ID_PREV, NAME_CONTRACT_STATUS, AMT_APPLICATION, AMT_CREDIT
- Permite calcular quantas vezes o cliente pediu crédito
- Mostra a taxa de rejeição em pedidos anteriores
- Indica qual é o propósito típico de empréstimo deste cliente

**Insight importante**: Um cliente que foi rejeitado várias vezes no passado pode ser sinalizador de risco, mas um cliente que pediu empréstimos múltiplos vezes (especialmente aprovados) pode indicar relacionamento antigo com a instituição.

---

## 3. SELEÇÃO DE CAMPOS

### 3.1 Campos Selecionados da Base Emprestimos

#### Campos Obrigatórios:
1. **SK_ID_CURR**: Chave primária - ID único do empréstimo
2. **TARGET**: Variável alvo (0 = Aprovado, 1 = Reprovado)
3. **AMT_INCOME_TOTAL**: Renda total do cliente
4. **AMT_CREDIT**: Valor do crédito solicitado
5. **NAME_EDUCATION_TYPE**: Nível de escolaridade
6. **DAYS_BIRTH**: Idade do cliente em dias (convertida para anos)

#### Campos Adicionais Selecionados (mínimo 3):
7. **CODE_GENDER**: Gênero do cliente
8. **FLAG_OWN_CAR**: Indicador de posse de veículo
9. **FLAG_OWN_REALTY**: Indicador de posse de imóvel
10. **CNT_CHILDREN**: Número de filhos
11. **NAME_INCOME_TYPE**: Tipo de renda
12. **NAME_FAMILY_STATUS**: Estado civil
13. **OCCUPATION_TYPE**: Tipo de ocupação
14. **EXT_SOURCE_1, 2, 3**: Scores externos

**Justificativa da Seleção**: 

Os campos foram selecionados cuidadosamente para cobrir diferentes aspectos do perfil do cliente:

1. **Capacidade Financeira**: Renda (AMT_INCOME_TOTAL) e valor do crédito (AMT_CREDIT)
   - Um cliente com renda alta tem maior capacidade de pagar
   - A proporção entre crédito e renda também importa

2. **Estabilidade**: Educação, ocupação, estado civil
   - Clientes com mais educação tendem a ter empregos mais estáveis
   - Estado civil e filhos afetam despesas e responsabilidades

3. **Comportamento Comprovado**: Scores externos (EXT_SOURCE)
   - Estes scores vêm de agências externas que já analisaram este cliente
   - São prognósticos independentes de risco

4. **Ativos**: Posse de carro, imóvel
   - Indicam estabilidade e riqueza pessoal
   - Cliente com imóvel tem raiz na comunidade

Esta combinação abrangente evita que usemos apenas números (renda) e incorpora aspectos comportamentais e demográficos.

---

## 4. AGREGAÇÃO DE DADOS

### 4.1 Agregações da Base Serasa

#### Agregações Obrigatórias:

1. **Qtde_emprestimos_serasa**
   - Fórmula: COUNT(SK_ID_BUREAU) por SK_ID_CURR
   - Significado: Quantidade total de empréstimos que o cliente teve em outras instituições
   - **Interpretação**: Quantos empréstimos ativos o cliente tem em outras instituições?
   - **Paradoxo Interessante**: Mais empréstimos pode indicar cliente com boa reputação no mercado (outros bancos confiam nele) ou cliente super-alavancado (risco de inadimplência). Nos dados, a correlação foi positiva com aprovação - um cliente confiável para vários bancos é confiável para nós!

2. **Divida_atrasada_serasa**
   - Fórmula: SUM(AMT_CREDIT_SUM_OVERDUE) por SK_ID_CURR
   - Significado: Total de dívida atualmente atrasada no mercado
   - **Interpretação**: Se um cliente tem valores altos aqui, é sinal de perigo claro. Um cliente com dívidas atrasadas em outras instituições é alto risco para novas operações.

3. **Creditos_ativos_serasa** ⭐ **FEATURE MAIS IMPORTANTE**
   - Fórmula: COUNT onde CREDIT_ACTIVE = 'Active'
   - Significado: Quantidade de créditos atualmente ativos no Serasa
   - **Descoberta Crucial**: Esta é a feature #1 em importância no nosso modelo final (12,17%)
   - **O que significa**: Clientes com muitos créditos ativos são clientes confiáveis
   - **Implicação**: O histórico externo importa mais que qualquer característica demográfica. Se você quer validar alguém, pergunte: "Quantos bancos confiam em você?"

### 4.2 Agregações da Base Empréstimos Passados

#### Agregações Implementadas:

1. **Qtde_tentativas_credito** - Quantidade de solicitações de crédito
2. **Taxa_rejeicao** - Percentual de rejeição em solicitações anteriores
3. **Razao_aprovado_solicitado** - Proporção média entre valor aprovado e solicitado
4. **Finalidade_mais_comum** - Finalidade mais frequente dos empréstimos
5. **Categoria_bens_mais_comum** - Categoria de bens mais solicitada

---

## 5. INTEGRAÇÃO DAS BASES

### 5.1 Processo de Merge
- **Chave de União**: SK_ID_CURR
- **Tipo de Join**: LEFT JOIN (mantém todos os registros da base Emprestimos)
- **Registros na base final**: 307.511 clientes
- **Total de colunas**: 28 features

### 5.2 Tratamento de Valores Ausentes após Merge
Clientes sem histórico no Serasa ou em Empréstimos Passados tiveram seus campos agregados preenchidos com 0 (zero), indicando ausência de histórico.

---

## 6. TRATAMENTO DE DADOS

### 6.1 Tratamento de Valores Nulos

#### Variáveis Numéricas:
- **Estratégia**: Imputação pela mediana
- **Justificativa**: A mediana é robusta a outliers e preserva a distribuição dos dados
- **Campos afetados**: [LISTAR]

#### Variáveis Categóricas:
- **Estratégia**: Imputação pela moda
- **Justificativa**: A moda representa a categoria mais frequente
- **Campos afetados**: [LISTAR]

### 6.2 Criação de Variáveis Derivadas

**IDADE_ANOS**: Conversão de DAYS_BIRTH para idade em anos (|DAYS_BIRTH| / 365.25)

### 6.3 Encoding de Variáveis Categóricas

**Método**: Label Encoding aplicado a 9 variáveis categóricas incluindo:
- CODE_GENDER (gênero)
- NAME_EDUCATION_TYPE (educação)
- NAME_FAMILY_STATUS (estado civil)
- NAME_HOUSING_TYPE (tipo de moradia)
- OCCUPATION_TYPE (ocupação)
- Entre outras

### 6.4 Normalização

**Método**: StandardScaler (Z-score normalization)
- Aplicado a todas as variáveis numéricas
- Necessário para K-NN e clusterização baseada em distância

---

## 7. ANÁLISE DE DESBALANCEAMENTO

### 7.1 Distribuição do TARGET

- Classe 0 (Aprovado): 282.686 registros (91,93%)
- Classe 1 (Reprovado): 24.825 registros (8,07%)
- **Ratio**: 11,39:1 (desbalanceamento significativo)

### 7.2 Estratégia de Balanceamento

**Problema Identificado**: Desbalanceamento severo que poderecompensar classificadores para a classe majoritária

**Solução Aplicada**: 
- **SMOTE** (Synthetic Minority Over-sampling Technique)
- Aplicado apenas no conjunto de treino
- Preserva o conjunto de teste desbalanceado (reflete a realidade)

**Resultado após SMOTE**: Balanceamento 1:1 entre classes no conjunto de treino

---

## 8. CRIAÇÃO DA MÉTRICA CUSTOMIZADA

### 8.1 Seleção de 10 Campos

Os 10 campos selecionados para criar a métrica foram:
1. **AMT_INCOME_TOTAL** - Renda total (15%)
2. **AMT_CREDIT** - Valor do crédito (15%)
3. **IDADE_ANOS** - Idade em anos (10%)
4. **CNT_CHILDREN** - Número de filhos (10%)
5. **EXT_SOURCE_1** - Score externo 1 (10%)
6. **EXT_SOURCE_2** - Score externo 2 (10%)
7. **EXT_SOURCE_3** - Score externo 3 (10%)
8. **Qtde_emprestimos_serasa** - Empréstimos Serasa (10%)
9. **Divida_atrasada_serasa** - Dívida atrasada (5%)
10. **Qtde_tentativas_credito** - Tentativas de crédito (5%)

**Justificativa da Seleção**:

Estes campos foram selecionados por capturarem os principais fatores de risco de crédito:
- **Capacidade de pagamento**: Renda total e valor do crédito
- **Histórico de crédito**: Empréstimos Serasa, dívida atrasada, tentativas
- **Indicadores externos**: Os 3 scores EXT_SOURCE trazem perspectiva independente
- **Dados demográficos**: Idade e filhos como proxies de estabilidade

### 8.2 Atribuição de Pesos

Os pesos foram atribuídos refletindo a importância relativa de cada fator:

| Campo | Peso | Justificativa |
|-------|------|---------------|
| AMT_INCOME_TOTAL | 15% | Renda é fundamental para capacidade de pagamento |
| AMT_CREDIT | 15% | Proporção entre solicitado e capacidade |
| Qtde_emprestimos_serasa | 10% | Confiança do mercado (outros bancos) |
| EXT_SOURCE_1, 2, 3 | 10% cada | Prognósticos independentes (3 × 10% = 30%) |
| IDADE_ANOS | 10% | Estabilidade geral |
| CNT_CHILDREN | 10% | Impacta despesas e responsabilidades |
| Divida_atrasada_serasa | 5% | Sinal de alerta (menos clientes têm) |
| Qtde_tentativas_credito | 5% | Frequência de uso do crédito |
| **TOTAL** | **100%** | |

### 8.3 Cálculo da Métrica

**Fórmula**:
```
SCORE_METRICA = Σ (Campo_normalizado_i × Peso_i)
```

Cada campo foi:
1. Normalizado (média 0, desvio 1) para ser comparável
2. Multiplicado pelo seu peso
3. Somado com os demais

**Estatísticas do Score**:
- **Mínimo**: -1,31 (cliente muito abaixo da média)
- **Máximo**: 73,40 (cliente extremamente acima - outlier!)
- **Média**: ~0 (conforme esperado após normalização)
- **Mediana**: -0,003 (distribuição próxima de simétrica)
- **Desvio Padrão**: 0,377

**Interpretação**: 
- Valores negativos indicam clientes abaixo da média
- Valores positivos indicam clientes acima da média
- O máximo de 73,4 corresponde àquele cliente de renda de R$ 117 milhões (outlier detectado!)

### 8.4 Estatística de Hopkins

**Resultado**: H = 0,9968

**Interpretação**:
- H < 0.3: Dados com forte tendência de clusterização
- 0.3 ≤ H < 0.5: Tendência moderada
- H ≥ 0.5: Distribuição uniforme (baixa clusterização)

**Conclusão para nossos dados**: 

O valor 0,9968 é extremamente alto, indicando que os dados estão distribuídos de forma **muito uniforme**. Isto significa:
- Os clientes não formam grupos naturais bem definidos
- A clusterização será limitada
- A maioria dos clientes são similares (o "cliente médio")
- Outliers são raros mas importantes

Este é um padrão comum em portfólios financeiros bem diversificados. Apesar da baixa clusterização, ainda conseguimos identificar alguns clientes excepcionais (outliers) usando K-Means e DBSCAN.

---

## 9. BASE FINAL

### 9.1 Estrutura da Base Final

**Dimensões**: [X registros × Y colunas]

**Grupos de Colunas**:
1. Identificação: SK_ID_CURR
2. Target: TARGET
3. Demográficas: [LISTAR]
4. Financeiras: [LISTAR]
5. Agregadas Serasa: [LISTAR]
6. Agregadas Histórico Interno: [LISTAR]
7. Derivadas: [LISTAR]
8. Métrica: SCORE_METRICA

### 9.2 Estatísticas Descritivas

[INCLUIR TABELA COM describe() DA BASE FINAL]

### 9.3 Correlações Importantes

[OPCIONAL: INCLUIR ANÁLISE DE CORRELAÇÃO COM O TARGET]

---

## 10. ARQUIVOS GERADOS

1. **base_integrada_bruta.csv**
   - Base após integração, antes do pré-processamento
   - [X] registros × [Y] colunas

2. **base_preprocessada.csv**
   - Base após pré-processamento completo
   - [X] registros × [Y] colunas

3. **base_com_metrica.csv**
   - Base com métrica calculada
   - [X] registros × [Y] colunas

---

## 11. CONCLUSÕES DO PRÉ-PROCESSAMENTO

### 11.1 Principais Transformações Realizadas

O pré-processamento foi um processo abrangente que transformou 3 bases brutas em 1 base consolidada e pronta para análise:

1. **Integração de 3 bases** (3,4 milhões de registros originais → 307 mil únicos)
   - Merge da base empréstimos com agregações Serasa e histórico interno
   - Estratégia: LEFT JOIN mantendo todos os clientes

2. **Criação de 12 campos agregados**
   - 7 do Serasa (empréstimos externos, dívidas, créditos ativos)
   - 5 do histórico interno (tentativas, taxa rejeição, finalidades)
   - Cada agregação traz perspectiva diferente do cliente

3. **Tratamento de 330 mil valores nulos**
   - Imputação por mediana (números) e moda (categorias)
   - 0% de dados perdidos

4. **Encoding de 9 variáveis categóricas**
   - Convertidas para formato numérico (necessário para ML)
   - 107 categorias diferentes processadas

5. **Normalização com StandardScaler**
   - Todos os números colocados na mesma escala
   - Essencial para algoritmos baseados em distância

6. **Balanceamento com SMOTE**
   - Desbalanceamento 11,39:1 reduzido para 1:1 no treino
   - Treino: 395.760 registros (197.880 reais + 197.880 sintéticos)
   - Teste: mantido original para refletir realidade

### 11.2 Qualidade dos Dados

**Antes do pré-processamento:**
- ❌ 330 mil valores nulos
- ❌ Dados em 3 tabelas separadas
- ❌ Desbalanceamento extremo (11,39:1)
- ❌ Variáveis categóricas não-processadas
- ❌ Escalas diferentes

**Depois do pré-processamento:**
- ✅ 100% de cobertura (sem nulos)
- ✅ 1 tabela consolidada
- ✅ Desbalanceamento tratado
- ✅ Tudo em formato numérico
- ✅ Dados normalizados

**Qualidade: Excelente** - Os dados estão prontos para machine learning

### 11.3 Descobertas Importantes

**Descoberta #1: O Serasa é crucial**
- Créditos ativos Serasa é a feature mais importante (12,17% de importância)
- Um cliente que múltiplos bancos confiam é cliente de baixo risco
- Paradigma: "a reputação no mercado fala mais que a renda"

**Descoberta #2: Dados muito uniformes**
- Hopkins = 0,9968 (distribuição quase perfeita)
- Clientes são homogêneos (portfólio bem diversificado)
- Clientes "especiais" são extremamente raros

**Descoberta #3: Outliers extremos existem**
- Um cliente com renda de R$ 117 milhões!
- Mesmo em 307 mil clientes, alguns são muito diferentes
- Necessário tratamento especial para outliers

### 11.4 Próximas Etapas

Com dados limpos e integrados, estamos prontos para:
1. **Classificação**: Treinar modelos que preveem aprovação/risco
2. **Clusterização**: Agrupar clientes similares
3. **Interpretação**: Entender o que cada feature significa

---

## 12. REFERÊNCIAS

1. Pandas Documentation: https://pandas.pydata.org/
2. Scikit-learn: https://scikit-learn.org/
3. Imbalanced-learn (SMOTE): https://imbalanced-learn.org/
4. Chawla, N. V., et al. "SMOTE: Synthetic Minority Over-sampling Technique." JAIR, 2002.


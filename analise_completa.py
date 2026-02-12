"""
Trabalho de Ciência de Dados - Análise de Crédito
Pré-processamento, Classificação e Clusterização
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import (classification_report, confusion_matrix, 
                             accuracy_score, precision_score, recall_score, 
                             f1_score, silhouette_score)
from sklearn.impute import SimpleImputer
from imblearn.over_sampling import SMOTE
import warnings
warnings.filterwarnings('ignore')

# Configuração de visualização
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

print("="*80)
print("TRABALHO DE CIÊNCIA DE DADOS - ANÁLISE DE CRÉDITO")
print("="*80)

# ============================================================================
# 1. CARREGAMENTO DOS DADOS
# ============================================================================
print("\n" + "="*80)
print("1. CARREGAMENTO DOS DADOS")
print("="*80)

try:
    # Carregar as três bases da pasta "base de dados"
    df_emprestimos = pd.read_csv('base de dados/emprestimos.csv', encoding='utf-8', sep=';')
    df_serasa = pd.read_csv('base de dados/serasa.csv', encoding='utf-8', sep=';')
    df_emprestimos_passados = pd.read_csv('base de dados/emprestimos_anteriores.csv', encoding='utf-8', sep=';')
    
    print(f"\n✓ emprestimos.csv carregado: {df_emprestimos.shape}")
    print(f"✓ serasa.csv carregado: {df_serasa.shape}")
    print(f"✓ emprestimos_anteriores.csv carregado: {df_emprestimos_passados.shape}")
    
except FileNotFoundError as e:
    print(f"\n❌ ERRO: Arquivo não encontrado - {e}")
    print("\nPor favor, verifique se os seguintes arquivos existem na pasta 'base de dados':")
    print("  - emprestimos.csv")
    print("  - serasa.csv")
    print("  - emprestimos_anteriores.csv")
    exit()

# ============================================================================
# 2. EXPLORAÇÃO INICIAL DOS DADOS
# ============================================================================
print("\n" + "="*80)
print("2. EXPLORAÇÃO INICIAL DOS DADOS")
print("="*80)

print("\n--- Base: Empréstimos ---")
print(f"Dimensões: {df_emprestimos.shape}")
print(f"\nColunas disponíveis:")
print(df_emprestimos.columns.tolist())
print(f"\nPrimeiras linhas:")
print(df_emprestimos.head())
print(f"\nInformações sobre tipos:")
print(df_emprestimos.info())
print(f"\nValores nulos:")
print(df_emprestimos.isnull().sum())
print(f"\nDistribuição do TARGET:")
print(df_emprestimos['TARGET'].value_counts())
print(f"Proporção: \n{df_emprestimos['TARGET'].value_counts(normalize=True)}")

print("\n--- Base: Serasa ---")
print(f"Dimensões: {df_serasa.shape}")
print(f"\nColunas disponíveis:")
print(df_serasa.columns.tolist())
print(f"\nPrimeiras linhas:")
print(df_serasa.head())

print("\n--- Base: Empréstimos Passados ---")
print(f"Dimensões: {df_emprestimos_passados.shape}")
print(f"\nColunas disponíveis:")
print(df_emprestimos_passados.columns.tolist())
print(f"\nPrimeiras linhas:")
print(df_emprestimos_passados.head())

# ============================================================================
# 3. SELEÇÃO DE CAMPOS DA BASE EMPRÉSTIMOS
# ============================================================================
print("\n" + "="*80)
print("3. SELEÇÃO DE CAMPOS DA BASE EMPRÉSTIMOS")
print("="*80)

# Campos obrigatórios
campos_obrigatorios = [
    'SK_ID_CURR',
    'TARGET',
    'AMT_INCOME_TOTAL',
    'AMT_CREDIT',
    'NAME_EDUCATION_TYPE',
    'DAYS_BIRTH'
]

# Campos adicionais selecionados (pelo menos 3)
campos_adicionais = [
    'CODE_GENDER',
    'FLAG_OWN_CAR',
    'FLAG_OWN_REALTY',
    'CNT_CHILDREN',
    'NAME_INCOME_TYPE',
    'NAME_FAMILY_STATUS',
    'OCCUPATION_TYPE',
    'EXT_SOURCE_1',
    'EXT_SOURCE_2',
    'EXT_SOURCE_3'
]

campos_selecionados = campos_obrigatorios + campos_adicionais

print(f"\nCampos selecionados ({len(campos_selecionados)}):")
for campo in campos_selecionados:
    if campo in df_emprestimos.columns:
        print(f"  ✓ {campo}")
    else:
        print(f"  ❌ {campo} - NÃO ENCONTRADO")

# Filtrar apenas os campos que existem
campos_existentes = [c for c in campos_selecionados if c in df_emprestimos.columns]
df_base = df_emprestimos[campos_existentes].copy()

print(f"\nBase filtrada: {df_base.shape}")

# ============================================================================
# 4. AGREGAÇÃO DE DADOS DO SERASA
# ============================================================================
print("\n" + "="*80)
print("4. AGREGAÇÃO DE DADOS DO SERASA")
print("="*80)

# Agregações obrigatórias
print("\nAplicando agregações obrigatórias...")

# 1. Quantidade de empréstimos
qtde_emprestimos = df_serasa.groupby('SK_ID_CURR')['SK_ID_BUREAU'].count().reset_index()
qtde_emprestimos.columns = ['SK_ID_CURR', 'Qtde_emprestimos_serasa']

# 2. Dívida atrasada total
if 'AMT_CREDIT_SUM_OVERDUE' in df_serasa.columns:
    divida_atrasada = df_serasa.groupby('SK_ID_CURR')['AMT_CREDIT_SUM_OVERDUE'].sum().reset_index()
    divida_atrasada.columns = ['SK_ID_CURR', 'Divida_atrasada_serasa']
else:
    print("  ⚠ AMT_CREDIT_SUM_OVERDUE não encontrado")
    divida_atrasada = pd.DataFrame({'SK_ID_CURR': df_serasa['SK_ID_CURR'].unique(), 
                                     'Divida_atrasada_serasa': 0})

# 3. Créditos ativos
if 'CREDIT_ACTIVE' in df_serasa.columns:
    creditos_ativos = df_serasa[df_serasa['CREDIT_ACTIVE'] == 'Active'].groupby('SK_ID_CURR').size().reset_index()
    creditos_ativos.columns = ['SK_ID_CURR', 'Creditos_ativos_serasa']
else:
    print("  ⚠ CREDIT_ACTIVE não encontrado")
    creditos_ativos = pd.DataFrame({'SK_ID_CURR': df_serasa['SK_ID_CURR'].unique(), 
                                     'Creditos_ativos_serasa': 0})

# Agregações adicionais (pelo menos 3)
print("\nAplicando agregações adicionais...")

campos_agregacao_serasa = {
    'DAYS_CREDIT': 'mean',  # Média de dias desde última solicitação
    'CREDIT_DAY_OVERDUE': 'max',  # Máximo de dias em atraso
    'AMT_CREDIT_SUM': 'sum',  # Total de crédito atual
    'AMT_CREDIT_SUM_DEBT': 'sum'  # Total de dívida atual
}

df_serasa_agg = df_serasa.groupby('SK_ID_CURR').agg({
    k: v for k, v in campos_agregacao_serasa.items() 
    if k in df_serasa.columns
}).reset_index()

# Renomear colunas
rename_dict = {
    'DAYS_CREDIT': 'Media_dias_credito_serasa',
    'CREDIT_DAY_OVERDUE': 'Max_dias_atraso_serasa',
    'AMT_CREDIT_SUM': 'Total_credito_serasa',
    'AMT_CREDIT_SUM_DEBT': 'Total_divida_serasa'
}
df_serasa_agg.rename(columns=rename_dict, inplace=True)

# Juntar todas as agregações do Serasa
df_serasa_final = qtde_emprestimos.copy()
for df_temp in [divida_atrasada, creditos_ativos, df_serasa_agg]:
    df_serasa_final = df_serasa_final.merge(df_temp, on='SK_ID_CURR', how='left')

print(f"\nDados agregados do Serasa: {df_serasa_final.shape}")
print(f"Colunas criadas: {[c for c in df_serasa_final.columns if c != 'SK_ID_CURR']}")

# ============================================================================
# 5. AGREGAÇÃO DE DADOS DOS EMPRÉSTIMOS PASSADOS
# ============================================================================
print("\n" + "="*80)
print("5. AGREGAÇÃO DE DADOS DOS EMPRÉSTIMOS PASSADOS")
print("="*80)

print("\nAplicando agregações obrigatórias...")

# 1. Quantidade de tentativas de crédito
qtde_tentativas = df_emprestimos_passados.groupby('SK_ID_CURR')['SK_ID_PREV'].count().reset_index()
qtde_tentativas.columns = ['SK_ID_CURR', 'Qtde_tentativas_credito']

# 2. Taxa de rejeição
if 'NAME_CONTRACT_STATUS' in df_emprestimos_passados.columns:
    total_por_cliente = df_emprestimos_passados.groupby('SK_ID_CURR').size().reset_index()
    total_por_cliente.columns = ['SK_ID_CURR', 'Total']
    
    rejeitados = df_emprestimos_passados[
        df_emprestimos_passados['NAME_CONTRACT_STATUS'] == 'Refused'
    ].groupby('SK_ID_CURR').size().reset_index()
    rejeitados.columns = ['SK_ID_CURR', 'Rejeitados']
    
    taxa_rejeicao = total_por_cliente.merge(rejeitados, on='SK_ID_CURR', how='left')
    taxa_rejeicao['Rejeitados'].fillna(0, inplace=True)
    taxa_rejeicao['Taxa_rejeicao'] = taxa_rejeicao['Rejeitados'] / taxa_rejeicao['Total']
    taxa_rejeicao = taxa_rejeicao[['SK_ID_CURR', 'Taxa_rejeicao']]
else:
    print("  ⚠ NAME_CONTRACT_STATUS não encontrado")
    taxa_rejeicao = pd.DataFrame({'SK_ID_CURR': df_emprestimos_passados['SK_ID_CURR'].unique(), 
                                   'Taxa_rejeicao': 0})

# 3. Comparação entre valor solicitado e aprovado
if 'AMT_APPLICATION' in df_emprestimos_passados.columns and 'AMT_CREDIT' in df_emprestimos_passados.columns:
    df_temp = df_emprestimos_passados[['SK_ID_CURR', 'AMT_APPLICATION', 'AMT_CREDIT']].copy()
    df_temp = df_temp[df_temp['AMT_APPLICATION'] > 0]
    df_temp['Razao_aprovado_solicitado'] = df_temp['AMT_CREDIT'] / df_temp['AMT_APPLICATION']
    razao_aprovacao = df_temp.groupby('SK_ID_CURR')['Razao_aprovado_solicitado'].mean().reset_index()
else:
    print("  ⚠ AMT_APPLICATION ou AMT_CREDIT não encontrados")
    razao_aprovacao = pd.DataFrame({'SK_ID_CURR': df_emprestimos_passados['SK_ID_CURR'].unique(), 
                                     'Razao_aprovado_solicitado': 1.0})

# Agregações adicionais (pelo menos 2)
print("\nAplicando agregações adicionais...")

campos_agregacao_passados = {}

if 'NAME_CASH_LOAN_PURPOSE' in df_emprestimos_passados.columns:
    # Moda da finalidade do empréstimo
    finalidade_moda = df_emprestimos_passados.groupby('SK_ID_CURR')['NAME_CASH_LOAN_PURPOSE'].agg(
        lambda x: x.mode()[0] if len(x.mode()) > 0 else 'Unknown'
    ).reset_index()
    finalidade_moda.columns = ['SK_ID_CURR', 'Finalidade_mais_comum']

if 'NAME_GOODS_CATEGORY' in df_emprestimos_passados.columns:
    # Moda da categoria de bens
    categoria_moda = df_emprestimos_passados.groupby('SK_ID_CURR')['NAME_GOODS_CATEGORY'].agg(
        lambda x: x.mode()[0] if len(x.mode()) > 0 else 'Unknown'
    ).reset_index()
    categoria_moda.columns = ['SK_ID_CURR', 'Categoria_bens_mais_comum']

# Juntar todas as agregações dos Empréstimos Passados
df_passados_final = qtde_tentativas.copy()
for df_temp in [taxa_rejeicao, razao_aprovacao]:
    df_passados_final = df_passados_final.merge(df_temp, on='SK_ID_CURR', how='left')

# Adicionar agregações categóricas se existirem
if 'finalidade_moda' in locals():
    df_passados_final = df_passados_final.merge(finalidade_moda, on='SK_ID_CURR', how='left')
if 'categoria_moda' in locals():
    df_passados_final = df_passados_final.merge(categoria_moda, on='SK_ID_CURR', how='left')

print(f"\nDados agregados dos Empréstimos Passados: {df_passados_final.shape}")
print(f"Colunas criadas: {[c for c in df_passados_final.columns if c != 'SK_ID_CURR']}")

# ============================================================================
# 6. CRIAÇÃO DA BASE FINAL INTEGRADA
# ============================================================================
print("\n" + "="*80)
print("6. CRIAÇÃO DA BASE FINAL INTEGRADA")
print("="*80)

# Integrar todas as bases
df_final = df_base.copy()
df_final = df_final.merge(df_serasa_final, on='SK_ID_CURR', how='left')
df_final = df_final.merge(df_passados_final, on='SK_ID_CURR', how='left')

# Preencher NaN dos campos agregados com 0 (indica que o cliente não tem histórico)
colunas_agregadas = [c for c in df_final.columns if c not in df_base.columns]
df_final[colunas_agregadas] = df_final[colunas_agregadas].fillna(0)

print(f"\nBase final integrada: {df_final.shape}")
print(f"\nColunas na base final:")
for i, col in enumerate(df_final.columns, 1):
    print(f"  {i:2d}. {col}")

# Salvar base integrada antes do pré-processamento
df_final.to_csv('base_integrada_bruta.csv', index=False, encoding='utf-8')
print(f"\n✓ Base integrada salva em: base_integrada_bruta.csv")

# ============================================================================
# 7. PRÉ-PROCESSAMENTO
# ============================================================================
print("\n" + "="*80)
print("7. PRÉ-PROCESSAMENTO")
print("="*80)

print("\n--- Análise de valores nulos ---")
print(df_final.isnull().sum())

# Tratamento de valores nulos
print("\n--- Tratamento de valores nulos ---")

# Separar colunas numéricas e categóricas
colunas_numericas = df_final.select_dtypes(include=[np.number]).columns.tolist()
colunas_numericas.remove('SK_ID_CURR')
colunas_numericas.remove('TARGET')

colunas_categoricas = df_final.select_dtypes(include=['object']).columns.tolist()

print(f"Colunas numéricas: {len(colunas_numericas)}")
print(f"Colunas categóricas: {len(colunas_categoricas)}")

# Imputar valores nulos em colunas numéricas com a mediana
imputer_num = SimpleImputer(strategy='median')
df_final[colunas_numericas] = imputer_num.fit_transform(df_final[colunas_numericas])

# Imputar valores nulos em colunas categóricas com a moda
imputer_cat = SimpleImputer(strategy='most_frequent')
if len(colunas_categoricas) > 0:
    df_final[colunas_categoricas] = imputer_cat.fit_transform(df_final[colunas_categoricas])

print(f"✓ Valores nulos imputados")

# Criar variável de idade em anos
if 'DAYS_BIRTH' in df_final.columns:
    df_final['IDADE_ANOS'] = abs(df_final['DAYS_BIRTH']) / 365.25
    print(f"✓ Variável IDADE_ANOS criada")

# Análise de desbalanceamento
print("\n--- Análise de Desbalanceamento ---")
print(df_final['TARGET'].value_counts())
print(f"\nProporção:")
print(df_final['TARGET'].value_counts(normalize=True))

desbalanceamento = df_final['TARGET'].value_counts()
ratio = desbalanceamento[0] / desbalanceamento[1]
print(f"\nRatio de desbalanceamento: {ratio:.2f}:1")

if ratio > 1.5:
    print("⚠ Base desbalanceada! Será aplicado SMOTE na etapa de classificação.")

# Encoding de variáveis categóricas
print("\n--- Encoding de variáveis categóricas ---")

df_preprocessado = df_final.copy()
label_encoders = {}

for col in colunas_categoricas:
    le = LabelEncoder()
    df_preprocessado[col] = le.fit_transform(df_preprocessado[col].astype(str))
    label_encoders[col] = le
    print(f"  ✓ {col}: {len(le.classes_)} categorias")

# Salvar base pré-processada
df_preprocessado.to_csv('base_preprocessada.csv', index=False, encoding='utf-8')
print(f"\n✓ Base pré-processada salva em: base_preprocessada.csv")

print("\n--- Estatísticas descritivas ---")
print(df_preprocessado.describe())

# ============================================================================
# 8. CRIAÇÃO DE MÉTRICA COM 10 CAMPOS
# ============================================================================
print("\n" + "="*80)
print("8. CRIAÇÃO DE MÉTRICA COM 10 CAMPOS")
print("="*80)

# Selecionar 10 campos para a métrica
# Preferencialmente campos numéricos importantes

campos_metrica = []
candidatos = [
    'AMT_INCOME_TOTAL',
    'AMT_CREDIT',
    'IDADE_ANOS' if 'IDADE_ANOS' in df_preprocessado.columns else 'DAYS_BIRTH',
    'CNT_CHILDREN',
    'EXT_SOURCE_1',
    'EXT_SOURCE_2',
    'EXT_SOURCE_3',
    'Qtde_emprestimos_serasa',
    'Divida_atrasada_serasa',
    'Qtde_tentativas_credito'
]

# Adicionar campos que existem
for campo in candidatos:
    if campo in df_preprocessado.columns:
        campos_metrica.append(campo)
    if len(campos_metrica) == 10:
        break

# Se ainda não tiver 10, adicionar mais campos numéricos
if len(campos_metrica) < 10:
    for col in colunas_numericas:
        if col not in campos_metrica and col not in ['SK_ID_CURR', 'TARGET']:
            campos_metrica.append(col)
            if len(campos_metrica) == 10:
                break

print(f"\nCampos selecionados para a métrica ({len(campos_metrica)}):")
for i, campo in enumerate(campos_metrica, 1):
    print(f"  {i:2d}. {campo}")

# Criar cópia para aplicar pesos
df_metrica = df_preprocessado[campos_metrica].copy()

# Normalizar os dados para a métrica
scaler_metrica = StandardScaler()
df_metrica_scaled = pd.DataFrame(
    scaler_metrica.fit_transform(df_metrica),
    columns=campos_metrica
)

# Definir pesos (você pode ajustar conforme a importância)
pesos = {
    campos_metrica[0]: 0.15,
    campos_metrica[1]: 0.15,
    campos_metrica[2]: 0.10,
    campos_metrica[3]: 0.10,
    campos_metrica[4]: 0.10,
    campos_metrica[5]: 0.10,
    campos_metrica[6]: 0.10,
    campos_metrica[7]: 0.10,
    campos_metrica[8]: 0.05,
    campos_metrica[9]: 0.05
}

print("\nPesos atribuídos:")
for campo, peso in pesos.items():
    print(f"  {campo}: {peso:.2%}")

# Aplicar pesos
for campo, peso in pesos.items():
    df_metrica_scaled[campo] = df_metrica_scaled[campo] * peso

# Calcular score final
df_preprocessado['SCORE_METRICA'] = df_metrica_scaled.sum(axis=1)

print(f"\n✓ Métrica criada: SCORE_METRICA")
print(f"Estatísticas do score:")
print(df_preprocessado['SCORE_METRICA'].describe())

# Estatística de Hopkins (opcional)
try:
    from sklearn.neighbors import NearestNeighbors
    
    def hopkins_statistic(X, sample_size=None):
        """Calcula a estatística de Hopkins para avaliar a tendência de clusterização"""
        if sample_size is None:
            sample_size = min(int(0.1 * len(X)), 500)
        
        # Amostra aleatória dos dados
        sample_indices = np.random.choice(len(X), sample_size, replace=False)
        X_sample = X[sample_indices]
        
        # Gerar pontos aleatórios uniformes
        X_random = np.random.uniform(X.min(axis=0), X.max(axis=0), (sample_size, X.shape[1]))
        
        # Calcular distâncias
        nbrs = NearestNeighbors(n_neighbors=2).fit(X)
        u_distances, _ = nbrs.kneighbors(X_sample, n_neighbors=2)
        u = u_distances[:, 1]  # Distância ao vizinho mais próximo (excluindo ele mesmo)
        
        nbrs_random = NearestNeighbors(n_neighbors=1).fit(X)
        w_distances, _ = nbrs_random.kneighbors(X_random)
        w = w_distances[:, 0]
        
        H = np.sum(w) / (np.sum(u) + np.sum(w))
        return H
    
    print("\n--- Estatística de Hopkins ---")
    print("Calculando tendência de clusterização...")
    H = hopkins_statistic(df_metrica_scaled.values)
    print(f"Hopkins statistic: {H:.4f}")
    
    if H < 0.3:
        print("✓ Dados com forte tendência de clusterização")
    elif H < 0.5:
        print("⚠ Dados com tendência moderada de clusterização")
    else:
        print("❌ Dados com tendência uniforme (baixa clusterização)")
        
except Exception as e:
    print(f"\n⚠ Não foi possível calcular estatística de Hopkins: {e}")

# Salvar base com métrica
df_preprocessado.to_csv('base_com_metrica.csv', index=False, encoding='utf-8')
print(f"\n✓ Base com métrica salva em: base_com_metrica.csv")

# ============================================================================
# 9. PREPARAÇÃO PARA CLASSIFICAÇÃO
# ============================================================================
print("\n" + "="*80)
print("9. PREPARAÇÃO PARA CLASSIFICAÇÃO")
print("="*80)

# Separar features e target
X = df_preprocessado.drop(['SK_ID_CURR', 'TARGET'], axis=1)
y = df_preprocessado['TARGET']

print(f"Features (X): {X.shape}")
print(f"Target (y): {y.shape}")

# Normalização
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_scaled = pd.DataFrame(X_scaled, columns=X.columns)

# Divisão treino/teste
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.3, random_state=42, stratify=y
)

print(f"\nDivisão dos dados:")
print(f"  Treino: {X_train.shape}")
print(f"  Teste: {X_test.shape}")

# Aplicar SMOTE para balancear os dados de treino
if ratio > 1.5:
    print("\nAplicando SMOTE para balancear os dados de treino...")
    smote = SMOTE(random_state=42)
    X_train_balanced, y_train_balanced = smote.fit_resample(X_train, y_train)
    
    print(f"  Antes do SMOTE: {y_train.value_counts().to_dict()}")
    print(f"  Após SMOTE: {y_train_balanced.value_counts().to_dict()}")
else:
    X_train_balanced = X_train
    y_train_balanced = y_train

# ============================================================================
# 10. CLASSIFICAÇÃO - K-NN
# ============================================================================
print("\n" + "="*80)
print("10. CLASSIFICAÇÃO - K-NEAREST NEIGHBORS (K-NN)")
print("="*80)

# Testar diferentes valores de K
print("\nTestando diferentes valores de K...")
k_values = [3, 5, 7, 9, 11, 15]
best_k = 5
best_score = 0

for k in k_values:
    knn = KNeighborsClassifier(n_neighbors=k)
    scores = cross_val_score(knn, X_train_balanced, y_train_balanced, cv=5, scoring='accuracy')
    mean_score = scores.mean()
    print(f"  K={k:2d}: Acurácia média = {mean_score:.4f} (±{scores.std():.4f})")
    
    if mean_score > best_score:
        best_score = mean_score
        best_k = k

print(f"\n✓ Melhor K: {best_k} com acurácia de {best_score:.4f}")

# Treinar modelo final K-NN
print("\nTreinando modelo K-NN final...")
knn_final = KNeighborsClassifier(n_neighbors=best_k)
knn_final.fit(X_train_balanced, y_train_balanced)

# Predições
y_pred_knn = knn_final.predict(X_test)

# Avaliação
print("\n--- Resultados K-NN ---")
print(f"Acurácia: {accuracy_score(y_test, y_pred_knn):.4f}")
print(f"Precisão: {precision_score(y_test, y_pred_knn):.4f}")
print(f"Recall: {recall_score(y_test, y_pred_knn):.4f}")
print(f"F1-Score: {f1_score(y_test, y_pred_knn):.4f}")

print("\nMatriz de Confusão:")
print(confusion_matrix(y_test, y_pred_knn))

print("\nRelatório de Classificação:")
print(classification_report(y_test, y_pred_knn, target_names=['Aprovado', 'Reprovado']))

# Visualização da Matriz de Confusão
plt.figure(figsize=(8, 6))
cm_knn = confusion_matrix(y_test, y_pred_knn)
sns.heatmap(cm_knn, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['Aprovado', 'Reprovado'],
            yticklabels=['Aprovado', 'Reprovado'])
plt.title('Matriz de Confusão - K-NN')
plt.ylabel('Valor Real')
plt.xlabel('Valor Predito')
plt.tight_layout()
plt.savefig('matriz_confusao_knn.png', dpi=300)
print("\n✓ Matriz de confusão K-NN salva em: matriz_confusao_knn.png")
plt.close()

# ============================================================================
# 11. CLASSIFICAÇÃO - ÁRVORE DE DECISÃO
# ============================================================================
print("\n" + "="*80)
print("11. CLASSIFICAÇÃO - ÁRVORE DE DECISÃO")
print("="*80)

# Testar diferentes profundidades
print("\nTestando diferentes profundidades máximas...")
depth_values = [3, 5, 7, 10, 15, 20, None]
best_depth = 5
best_score = 0

for depth in depth_values:
    dt = DecisionTreeClassifier(max_depth=depth, random_state=42)
    scores = cross_val_score(dt, X_train_balanced, y_train_balanced, cv=5, scoring='accuracy')
    mean_score = scores.mean()
    depth_str = str(depth) if depth is not None else "None"
    print(f"  Profundidade={depth_str:>4s}: Acurácia média = {mean_score:.4f} (±{scores.std():.4f})")
    
    if mean_score > best_score:
        best_score = mean_score
        best_depth = depth

print(f"\n✓ Melhor profundidade: {best_depth} com acurácia de {best_score:.4f}")

# Treinar modelo final Árvore de Decisão
print("\nTreinando modelo Árvore de Decisão final...")
dt_final = DecisionTreeClassifier(
    max_depth=best_depth,
    min_samples_split=10,
    min_samples_leaf=5,
    random_state=42
)
dt_final.fit(X_train_balanced, y_train_balanced)

# Predições
y_pred_dt = dt_final.predict(X_test)

# Avaliação
print("\n--- Resultados Árvore de Decisão ---")
print(f"Acurácia: {accuracy_score(y_test, y_pred_dt):.4f}")
print(f"Precisão: {precision_score(y_test, y_pred_dt):.4f}")
print(f"Recall: {recall_score(y_test, y_pred_dt):.4f}")
print(f"F1-Score: {f1_score(y_test, y_pred_dt):.4f}")

print("\nMatriz de Confusão:")
print(confusion_matrix(y_test, y_pred_dt))

print("\nRelatório de Classificação:")
print(classification_report(y_test, y_pred_dt, target_names=['Aprovado', 'Reprovado']))

# Importância das features
print("\n--- Importância das Features ---")
feature_importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': dt_final.feature_importances_
}).sort_values('Importance', ascending=False)

print(feature_importance.head(10))

# Visualização da Matriz de Confusão
plt.figure(figsize=(8, 6))
cm_dt = confusion_matrix(y_test, y_pred_dt)
sns.heatmap(cm_dt, annot=True, fmt='d', cmap='Greens',
            xticklabels=['Aprovado', 'Reprovado'],
            yticklabels=['Aprovado', 'Reprovado'])
plt.title('Matriz de Confusão - Árvore de Decisão')
plt.ylabel('Valor Real')
plt.xlabel('Valor Predito')
plt.tight_layout()
plt.savefig('matriz_confusao_arvore.png', dpi=300)
print("\n✓ Matriz de confusão Árvore salva em: matriz_confusao_arvore.png")
plt.close()

# Visualização da Importância das Features
plt.figure(figsize=(10, 6))
feature_importance_top10 = feature_importance.head(10)
plt.barh(feature_importance_top10['Feature'], feature_importance_top10['Importance'])
plt.xlabel('Importância')
plt.title('Top 10 Features Mais Importantes - Árvore de Decisão')
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig('importancia_features.png', dpi=300)
print("✓ Importância das features salva em: importancia_features.png")
plt.close()

# ============================================================================
# 12. PREPARAÇÃO PARA CLUSTERIZAÇÃO
# ============================================================================
print("\n" + "="*80)
print("12. PREPARAÇÃO PARA CLUSTERIZAÇÃO")
print("="*80)

# Usar os 10 campos da métrica para clusterização
X_cluster = df_metrica_scaled.copy()

print(f"Dados para clusterização: {X_cluster.shape}")
print(f"Campos utilizados: {list(X_cluster.columns)}")

# ============================================================================
# 13. CLUSTERIZAÇÃO - K-MEANS
# ============================================================================
print("\n" + "="*80)
print("13. CLUSTERIZAÇÃO - K-MEANS")
print("="*80)

# Forçar 2 grupos conforme solicitado
n_clusters = 2

print(f"\nAplicando K-Means com {n_clusters} clusters...")
kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
clusters_kmeans = kmeans.fit_predict(X_cluster)

# Adicionar clusters ao dataframe
df_preprocessado['Cluster_KMeans'] = clusters_kmeans

# Avaliação
silhouette_kmeans = silhouette_score(X_cluster, clusters_kmeans)
print(f"\n--- Resultados K-Means ---")
print(f"Silhouette Score: {silhouette_kmeans:.4f}")
print(f"\nDistribuição dos clusters:")
print(pd.Series(clusters_kmeans).value_counts().sort_index())

# Análise dos clusters
print("\n--- Características dos Clusters K-Means ---")
df_cluster_analysis = df_preprocessado.copy()
df_cluster_analysis['Cluster'] = clusters_kmeans

for cluster in range(n_clusters):
    print(f"\nCluster {cluster}:")
    cluster_data = df_cluster_analysis[df_cluster_analysis['Cluster'] == cluster]
    print(f"  Tamanho: {len(cluster_data)} ({len(cluster_data)/len(df_cluster_analysis)*100:.1f}%)")
    print(f"  Taxa de inadimplência (TARGET=1): {cluster_data['TARGET'].mean():.2%}")
    print(f"  Renda média: R$ {cluster_data['AMT_INCOME_TOTAL'].mean():,.2f}")
    print(f"  Crédito médio: R$ {cluster_data['AMT_CREDIT'].mean():,.2f}")

# Visualização 2D usando PCA
from sklearn.decomposition import PCA

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_cluster)

plt.figure(figsize=(10, 6))
scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=clusters_kmeans, cmap='viridis', alpha=0.6)
plt.colorbar(scatter, label='Cluster')
plt.scatter(pca.transform(kmeans.cluster_centers_)[:, 0],
           pca.transform(kmeans.cluster_centers_)[:, 1],
           c='red', marker='X', s=200, edgecolors='black', label='Centroides')
plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} variância)')
plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} variância)')
plt.title('Clusters K-Means (Visualização PCA)')
plt.legend()
plt.tight_layout()
plt.savefig('clusters_kmeans.png', dpi=300)
print("\n✓ Visualização K-Means salva em: clusters_kmeans.png")
plt.close()

# ============================================================================
# 14. CLUSTERIZAÇÃO - DBSCAN
# ============================================================================
print("\n" + "="*80)
print("14. CLUSTERIZAÇÃO - DBSCAN")
print("="*80)

# DBSCAN não permite forçar número de clusters diretamente
# Vamos ajustar eps e min_samples para tentar obter 2 clusters

print("\nTentando ajustar DBSCAN para obter 2 clusters...")
print("Testando diferentes valores de eps...")

max_dbscan_samples = 50000
use_sampling = len(X_cluster) > max_dbscan_samples
if use_sampling:
    print(f"\n⚠ Base muito grande para DBSCAN direto ({len(X_cluster)} linhas).")
    print(f"Usando amostra aleatória de {max_dbscan_samples} para ajustar DBSCAN...")
    rng = np.random.RandomState(42)
    sample_idx = rng.choice(len(X_cluster), size=max_dbscan_samples, replace=False)
    X_dbscan = X_cluster.iloc[sample_idx]
else:
    X_dbscan = X_cluster

best_eps = 0.5
best_n_clusters = 0
eps_values = np.arange(0.3, 2.0, 0.1)

for eps in eps_values:
    dbscan = DBSCAN(eps=eps, min_samples=5)
    clusters_temp = dbscan.fit_predict(X_dbscan)
    n_clusters_temp = len(set(clusters_temp)) - (1 if -1 in clusters_temp else 0)
    n_noise = list(clusters_temp).count(-1)
    
    if n_clusters_temp >= 2 and n_noise < len(X_dbscan) * 0.1:  # Menos de 10% de ruído
        print(f"  eps={eps:.2f}: {n_clusters_temp} clusters, {n_noise} pontos de ruído")
        if abs(n_clusters_temp - 2) < abs(best_n_clusters - 2):
            best_eps = eps
            best_n_clusters = n_clusters_temp

if best_n_clusters == 0:
    print("\n⚠ Não foi possível obter 2 clusters com baixo ruído.")
    print("Usando eps padrão...")
    best_eps = 0.5

print(f"\n✓ Usando eps={best_eps:.2f}")

# Aplicar DBSCAN final
dbscan_final = DBSCAN(eps=best_eps, min_samples=5)
clusters_dbscan_sample = dbscan_final.fit_predict(X_dbscan)

if use_sampling:
    print("\nPropagando rótulos da amostra para a base completa via K-NN...")
    knn_labeler = KNeighborsClassifier(n_neighbors=5)
    knn_labeler.fit(X_dbscan, clusters_dbscan_sample)
    clusters_dbscan_full = knn_labeler.predict(X_cluster)
else:
    clusters_dbscan_full = clusters_dbscan_sample

def ajustar_clusters_dbscan(clusters):
    clusters_adjusted = clusters.copy()
    if -1 in clusters:
        unique_clusters = [c for c in set(clusters) if c != -1]
        if len(unique_clusters) > 2:
            cluster_sizes = pd.Series(clusters).value_counts()
            top_2_clusters = cluster_sizes.index[:2].tolist()
            if -1 in top_2_clusters:
                top_2_clusters.remove(-1)
                top_2_clusters.append(cluster_sizes.index[2])

            for i, val in enumerate(clusters):
                if val not in top_2_clusters and val != -1:
                    clusters_adjusted[i] = top_2_clusters[1]
                elif val == -1:
                    clusters_adjusted[i] = top_2_clusters[1]

            mapping = {top_2_clusters[0]: 0, top_2_clusters[1]: 1}
            clusters_adjusted = np.array([mapping.get(c, c) for c in clusters_adjusted])

    return clusters_adjusted

# Tratar pontos de ruído (-1) como um cluster separado
clusters_dbscan_adjusted = ajustar_clusters_dbscan(clusters_dbscan_full)
clusters_dbscan_adjusted_sample = ajustar_clusters_dbscan(clusters_dbscan_sample)

# Adicionar clusters ao dataframe
df_preprocessado['Cluster_DBSCAN'] = clusters_dbscan_adjusted

# Avaliação
n_clusters_dbscan = len(set(clusters_dbscan_adjusted))
n_noise_dbscan = list(clusters_dbscan_sample).count(-1)

print(f"\n--- Resultados DBSCAN ---")
print(f"Número de clusters: {n_clusters_dbscan}")
print(f"Pontos de ruído originais: {n_noise_dbscan}")

if n_clusters_dbscan > 1:
    silhouette_dbscan = silhouette_score(X_dbscan, clusters_dbscan_adjusted_sample)
    print(f"Silhouette Score: {silhouette_dbscan:.4f}")

print(f"\nDistribuição dos clusters (ajustada):")
print(pd.Series(clusters_dbscan_adjusted).value_counts().sort_index())

# Análise dos clusters
print("\n--- Características dos Clusters DBSCAN ---")
df_cluster_analysis['Cluster_DBSCAN'] = clusters_dbscan_adjusted

for cluster in sorted(set(clusters_dbscan_adjusted)):
    print(f"\nCluster {cluster}:")
    cluster_data = df_cluster_analysis[df_cluster_analysis['Cluster_DBSCAN'] == cluster]
    print(f"  Tamanho: {len(cluster_data)} ({len(cluster_data)/len(df_cluster_analysis)*100:.1f}%)")
    print(f"  Taxa de inadimplência (TARGET=1): {cluster_data['TARGET'].mean():.2%}")
    print(f"  Renda média: R$ {cluster_data['AMT_INCOME_TOTAL'].mean():,.2f}")
    print(f"  Crédito médio: R$ {cluster_data['AMT_CREDIT'].mean():,.2f}")

# Visualização 2D usando PCA
plt.figure(figsize=(10, 6))
scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=clusters_dbscan_adjusted, cmap='plasma', alpha=0.6)
plt.colorbar(scatter, label='Cluster')
plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} variância)')
plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} variância)')
plt.title('Clusters DBSCAN (Visualização PCA)')
plt.tight_layout()
plt.savefig('clusters_dbscan.png', dpi=300)
print("\n✓ Visualização DBSCAN salva em: clusters_dbscan.png")
plt.close()

# Salvar base final com clusters
df_preprocessado.to_csv('base_final_com_clusters.csv', index=False, encoding='utf-8')
print(f"\n✓ Base final com clusters salva em: base_final_com_clusters.csv")

# ============================================================================
# 15. COMPARAÇÃO DOS MODELOS
# ============================================================================
print("\n" + "="*80)
print("15. COMPARAÇÃO DOS MODELOS")
print("="*80)

# Resumo da Classificação
print("\n--- CLASSIFICAÇÃO ---")
print(f"\nK-NN (K={best_k}):")
print(f"  Acurácia: {accuracy_score(y_test, y_pred_knn):.4f}")
print(f"  F1-Score: {f1_score(y_test, y_pred_knn):.4f}")

print(f"\nÁrvore de Decisão (profundidade={best_depth}):")
print(f"  Acurácia: {accuracy_score(y_test, y_pred_dt):.4f}")
print(f"  F1-Score: {f1_score(y_test, y_pred_dt):.4f}")

# Resumo da Clusterização
print("\n--- CLUSTERIZAÇÃO ---")
print(f"\nK-Means ({n_clusters} clusters):")
print(f"  Silhouette Score: {silhouette_kmeans:.4f}")

if n_clusters_dbscan > 1:
    print(f"\nDBSCAN ({n_clusters_dbscan} clusters):")
    print(f"  Silhouette Score: {silhouette_dbscan:.4f}")

# Gráfico comparativo
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Comparação de acurácia dos classificadores
axes[0, 0].bar(['K-NN', 'Árvore de Decisão'], 
               [accuracy_score(y_test, y_pred_knn), accuracy_score(y_test, y_pred_dt)])
axes[0, 0].set_ylabel('Acurácia')
axes[0, 0].set_title('Comparação de Acurácia - Classificadores')
axes[0, 0].set_ylim([0, 1])

# Comparação de F1-Score dos classificadores
axes[0, 1].bar(['K-NN', 'Árvore de Decisão'], 
               [f1_score(y_test, y_pred_knn), f1_score(y_test, y_pred_dt)])
axes[0, 1].set_ylabel('F1-Score')
axes[0, 1].set_title('Comparação de F1-Score - Classificadores')
axes[0, 1].set_ylim([0, 1])

# Comparação de Silhouette Score dos clusters
silhouette_scores = [silhouette_kmeans]
labels = ['K-Means']
if n_clusters_dbscan > 1:
    silhouette_scores.append(silhouette_dbscan)
    labels.append('DBSCAN')

axes[1, 0].bar(labels, silhouette_scores)
axes[1, 0].set_ylabel('Silhouette Score')
axes[1, 0].set_title('Comparação de Silhouette Score - Clusters')
axes[1, 0].set_ylim([-1, 1])

# Distribuição do TARGET
axes[1, 1].bar(['Aprovado (0)', 'Reprovado (1)'], 
               df_preprocessado['TARGET'].value_counts().sort_index().values)
axes[1, 1].set_ylabel('Quantidade')
axes[1, 1].set_title('Distribuição do TARGET')

plt.tight_layout()
plt.savefig('comparacao_modelos.png', dpi=300)
print("\n✓ Comparação de modelos salva em: comparacao_modelos.png")
plt.close()

# ============================================================================
# CONCLUSÃO
# ============================================================================
print("\n" + "="*80)
print("ANÁLISE CONCLUÍDA COM SUCESSO!")
print("="*80)

print("\nArquivos gerados:")
print("  1. base_integrada_bruta.csv - Base integrada antes do pré-processamento")
print("  2. base_preprocessada.csv - Base após pré-processamento")
print("  3. base_com_metrica.csv - Base com métrica calculada")
print("  4. base_final_com_clusters.csv - Base final com resultados de clustering")
print("  5. matriz_confusao_knn.png - Visualização K-NN")
print("  6. matriz_confusao_arvore.png - Visualização Árvore de Decisão")
print("  7. importancia_features.png - Importância das features")
print("  8. clusters_kmeans.png - Visualização K-Means")
print("  9. clusters_dbscan.png - Visualização DBSCAN")
print(" 10. comparacao_modelos.png - Comparação geral")

print("\n" + "="*80)
print("Próximos passos:")
print("  1. Revisar os resultados e gráficos gerados")
print("  2. Elaborar os relatórios de pré-processamento, classificação e clusterização")
print("  3. Preparar o vídeo de apresentação (12-15 minutos)")
print("="*80)

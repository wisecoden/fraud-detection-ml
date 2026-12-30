# Detecção de Fraudes em Cartão de Crédito com Machine Learning e SHAP

Projeto prático de **Detecção de Fraudes em Transações de Cartão de Crédito** desenvolvido em Python (`scikit-learn`, `imbalanced-learn`, `XGBoost` e `SHAP`), focado nos desafios reais de **classificação severamente desbalanceada**, escolha de métricas orientadas ao negócio financeiro, ajuste de limiar de decisão e explicabilidade auditável por transação.

---

## 1. O Problema e Por Que a Acurácia Engana

A base oficial (*ULB Machine Learning Group*, hospedada pelo TensorFlow) contém **284.807 transações reais** realizadas por titulares europeus ao longo de dois dias, com variáveis anonimizadas via PCA (`V1` a `V28`), tempo decorrido (`Time`), valor (`Amount`) e rótulo (`Class`: `0` = Normal, `1` = Fraude):

- **Transações Normais (`Class = 0`):** `284.315` (**99,8273%**)
- **Transações Fraudulentas (`Class = 1`):** `492` (**0,1727%**) — aproximadamente **1 fraude a cada 578 transações**.

![Exploração e Desbalanceamento](assets/01_exploracao_desbalanceamento.png)

### Por que o desbalanceamento muda toda a avaliação?
Se um modelo simplesmente responder **"não é fraude"** para 100% das compras, ele atingirá **99,83% de acurácia**, porém terá **0% de utilidade prática**, deixando passar todas as fraudes. Por isso, abandonamos a acurácia como critério de sucesso e avaliamos os algoritmos exclusivamente pela performance na **Classe 1 (Fraude)**:

- **Recall (Sensibilidade):** fração das fraudes reais capturadas pelo modelo ($\frac{TP}{TP + FN}$). É a métrica prioritária para estancar prejuízo financeiro direto.
- **Precisão (Precision):** fração dos alertas emitidos que realmente eram fraude ($\frac{TP}{TP + FP}$). Controla o atrito com clientes legítimos (cartões bloqueados indevidamente).
- **F1-Score e PR-AUC (Área sob a Curva de Precisão e Recall):** medem o equilíbrio entre capturar o máximo de fraudes e manter os falsos alarmes sob controle — muito mais informativos que a Curva ROC quando os verdadeiros negativos representam 99,83% da base.

---

## 2. Preparação dos Dados (Prevenção de *Data Leakage*)

Toda a preparação foi construída em [`notebook/frauds.ipynb`](notebook/frauds.ipynb) garantindo **zero vazamento de informação** entre treino e teste:

1. **Ingestão Remota Direta:** Os dados são carregados em tempo de execução via URL oficial (`https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv`), evitando versionar arquivos acima do limite de 100 MB do GitHub (protegido também via [`.gitignore`](.gitignore)).
2. **Transformação Logarítmica de Valor:** Criamos `Amount_log = np.log1p(Amount)` para comprimir a forte assimetria de valores financeiros e removemos `Amount` bruto para eliminar multicolinearidade.
3. **Engenharia Temporal Cíclica:** Extraímos `Hour_sin` e `Hour_cos` a partir de `Time`, capturando a variação de densidade de fraudes ao longo das 24 horas do dia (notadamente mais concentrada proporcionalmente na madrugada relativa, entre `0h` e `6h`).
4. **Divisão Estratificada Antes de Qualquer Ajuste:** Aplicamos `train_test_split(..., test_size=0.30, stratify=y, random_state=42)` **antes** da padronização e do balanceamento:
   - **Treino:** `199.364` transações (`344` fraudes — `0,1725%`)
   - **Teste:** `85.443` transações (`148` fraudes — `0,1732%`)
5. **Padronização Encapsulada:** O `StandardScaler` é ajustado **apenas no conjunto de treino** (via `sklearn.pipeline.Pipeline`), eliminando vazamento estatístico e resolvendo problemas de convergência numérica nos modelos lineares.

---

## 3. Comparação entre Modelos e Estratégias de Balanceamento

Todos os modelos foram avaliados no mesmo conjunto de teste intocado (**85.443 transações, sendo 148 fraudes reais**):

| Modelo / Estratégia | Limiar | Recall (Fraude) | Precisão (Fraude) | F1-Score (Fraude) | PR-AUC | ROC-AUC | Fraudes Capturadas (TP / 148) | Fraudes Perdidas (FN) | Falsos Alarmes (FP) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **XGBoost (`scale_pos_weight=10`)** | `0.50` | **0.8041** | **0.8947** | **0.8470** | **0.8283** | 0.9655 | 119 | 29 | **14** |
| **Random Forest (`class_weight='balanced'`)** | `0.50` | 0.8041 | 0.7083 | 0.7532 | 0.7959 | **0.9767** | 119 | 29 | 49 |
| **Logistic Regression (Baseline Pipeline)** | `0.50` | 0.6284 | 0.8532 | 0.7237 | 0.7144 | 0.9589 | 93 | 55 | 16 |
| **Pipeline LogReg (Limiar Ajustado)** | `0.30` | 0.6554 | 0.8017 | 0.7212 | 0.7144 | 0.9589 | 97 | 51 | 24 |
| **XGBoost `GridSearchCV` (foco Recall)** | `0.50` | 0.8108 | 0.6154 | 0.6997 | 0.6850 | 0.9634 | 120 | 28 | 75 |
| **XGBoost `GridSearchCV` (foco Recall)** | `0.30` | **0.8378** | 0.4733 | 0.6049 | 0.6850 | 0.9634 | **124** | **24** | 138 |
| **Pipeline Random Forest (Limiar Ajustado)** | `0.30` | **0.8378** | 0.4444 | 0.5808 | 0.7959 | **0.9767** | **124** | **24** | 155 |
| **LogReg + SMOTE (apenas no treino)** | `0.50` | 0.8649 | 0.0601 | 0.1123 | 0.7068 | 0.9700 | 128 | 20 | 2.003 |
| **LogReg + Undersampling (apenas no treino)** | `0.50` | **0.8784** | 0.0598 | 0.1120 | 0.5473 | 0.9733 | **130** | **18** | 2.044 |

![Curvas ROC e Precisão-Recall](assets/02_curvas_roc_e_precision_recall.png)

### Principais Aprendizados da Comparação
- **A Curva ROC esconde falsos alarmes:** Note que o *Undersampling* tem `ROC-AUC = 0.9733`, mas `PR-AUC = 0.5473` e **Precisão de apenas 5,98%** (gerando **2.044 bloqueios indevidos** para capturar 130 fraudes).
- **Superioridade dos Ensembles com Peso de Classe:** O **XGBoost (`scale_pos_weight=10`)** alcançou o melhor equilíbrio global (**F1 = 0.8470**, **PR-AUC = 0.8283**, errando apenas 14 transações legítimas em mais de 85 mil), enquanto o **XGBoost otimizado via `GridSearchCV`** e o **Random Forest em Pipeline** com limiar `0.30` entregaram alto **Recall (`83,78%` — 124/148 fraudes)** com ~14x menos falsos alarmes que o SMOTE/Undersampling.

---

## 4. Limiar de Decisão (`0.30`) e Explicabilidade com SHAP

### O Impacto do Limiar de Decisão (`0.50` → `0.30`)
Por padrão, classificadores exigem probabilidade $\ge 0,50$ para marcar fraude. Ao reduzir o limiar para **`0.30`** nos pipelines probabilísticos, priorizamos a captura de transações suspeitas limítrofes:
- No **Baseline (Regressão Logística)**, o Recall subiu de `62,84%` para `65,54%`.
- No **Pipeline Random Forest** e no **XGBoost otimizado por Recall (`GridSearchCV`)**, o limiar `0.30` elevou o Recall para **`83,78%`** (reduzindo as fraudes não detectadas de `55` no baseline para apenas **`24`**), mantendo uma taxa operacionalmente viável de alertas para validação secundária (ex.: confirmação via push/2FA no aplicativo).

![Matrizes de Confusão Comparativas](assets/03_matrizes_confusao.png)

### O que o SHAP Mostrou (Visão Global e Auditoria Individual)
Aplicamos o `shap.TreeExplainer` sobre uma amostra estratificada do conjunto de teste contendo **todas as 148 fraudes reais + 500 transações normais**:

| Visão Global — Impacto Médio (`SHAP Bar`) | Direção do Risco (`SHAP Beeswarm`) |
| :---: | :---: |
| ![SHAP Bar](assets/04_shap_global_bar.png) | ![SHAP Beeswarm](assets/05_shap_global_beeswarm.png) |

1. **Variáveis Dominantes:** As componentes **`V14` (`+1.62`)**, **`V4` (`+1.02`)**, **`V10` (`+0.52`)**, **`V12` (`+0.40`)**, **`V17` (`+0.22`)**, **`V21` (`+0.14`)** e o valor transformado **`Amount_log` (`+0.10`)** lideram as decisões do modelo.
2. **Assinatura Comportamental da Fraude (*Beeswarm*):** Valores fortemente negativos (pontos azuis à direita) em **`V14`**, **`V10`**, **`V12`** e **`V17`**, combinados com valores positivos elevados (pontos vermelhos à direita) em **`V4`**, empurram intensamente o score para fraude.
3. **Auditoria de uma Transação Individual (*SHAP Waterfall*):**

![SHAP Waterfall Fraude](assets/06_shap_local_fraude_waterfall.png)

Na transação fraudulenta auditada (`índice 541`, marcada com **98,58% de probabilidade de fraude**), o modelo parte do valor base `E[f(X)] = -3.275` e soma evidências concretas de risco: **`V14 = -4.289` (`+3.73`)**, **`V4 = 3.998` (`+0.89`)**, **`V10 = -2.772` (`+0.83`)**, **`V17 = -2.83` (`+0.79`)**, **`V12 = -2.9` (`+0.66`)** e **`Amount_log = 0` (`+0.19`)** — este último refletindo uma transação de valor zero típica de *card testing* (teste automatizado de cartão clonado antes de compras maiores), atingindo `f(x) = +4.242`.

---

## 5. O Que Evoluímos em Relação ao Roteiro Base da Aula

- **Eliminação de *Data Leakage* e Convergência Limpa:** Remoção de `StandardScaler` e `SMOTE`/Undersampling antes do `train_test_split`; encapsulamento em `Pipeline` e remoção de `Amount` bruto redundante, eliminando o `ConvergenceWarning` da Regressão Logística.
- **Engenharia de Variáveis Temporais:** Criação das componentes cíclicas `Hour_sin` e `Hour_cos` e análise de densidade horária das fraudes.
- **Teste Prático Undersampling vs. SMOTE no Treino:** Implementação comparativa real no conjunto de teste demonstrando numericamente o *trade-off* entre alto Recall (~87%) e baixa Precisão (~6%).
- **Random Forest no `Pipeline` com Ajuste de Limiar `0.30`:** Implementação da sugestão de evolução da Expert levando o Random Forest ao fluxo de corte probabilístico customizado.
- **Busca Ampliada no `GridSearchCV`:** Uso de `StratifiedKFold(n_splits=3)` explorando `n_estimators`, `max_depth`, `learning_rate` e `scale_pos_weight` otimizados por `scoring="recall"`, com avaliação completa no conjunto de teste.
- **SHAP Estratificado + Explicação Local (*Waterfall*):** Substituição do recorte sequencial `x_test[:100]` (quase sem fraudes) por uma amostra estratificada com todas as fraudes do teste, adicionando gráficos `beeswarm` e auditoria transacional `waterfall` (fraude real vs. compra legítima).

---

## 6. Estrutura do Repositório e Como Executar

```text
.
├── assets/                    # Gráficos exportados automaticamente pelo notebook
├── notebook/
│   └── frauds.ipynb           # Notebook completo executado com todas as tabelas e curvas salvas
├── .gitignore                 # Proteção contra arquivos > 100 MB (*.csv) e ambientes virtuais
├── requirements.txt           # Dependências Python do projeto
└── README.md                  # Documentação técnica e resultados
```

### Executar no Google Colab
Abra [`notebook/frauds.ipynb`](notebook/frauds.ipynb) diretamente no Google Colab e selecione **`Runtime -> Restart session and run all`**. O dataset será lido automaticamente pela URL oficial.

### Executar Localmente
```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
jupyter notebook notebook/frauds.ipynb
```

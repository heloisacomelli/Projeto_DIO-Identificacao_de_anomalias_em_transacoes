# Detecção de Fraude em Transações de Cartão de Crédito

Projeto em Python desenvolvido no notebook [`identificacao_de_anomalias.ipynb`](identificacao_de_anomalias.ipynb), utilizando a base de dados carregada diretamente via URL (<https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv>), sem versionar o arquivo CSV no repositório.

---

## 1. O problema e por que o desbalanceamento muda a forma de avaliar

O dataset possui **284.807 transações** e **31 colunas originais**:

* `Time`: tempo decorrido em segundos desde a primeira transação registrada;
* `V1` a `V28`: variáveis numéricas já transformadas por PCA (média `0,00`) para preservar a privacidade dos clientes;
* `Amount`: valor financeiro da transação;
* `Class`: variável-alvo (`0` = transação normal, `1` = fraude).

Na exploração inicial (`df["Class"].value_counts(normalize=True) * 100`), o desbalanceamento encontrado foi:

| Classe | Descrição | Proporção |
| :---: | :--- | :---: |
| `0` | Transação normal | **`99,827251%`** (~`99,83%`) |
| `1` | Fraude | **`0,172749%`** (~`0,17%`) |

Por causa dessa proporção extrema (cerca de **578 transações normais para cada fraude**), a **acurácia engana**: um modelo que simplesmente responde "não é fraude" (`0`) para tudo atinge **`99,83%`** de acurácia e deixa passar **100% das fraudes**. O mesmo acontece com a **média ponderada (`weighted avg`)** do `classification_report`, que fica dominada pela classe `0`.

Por isso, a avaliação é centrada na **classe `1` (fraude)** e em curvas adequadas para classes raras:

* **Recall:** das fraudes reais, quantas o modelo encontrou (mede o risco de deixar uma fraude passar);
* **Precisão:** das transações marcadas como fraude, quantas eram realmente fraude (mede o volume de falsos alarmes/bloqueios indevidos);
* **F1-score:** média harmônica entre precisão e recall, penalizando modelos que acertam bem só uma delas;
* **Curva ROC (AUC):** avalia a capacidade geral de separação entre classes, mas pode suavizar o efeito dos falsos positivos em bases muito desbalanceadas;
* **Curva Precisão-Recall (AP):** mais útil em fraude porque foca diretamente no comportamento da classe minoritária.

---

## 2. O que foi feito na preparação dos dados (e por quê)

1. **Carregamento direto pela URL (`pd.read_csv(url)`):** evita baixar e versionar um arquivo acima do limite de 100 MB do GitHub e garante reprodutibilidade do notebook.
2. **Inspeção inicial de estrutura e qualidade:**
   * `df.shape`: **`(284807, 31)`** — por ser uma base grande, a divisão `80% / 20%` mantém volume suficiente de fraudes no conjunto de teste;
   * `df.isna().sum()`: **`0` valores nulos** em todas as 31 colunas, dispensando imputação;
   * `df.agg(["min", "max", "mean"]).round(2)`: confirmou forte diferença de magnitude e assimetria nas colunas brutas:
     * `Time`: mínimo `0,00`, máximo **`172.792,00`**, média **`94.813,86`**;
     * `Amount`: mínimo `0,00`, máximo **`25.691,16`**, média **`88,35`** (assimetria à direita, com muitas transações baixas e poucas muito altas);
     * `V1` a `V28`: média **`0,00`** (já centradas pelo PCA).
3. **Transformação de variáveis:**
   * `Amount_log = np.log1p(df["Amount"])`: comprime valores extremos de `Amount` e reduz a assimetria sem falhar quando o valor é `0,00`;
   * `Hour = (df["Time"] // 3600) % 24`: transforma segundos acumulados em **hora do dia (`0` a `23`)**, permitindo avaliar se existe padrão horário na incidência de fraudes.
4. **Seleção de variáveis (`x` e `y`):**
   * `x = df.drop(["Class", "Amount", "Time"], axis=1)` e `y = df["Class"]`;
   * As colunas originais `Time` e `Amount` foram descartadas para evitar redundância e impedir que a discrepância de magnitude atrapalhe o aprendizado dos modelos, mantendo apenas `V1`–`V28`, `Amount_log` e `Hour`.
5. **Divisão treino/teste estratificada:**
   * `train_test_split(x, y, stratify=y, test_size=0.2, random_state=42)`;
   * `stratify=y` garante a mesma proporção de fraudes (`~0,17%`) no treino e no teste;
   * `random_state=42` assegura reprodutibilidade;
   * O conjunto de teste ficou com **56.962 transações**: **56.864 normais** (`Class = 0`) e **98 fraudes** (`Class = 1`).
6. **Padronização sem vazamento de dados (*data leakage*):**
   * Antes de escalonar manualmente, foram salvas as cópias `x_train_bruto` e `x_test_bruto` para alimentar o `Pipeline`, o `GridSearchCV` e o `SHAP` — garantindo que o `StandardScaler` interno do `Pipeline` seja aplicado **uma única vez** sobre os dados originais;
   * Para a comparação inicial, `StandardScaler()` foi aplicado **somente** em `["Amount_log", "Hour"]`, usando `.fit_transform()` **apenas em `x_train`** e `.transform()` em `x_test` (com média e desvio padrão aprendidos somente do treino).

---

## 3. Comparação entre os modelos e motivo da escolha do XGBoost

### Estratégias de treinamento e métricas da classe `1` (Fraude) — conjunto de teste (`support = 98`)

| Modelo | Decisão de modelagem | Precisão | Recall | F1-score | Acurácia | Macro avg F1 | ROC AUC | PR AP | Fraudes detectadas | Falsos positivos |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Regressão Logística** | `max_iter=1000` (baseline linear, sem peso de classe, limiar `0,5`) | `0,8182` | `0,6429` | `0,7200` | `0,9991` | `0,8598` | `0,96` | `0,74` | 63 / 98 | 14 |
| **Random Forest** | `n_estimators=50`, `max_depth=10`, `class_weight="balanced"` (limiar `0,5`) | `0,6241` | `0,8469` | `0,7186` | `0,9989` | `0,8590` | `0,98` | `0,81` | 83 / 98 | 50 |
| **XGBoost (inicial)** | `scale_pos_weight=10`, `eval_metric="logloss"` (limiar `0,5`) | **`0,8817`** | `0,8367` | **`0,8586`** | **`0,9995`** | **`0,9292`** | **`0,98`** | **`0,86`** | 82 / 98 | **11** |
| **XGBoost (`Pipeline` + `GridSearchCV`)** | `max_depth=3`, `n_estimators=50`, `scale_pos_weight=50`, limiar **`0,3`** | `0,4265` | **`0,8878`** | `0,5762` | `0,9978` | `0,7875` | — | — | **87 / 98** | 117 |

*(Na classe `0` — normal, `support = 56.864` — os três modelos iniciais mantiveram precisão e recall acima de `0,9991` e F1 entre `0,9994` e `0,9998`; no XGBoost otimizado com limiar `0,3`, a classe `0` ficou com precisão `0,9998`, recall `0,9979` e F1 `0,9989`, refletindo o aumento de falsos positivos.)*

### Discussão dos relatórios e dos gráficos de comparação (`Curva ROC` e `Curva Precisão-Recall`)

* **Regressão Logística (baseline):** obteve `99,91%` de acurácia, mas encontrou apenas **`63` das `98` fraudes** (`recall = 0,6429`, **35 fraudes perdidas**). Como modelo linear sem peso para a classe rara, priorizou evitar falsos alarmes (`14` FP, precisão `0,8182`), mas ficou abaixo dos modelos baseados em árvores.
* **Random Forest (`class_weight="balanced"`):** o balanceamento automático atribuiu um peso muito alto à classe rara (~`578 : 1`), o que elevou o recall para **`0,8469`** (`83/98` fraudes). Porém, a precisão caiu para **`0,6241`** (**50 falsos positivos** — quase 5× mais que o XGBoost inicial), derrubando o F1-score para **`0,7186`**, praticamente empatado com a Regressão Logística (`0,7200`).
* **Curva ROC (Comparação):** as três curvas ficam muito acima da linha aleatória (`AUC = 0,50`) e coladas no canto superior esquerdo (`LR = 0,96`, `RF = 0,98`, `XGB = 0,98`). Olhando apenas a curva ROC, **Random Forest e XGBoost parecem empatados (`0,98`)** — isso acontece porque o eixo horizontal (taxa de falsos positivos) divide os falsos positivos pelas `56.864` transações normais, escondendo visualmente a diferença entre `50` FP (`0,09%`) e `11` FP (`0,02%`).
* **Curva Precisão-Recall (Mais útil para fraude):** é esse gráfico que **separa claramente os modelos**. A curva do **XGBoost** permanece bem acima das demais na maior parte da faixa de recall — mantendo precisão próxima de `0,95–1,00` entre recall `0,35` e `0,75`, e acima de `0,85` até perto de `0,85` de recall, antes da queda brusca após `~0,85`. O **Random Forest** cai antes para a faixa de `0,85–0,94`, e a **Regressão Logística** já opera abaixo (`0,72–0,88`) nessa mesma região. Isso se reflete na área média sob a curva (**`AP = 0,86`** no XGBoost, contra **`0,81`** no Random Forest e **`0,74`** na Regressão Logística).

### Por que o XGBoost foi escolhido para o `Pipeline` e otimização

O **XGBoost (`scale_pos_weight=10`)** foi escolhido porque venceu em praticamente todos os critérios de equilíbrio na classe de fraude:

* **Maior precisão (`0,8817`):** apenas **11 falsos positivos** em `56.864` transações normais;
* **Recall competitivo (`0,8367`):** encontrou **82 das 98 fraudes** (apenas 1 a menos que o Random Forest, mas com **39 falsos positivos a menos**);
* **Maior F1-score (`0,8586`) e maior Macro avg F1 (`0,9292`):** salto de `+0,14` no F1 da classe de fraude em relação aos outros dois modelos;
* **Melhor Curva Precisão-Recall (`AP = 0,86`) e maior ROC AUC (`0,98`):** melhor capacidade de manter precisão alta enquanto aumenta o recall.

Na etapa seguinte, o XGBoost foi colocado em um `Pipeline([("scaler", StandardScaler()), ("model", XGBClassifier(...))])` ajustado em `x_train_bruto` e otimizado com **`GridSearchCV`** (`cv=3`, `scoring="recall"` — escolhido conforme a proposta do desafio de priorizar captura de fraudes):

* **Grade testada:** `model__max_depth: [3, 5]`, `model__n_estimators: [50, 100]`, `model__scale_pos_weight: [10, 50]`;
* **Melhores parâmetros encontrados:** `{'model__max_depth': 3, 'model__n_estimators': 50, 'model__scale_pos_weight': 50}`.

---

## 4. Limiar de decisão escolhido e o que os gráficos de explicabilidade mostraram

### Redução do limiar de decisão (`0,5` → `0,3`)

Por padrão, os classificadores marcam uma transação como fraude apenas quando a probabilidade prevista passa de `0,5`. Seguindo o desafio, o limiar do modelo otimizado (`grid.best_estimator_`) foi reduzido para **`0,3`** sobre `predict_proba(x_test_bruto)[:, 1]`:

* **Recall:** subiu para **`0,8878`**, detectando **`87` das `98` fraudes** (apenas `11` não detectadas — o maior recall de todo o projeto);
* **Precisão:** caiu para **`0,4265`** (**`117` falsos positivos**);
* **F1-score:** ficou em **`0,5762`** (acurácia geral `0,9978`, `macro avg F1 = 0,7875`).

A combinação de **`scale_pos_weight=50`** (escolhido pelo `GridSearchCV` focado em `recall`) com o **limiar `0,3`** empurra o modelo para máxima sensibilidade: excelente quando o custo de perder uma fraude real é muito maior do que o custo de revisar/confirmar um alerta falso, mas com queda expressiva de precisão em comparação ao XGBoost inicial (`scale_pos_weight=10`, limiar `0,5`).

### Gráfico de importância das variáveis (`feature_importances_` do XGBoost otimizado)

O gráfico de barras nativo do XGBoost mostra forte concentração em poucas componentes PCA:

* **`V14`** lidera com grande destaque (**~`0,55`**);
* **`V17`** aparece em segundo (**~`0,13`**);
* Juntas, **`V14` e `V17`** concentram cerca de **68%** da importância atribuída pelas árvores;
* Depois vêm **`V12`** (~`0,04`), **`V10`** (~`0,035`), **`V4`** (~`0,025`), **`V13`** (~`0,018`), **`V20`** (~`0,015`) e **`V1`** (~`0,014`);
* As variáveis criadas **`Amount_log`** (~`0,01`) e **`Hour`** (~`0,005`) tiveram baixa importância relativa pelo critério interno das árvores.

### Gráfico de barras do SHAP (`shap.plots.bar(shap_values)`)

O SHAP mede a **contribuição média absoluta** (`mean(|SHAP value|)`) de cada variável nas decisões individuais do modelo sobre `x_test_scaled` (obtido com `scaler.transform(x_test_bruto)`):

* **`V14` (`+1.2`)** e **`V4` (`+1.17`)** dominam as decisões do modelo;
* Na sequência aparecem **`V8` (`+0.34`)**, **`V10` (`+0.32`)**, **`V26` (`+0.29`)**, **`V12` (`+0.27`)**, **`Amount_log` (`+0.25`)**, **`V7` (`+0.24`)** e **`V13` (`+0.23`)**;
* As outras **21 variáveis somadas** acumulam **`+2.67`**.

**O que a comparação entre os dois gráficos revela:**

* **`V14` é unanimemente a variável mais decisiva** para identificar fraudes tanto em `feature_importances_` quanto no SHAP.
* **`V4` e `Amount_log` têm muito mais peso no SHAP do que no critério nativo:** `V4` salta de ~`0,025` para **2º lugar (`+1.17`)**, e `Amount_log` aparece em **7º lugar (`+0.25`)**, mostrando que o valor da transação (em escala logarítmica) contribui mais nas previsões do que a importância interna das árvores sugeria.
* **`V17` (2º lugar em `feature_importances_`, ~`0,13`) não entra no top 9 do SHAP:** indica que, embora ajude a dividir poucos nós relevantes, seu impacto médio no conjunto de teste é menor do que o de `V4`, `V8`, `V10`, `V26`, `V12`, `Amount_log`, `V7` e `V13`.
* **`Hour` não entrou no top 9 do SHAP e teve baixa importância nativa (~`0,005`):** nesse modelo e amostra de 48 horas, o horário do dia sozinho não foi um dos principais determinantes de fraude frente às componentes PCA.
* **Observação sobre o gráfico utilizado:** `shap.plots.bar` mostra a **magnitude média** do impacto de cada variável (o quanto ela altera a saída do modelo), mas não a **direção** (se valores altos ou baixos aumentam ou reduzem a probabilidade de fraude).

---

## 5. O que foi mudado em relação ao que a Expert fez

1. **Criação da coluna `Hour` a partir de `Time`:** alterei `Time` para `Hour` (`(df["Time"] // 3600) % 24`) para que o modelo avalie se existe relação entre o **horário do dia** e a incidência de fraudes — o que faz mais sentido do que usar o total de segundos decorridos desde a primeira até a última transação.
2. **Remoção das colunas originais `Time` e `Amount`:** diferente da Expert, na separação de `x` e `y`, retirei `Time` e `Amount` das variáveis de entrada (`x`, mantendo `Class` em `y`) para que a discrepância entre os valores brutos não atrapalhasse a aprendizagem dos modelos — usando no lugar `Hour` e `Amount_log`.
3. **Padronização sem vazamento de dados (*data leakage*):** apliquei `.fit_transform()` do `StandardScaler` **apenas nos dados de treino** (`x_train`) e `.transform()` nos dados de teste (`x_test`), preservando as cópias `x_train_bruto` e `x_test_bruto` para que o `Pipeline`, o `GridSearchCV` e o `SHAP` fizessem o escalonamento uma única vez sobre os dados originais.
#   P r o j e t o _ D I O - I d e n t i f i c a c a o _ d e _ a n o m a l i a s _ e m _ t r a n s a c o e s  
 #   P r o j e t o _ D I O - I d e n t i f i c a c a o _ d e _ a n o m a l i a s _ e m _ t r a n s a c o e s  
 
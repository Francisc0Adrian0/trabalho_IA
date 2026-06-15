# Detecção de Fraude em Transações de Varejo — Pipeline de ML

Pipeline completo (EDA → pré-processamento → modelagem → avaliação) sobre o
dataset **Retail Intelligence Fraud Detection** (`retail_fraud_detection_100k.csv`,
100.000 transações). Alvo: `fraud_flag`.

## Conteúdo
```
pipeline_fraude_kaggle.ipynb   # notebook completo, JÁ EXECUTADO (saídas embutidas)
data/retail_fraud_detection_100k.csv
README.md
requirements.txt
```

## Como executar
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
jupyter notebook pipeline_fraude_kaggle.ipynb       # ou abra no VS Code / Colab
```
O notebook localiza o CSV automaticamente em `data/` (ou na mesma pasta). Basta
*Run All*. Dependências: `pandas`, `numpy`, `scipy`, `scikit-learn`, `matplotlib`,
`seaborn` (Python 3.10+).

## O que o pipeline faz
1. **Carga e limpeza** — remove identificadores (`transaction_id`, `customer_id`),
   extrai **hora** e **dia da semana** de `transaction_timestamp` e **descarta
   `fraud_risk` por vazamento de alvo** (`High`⇒100% fraude, `Low`⇒100% legítima).
2. **EDA** — balanceamento de classes, distribuições, boxplots por classe, taxa de
   fraude por categoria, correlação com o alvo, projeção PCA e o **insight-chave**:
   a fraude é quase determinística no nº de indicadores de risco ativos.
3. **Pré-processamento** — `StandardScaler` (numéricas) + `OneHotEncoder`
   (categóricas) via `ColumnTransformer`/`Pipeline`.
4. **3 modelos supervisionados** — Regressão Logística, Random Forest e Gradient
   Boosting (histogram-based), com `class_weight='balanced'` e F1 por validação
   cruzada.
5. **Detecção de anomalias** — Isolation Forest, LOF e One-Class SVM (ajustados em
   subamostra, por escala) e comparação com os supervisionados.
6. **Avaliação** — F1, ROC-AUC, precisão, revocação, acurácia, matriz de confusão,
   curvas ROC e gráfico comparativo.

## Principais conclusões
- Dataset **balanceado** (~47,5% fraude) e **quase determinístico**: os indicadores
  de risco, juntos, definem quase totalmente o rótulo (0–1 flags ⇒ ~0% fraude;
  ≥5 ⇒ 100%).
- **Supervisionado vence com folga:** os três modelos chegam a F1/ROC-AUC ≈ 1,0
  (confirmado por validação cruzada). **Regressão Logística** é a recomendação —
  desempenho máximo, simples e interpretável.
- **Detecção de anomalias fica bem abaixo** (ROC-AUC ~0,5–0,7), pois a fraude aqui
  não é um evento raro/outlier — é metade dos dados e segue uma regra.
- **Limitação:** por ser sintético e quase determinístico, os números são
  otimistas; um cenário realista (sem os flags prontos) tornaria o problema mais
  difícil.

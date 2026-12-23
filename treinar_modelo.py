"""Treina o modelo de detecção de fraudes e salva em modelo.pkl.

Reaproveita as transações sintéticas do projeto irmão
../detecao-fraudes-ml/dados/transacoes.csv (10.000 transações, ~3% fraudes).

O treino é o mesmo do treinar.py original:
- RandomForest com 200 árvores, class_weight="balanced_subsample"
- Mesmas 10 variáveis de entrada (FEATURES)
- Divisão 80% treino / 20% teste para medir a qualidade

Diferença: aqui o modelo treinado com TODOS os dados é salvo em
modelo.pkl (joblib), para a API carregar na hora de responder.

Uso:
    python treinar_modelo.py
"""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent
CSV_ORIGEM = BASE_DIR.parent / "detecao-fraudes-ml" / "dados" / "transacoes.csv"
MODELO_ARQUIVO = BASE_DIR / "modelo.pkl"

FEATURES = [
    "valor",
    "hora",
    "dia_semana",
    "online",
    "pais_estrangeiro",
    "dispositivo_novo",
    "distancia_km",
    "tentativas_falhas_24h",
    "idade_conta_dias",
    "valor_medio_30d",
]


def main():
    df = pd.read_csv(CSV_ORIGEM)
    print(f"Lidas {len(df)} transações de {CSV_ORIGEM}")
    print(f"Fraudes: {int(df['fraude'].sum())} ({df['fraude'].mean() * 100:.2f}%)")

    X = df[FEATURES]
    y = df["fraude"]

    # 1) Mede a qualidade com a divisão 80/20 (igual ao projeto original)
    X_treino, X_teste, y_treino, y_teste = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    modelo_avaliacao = RandomForestClassifier(
        n_estimators=200, random_state=42, class_weight="balanced_subsample", n_jobs=-1
    )
    modelo_avaliacao.fit(X_treino, y_treino)
    y_pred = modelo_avaliacao.predict(X_teste)
    y_prob = modelo_avaliacao.predict_proba(X_teste)[:, 1]
    print("\nMétricas na base de teste (20%):")
    print(f"  Acurácia:  {accuracy_score(y_teste, y_pred):.4f}")
    print(f"  Precisão:  {precision_score(y_teste, y_pred, zero_division=0):.4f}")
    print(f"  Recall:    {recall_score(y_teste, y_pred, zero_division=0):.4f}")
    print(f"  F1-score:  {f1_score(y_teste, y_pred, zero_division=0):.4f}")
    print(f"  ROC-AUC:   {roc_auc_score(y_teste, y_prob):.4f}")

    # 2) Treina o modelo final com 100% dos dados e salva
    modelo_final = RandomForestClassifier(
        n_estimators=200, random_state=42, class_weight="balanced_subsample", n_jobs=-1
    )
    modelo_final.fit(X, y)
    joblib.dump(modelo_final, MODELO_ARQUIVO)
    print(f"\nModelo final (treinado com {len(df)} transações) salvo em {MODELO_ARQUIVO}")


if __name__ == "__main__":
    main()

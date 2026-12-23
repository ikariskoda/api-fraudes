"""API REST de detecção de fraudes — serve o modelo RandomForest treinado
no projeto irmão detecao-fraudes-ml (10.000 transações sintéticas).

Endpoints:
- GET  /        -> informações da API
- GET  /health  -> verifica se a API e o modelo estão prontos
- POST /prever  -> recebe uma transação e devolve se é fraude + probabilidade
- POST /prever-lote -> recebe uma lista de transações e devolve a previsão de cada uma
- GET  /metricas -> métricas do modelo no conjunto de teste

Documentação automática (Swagger): http://127.0.0.1:8000/docs

Como rodar:
    uvicorn main:app --reload
"""

from pathlib import Path

import joblib
from fastapi import FastAPI
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
MODELO_ARQUIVO = BASE_DIR / "modelo.pkl"

# Ordem das variáveis que o modelo espera (a mesma do treino)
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

# Limiar: acima de 50% de probabilidade, a transação é marcada como fraude
LIMIAR_FRAUDE = 0.5

# Métricas do modelo no conjunto de teste, medidas em 18/12/2026
# (base de teste: 2.000 transações, 60 fraudes, 58 detectadas).
METRICAS_TESTE = {
    "acuracia": 0.9990,
    "precisao": 1.0000,
    "recall": 0.9667,
    "f1_score": 0.9831,
    "roc_auc": 1.0000,
    "base_teste_transacoes": 2000,
    "base_teste_fraudes": 60,
    "fraudes_detectadas": 58,
    "medido_em": "2026-12-18",
}

app = FastAPI(
    title="API de Detecção de Fraudes",
    description=(
        "Recebe os dados de uma transação e responde se ela parece fraude, "
        "usando um modelo de Machine Learning (RandomForest) treinado com "
        "10.000 transações sintéticas. Projeto de portfólio de "
        "Erik Luan Rodrigues Florêncio."
    ),
    version="1.1.0",
)

# Carrega o modelo uma única vez, quando a API sobe
modelo = joblib.load(MODELO_ARQUIVO)


class Transacao(BaseModel):
    """Os dados de uma transação. Os nomes são os mesmos do treino."""

    valor: float = Field(..., gt=0, description="Valor da transação em R$")
    hora: int = Field(..., ge=0, le=23, description="Hora do dia (0 a 23)")
    dia_semana: int = Field(..., ge=0, le=6, description="Dia da semana (0=segunda, 6=domingo)")
    online: int = Field(..., ge=0, le=1, description="1 = compra online, 0 = presencial")
    pais_estrangeiro: int = Field(..., ge=0, le=1, description="1 = país diferente do habitual")
    dispositivo_novo: int = Field(..., ge=0, le=1, description="1 = dispositivo nunca usado antes")
    distancia_km: float = Field(..., ge=0, description="Distância da compra até a casa do cliente (km)")
    tentativas_falhas_24h: int = Field(..., ge=0, description="Tentativas negadas nas últimas 24h")
    idade_conta_dias: int = Field(..., ge=0, description="Há quantos dias a conta existe")
    valor_medio_30d: float = Field(..., gt=0, description="Valor médio das compras dos últimos 30 dias (R$)")


class ResultadoPrevisao(BaseModel):
    """A resposta da API para uma transação."""

    fraude: bool
    probabilidade_fraude: float
    risco: str


@app.get("/", summary="Informações da API")
def raiz():
    return {
        "api": "Detecção de Fraudes",
        "versao": "1.1.0",
        "modelo": "RandomForest (200 árvores), treinado com 10.000 transações sintéticas",
        "endpoints": {
            "saude": "GET /health",
            "previsao": "POST /prever",
            "previsao_lote": "POST /prever-lote",
            "metricas": "GET /metricas",
            "documentacao": "GET /docs",
        },
    }


@app.get("/health", summary="Saúde da API")
def health():
    return {"status": "ok", "modelo_carregado": modelo is not None}


def avaliar(transacao: Transacao) -> ResultadoPrevisao:
    """Roda o modelo numa transação e monta a resposta. Usado por /prever e /prever-lote."""
    dados = [[getattr(transacao, campo) for campo in FEATURES]]
    prob_fraude = float(modelo.predict_proba(dados)[0][1])

    if prob_fraude >= 0.8:
        risco = "alto"
    elif prob_fraude >= 0.5:
        risco = "medio"
    elif prob_fraude >= 0.1:
        risco = "baixo"
    else:
        risco = "muito baixo"

    return ResultadoPrevisao(
        fraude=prob_fraude >= LIMIAR_FRAUDE,
        probabilidade_fraude=round(prob_fraude, 4),
        risco=risco,
    )


@app.post("/prever", response_model=ResultadoPrevisao, summary="Avalia uma transação")
def prever(transacao: Transacao):
    """Recebe uma transação e devolve se ela é fraude e com qual probabilidade."""
    return avaliar(transacao)


@app.post(
    "/prever-lote",
    response_model=list[ResultadoPrevisao],
    summary="Avalia várias transações de uma vez",
)
def prever_lote(transacoes: list[Transacao]):
    """Recebe uma lista de transações e devolve a previsão de cada uma, na mesma ordem.

    A validação é a mesma do /prever: se qualquer transação da lista tiver um
    campo faltando ou inválido, a API responde 422 e não avalia nenhuma.
    """
    return [avaliar(transacao) for transacao in transacoes]


@app.get("/metricas", summary="Métricas do modelo no conjunto de teste")
def metricas():
    """Devolve as métricas medidas em 18/12/2026 na base de teste (2.000 transações)."""
    return METRICAS_TESTE

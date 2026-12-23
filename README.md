# API de Detecção de Fraudes

API REST em Python que recebe os dados de uma transação e responde na hora se ela
parece fraude, com a probabilidade e um nível de risco. Por baixo usa um modelo
RandomForest treinado com 10.000 transações sintéticas, que vem do projeto
[detecao-fraudes-ml](https://github.com/ikariskoda/detecao-fraudes-ml).

Feita com FastAPI, então a documentação interativa já vem pronta em `/docs`, dá para
testar tudo pelo navegador.

## O que ela faz

A API tem cinco rotas úteis:

- `GET /` mostra as informações da API e a lista de endpoints
- `GET /health` diz se a API está no ar e se o modelo foi carregado
- `POST /prever` avalia uma transação e devolve fraude ou não, com probabilidade e risco
- `POST /prever-lote` avalia uma lista de transações de uma vez e devolve uma previsão para cada uma, na mesma ordem
- `GET /metricas` devolve as métricas do modelo medidas na base de teste

## Como rodar

Precisa de Python 3.12 ou superior.

```bash
git clone https://github.com/ikariskoda/api-fraudes.git
cd api-fraudes

python -m venv .venv
source .venv/bin/activate
# no Windows: .venv\Scripts\activate

pip install -r requirements.txt
uvicorn main:app --reload
```

A API sobe em `http://127.0.0.1:8000` e o Swagger fica em
`http://127.0.0.1:8000/docs`. O arquivo `modelo.pkl`, com o modelo já treinado, já
vem no repositório, então não precisa treinar nada para começar a usar.

## Testando os endpoints

### Saúde da API

```bash
curl http://127.0.0.1:8000/health
```

```json
{"status": "ok", "modelo_carregado": true}
```

### Avaliar uma transação: `POST /prever`

O corpo é um JSON com os 10 campos da transação, os mesmos usados no treino:

```bash
curl -X POST http://127.0.0.1:8000/prever -H 'Content-Type: application/json' -d '{
  "valor": 85.50, "hora": 14, "dia_semana": 2, "online": 0,
  "pais_estrangeiro": 0, "dispositivo_novo": 0, "distancia_km": 12.5,
  "tentativas_falhas_24h": 0, "idade_conta_dias": 900, "valor_medio_30d": 78.0
}'
```

```json
{"fraude": false, "probabilidade_fraude": 0.0, "risco": "muito baixo"}
```

Os campos:

| Campo | O que é |
|---|---|
| `valor` | Valor da transação em R$ |
| `hora` | Hora do dia, de 0 a 23 |
| `dia_semana` | Dia da semana, 0 é segunda e 6 é domingo |
| `online` | 1 para compra online, 0 para presencial |
| `pais_estrangeiro` | 1 se o país é diferente do habitual |
| `dispositivo_novo` | 1 se o dispositivo nunca foi usado antes |
| `distancia_km` | Distância da compra até a casa do cliente, em km |
| `tentativas_falhas_24h` | Tentativas negadas nas últimas 24h |
| `idade_conta_dias` | Há quantos dias a conta existe |
| `valor_medio_30d` | Valor médio das compras dos últimos 30 dias, em R$ |

A resposta tem três campos:

| Campo | O que é |
|---|---|
| `fraude` | `true` quando a probabilidade é 50% ou mais, senão `false` |
| `probabilidade_fraude` | Chance de ser fraude, de 0.0 (0%) a 1.0 (100%) |
| `risco` | `muito baixo` (menos de 10%), `baixo` (menos de 50%), `medio` (menos de 80%) ou `alto` (80% ou mais) |

Se faltar um campo ou vier um valor fora do permitido, a API responde `422` com o
detalhe do erro. É o FastAPI validando o corpo antes de chegar no modelo.

Um exemplo do outro lado, uma transação com cara de golpe: valor 5x acima da média,
às 2h da manhã, país estrangeiro, dispositivo novo, 450 km de casa, 3 tentativas
negadas antes e conta com 15 dias.

```bash
curl -X POST http://127.0.0.1:8000/prever -H 'Content-Type: application/json' -d '{
  "valor": 320.00, "hora": 2, "dia_semana": 5, "online": 1,
  "pais_estrangeiro": 1, "dispositivo_novo": 1, "distancia_km": 450.0,
  "tentativas_falhas_24h": 3, "idade_conta_dias": 15, "valor_medio_30d": 65.0
}'
```

```json
{"fraude": true, "probabilidade_fraude": 1.0, "risco": "alto"}
```

### Avaliar várias de uma vez: `POST /prever-lote`

Em vez de uma transação, manda uma lista. A validação é a mesma do `/prever`: se
qualquer item da lista tiver campo faltando ou inválido, a API responde `422` e não
avalia ninguém. Se tudo estiver certo, devolve uma lista de previsões na mesma ordem
da entrada.

```bash
curl -X POST http://127.0.0.1:8000/prever-lote -H 'Content-Type: application/json' -d '[
  {"valor": 85.50, "hora": 14, "dia_semana": 2, "online": 0, "pais_estrangeiro": 0, "dispositivo_novo": 0, "distancia_km": 12.5, "tentativas_falhas_24h": 0, "idade_conta_dias": 900, "valor_medio_30d": 78.0},
  {"valor": 320.00, "hora": 2, "dia_semana": 5, "online": 1, "pais_estrangeiro": 1, "dispositivo_novo": 1, "distancia_km": 450.0, "tentativas_falhas_24h": 3, "idade_conta_dias": 15, "valor_medio_30d": 65.0}
]'
```

```json
[
  {"fraude": false, "probabilidade_fraude": 0.0, "risco": "muito baixo"},
  {"fraude": true, "probabilidade_fraude": 1.0, "risco": "alto"}
]
```

### Métricas do modelo: `GET /metricas`

```bash
curl http://127.0.0.1:8000/metricas
```

```json
{"acuracia": 0.999, "precisao": 1.0, "recall": 0.9667, "f1_score": 0.9831, "roc_auc": 1.0, "base_teste_transacoes": 2000, "base_teste_fraudes": 60, "fraudes_detectadas": 58, "medido_em": "2026-12-18"}
```

## O modelo por trás

O modelo é uma RandomForest com 200 árvores de decisão, treinada com 10.000
transações sintéticas, 9.700 legítimas e 300 fraudes. Cada transação tem as 10
características da tabela acima. O treino usou 80% dos dados e a avaliação, os 20%
restantes, que dá uma base de teste com 2.000 transações e 60 fraudes.

Na base de teste o modelo acertou 58 das 60 fraudes e não marcou nenhuma compra
legítima como fraude:

| Métrica | Valor |
|---|---|
| Acurácia | 0.9990 |
| Precisão | 1.0000 |
| Recall | 0.9667 |
| F1-score | 0.9831 |
| ROC-AUC | 1.0000 |

O que mais pesa na decisão do modelo: idade da conta (46,6%), distância da última
compra (22,7%) e tentativas falhas em 24h (11,1%). Depois vêm valor (7,1%),
dispositivo novo (5,2%) e país estrangeiro (3,0%).

Vale lembrar que os dados são sintéticos e o padrão de fraude foi simulado com
sinais bem claros, então esses números são altos. Na vida real os fraudadores tentam
imitar o comportamento normal e o acerto cai. O que o projeto mostra é o fluxo
completo, do treino até a API respondendo, que é o mesmo usado em produção.

## Treinar o modelo de novo

O `modelo.pkl` já vem pronto, então só precisa treinar de novo se quiser refazer o
modelo. Nesse caso, é preciso clonar o repositório detecao-fraudes-ml na mesma pasta
deste, porque o `treinar_modelo.py` lê o CSV dele
(`detecao-fraudes-ml/dados/transacoes.csv`):

```bash
git clone https://github.com/ikariskoda/detecao-fraudes-ml.git
git clone https://github.com/ikariskoda/api-fraudes.git
cd api-fraudes
python treinar_modelo.py
```

O script primeiro mede a qualidade do modelo na divisão 80/20, depois treina o
modelo final com 100% dos dados e salva um novo `modelo.pkl`. É só reiniciar a API
que ela carrega o modelo novo.

## Estrutura do projeto

```
api-fraudes/
├── main.py            # A API FastAPI: /, /health, /prever, /prever-lote, /metricas
├── treinar_modelo.py  # Treina a RandomForest e salva modelo.pkl
├── modelo.pkl         # O modelo treinado
├── requirements.txt   # Dependências
└── README.md          # Esta documentação
```

Tecnologias: Python 3.12, FastAPI, Uvicorn, scikit-learn, pandas, NumPy e joblib.

## Limitações

- Os dados são sintéticos, não transações reais. O modelo serve para demonstrar o
  fluxo completo, não para uso em produção.
- O modelo só conhece os padrões que estavam nos dados de treino. Fraudes novas, com
  outro comportamento, podem passar.
- O limiar de 50% pode ser ajustado. Baixar o limiar pega mais fraudes, mas gera
  mais falsos alarmes.

## Autor

Erik Luan Rodrigues Florêncio, estudante de Ciência da Computação na UFCG e de
Análise e Desenvolvimento de Sistemas no IF Goiano (EaD).

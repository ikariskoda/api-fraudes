# API de Detecção de Fraudes

Uma API REST que recebe os dados de uma transação e responde, na hora, se ela parece
fraude — usando Machine Learning. Projeto de portfólio de **Erik Luan Rodrigues
Florêncio**.

> **Em linguagem simples:** imagine um funcionário de banco que já viu milhares de
> compras, legítimas e fraudulentas, e aprendeu a desconfiar de certos padrões —
> compra de madrugada, de outro país, num celular novo, com valor muito acima do
> normal. Esta API é esse funcionário, em forma de programa: você manda os dados da
> transação e ela devolve "é fraude" ou "não é fraude", junto com a probabilidade
> (de 0% a 100%).

## O problema

Fraudes em transações são raras (cerca de 3% do total), mas cada uma pode dar muito
prejuízo. Revisar tudo na mão é impossível. A solução é um modelo que aprende o
padrão das fraudes e sinaliza só as transações suspeitas, para um humano revisar.

## Como funciona (passo a passo)

1. **Dados:** 10.000 transações sintéticas (fictícias, geradas com seed fixa),
   reaproveitadas do projeto irmão `detecao-fraudes-ml`. Cada transação tem 10
   informações (valor, hora, país, dispositivo, distância, etc.) e um rótulo:
   `fraude = 0` (legítima) ou `1` (fraude).
2. **Modelo:** uma RandomForest — uma "floresta" de 200 árvores de decisão. Cada
   árvore vota "fraude" ou "legítima" e a maioria vence. A probabilidade é a fração
   de árvores que votaram "fraude".
3. **Treino:** o script `treinar_modelo.py` treina o modelo e o salva em `modelo.pkl`.
   Antes de salvar, ele mede a qualidade numa base de teste separada (20% dos dados).
4. **API:** o `main.py` (FastAPI) carrega o `modelo.pkl` uma única vez ao subir e
   responde às requisições. A documentação interativa é gerada automaticamente pelo
   FastAPI (Swagger).

### Qualidade do modelo (base de teste, 2.000 transações)

| Métrica | Valor |
|---|---|
| Acurácia | 0.9990 |
| Precisão | 1.0000 |
| Recall | 0.9667 |
| F1-score | 0.9831 |
| ROC-AUC | 1.0000 |

Em palavras simples: de cada 60 fraudes do teste, o modelo pegou 58 (96,7%) e não
gerou nenhum falso alarme (nenhuma compra legítima foi marcada como fraude).

### O que mais pesa na decisão

1. `idade_conta_dias` (46,6%) — conta recém-criada é o maior sinal de alerta
2. `distancia_km` (22,7%) — compra longe de casa
3. `tentativas_falhas_24h` (11,1%) — várias tentativas negadas antes
4. `valor` (7,1%), `dispositivo_novo` (5,2%), `pais_estrangeiro` (3,0%)

## Tecnologias

- **Python 3.12**
- **FastAPI** — o framework da API (valida os dados e gera a documentação)
- **Uvicorn** — o servidor que coloca a API no ar
- **scikit-learn** — o modelo RandomForest
- **pandas / numpy** — leitura e preparo dos dados
- **joblib** — salva e carrega o modelo em arquivo (`modelo.pkl`)

## Pré-requisitos

- Python 3.12 ou superior
- pip

## Como rodar

```bash
# 1. Clone o repositório
git clone https://github.com/ikariskoda/api-fraudes.git
cd api-fraudes

# 2. (recomendado) crie um ambiente virtual
python -m venv .venv
source .venv/bin/activate   # no Windows: .venv\Scripts\activate

# 3. Instale as dependências
pip install -r requirements.txt

# 4. Suba a API (o modelo treinado modelo.pkl já vem no repositório)
uvicorn main:app --reload
```

A API fica em `http://127.0.0.1:8000` e a documentação interativa (Swagger), onde dá
para testar os endpoints pelo navegador, em `http://127.0.0.1:8000/docs`.

### Para treinar o modelo novamente (opcional)

O arquivo `modelo.pkl` já vem pronto, então treinar de novo só é preciso se você
quiser refazer o modelo. O treino lê o CSV do projeto irmão, então clone os dois
repositórios lado a lado na mesma pasta:

```bash
git clone https://github.com/ikariskoda/detecao-fraudes-ml.git
git clone https://github.com/ikariskoda/api-fraudes.git
cd api-fraudes
python treinar_modelo.py   # gera um novo modelo.pkl
```

## Endpoints

| Método | Rota | O que faz |
|---|---|---|
| `GET` | `/` | Informações da API e lista de endpoints |
| `GET` | `/health` | Verifica se a API está no ar e o modelo carregado |
| `POST` | `/prever` | Recebe uma transação e devolve se é fraude |
| `GET` | `/docs` | Documentação interativa (Swagger) |

### `POST /prever` — o que enviar

Um JSON com os 10 campos da transação (os mesmos usados no treino):

```json
{
  "valor": 85.50,
  "hora": 14,
  "dia_semana": 2,
  "online": 0,
  "pais_estrangeiro": 0,
  "dispositivo_novo": 0,
  "distancia_km": 12.5,
  "tentativas_falhas_24h": 0,
  "idade_conta_dias": 900,
  "valor_medio_30d": 78.0
}
```

| Campo | Significado |
|---|---|
| `valor` | Valor da transação em R$ |
| `hora` | Hora do dia (0 a 23) |
| `dia_semana` | Dia da semana (0 = segunda, 6 = domingo) |
| `online` | 1 = compra online, 0 = presencial |
| `pais_estrangeiro` | 1 = país diferente do habitual |
| `dispositivo_novo` | 1 = dispositivo nunca usado antes |
| `distancia_km` | Distância da compra até a casa do cliente (km) |
| `tentativas_falhas_24h` | Tentativas negadas nas últimas 24h |
| `idade_conta_dias` | Há quantos dias a conta existe |
| `valor_medio_30d` | Valor médio das compras dos últimos 30 dias (R$) |

### O que a API devolve

```json
{
  "fraude": false,
  "probabilidade_fraude": 0.0,
  "risco": "muito baixo"
}
```

| Campo | Significado |
|---|---|
| `fraude` | `true` se a probabilidade for ≥ 50%, senão `false` |
| `probabilidade_fraude` | Chance de ser fraude, de 0.0 (0%) a 1.0 (100%) |
| `risco` | `muito baixo` (< 10%), `baixo` (< 50%), `medio` (< 80%) ou `alto` (≥ 80%) |

Se faltar um campo ou vier um valor inválido, a API responde com erro `422`
explicando o que está errado.

## Testes reais (executados em 18/12/2026)

A API foi subida com `uvicorn main:app` e testada com `curl`. Respostas reais,
copiadas da saída:

### 1. Saúde da API

```bash
curl http://127.0.0.1:8000/health
```

```json
{"status": "ok", "modelo_carregado": true}
```

A documentação Swagger (`/docs`) também respondeu com status HTTP `200`.

### 2. Transação legítima

Perfil normal, seguindo o gerador de dados: compra à tarde, perto de casa, no
dispositivo de sempre, valor próximo da média, conta antiga.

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

### 3. Transação fraudulenta

Perfil típico de golpe, seguindo o gerador de dados: valor 5x acima da média, às 2h
da manhã, país estrangeiro, dispositivo novo, 450 km de casa, 3 tentativas negadas
antes, conta com 15 dias.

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

Nos dois casos a API acertou: a transação normal foi liberada e a suspeita foi
bloqueada.

## Estrutura do projeto

```
api-fraudes/
├── main.py            # A API FastAPI (endpoints /, /health, /prever)
├── treinar_modelo.py  # Treina a RandomForest e salva modelo.pkl
├── modelo.pkl         # O modelo treinado (gerado pelo treinar_modelo.py)
├── requirements.txt   # Dependências
└── README.md          # Esta documentação
```

O projeto original de Machine Learning (gerador de dados, treino e análise) está no
repositório [detecao-fraudes-ml](https://github.com/ikariskoda/detecao-fraudes-ml)
e não foi alterado — este projeto só lê o CSV dele (`dados/transacoes.csv`) na hora
de treinar.

## Limitações (para falar com honestidade na avaliação)

- Os dados são **sintéticos** (inventados), não transações reais — o modelo serve
  para demonstrar o fluxo completo, não para uso em produção.
- O modelo só conhece os padrões que estavam nos dados de treino; fraudes novas,
  com outro comportamento, podem passar.
- O limiar de 50% pode ser ajustado: baixar o limiar pega mais fraudes, mas gera
  mais falsos alarmes.

## Autor

**Erik Luan Rodrigues Florêncio** — estudante de Ciência da Computação (UFCG) e de
Análise e Desenvolvimento de Sistemas (IF Goiano EaD). Projeto de portfólio em Python
e Machine Learning.

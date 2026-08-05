# nextStep.md — Evolução do Projeto de Credit Risk Modeling

> Guia de spec-driven development para transformar `projeto_credito` de um pipeline de modelagem em uma **plataforma de crédito end-to-end**, cobrindo os gaps técnicos identificados nas vagas de mercado (BR + Itália): deploy/API, MLOps, LLM/RAG, CI/CD e monitoramento.

**Estado atual do repositório (confirmado em github.com/caueassmann-data/projeto_credito):**
- Estrutura flat, scripts sequenciais: `generate_data.py` → `extract_features.py` → `eda_analise.py` → `treinar_modelo.py` → `simular_credito.py` → `explicar_decisao.py`
- Gerenciamento de dependências com `uv` (pyproject.toml + uv.lock) — bom, já é uma boa prática
- Modelo salvo em `melhor_modelo_credito.pkl`, colunas em `colunas_modelo.pkl`
- README já bem escrito, com decisões de engenharia documentadas (ótimo diferencial)
- **Faltando:** testes, API, containerização, CI/CD, monitoramento, integração com LLM

---

## Fase 0 — Higiene e fundação (1-2 dias)

Antes de adicionar features novas, arrumar a base facilita tudo depois.

- [ ] Criar pasta `src/` e mover os scripts para dentro (`src/data/`, `src/features/`, `src/model/`, `src/explain/`)
- [ ] Adicionar `tests/` com testes unitários básicos (pytest) para pelo menos:
  - `extract_features.py` (testar se as features derivadas — spending trend, credit utilization — calculam corretamente com dados mockados)
  - `treinar_modelo.py` (testar se o modelo carregado aceita o schema esperado de colunas)
- [ ] Adicionar `requirements.txt` além do `pyproject.toml` (alguns ATS/recrutadores ainda esperam ver esse arquivo, mesmo que você use `uv`)
- [ ] Atualizar README com uma seção "Roadmap" mostrando que o projeto está em evolução ativa (sinaliza contribuição contínua, não projeto abandonado)

**O que estudar se for novo:** pytest básico (fixtures, `assert`), estrutura de projeto Python (`src/` layout).

---

## Fase 1 — API de inferência (3-5 dias)

Transforma o modelo de "script que eu rodo local" em "serviço que qualquer sistema pode consumir".

- [ ] Criar `src/api/main.py` com **FastAPI**
- [ ] Endpoint `POST /predict` — recebe dados de um cliente (JSON), roda `melhor_modelo_credito.pkl`, retorna:
  ```json
  {
    "score_risco": 0.12,
    "decisao": "aprovado",
    "threshold_usado": 0.15
  }
  ```
- [ ] Endpoint `POST /explain` — reaproveita a lógica de `explicar_decisao.py`, mas exposta via API
- [ ] Endpoint `GET /health` — health check simples (padrão em qualquer serviço em produção, mostra que você conhece a prática)
- [ ] Validação de entrada com **Pydantic** (schemas tipados para o payload do cliente)
- [ ] Documentação automática via Swagger (`/docs`) — vem de graça com FastAPI, mas vale mencionar no README

**O que estudar se for novo:** FastAPI (tutorial oficial é ótimo e rápido), Pydantic básico.

---

## Fase 2 — Containerização (1-2 dias)

- [ ] `Dockerfile` multi-stage (build enxuto, sem dependências de dev na imagem final)
- [ ] `docker-compose.yml` (mesmo que seja só um serviço, mostra familiaridade com a ferramenta)
- [ ] Testar `docker build` + `docker run` localmente, confirmar que a API sobe e responde

**O que estudar se for novo:** Dockerfile básico para apps Python, conceito de multi-stage build.

---

## Fase 3 — CI/CD com GitHub Actions (1-2 dias)

- [ ] Workflow `.github/workflows/ci.yml`:
  - Roda `pytest` a cada push/PR
  - Roda um linter (`ruff` ou `flake8`)
  - (Opcional, mais avançado) Build da imagem Docker como validação
- [ ] Badge de status do CI no README (visual, recrutador vê de cara que tem pipeline rodando)

**O que estudar se for novo:** sintaxe básica de GitHub Actions (YAML), conceito de pipeline CI.

---

## Fase 4 — Camada de explicabilidade com LLM (4-6 dias) ⭐ diferencial mais forte

Esta é a fase que conecta seu ML tradicional (força atual) com LLM/RAG (gap identificado nas vagas — Meta Assessoria, Autoglass, Vetta).

- [ ] Criar `src/llm/explain_llm.py`: usa a saída de `explicar_decisao.py` (fatores técnicos: score do bureau, histórico de atraso, relação dívida/renda) como **input estruturado** para um LLM
- [ ] O LLM traduz o resultado técnico em linguagem natural para o cliente final, ex:
  > "Sua solicitação foi negada principalmente porque sua relação dívida/renda está acima do limite seguro, e há um histórico recente de atraso em pagamentos. Isso reduz sua pontuação de crédito interna."
- [ ] (Avançado, opcional) Adicionar um componente **RAG leve**: uma base de conhecimento simples (ex: normas LGPD sobre explicabilidade de decisões automatizadas, políticas internas de crédito fictícias) que o LLM consulta antes de gerar a explicação — isso mostra domínio de RAG de verdade, não só "chamar a API da OpenAI/Anthropic"
- [ ] Novo endpoint na API: `POST /explain-natural` retornando o texto gerado

**O que estudar se for novo:** chamadas básicas à API da Anthropic ou OpenAI (prompt simples primeiro), depois conceito de RAG (embeddings + busca por similaridade — pode usar algo simples tipo `chromadb` ou até busca por keyword se quiser começar leve).

---

## Fase 5 — Monitoramento de modelo (3-4 dias)

- [ ] Script `src/monitoring/simulate_drift.py`: reaproveita `generate_data.py` para gerar novos "lotes" de clientes ao longo do tempo, simulando dados chegando em produção
- [ ] Dashboard simples em **Streamlit** (mais rápido de entregar que Power BI para portfólio) mostrando:
  - Distribuição do score de risco ao longo do tempo (detectar drift)
  - Taxa de aprovação/reprovação por período
  - Comparação de performance do modelo em dados novos vs. dados de treino originais
- [ ] (Opcional) Registrar métricas de cada "rodada" de inferência em um arquivo/DB simples para alimentar o dashboard

**O que estudar se for novo:** Streamlit (muito rápido de aprender, 1-2 dias), conceito de data/model drift.

---

## Fase 6 — Deploy público (1-2 dias)

- [ ] Subir a API + dashboard em um serviço com free tier: **Azure Container Apps** (alinhado com seu AI-103 em progresso) ou **Render**/**Fly.io** como alternativa mais simples
- [ ] Link público funcionando — isso é o que você cola no CV/LinkedIn, não só o link do repo

**O que estudar se for novo:** deploy básico de container em nuvem (documentação do serviço escolhido costuma ser suficiente).

---

## Fase 7 — Documentação e divulgação

- [ ] Reescrever o README com a arquitetura nova completa (diagrama simples da arquitetura ajuda muito — pode ser até um desenho no draw.io/Excalidraw)
- [ ] Sequência de posts no LinkedIn (você já tem `gerar_post_linkedin.py` — evoluir esse script pra gerar posts sobre cada fase):
  1. "Peguei meu projeto de credit scoring e coloquei ele pra rodar em produção — parte 1: a API"
  2. Parte 2: Docker + CI/CD
  3. Parte 3: LLM explicando decisões de crédito
  4. Parte 4: dashboard de monitoramento
- [ ] Atualizar CV e "apresente-se" de vagas futuras mencionando a versão evoluída do projeto

---

## Ordem de prioridade sugerida (se o tempo for curto)

Se você não puder fazer tudo de uma vez, a ordem de maior impacto por esforço é:

1. **Fase 1 (API)** — maior impacto, mostra engenharia básica de deploy
2. **Fase 4 (LLM)** — diferencial mais forte no mercado atual, poucas pessoas júnior têm isso
3. **Fase 2 + 3 (Docker + CI/CD)** — reforça a percepção de maturidade de engenharia
4. **Fase 5 (Monitoramento)** — bom complemento, mas menos crítico que os anteriores
5. **Fase 6 (Deploy público)** — o "cereja do bolo" que transforma tudo em algo demonstrável ao vivo

---

## Checklist de "pronto para o mercado"

Ao final, seu projeto deve conseguir responder "sim" para:

- [ ] Alguém de fora consegue rodar isso sem eu explicar por chat?
- [ ] Tem teste automatizado rodando?
- [ ] Tem uma API que responde de verdade (não só notebook)?
- [ ] Tem alguma peça de LLM/GenAI aplicada a um problema real (não só "chamei a OpenAI")?
- [ ] Tem link público que eu posso colar em uma candidatura ou post do LinkedIn?
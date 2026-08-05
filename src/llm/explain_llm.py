"""Natural-language, customer-facing credit decision explanations.

Takes the structured output of ``src.explain.local_explainer`` (risk
score, decision, top technical factors) and turns it into a paragraph a
non-technical customer can read -- optionally grounded in a small
retrieval-augmented knowledge base of LGPD/credit-policy snippets (see
``src.llm.retrieval``).

Two code paths:

- If ``OPENAI_API_KEY`` is configured (``src.config.settings``), calls
  OpenAI with the structured factors plus the retrieved snippets as
  context.
- Otherwise, falls back to a deterministic, offline template
  (``_stub_explain``) built from the same translated factors. This is
  what powers the test suite and CI -- no network call, no cost, no
  flakiness, no secret required.

The generated text stays in Portuguese regardless of path: the audience
is the (Brazilian) credit applicant reading their own transparency
report, consistent with the rest of the explainability module.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from src.config import Settings
from src.explain.local_explainer import LocalExplanation
from src.llm.retrieval import retrieve_relevant_snippets

SYSTEM_PROMPT = (
    "Você é um assistente de uma instituição financeira brasileira, responsável por "
    "explicar decisões de crédito automatizadas para clientes em linguagem simples, "
    "empática e em conformidade com a LGPD. Use apenas os fatores técnicos e o "
    "contexto de política fornecidos. Não invente números ou motivos. Responda em "
    "no máximo 3 frases em português."
)


@dataclass
class NaturalExplanation:
    risk_score: float
    decision: str
    explanation_text: str
    source: str  # "llm" | "stub"
    citations: list[str] = field(default_factory=list)


def _build_query(explanation: LocalExplanation) -> str:
    return " ".join(factor.description for factor in explanation.top_factors)


def _stub_explain(explanation: LocalExplanation) -> NaturalExplanation:
    """Deterministic, offline template -- no randomness, no network."""
    factor_descriptions = [factor.description for factor in explanation.top_factors]
    outcome = "negada" if explanation.decision == "denied" else "aprovada"

    if factor_descriptions:
        factors_text = ", ".join(factor_descriptions[:-1])
        factors_text = f"{factors_text} e {factor_descriptions[-1]}" if factors_text else factor_descriptions[-1]
        reasons_sentence = f"Isso se deve principalmente a: {factors_text}."
    else:
        reasons_sentence = ""

    text = (
        f"Sua solicitação de crédito foi {outcome}. {reasons_sentence} "
        "Você tem o direito de solicitar uma revisão humana desta decisão, "
        "conforme previsto na LGPD."
    ).strip()

    return NaturalExplanation(
        risk_score=explanation.risk_score,
        decision=explanation.decision,
        explanation_text=text,
        source="stub",
        citations=[],
    )


def _call_openai(explanation: LocalExplanation) -> NaturalExplanation:
    from openai import OpenAI  # imported lazily -- only needed on this path

    snippets = retrieve_relevant_snippets(_build_query(explanation), k=3)
    context = "\n\n".join(f"[{s.source}]\n{s.text}" for s in snippets)
    factors = "\n".join(f"- {f.description}" for f in explanation.top_factors)
    outcome = "negada" if explanation.decision == "denied" else "aprovada"

    user_prompt = (
        f"Decisão: solicitação {outcome}.\n"
        f"Probabilidade de risco calculada: {explanation.risk_score:.2%}\n"
        f"Principais fatores técnicos:\n{factors}\n\n"
        f"Contexto de política/regulação relevante:\n{context}\n\n"
        "Escreva a explicação para o cliente."
    )

    settings = Settings()
    client = OpenAI(api_key=settings.openai_api_key)
    response = client.chat.completions.create(
        model=settings.openai_model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.3,
    )
    text = response.choices[0].message.content or ""

    return NaturalExplanation(
        risk_score=explanation.risk_score,
        decision=explanation.decision,
        explanation_text=text.strip(),
        source="llm",
        citations=[s.source for s in snippets],
    )


def generate_natural_explanation(explanation: LocalExplanation, use_llm: bool | None = None) -> NaturalExplanation:
    """Generate the customer-facing explanation for one prediction.

    ``use_llm`` defaults to whether an API key is configured; pass it
    explicitly to force one path or the other (mainly for tests).
    """
    if use_llm is None:
        use_llm = bool(Settings().openai_api_key)
    if use_llm:
        return _call_openai(explanation)
    return _stub_explain(explanation)

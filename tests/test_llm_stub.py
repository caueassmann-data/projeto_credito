from __future__ import annotations

from src.explain.local_explainer import ExplanationFactor, LocalExplanation
from src.llm.explain_llm import generate_natural_explanation


def _explanation(decision: str) -> LocalExplanation:
    return LocalExplanation(
        risk_score=0.42,
        decision=decision,
        top_factors=[
            ExplanationFactor(
                feature_key="score_bureau",
                description="Pontuação de crédito em órgãos externos (birôs)",
                impact_score=0.1,
            ),
            ExplanationFactor(
                feature_key="comprometimento_renda",
                description="Nível de comprometimento da sua renda mensal com parcelas",
                impact_score=0.05,
            ),
        ],
    )


def test_stub_is_deterministic():
    result_a = generate_natural_explanation(_explanation("denied"), use_llm=False)
    result_b = generate_natural_explanation(_explanation("denied"), use_llm=False)
    assert result_a.explanation_text == result_b.explanation_text
    assert result_a.source == "stub"
    assert result_a.citations == []


def test_stub_mentions_denial_and_top_factors():
    result = generate_natural_explanation(_explanation("denied"), use_llm=False)
    assert "negada" in result.explanation_text
    assert "Pontuação de crédito em órgãos externos (birôs)" in result.explanation_text
    assert "LGPD" in result.explanation_text


def test_stub_mentions_approval():
    result = generate_natural_explanation(_explanation("approved"), use_llm=False)
    assert "aprovada" in result.explanation_text


def test_defaults_to_stub_when_no_api_key_configured(no_openai_key):
    # no_openai_key (autouse) has already removed OPENAI_API_KEY from the
    # environment; use_llm=None must resolve to the offline stub.
    result = generate_natural_explanation(_explanation("approved"), use_llm=None)
    assert result.source == "stub"

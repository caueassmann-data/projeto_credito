from __future__ import annotations

from src.llm.retrieval import retrieve_relevant_snippets


def test_retrieval_returns_requested_count():
    results = retrieve_relevant_snippets("score bureau pontuação crédito", k=3)
    assert len(results) == 3


def test_late_payment_query_ranks_late_payment_policy_first():
    results = retrieve_relevant_snippets("histórico de atraso em pagamentos anteriores", k=1)
    assert results[0].source == "politica_atraso_pagamento.md"


def test_lgpd_query_ranks_lgpd_snippet_first():
    results = retrieve_relevant_snippets("direito à revisão humana da decisão automatizada LGPD", k=1)
    assert results[0].source == "lgpd_direito_revisao.md"

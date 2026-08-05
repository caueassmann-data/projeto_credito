"""Human-readable (LGPD-compliant) translations for model feature names.

Ported from ``explicar_decisao.py``'s ``dicionario_lgpd``. The dictionary
values stay in Portuguese on purpose: this is customer-facing text shown
to the (Brazilian) credit applicant, not internal code -- the project's
"new code in English" convention applies to names/comments/docstrings,
not to the localized text a real customer would read in their transparency
report.
"""

FEATURE_TRANSLATIONS: dict[str, str] = {
    "score_bureau": "Pontuação de crédito em órgãos externos (birôs)",
    "maior_atraso_historico": "Histórico de atrasos em pagamentos anteriores",
    "comprometimento_renda": "Nível de comprometimento da sua renda mensal com parcelas",
    "qtd_apontamentos_negativos": "Presença de restrições ou dívidas ativas",
    "consultas_cpf_ultimos_90d": "Alta frequência de busca por crédito recentemente",
    "valor_total_negativado": "Valor total de pendências financeiras externas",
    "idade": "Perfil de faixa etária e estabilidade financeira",
    "renda_mensal_declarada": "Capacidade de pagamento baseada na renda informada",
    "taxa_utilizacao_limite": "Nível de utilização dos seus limites de crédito disponíveis",
    "tendencia_gastos_recente": "Tendência de aumento recente nos seus gastos",
}

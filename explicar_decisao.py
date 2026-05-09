import pandas as pd
import joblib
import matplotlib.pyplot as plt

def gerar_relatorio_transparencia(dados_cliente):
    # 1. Carregar modelo e colunas
    model = joblib.load('melhor_modelo_credito.pkl')
    model_columns = joblib.load('colunas_modelo.pkl')

    # 2. Preparar dados
    df_input = pd.DataFrame([dados_cliente])
    df_input = pd.get_dummies(df_input)
    for col in model_columns:
        if col not in df_input.columns:
            df_input[col] = 0
    df_input = df_input[model_columns]

    # 3. Predição e Probabilidade
    probabilidade = model.predict_proba(df_input)[0][1]
    
    # 4. Cálculo de Importância Local (Simulação de SHAP simplificada)
    # Para o Random Forest, vemos quais colunas do cliente mais impactaram a árvore
    feature_importances = model.feature_importances_
    
    # Criamos um "Impacto" multiplicando o valor do dado pela importância da feature
    # (Simplificação para fins didáticos de explicabilidade)
    explicacoes = []
    for col, imp in zip(model_columns, feature_importances):
        valor = df_input[col].values[0]
        # Se o valor for alto e a feature for de risco, ou se for baixo e a feature for de segurança
        explicacoes.append({'feature': col, 'impacto': imp * valor, 'valor_original': valor})

    # Ordenar pelos maiores impactos negativos
    explicacoes = sorted(explicacoes, key=lambda x: x['impacto'], reverse=True)

    # 5. Tradução para Linguagem Humana (Dicionário de LGPD)
    dicionario_lgpd = {
        'score_bureau': 'Pontuação de crédito em órgãos externos (birôs)',
        'maior_atraso_historico': 'Histórico de atrasos em pagamentos anteriores',
        'comprometimento_renda': 'Nível de comprometimento da sua renda mensal com parcelas',
        'qtd_apontamentos_negativos': 'Presença de restrições ou dívidas ativas',
        'consultas_cpf_ultimos_90d': 'Alta frequência de busca por crédito recentemente',
        'valor_total_negativado': 'Valor total de pendências financeiras externas',
        'idade': 'Perfil de faixa etária e estabilidade financeira',
        'renda_mensal_declarada': 'Capacidade de pagamento baseada na renda informada'
    }

    print("====================================================")
    print("      RELATÓRIO DE TRANSPARÊNCIA DE CRÉDITO         ")
    print("====================================================")
    print(f"Probabilidade de Risco Calculada: {probabilidade:.2%}")
    print(f"Status Final: {'NEGADO' if probabilidade > 0.15 else 'APROVADO'}")
    print("\n--- Motivos Principais da Decisão ---")
    
    contador = 0
    for exp in explicacoes:
        traducao = dicionario_lgpd.get(exp['feature'])
        if traducao and contador < 3:
            print(f"{contador+1}. {traducao}")
            contador += 1

    print("\n----------------------------------------------------")
    print("Nota de Conformidade (LGPD):")
    print("Esta análise foi realizada por um modelo estatístico automatizado")
    print("que avalia padrões de risco baseados em seu histórico financeiro.")
    print("Você tem o direito de solicitar uma revisão humana desta decisão.")
    print("====================================================")

if __name__ == "__main__":
    # Testando com o mesmo cliente arriscado do simulador
    cliente_exemplo = {
        'idade': 25,
        'renda_mensal_declarada': 2500.0,
        'tempo_emprego_atual_meses': 6,
        'quantidade_dependentes': 3,
        'score_bureau': 350,
        'qtd_apontamentos_negativos': 2,
        'valor_total_negativado': 1500.0,
        'consultas_cpf_ultimos_90d': 5,
        'maior_atraso_historico': 45,
        'saldo_devedor_interno': 1200.0,
        'dias_relacionamento': 100,
        'valor_solicitado': 5000.0,
        'prazo_meses': 12,
        'media_valor_transacao': 150.0,
        'qtd_transacoes_90d': 10,
        'total_gastos_90d': 1500.0,
        'total_entradas_90d': 2500.0,
        'comprometimento_renda': 0.18,
        'estado_civil': 'Solteiro',
        'nivel_escolaridade': 'Médio'
    }
    gerar_relatorio_transparencia(cliente_exemplo)

import pandas as pd
import joblib
import numpy as np

def simular_novo_cliente():
    # 1. Carregar o modelo e a lista de colunas esperadas
    try:
        model = joblib.load('melhor_modelo_credito.pkl')
        model_columns = joblib.load('colunas_modelo.pkl')
    except:
        print("Erro: Modelo não encontrado. Rode o 'treinar_modelo.py' primeiro.")
        return

    print("--- Simulador de Aprovação de Crédito ---")
    
    # 2. Entrada de Dados Fictícios
    dados_cliente = {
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
        'total_gastos_90d': 1500.0,
        'total_entradas_90d': 2500.0,
        'total_gastos_30d': 800.0, # Novo campo
        'limite_total': 2000.0,     # Novo campo
        'estado_civil': 'Solteiro',
        'nivel_escolaridade': 'Médio'
    }

    # 3. Calculando as features derivadas (Engenharia de Variáveis "on-the-fly")
    dados_cliente['tendencia_gastos_recente'] = dados_cliente['total_gastos_30d'] / ((dados_cliente['total_gastos_90d'] / 3.0) + 1)
    dados_cliente['taxa_utilizacao_limite'] = dados_cliente['saldo_devedor_interno'] / (dados_cliente['limite_total'] + 1)
    
    parcela_estimada = (dados_cliente['valor_solicitado'] * 1.05) / dados_cliente['prazo_meses']
    dados_cliente['comprometimento_renda'] = parcela_estimada / (dados_cliente['renda_mensal_declarada'] + 1)

    df_input = pd.DataFrame([dados_cliente])
    
    # Criar as colunas Dummy (One-Hot Encoding)
    df_input = pd.get_dummies(df_input)
    
    # Garantir que o DF de entrada tenha exatamente as mesmas colunas do treino
    # (Adiciona as que faltam com 0 e remove as que não existem no modelo)
    for col in model_columns:
        if col not in df_input.columns:
            df_input[col] = 0
    df_input = df_input[model_columns]

    # 4. Predição
    probabilidade = model.predict_proba(df_input)[0][1]
    
    # AJUSTE DE REGUA DE MERCADO (Threshold de 15%)
    # No mercado real, se o risco passa de 15-20%, o crédito raramente é aprovado.
    THRESHOLD = 0.15 
    decisao_ajustada = 1 if probabilidade > THRESHOLD else 0

    print("\n--- Resultado da Análise (Régua de 15%) ---")
    print(f"Probabilidade de Inadimplência: {probabilidade:.2%}")
    
    if decisao_ajustada == 1:
        status = "CRÉDITO NEGADO (Alto Risco)"
        if probabilidade > 0.5:
            risco_msg = "Risco Crítico"
        else:
            risco_msg = "Risco Moderado/Alto (Acima da régua de 15%)"
    else:
        status = "CRÉDITO APROVADO"
        risco_msg = "Risco Baixo (Dentro dos limites de aceitação)"

    print(f"DECISÃO: {status}")
    print(f"Classificação: {risco_msg}")
        
    print("\n--- Dica ---")
    print("Altere os valores dentro do script 'simular_credito.py' para testar outros perfis de clientes!")

if __name__ == "__main__":
    simular_novo_cliente()

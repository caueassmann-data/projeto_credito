import pandas as pd
from sqlalchemy import create_engine
import urllib
import os

# --- CONFIGURAÇÃO DE CONEXÃO ---
SERVER = 'YOUR_SERVER.database.windows.net'
DATABASE = 'YOUR_DATABASE_NAME'
USERNAME = 'YOUR_USERNAME'
PASSWORD = 'YOUR_PASSWORD'
DRIVER = '{ODBC Driver 18 for SQL Server}'


def get_engine():
    connection_str = f"DRIVER={DRIVER};SERVER={SERVER};DATABASE={DATABASE};UID={USERNAME};PWD={PASSWORD};Encrypt=yes;TrustServerCertificate=yes;"
    params = urllib.parse.quote_plus(connection_str)
    return create_engine(f"mssql+pyodbc:///?odbc_connect={params}")

def extract_consolidated_data():
    engine = get_engine()
    
    print("Iniciando extração de dados e Feature Engineering via SQL...")
    
    # Esta query consolida as informações principais e já calcula algumas features
    # Usamos LEFT JOIN para garantir que não perderemos solicitações de crédito
    query = """
    SELECT 
        s.id_solicitacao,
        s.id_cliente,
        s.data_solicitacao,
        s.valor_solicitado,
        s.prazo_meses,
        s.target_inadimplencia,
        
        -- Features de Clientes
        c.idade,
        c.estado_civil,
        c.nivel_escolaridade,
        c.renda_mensal_declarada,
        c.tempo_emprego_atual_meses,
        c.quantidade_dependentes,
        
        -- Features de Bureau (Externo)
        b.score_bureau,
        b.qtd_apontamentos_negativos,
        b.valor_total_negativado,
        b.consultas_cpf_ultimos_90d,
        
        -- Features de Histórico Interno (Calculadas)
        ISNULL(h.maior_atraso_historico_dias, 0) as maior_atraso_historico,
        ISNULL(h.saldo_devedor_atual, 0) as saldo_devedor_interno,
        
        -- Feature de Relacionamento (Tempo em dias desde a abertura da primeira conta)
        DATEDIFF(day, (SELECT MIN(data_abertura) FROM contas WHERE id_cliente = s.id_cliente), s.data_solicitacao) as dias_relacionamento
        
    FROM solicitacoes_credito s
    LEFT JOIN clientes c ON s.id_cliente = c.id_cliente
    LEFT JOIN bureau_externo b ON s.id_cliente = b.id_cliente
    LEFT JOIN historico_credito_interno h ON s.id_cliente = h.id_cliente
    """
    
    df_base = pd.read_sql(query, engine)
    print(f"Dataset base extraído: {len(df_base)} registros.")
    
    # Extração de Features de Transações (Agregações Temporais para Tendência)
    print("Calculando features de comportamento transacional e tendências...")
    query_transacoes = """
    WITH TransacoesAgregadas AS (
        SELECT 
            cta.id_cliente,
            -- Totais nos últimos 90 dias
            SUM(CASE WHEN t.natureza = 'Saída' THEN t.valor ELSE 0 END) as total_gastos_90d,
            SUM(CASE WHEN t.natureza = 'Entrada' THEN t.valor ELSE 0 END) as total_entradas_90d,
            COUNT(t.id_transacao) as qtd_transacoes_90d,
            -- Totais nos últimos 30 dias (para pegar a tendência recente)
            SUM(CASE WHEN t.natureza = 'Saída' AND t.data_hora_transacao >= DATEADD(day, -30, GETDATE()) THEN t.valor ELSE 0 END) as total_gastos_30d
        FROM transacoes_conta t
        JOIN contas cta ON t.id_conta = cta.id_conta
        GROUP BY cta.id_cliente
    )
    SELECT 
        *,
        -- Feature de Tendência: Razão entre o gasto recente (30d) e a média mensal dos últimos 90d
        -- Se for > 1, o cliente está gastando mais agora do que a média.
        CASE 
            WHEN (total_gastos_90d / 3.0) > 0 
            THEN total_gastos_30d / (total_gastos_90d / 3.0) 
            ELSE 1 
        END as tendencia_gastos_recente
    FROM TransacoesAgregadas
    """
    df_trans = pd.read_sql(query_transacoes, engine)

    # Extração de Limites de Crédito para Taxa de Utilização
    print("Calculando taxa de utilização de limite...")
    query_utilizacao = """
    SELECT 
        id_cliente,
        SUM(limite_cheque_especial) as limite_total,
        SUM(saldo_atual) as saldo_total_contas
    FROM contas
    GROUP BY id_cliente
    """
    df_limites = pd.read_sql(query_utilizacao, engine)

    # Merge Final
    df_final = pd.merge(df_base, df_trans, on='id_cliente', how='left')
    df_final = pd.merge(df_final, df_limites, on='id_cliente', how='left')

    # Feature Engineering Adicional no Pandas
    # 1. Taxa de Utilização: (Saldo Devedor Interno / Limite Total)
    # Quanto mais próximo de 1 (ou maior), maior o risco de "estouro"
    df_final['taxa_utilizacao_limite'] = df_final['saldo_devedor_interno'] / (df_final['limite_total'] + 1)

    # 2. Comprometimento de renda
    parcela_estimada = (df_final['valor_solicitado'] * 1.05) / df_final['prazo_meses']
    df_final['comprometimento_renda'] = parcela_estimada / (df_final['renda_mensal_declarada'] + 1)

    
    # Limpeza básica: Preencher nulos de quem não tem transações ou histórico
    df_final = df_final.fillna(0)
    
    return df_final

if __name__ == "__main__":
    try:
        df = extract_consolidated_data()
        
        # Salva o dataset localmente para os próximos passos (EDA e ML)
        output_file = 'dataset_credito_consolidado.csv'
        df.to_csv(output_file, index=False)
        
        print(f"\nSucesso! Dataset consolidado salvo em: {output_file}")
        print("\nPrimeiras linhas do dataset:")
        print(df[['id_cliente', 'idade', 'renda_mensal_declarada', 'score_bureau', 'target_inadimplencia']].head())
        
    except Exception as e:
        print(f"Erro na extração: {e}")

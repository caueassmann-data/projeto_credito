import pandas as pd
import numpy as np
from faker import Faker
from sqlalchemy import create_engine
import urllib
import random
from datetime import datetime, timedelta

# --- CONFIGURAÇÃO ---
# Preencha com seus dados de acesso
SERVER = 'YOUR_SERVER.database.windows.net'
DATABASE = 'YOUR_DATABASE_NAME'
USERNAME = 'YOUR_USERNAME'
PASSWORD = 'YOUR_PASSWORD'


def get_best_driver():
    import pyodbc
    drivers = [d for d in pyodbc.drivers() if 'ODBC Driver' in d and 'SQL Server' in d]
    if not drivers:
        raise Exception("Nenhum Driver ODBC moderno encontrado! Por favor, instale o 'ODBC Driver 17 for SQL Server' da Microsoft.")
    
    # Prioriza o 17 ou 18
    for preferred in ['ODBC Driver 17 for SQL Server', 'ODBC Driver 18 for SQL Server']:
        for d in drivers:
            if preferred in d:
                return f'{{{d}}}'
    return f'{{{drivers[0]}}}'

DRIVER = get_best_driver()
print(f"Usando o driver: {DRIVER}")

def get_engine(server, database, username, password, driver):
    # String de conexão limpa e moderna
    connection_str = f"DRIVER={driver};SERVER={server};DATABASE={database};UID={username};PWD={password};Encrypt=yes;"
    
    # Driver 18 exige TrustServerCertificate ou um certificado válido
    if "18" in driver:
        connection_str += "TrustServerCertificate=yes;"
    
    params = urllib.parse.quote_plus(connection_str)
    return create_engine(f"mssql+pyodbc:///?odbc_connect={params}", fast_executemany=True)

fake = Faker('pt_BR')
num_clientes = 2000 # Aumentado para 2000 conforme solicitado

# 1. Tabela Clientes
print("Gerando tabela: clientes...")
clientes = []
for i in range(1, num_clientes + 1):
    clientes.append({
        'id_cliente': i,
        'idade': random.randint(18, 75),
        'estado_civil': random.choice(['Solteiro', 'Casado', 'Divorciado', 'Viúvo']),
        'nivel_escolaridade': random.choice(['Fundamental', 'Médio', 'Superior', 'Pós-Graduação']),
        'profissao': fake.job(),
        'renda_mensal_declarada': round(random.uniform(1500, 25000), 2),
        'tempo_emprego_atual_meses': random.randint(0, 240),
        'estado_residencia': fake.state_abbr(),
        'quantidade_dependentes': random.randint(0, 4)
    })
df_clientes = pd.DataFrame(clientes)

# 2. Tabela Contas
print("Gerando tabela: contas...")
contas = []
conta_id_counter = 1
for cli in clientes:
    for _ in range(random.randint(1, 2)):
        contas.append({
            'id_conta': conta_id_counter,
            'id_cliente': cli['id_cliente'],
            'tipo_conta': random.choice(['Corrente', 'Poupança', 'Salário']),
            'data_abertura': fake.date_between(start_date='-10y', end_date='today'),
            'saldo_atual': round(random.uniform(0, 50000), 2),
            'limite_cheque_especial': random.choice([0, 500, 1000, 2000, 5000])
        })
        conta_id_counter += 1
df_contas = pd.DataFrame(contas)

# 3. Tabela Transações
print("Gerando tabela: transacoes_conta...")
transacoes = []
trans_id_counter = 1
for cta in contas:
    for _ in range(random.randint(5, 20)):
        data = fake.date_time_between(start_date='-90d', end_date='now')
        natureza = random.choice(['Entrada', 'Saída'])
        transacoes.append({
            'id_transacao': trans_id_counter,
            'id_conta': cta['id_conta'],
            'data_hora_transacao': data,
            'tipo_transacao': random.choice(['Pix', 'TED', 'Boleto', 'Débito']),
            'natureza': natureza,
            'valor': round(random.uniform(10, 5000), 2),
            'categoria': random.choice(['Alimentação', 'Lazer', 'Saúde', 'Transporte', 'Serviços'])
        })
        trans_id_counter += 1
df_transacoes = pd.DataFrame(transacoes)

# 4. Histórico Crédito Interno
print("Gerando tabela: historico_credito_interno...")
historico = []
contrato_id_counter = 1
for cli in clientes:
    if random.random() > 0.3: # 70% chance de ter histórico
        total_parc = random.choice([12, 24, 36, 48])
        parc_pagas = random.randint(0, total_parc)
        historico.append({
            'id_contrato': contrato_id_counter,
            'id_cliente': cli['id_cliente'],
            'tipo_modalidade': random.choice(['Cartão', 'Financiamento Auto', 'Pessoal']),
            'valor_financiado': round(random.uniform(1000, 50000), 2),
            'saldo_devedor_atual': round(random.uniform(0, 10000), 2),
            'total_parcelas': total_parc,
            'parcelas_pagas': parc_pagas,
            'maior_atraso_historico_dias': random.randint(0, 120),
            'status_contrato': random.choice(['Ativo', 'Quitado', 'Em Atraso'])
        })
        contrato_id_counter += 1
df_historico = pd.DataFrame(historico)

# 5. Bureau Externo
print("Gerando tabela: bureau_externo...")
bureau = []
for i, cli in enumerate(clientes):
    bureau.append({
        'id_consulta': i + 1,
        'id_cliente': cli['id_cliente'],
        'data_consulta': datetime.now() - timedelta(days=random.randint(0, 30)),
        'score_bureau': random.randint(200, 1000),
        'qtd_apontamentos_negativos': random.randint(0, 5),
        'valor_total_negativado': round(random.uniform(0, 10000), 2) if random.random() > 0.8 else 0,
        'consultas_cpf_ultimos_90d': random.randint(0, 10)
    })
df_bureau = pd.DataFrame(bureau)

# 6. Solicitações de Crédito (Target)
print("Gerando tabela: solicitacoes_credito...")
solicitacoes = []
for i, cli in enumerate(clientes):
    # Definindo um target simplista baseado em renda e histórico para parecer real
    score_fake = (cli['renda_mensal_declarada'] / 5000) + (cli['idade'] / 20)
    target = 1 if score_fake < 2.5 and random.random() > 0.4 else 0
    
    solicitacoes.append({
        'id_solicitacao': i + 1,
        'id_cliente': cli['id_cliente'],
        'data_solicitacao': datetime.now(),
        'valor_solicitado': round(random.uniform(1000, 20000), 2),
        'prazo_meses': random.choice([6, 12, 18, 24]),
        'finalidade_declarada': random.choice(['Reforma', 'Dívidas', 'Viagem', 'Consumo']),
        'target_inadimplencia': target
    })
df_solicitacoes = pd.DataFrame(solicitacoes)

# --- UPLOAD PARA O BANCO ---
try:
    print("\nConectando ao banco de dados Azure...")
    engine = get_engine(SERVER, DATABASE, USERNAME, PASSWORD, DRIVER)
    
    tables = {
        'clientes': df_clientes,
        'contas': df_contas,
        'transacoes_conta': df_transacoes,
        'historico_credito_interno': df_historico,
        'bureau_externo': df_bureau,
        'solicitacoes_credito': df_solicitacoes
    }
    
    for name, df in tables.items():
        print(f"Subindo tabela {name} ({len(df)} registros)...")
        df.to_sql(name, engine, if_exists='replace', index=False)
    
    print("\nSucesso! Todas as tabelas foram criadas e populadas.")

except Exception as e:
    print(f"\nErro ao conectar ou subir os dados: {e}")
    print("\nDica: Verifique se o seu IP está liberado no Firewall do Azure e se o usuário/senha estão corretos.")

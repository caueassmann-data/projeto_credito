import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Configuração visual
sns.set_theme(style="whitegrid")
plt.rcParams['figure.figsize'] = [10, 6]

def perform_eda():
    # 1. Carregar os dados consolidados
    print("Carregando dataset para análise...")
    df = pd.read_csv('dataset_credito_consolidado.csv')
    
    # 2. Visão Geral
    print("\n--- Resumo Estatístico ---")
    print(df.describe())
    
    # 3. Distribuição do Target (Inadimplência)
    plt.figure()
    sns.countplot(x='target_inadimplencia', data=df, hue='target_inadimplencia', palette='viridis', legend=False)
    plt.title('Distribuição de Inadimplência (0 = Bom, 1 = Mau)')
    plt.savefig('eda_distribuicao_target.png')
    print("\nGráfico de distribuição do target salvo.")

    # 4. Relação: Renda vs Inadimplência
    plt.figure()
    sns.boxplot(x='target_inadimplencia', y='renda_mensal_declarada', data=df, hue='target_inadimplencia', palette='magma', legend=False)
    plt.title('Renda Mensal vs Inadimplência')
    plt.ylim(0, 30000) # Limitando para melhor visualização
    plt.savefig('eda_renda_vs_target.png')

    # 5. Relação: Score Bureau vs Inadimplência
    plt.figure()
    sns.boxplot(x='target_inadimplencia', y='score_bureau', data=df, hue='target_inadimplencia', palette='coolwarm', legend=False)
    plt.title('Score do Bureau vs Inadimplência')
    plt.savefig('eda_score_vs_target.png')

    # 6. Matriz de Correlação (Principais Features)
    plt.figure(figsize=(12, 8))
    cols_analise = [
        'target_inadimplencia', 'idade', 'renda_mensal_declarada', 
        'score_bureau', 'maior_atraso_historico', 'comprometimento_renda',
        'qtd_transacoes_90d', 'dias_relacionamento'
    ]
    corr = df[cols_analise].corr()
    sns.heatmap(corr, annot=True, cmap='RdBu', fmt='.2f')
    plt.title('Matriz de Correlação das Features')
    plt.tight_layout()
    plt.savefig('eda_correlacao.png')
    
    print("\nAnálise concluída! Os seguintes gráficos foram gerados:")
    print("- eda_distribuicao_target.png")
    print("- eda_renda_vs_target.png")
    print("- eda_score_vs_target.png")
    print("- eda_correlacao.png")

if __name__ == "__main__":
    try:
        perform_eda()
    except Exception as e:
        print(f"Erro na análise: {e}")

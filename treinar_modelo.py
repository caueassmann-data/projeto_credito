import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, precision_score
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier
import joblib

def train_and_compare():
    # 1. Carregar os dados
    print("Carregando dataset...")
    df = pd.read_csv('dataset_credito_consolidado.csv')
    
    # 2. Pré-processamento
    cols_to_drop = ['id_solicitacao', 'id_cliente', 'data_solicitacao']
    df_ml = df.drop(columns=cols_to_drop)
    df_ml = pd.get_dummies(df_ml, columns=['estado_civil', 'nivel_escolaridade'])
    
    X = df_ml.drop(columns=['target_inadimplencia'])
    y = df_ml['target_inadimplencia']
    
    # 3. Divisão Treino e Teste (70/30)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
    print(f"Dados divididos: Treino={len(X_train)}, Teste={len(X_test)}")

    # 4. Definição dos Modelos para Comparação
    models = {
        "XGBoost": XGBClassifier(n_estimators=100, learning_rate=0.1, max_depth=5, random_state=42, eval_metric='logloss'),
        "RandomForest": RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
    }

    results = {}
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    THRESHOLD = 0.15

    for name, model in models.items():
        print(f"\n--- Avaliando Modelo: {name} ---")
        
        # Cross-Validation (CV)
        cv_scores = cross_val_score(model, X_train, y_train, cv=kf, scoring='roc_auc')
        print(f"Cross-Validation ROC-AUC (5 folds): {cv_scores.mean():.4f}")
        
        # Treinamento no set de treino completo
        model.fit(X_train, y_train)
        
        # Predições e Probabilidades
        y_proba = model.predict_proba(X_test)[:, 1]
        y_pred_threshold = (y_proba > THRESHOLD).astype(int)
        
        # Métricas com Threshold de 15%
        auc = roc_auc_score(y_test, y_proba)
        
        print(f"Performance no Teste (Regua 15%):")
        print(f"  ROC-AUC: {auc:.4f}")
        print(f"\nRelatório de Classificação ({name}):")
        print(classification_report(y_test, y_pred_threshold))
        
        results[name] = {
            'model': model,
            'auc': auc,
            'y_proba': y_proba,
            'y_pred_threshold': y_pred_threshold
        }

    # 5. Comparação Visual e Seleção Automática pelo F1-Score (Melhor Equilíbrio)
    # Calculando F1-Score macro para decidir o vencedor
    from sklearn.metrics import f1_score
    
    f1_scores = {name: f1_score(y_test, res['y_pred_threshold'], average='macro') for name, res in results.items()}
    best_model_name = max(f1_scores, key=f1_scores.get)
    
    print(f"\n>>> Veredito: O modelo {best_model_name} apresentou o melhor equilíbrio (F1-Score: {f1_scores[best_model_name]:.4f})")
    print(f">>> Selecionado para uso oficial: {best_model_name}")

    # Plotando Matrizes de Confusão para comparação
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    for i, (name, res) in enumerate(results.items()):
        cm = confusion_matrix(y_test, res['y_pred_threshold'])
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[i])
        axes[i].set_title(f'Matriz de Confusão: {name} (Regua 15%)')
        axes[i].set_ylabel('Real')
        axes[i].set_xlabel('Previsto')
    
    plt.tight_layout()
    plt.savefig('ml_comparacao_modelos.png')
    
    # 6. Salvar o modelo escolhido
    joblib.dump(results[best_model_name]['model'], 'melhor_modelo_credito.pkl')
    joblib.dump(X.columns.tolist(), 'colunas_modelo.pkl')
    print(f"\nModelo {best_model_name} salvo com sucesso como 'melhor_modelo_credito.pkl'")

if __name__ == "__main__":
    try:
        train_and_compare()
    except Exception as e:
        print(f"Erro no treinamento: {e}")

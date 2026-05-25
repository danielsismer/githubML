import os
import time
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

def main():
    print("=" * 60)
    print(">>> INICIANDO O TREINAMENTO DO MODELO DE MACHINE LEARNING")
    print("=" * 60)
    
    csv_path = os.path.join("assets", "repository_data.csv")
    model_dir = "assets"
    model_path = os.path.join(model_dir, "model.pkl")
    
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Erro: O arquivo de dados {csv_path} não foi encontrado!")
    
    # 1. Carregando dados de forma eficiente (apenas as colunas necessárias)
    print("\n[INFO] Carregando dados do arquivo CSV...")
    start_time = time.time()
    cols_to_use = ['stars_count', 'commit_count', 'pull_requests', 'forks_count']
    
    try:
        df = pd.read_csv(csv_path, usecols=cols_to_use)
    except Exception as e:
        print(f"Erro ao carregar o CSV: {e}")
        return
        
    load_time = time.time() - start_time
    print(f"[OK] Dados carregados com sucesso em {load_time:.2f} segundos!")
    print(f"   Dimensao inicial do dataset: {df.shape[0]:,} linhas e {df.shape[1]} colunas.")
    
    # 2. Limpeza e Pré-processamento
    print("\n[INFO] Pre-processando e limpando os dados...")
    
    # Converter colunas para numérico, forçando erros para NaN
    for col in cols_to_use:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    
    # Remover linhas com valores ausentes
    initial_len = len(df)
    df = df.dropna(subset=cols_to_use)
    dropped_len = initial_len - len(df)
    print(f"[OK] Limpeza concluida:")
    print(f"   - {dropped_len:,} linhas com valores nulos foram removidas.")
    print(f"   - {len(df):,} linhas restantes de alta qualidade.")
    
    # Remover outliers absurdos ou valores negativos se existirem
    df = df[(df['stars_count'] >= 0) & (df['commit_count'] >= 0) & (df['pull_requests'] >= 0) & (df['forks_count'] >= 0)]
    print(f"   - Dimensao final pos-limpeza: {len(df):,} registros.")
    
    # 3. Amostragem inteligente para eficiência
    max_samples = 150000
    if len(df) > max_samples:
        print(f"\n[INFO] Amostrando {max_samples:,} registros para otimizar o tempo de treinamento...")
        df_sample = df.sample(n=max_samples, random_state=42)
    else:
        df_sample = df
        
    # 4. Divisão de Features (X) e Target (y)
    X = df_sample[['commit_count', 'pull_requests', 'forks_count']]
    y = df_sample['stars_count']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"[OK] Divisao de treino/teste concluida:")
    print(f"   - Treino: {X_train.shape[0]:,} amostras")
    print(f"   - Teste: {X_test.shape[0]:,} amostras")
    
    # 5. Treinamento do Modelo Random Forest
    print("\n[INFO] Treinando o modelo Random Forest Regressor...")
    train_start = time.time()
    
    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=15,
        min_samples_split=10,
        min_samples_leaf=5,
        random_state=42,
        n_jobs=-1
    )
    
    model.fit(X_train, y_train)
    train_time = time.time() - train_start
    print(f"[OK] Treinamento concluido em {train_time:.2f} segundos!")
    
    # 6. Avaliação do Modelo
    print("\n[INFO] Avaliando a performance do modelo...")
    y_pred = model.predict(X_test)
    
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    
    print("-" * 40)
    print(f"[METRICAS] Metricas de Avaliacao (Conjunto de Teste):")
    print(f"   - R2 (Coeficiente de Determinacao): {r2:.4f}")
    print(f"   - MAE (Erro Medio Absoluto): {mae:.2f} estrelas")
    print(f"   - RMSE (Raiz do Erro Quadratico Medio): {rmse:.2f} estrelas")
    print("-" * 40)
    
    # Importância das features
    importances = model.feature_importances_
    features = X.columns
    print("\n[INFO] Importancia das Features:")
    for feature, importance in zip(features, importances):
        print(f"   - {feature}: {importance * 100:.2f}%")
        
    # 7. Salvando o modelo
    print(f"\n[INFO] Salvando o modelo treinado em '{model_path}'...")
    try:
        joblib.dump(model, model_path)
        print("[OK] Modelo salvo com sucesso!")
    except Exception as e:
        print(f"[ERRO] Erro ao salvar o modelo: {e}")
        
    print("\n" + "=" * 60)
    print(">>> PROCESSO CONCLUIDO COM SUCESSO!")
    print("=" * 60)

if __name__ == "__main__":
    main()

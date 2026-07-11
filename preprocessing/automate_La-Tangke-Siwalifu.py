import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import os

def load_data(file_path):
    """
    Loads raw CSV dataset from file_path.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Raw data file not found at {file_path}")
    df = pd.read_csv(file_path)
    print(f"Data loaded successfully. Shape: {df.shape}")
    return df

def preprocess_data(df):
    """
    Cleans and preprocesses the raw Titanic dataset.
    """
    df_cleaned = df.copy()
    
    # 1. Menangani Data Kosong (Missing Values)
    # Mengisi 'Age' dengan median
    df_cleaned['Age'] = df_cleaned['Age'].fillna(df_cleaned['Age'].median())
    # Mengisi 'Embarked' dengan modus
    df_cleaned['Embarked'] = df_cleaned['Embarked'].fillna(df_cleaned['Embarked'].mode()[0])
    
    # 2. Menghapus Data Duplikat
    df_cleaned = df_cleaned.drop_duplicates()
    
    # 3. Menghapus fitur yang tidak relevan untuk pemodelan
    columns_to_drop = ['PassengerId', 'Name', 'Ticket', 'Cabin']
    df_cleaned = df_cleaned.drop(columns=columns_to_drop)
    
    # 4. Encoding Data Kategorikal (Sex dan Embarked)
    # Gunakan get_dummies dengan drop_first=True untuk klasifikasi
    df_cleaned = pd.get_dummies(df_cleaned, columns=['Sex', 'Embarked'], drop_first=True, dtype=int)
    
    # 5. Normalisasi/Standarisasi Fitur Numerik (Age dan Fare)
    scaler = StandardScaler()
    df_cleaned[['Age', 'Fare']] = scaler.fit_transform(df_cleaned[['Age', 'Fare']])
    
    return df_cleaned

def main():
    # Definisikan path input (raw) dan output (preprocessing)
    # Script ini dijalankan di dalam folder 'preprocessing'
    raw_path = "../titanic_raw.csv"
    output_path = "titanic_preprocessing.csv"
    
    print("Memulai otomatisasi preprocessing...")
    df_raw = load_data(raw_path)
    df_processed = preprocess_data(df_raw)
    
    # Save the processed dataset
    df_processed.to_csv(output_path, index=False)
    print(f"Otomatisasi selesai. Dataset baru disimpan di {output_path} dengan ukuran {df_processed.shape}")

if __name__ == "__main__":
    main()

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from google.cloud import bigquery
from google.cloud import storage
from sklearn.preprocessing import LabelEncoder
import io
import os

# # En lugar de open('extract_data.sql', 'r')
# sql_path = os.path.join(os.path.dirname(__file__), 'extract_data.sql')
# with open(sql_path, 'r') as f:
#     query = f.read()

def preprocess() -> pd.DataFrame:
    ## Extraemos datos desde bigquery
    # 1. Crear el cliente
    #client = bigquery.Client()
    client = bigquery.Client(project='mlops1-487600', location='us-central1')

    # # 2. LEER EL ARCHIVO SQL
    # with open('extract_data.sql', 'r') as f:
    #     query_sql = f.read()

    sql_path = os.path.join(os.path.dirname(__file__), 'extract_data.sql')
    with open(sql_path, 'r') as f:
        query_sql = f.read()

    # 3. Ejecutar y traer a Pandas
    df = client.query(query_sql).to_dataframe()

    # 4. Ahora ya tienes tu DF para transformaciones
    print(f"Datos cargados: {df.shape}")

    # Convertir columnas numéricas (ajusta según tus datos)
    cols_numericas = ['MinTemp', 'MaxTemp', 'Rainfall', 'Evaporation', 'Sunshine', 
                    'WindGustSpeed', 'WindSpeed9am', 'WindSpeed3pm',
                    'Humidity9am', 'Humidity3pm', 'Pressure9am', 'Pressure3pm',
                    'Cloud9am', 'Cloud3pm', 'Temp9am', 'Temp3pm', 'RISK_MM']

    # Convertir a numérico (errors='coerce' convierte los no-numéricos a NaN)
    for col in cols_numericas:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')

    # Ahora sí obtener las columnas numéricas
    numericas = df.select_dtypes(include='number').columns.tolist()
    print(f"Columnas numéricas: {len(numericas)}")
    #numericas

    # Convertir Date a tipo object (string)
    df['Date'] = df['Date'].astype(str)

    data = df 

    #Seleccionamos las columnas tipo Objeto
    categorical_features = list(data.select_dtypes(include='object').columns)
    print(categorical_features)
    #Obtener variables numericas por negacion ( las que no son objeto)
    numerical_features = list(data.select_dtypes(exclude='object').columns)
    print(numerical_features)
    #Observamos los valores nulos de variables categicas
    data[categorical_features].isnull().any()
    #De las categoricas cuales tienen nulos (sacamos date y location "No tiene nulos")
    categorical=data[categorical_features].columns[2:]
    #Sustituimos para las variables categoricas con el primer valor de todos
    for i in categorical:
        data[i].fillna(data[i].value_counts().index[0],inplace=True)

    #Rellenamos con la media los valores vacios 
    for i in numerical_features:
        data[i]=data[i].fillna(data[i].mean())
    #Validamos 
    data[numerical_features].isnull().any()

    #Convertimos a tipo dia-tiempo
    data['Date'] = pd.to_datetime(data['Date'])
    #Creamos una columna de por año, mes , dia 
    data['Year'] = data['Date'].dt.year
    data['Month'] = data['Date'].dt.month
    data['Day'] = data['Date'].dt.day
    #Eliminamos la columna de la cual ya obtuvimos las 3 columnas nuevas 
    data.drop(['Date'],inplace=True,axis=1)

    #Convertimos a tipo categocrica a tipado de numero 

    Label_Encoder = LabelEncoder()
    for i in data.select_dtypes(include='object').columns:
        data[i] = Label_Encoder.fit_transform(data[i].astype(str))

    #Guardar en bucket
    # Opción 2: Guardar como Parquet (más eficiente)

    # 1. Convertir a Parquet en memoria
    parquet_buffer = io.BytesIO()
    data.to_parquet(parquet_buffer, index=False)
    parquet_buffer.seek(0)

    # 2. Subir a GCS
    client = storage.Client()
    bucket = client.bucket('ausweather')
    blob = bucket.blob('proccesed_data.parquet')
    blob.upload_from_file(parquet_buffer, content_type='application/octet-stream')

    print("DataFrame guardado como Parquet en GCS!")    
    return data
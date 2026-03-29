import pandas as pd
import io
from datetime import datetime
from google.cloud import storage

def run_inference_pipeline(input_blob_name="inputs/new_data.parquet"):
    BUCKET_NAME = "ausweather"
    storage_client = storage.Client()
    bucket = storage_client.bucket(BUCKET_NAME)

    # --- PASO 1: Leer datos del Bucket ---
    print(f"Leyendo datos desde {input_blob_name}...")
    blob_input = bucket.blob(input_blob_name)
    data_bytes = blob_input.download_as_bytes()
    df_new = pd.read_parquet(io.BytesIO(data_bytes))

    # --- PASO 2: Cargar el modelo desde Vertex AI ---
    # Usamos tu función load_model_version
    modelo_dict = load_model_version(model_name="rain-predictor")
    classifier = modelo_dict['classifier']
    scaler = modelo_dict['scaler']

    # --- PASO 3: Inferencia ---
    print("Realizando predicciones...")
    # Escalar
    datos_escalados = scaler.transform(df_new)
    # Predecir
    predicciones = classifier.predict(datos_escalados)
    probabilidades = classifier.predict_proba(datos_escalados)[:, 1]

    # Agregar resultados al DataFrame
    df_new['prediccion_lluvia'] = predicciones
    df_new['probabilidad_lluvia'] = probabilidades
    df_new['fecha_inferencia'] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # --- PASO 4: Guardar Resultados en el Bucket ---
    output_path = f"predictions/results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.parquet"
    
    buffer_out = io.BytesIO()
    df_new.to_parquet(buffer_out, index=False)
    buffer_out.seek(0)
    
    blob_output = bucket.blob(output_path)
    blob_output.upload_from_file(buffer_out, content_type='application/octet-stream')
    
    print(f"✅ Proceso terminado. Resultados en: gs://{BUCKET_NAME}/{output_path}")
    print(df_new[['prediccion_lluvia', 'probabilidad_lluvia']].head())

# # Correr el proceso
# run_inference_pipeline()
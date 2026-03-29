import kfp
from kfp import dsl
from kfp.dsl import Dataset, Input, Output, Model, Metrics
from google.cloud import aiplatform

# =============================================================================
# CONFIGURACIÓN GLOBAL
# =============================================================================
PROJECT_ID = "mlops1-487600"
LOCATION = "us-central1"
# Tu nueva ruta de Artifact Registry generada por el Makefile
CUSTOM_DOCKER_IMAGE = f"{LOCATION}-docker.pkg.dev/{PROJECT_ID}/kbf-images/prediccion-lluvia:latest"
PIPELINE_ROOT = "gs://ausweather/pipeline_root"

# =============================================================================
# 1. COMPONENTE DE PREPROCESAMIENTO
# =============================================================================
@dsl.component(base_image=CUSTOM_DOCKER_IMAGE)
def preprocess_op(
    project_id: str,
    dataset_output: Output[Dataset]
):
    import sys
    import pandas as pd
    # GPS para encontrar los archivos en la raíz del contenedor (/app)
    sys.path.append("/app") 
    
    from preprocessing import preprocess
    
    # Ejecuta tu lógica (lectura de SQL y limpieza)
    df = preprocess() 
    
    # Guardamos en la ruta que Vertex AI orquestará automáticamente
    df.to_parquet(dataset_output.path, index=False)
    print(f"Dataset procesado guardado en: {dataset_output.path}")

# =============================================================================
# 2. COMPONENTE DE ENTRENAMIENTO Y REGISTRO
# =============================================================================
@dsl.component(base_image=CUSTOM_DOCKER_IMAGE)
def train_and_register_op(
    project_id: str,
    location: str,
    input_dataset: Input[Dataset],
    model_output: Output[Model]
):
    import sys
    import pandas as pd
    sys.path.append("/app")
    
    from training import training, save_model_version
    
    # 1. Cargar el dataset que viene del componente anterior
    data = pd.read_parquet(input_dataset.path)
    
    # 2. Entrenar el modelo (tu función devuelve clasificador y scaler)
    classifier, scaler = training(data)
    
    # 3. Registrar en Vertex AI Model Registry 
    # (Usamos tu función save_model_version que ya tiene la lógica de upload)
    save_model_version(classifier, scaler, version="v2.0")
    
    # Escribimos algo en el path de salida para que Vertex sepa que terminó bien
    with open(model_output.path, "w") as f:
        f.write("Modelo registrado exitosamente en Vertex AI")

# =============================================================================
# 3. DEFINICIÓN DEL PIPELINE (EL DAG)
# =============================================================================
@dsl.pipeline(
    name="rain-prediction-pipeline-v2",
    pipeline_root=PIPELINE_ROOT
)
def rain_pipeline(project_id: str, location: str):
    # Paso 1: Preprocesamiento
    prep_task = preprocess_op(project_id=project_id)
    
    # Paso 2: Entrenamiento (recibe la salida de prep_task)
    train_task = train_and_register_op(
        project_id=project_id,
        location=location,
        input_dataset=prep_task.outputs["dataset_output"]
    )

# =============================================================================
# 4. COMPILACIÓN Y EJECUCIÓN
# =============================================================================
if __name__ == "__main__":
    # 1. Compilar el pipeline a un archivo YAML
    pipeline_file = "pipeline_optimized.yaml"
    kfp.compiler.Compiler().compile(
        pipeline_func=rain_pipeline,
        package_path=pipeline_file
    )
    print(f"✅ Pipeline compilado en: {pipeline_file}")

    # 2. Inicializar SDK de AI Platform
    aiplatform.init(project=PROJECT_ID, location=LOCATION)

    
    # Descomenta estas líneas para lanzar el job inmediatamente
    job = aiplatform.PipelineJob(
        display_name="rain-prediction-run",
        template_path=pipeline_file,
        parameter_values={
            "project_id": PROJECT_ID,
            "location": LOCATION
        },
        enable_caching=True # Evita re-ejecutar pasos si nada cambió
    )
    job.submit(service_account="mlops-1@mlops1-487600.iam.gserviceaccount.com")
    print("🚀 Pipeline enviado a Vertex AI. Revisa la consola de Google Cloud.")

    
    """
    schedule = aiplatform.PipelineJobSchedule(
        display_name="daily_rain_prediction",
        template_path=pipeline_file,
        pipeline_root=PIPELINE_ROOT,
        parameter_values={"project_id": PROJECT_ID, "location": LOCATION},
    )
    schedule.create(cron="0 2 * * *") # Corre a las 2 AM diariamente
    """
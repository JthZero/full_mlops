import kfp
from kfp import dsl
from kfp.dsl import Dataset, Input, Output, Model, Metrics
from google.cloud import aiplatform

# =============================================================================
# CONFIGURACIÓN GLOBAL
# =============================================================================
PROJECT_ID = "mlops1-487600"
LOCATION = "us-central1"
CUSTOM_DOCKER_IMAGE = f"{LOCATION}-docker.pkg.dev/{PROJECT_ID}/kbf-images/prediccion-lluvia:latest"
PIPELINE_ROOT = "gs://ausweather/pipeline_root"



# =============================================================================
# 3. COMPONENTE DE INFERENCIA (BATCH PREDICTION)
# =============================================================================
@dsl.component(base_image=CUSTOM_DOCKER_IMAGE)
def inference_op(
    input_blob_name: str,
    prediction_output: Output[Dataset]
):
    import sys
    import pandas as pd
    
    sys.path.append("/app") 
    
    from inference import run_inference_pipeline
    
    print(f"Iniciando inferencia para: {input_blob_name}")
    
    
    run_inference_pipeline(input_blob_name=input_blob_name)
    
    # Opcional: Escribir un pequeño log en el output del componente
    with open(prediction_output.path, "w") as f:
        f.write(f"Inferencia completada exitosamente para {input_blob_name}")

# =============================================================================
# 4. DEFINICIÓN DEL PIPELINE (DAG ACTUALIZADO)
# =============================================================================
@dsl.pipeline(
    name="rain-prediction-full-pipeline",
    pipeline_root=PIPELINE_ROOT
)
def rain_pipeline(
    project_id: str, 
    location: str,
    input_data_for_inference: str = "inputs/new_data.parquet"
):
   
    inf_task = inference_op(
        input_blob_name=input_data_for_inference
    ).set_display_name("Inferencia Batch - Predicción de Lluvia")

# =============================================================================
# 5. COMPILACIÓN Y EJECUCIÓN
# =============================================================================
if __name__ == "__main__":
    pipeline_file = "pipeline_with_inference.yaml"
    kfp.compiler.Compiler().compile(
        pipeline_func=rain_pipeline,
        package_path=pipeline_file
    )

    aiplatform.init(project=PROJECT_ID, location=LOCATION)

    job = aiplatform.PipelineJob(
        display_name="rain-full-run-with-inference",
        template_path=pipeline_file,
        parameter_values={
            "project_id": PROJECT_ID,
            "location": LOCATION,
            "input_data_for_inference": "inputs/new_data.parquet" # El archivo que quieres predecir
        },
        enable_caching=False # Desactivado para forzar la inferencia cada vez
    )
    
    job.submit(service_account="mlops-1@mlops1-487600.iam.gserviceaccount.com")
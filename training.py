from sklearn.model_selection import train_test_split
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from google.cloud import bigquery
from google.cloud import storage
from sklearn.preprocessing import LabelEncoder
import io
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report
import joblib



def training(data: pd.DataFrame) -> dict:
    #Separamos en varaiables (X= todas menos si va a llover hoy) y objetivo (Y= va a llover o no)
    x = data.drop(['RainTomorrow'],axis=1).values # .values convierte en  Objeto de numpy
    y = data['RainTomorrow'].values

    #Separamos en Test y entrenamiento 

    x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.30,random_state=100) 

    #Escalamos los 2 conjuntos de variables 

    scaler = StandardScaler()
    x_train = scaler.fit_transform(x_train)
    x_test = scaler.transform(x_test)

    #Veamos cuanto aporta cada variable al modelo


    feat_labels = data.columns[:-1]

    forest = RandomForestClassifier(n_estimators=500,
                                    random_state=1,n_jobs=-1)

    forest.fit(x_train, y_train)
    importances = forest.feature_importances_

    indices = np.argsort(importances)[::-1]

    for f in range(x_train.shape[1]):
        print("%2d) %-*s %f" % (f + 1, 30, 
                                feat_labels[indices[f]], 
                                importances[indices[f]]))

    plt.figure(figsize = (8, 8))    
    plt.title('Feature Importance')
    plt.bar(range(x_train.shape[1]), 
            importances[indices],
            align='center')

    plt.xticks(range(x_train.shape[1]), 
            feat_labels[indices], rotation=90)
    plt.xlim([-1, x_train.shape[1]])
    plt.tight_layout()
    #plt.savefig('images/04_09.png', dpi=300)
    plt.show()


    classifier = GaussianNB()
    classifier.fit(x_train, y_train)
    #Predicción de los resultados con el Conjunto de Testing
    y_pred  = classifier.predict(x_test)

    #Presición del DF Con este modelo y ( todas las variables )

    print(accuracy_score(y_test, y_pred)*100,"%")
    print("__________________")


    cm = confusion_matrix(y_test, y_pred)
    print("matriz de confusión \n",cm)
    print("__________________")

    #Valores
    TP = cm[0,0]# True Positive
    TN = cm[1,1]# True Negative
    FP = cm[0,1]# False Positive 
    FN = cm[1,0]# False Negative 

    classification_accuracy = (TP + TN) / float(TP + TN + FP + FN)
    print("Exactitud de calsificación :",classification_accuracy)
    classification_error = (FP + FN) / float(TP + TN + FP + FN)
    print("Error de clasificación :",classification_error)
    recall = TP / float(TP + FN)# Recordar
    print("Recall :",recall)
    print("__________________")


    print("Reporte de clasificación \n",classification_report(y_test, y_pred))

    # Guardar el modelo entrenado


    # Guardar modelo
    joblib.dump(classifier, 'clasificador_bayesiano.pkl')

    # También puedes guardar el scaler si lo usaste
    joblib.dump(scaler, 'scaler.pkl')

    print("Modelo guardado exitosamente!")
    return classifier, scaler

    
from google.cloud import aiplatform
from google.cloud import storage
import joblib
import tempfile
import os
from datetime import datetime

def save_model_version(classifier, scaler, model_name="rain-predictor", version=None):
    """
    Guarda y versiona modelo en Vertex AI Model Registry
    
    Args:
        classifier: Modelo entrenado
        scaler: Scaler entrenado
        model_name: Nombre del modelo
        version: Versión (si es None, usa timestamp)
    
    Returns:
        model: Objeto del modelo registrado en Vertex AI
    """
    # Configuración
    PROJECT_ID = "mlops1-487600"  # Cambia por tu project ID
    LOCATION = "us-central1"
    BUCKET_NAME = "ausweather"
    
    # Si no se especifica versión, usar timestamp
    if version is None:
        version = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # 1. Guardar modelo y scaler localmente
    with tempfile.TemporaryDirectory() as tmp_dir:
        model_path = os.path.join(tmp_dir, 'model.joblib')
        scaler_path = os.path.join(tmp_dir, 'scaler.joblib')
        
        joblib.dump(classifier, model_path)
        joblib.dump(scaler, scaler_path)
        
        # 2. Subir a GCS con versionamiento
        storage_client = storage.Client()
        bucket = storage_client.bucket(BUCKET_NAME)
        
        # Crear carpeta con versión
        version_path = f"models/{model_name}/{version}"
        
        blob_model = bucket.blob(f"{version_path}/model.joblib")
        blob_model.upload_from_filename(model_path)
        
        blob_scaler = bucket.blob(f"{version_path}/scaler.joblib")
        blob_scaler.upload_from_filename(scaler_path)
        
        print(f"Archivos subidos a: gs://{BUCKET_NAME}/{version_path}/")
    
    # 3. Registrar en Vertex AI Model Registry
    aiplatform.init(project=PROJECT_ID, location=LOCATION)
    
    # Limpiar la versión para que sea compatible con labels
    # Labels solo permiten: letras minúsculas, números, guiones y guiones bajos
    version_label = version.replace(".", "-").replace("_", "-").lower()
    
    model = aiplatform.Model.upload(
        display_name=model_name,
        artifact_uri=f"gs://{BUCKET_NAME}/{version_path}",
        serving_container_image_uri="us-docker.pkg.dev/vertex-ai/prediction/sklearn-cpu.1-0:latest",
        description=f"Versión {version} - Clasificador Bayesiano para predicción de lluvia",
        labels={
            "version": version_label,  # v1.0 → v1-0
            "model-type": "gaussian-nb",  # Cambiado _ por -
            "framework": "sklearn"
        }
    )
    
    print(f"Modelo registrado en Vertex AI")
    print(f"   Resource name: {model.resource_name}")
    print(f"   Version: {version}")
    print(f"   Model ID: {model.name}")
    
    return model

# Usar la función
#modelo_vertex = save_model_version(classifier, scaler=scaler, version="v2.0")


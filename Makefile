# ==========================================
# VARIABLES
# ==========================================
PROJECT_ID=mlops1-487600
REGION=us-central1
REPO_NAME=kbf-images
IMAGE_NAME=prediccion-lluvia
TAG=latest

# Ruta completa para Artifact Registry
FULL_IMAGE_NAME=$(REGION)-docker.pkg.dev/$(PROJECT_ID)/$(REPO_NAME)/$(IMAGE_NAME):$(TAG)

# ==========================================
# COMANDOS (TARGETS)
# ==========================================

# 1. Autenticar Docker con Google Cloud (Solo se hace una vez)
auth:
	gcloud auth configure-docker $(REGION)-docker.pkg.dev

# 2. Construir la imagen localmente
build:
	docker build --platform linux/amd64 -t $(IMAGE_NAME) .

# 3. Etiquetar para Google Cloud
tag:
	docker tag $(IMAGE_NAME) $(FULL_IMAGE_NAME)

# 4. Subir al repositorio
push:
	docker push $(FULL_IMAGE_NAME)

# 5. TODO EN UNO: Build, Tag y Push
deploy: build tag push
	@echo "Imagen desplegada en: $(FULL_IMAGE_NAME)"

# Limpiar imagenes locales antiguas (opcional)
clean:
	docker rmi $(IMAGE_NAME) || true
	docker rmi $(FULL_IMAGE_NAME) || true
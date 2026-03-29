# # Usamos Python 3.12 slim para una imagen ligera y moderna
# FROM python:3.12-slim

# # Instalar uv desde la imagen oficial
# COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

# # Definir el directorio de trabajo
# WORKDIR /app

# # 1. Copiar archivos de dependencias PRIMERO
# # Esto es vital para la velocidad de construcción
# COPY pyproject.toml uv.lock ./

# # 2. Instalar dependencias 
# # Forzamos a que ignore conflictos si es necesario o usamos --frozen
# RUN uv pip install --system --frozen -r pyproject.toml || \
#     uv pip install --system -r pyproject.toml

# # 3. Copiar el resto de los archivos (tu código, SQL, etc.)
# COPY . .

# # Configurar PYTHONPATH para que reconozca los imports en la raíz
# ENV PYTHONPATH="/app"

# # Opcional: comentar si solo se usará en Vertex AI
# # CMD ["python", "training.py"]

# FROM python:3.12-slim

# # ... (instalación de uv igual que antes)

# WORKDIR /app

# # Copiamos las dependencias
# COPY pyproject.toml uv.lock ./
# RUN uv pip install --system -r pyproject.toml

# # COPIA CRÍTICA: Copiamos TODO el contenido de tu carpeta local a /app
# # Esto incluye preprocessing.py, training.py y extract_data.sql
# COPY . .

# # Permisos de lectura por si acaso
# RUN chmod +r /app/extract_data.sql

# ENV PYTHONPATH="/app"

# 1. Imagen base
FROM python:3.12-slim

# 2. INSTALACIÓN DE UV (ESTO ES LO QUE FALTABA)
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

# 3. Directorio de trabajo
WORKDIR /app

# 4. Copiar archivos de dependencias
COPY pyproject.toml uv.lock ./

# 5. Instalar dependencias usando uv
RUN uv pip install --system -r pyproject.toml

# 6. FUERZA LA COPIA DEL SQL
# Lo hacemos antes del resto del código para asegurar que esté
COPY extract_data.sql /app/extract_data.sql

# 7. Copiar el resto del proyecto
COPY . .

# 8. Configurar variables de entorno
ENV PYTHONPATH="/app"

# Verificación opcional durante el build
RUN ls -l /app/extract_data.sql
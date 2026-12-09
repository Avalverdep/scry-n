# Imagen oficial de AWS Lambda para Python 3.14 (la misma versión que el venv local).
# Se construye desde la RAÍZ del repositorio:
#   docker build --platform linux/amd64 --provenance=false -f src/utils/nube/Dockerfile -t magic-predictor .
FROM public.ecr.aws/lambda/python:3.14

# LightGBM necesita la librería de OpenMP del sistema
RUN dnf install -y libgomp && dnf clean all

COPY src/utils/nube/requirements.txt ${LAMBDA_TASK_ROOT}/
RUN pip install --no-cache-dir -r ${LAMBDA_TASK_ROOT}/requirements.txt

# El algoritmo, y los modelos de producción en su propia carpeta (config.py la lee de SCRYN_MODELOS)
COPY src/utils/algoritmo/ ${LAMBDA_TASK_ROOT}/algoritmo/
COPY src/model/production/ ${LAMBDA_TASK_ROOT}/modelos/
COPY src/utils/nube/lambda_handler.py ${LAMBDA_TASK_ROOT}/
ENV SCRYN_MODELOS=${LAMBDA_TASK_ROOT}/modelos

CMD ["lambda_handler.handler"]

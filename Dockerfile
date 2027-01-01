FROM python:3.12-slim

WORKDIR /app
RUN useradd --create-home app && mkdir data && chown app data

COPY requirements.txt .
# The normal Linux torch build adds several GB of graphics card support that is not used here
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

USER app
RUN python -c "from sentence_transformers import SentenceTransformer as S; S('sentence-transformers/all-MiniLM-L6-v2')"

COPY *.py ./
ENV HF_HUB_OFFLINE=1 GRADIO_SERVER_NAME=0.0.0.0 GRADIO_ANALYTICS_ENABLED=False REQUIRE_LOGIN=1 PYTHONUNBUFFERED=1 FORWARDED_ALLOW_IPS=*
CMD ["python", "gradio_rag.py"]

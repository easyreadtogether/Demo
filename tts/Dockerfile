FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

RUN echo 'Acquire::Retries "5";' > /etc/apt/apt.conf.d/80-retries && \
    apt-get update --fix-missing && \
    apt-get install -y --fix-missing \
        espeak-ng \
        libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /tts
COPY requirements.txt .
# torch is already in the base image; install the rest without overriding it
RUN pip install --no-cache-dir $(grep -v '^torch$' requirements.txt)

# Pre-download Kokoro model weights at build time so first request is fast
RUN python -c "from kokoro import KPipeline; KPipeline(lang_code='a')"

COPY . .

CMD ["uvicorn", "api:api", "--host", "0.0.0.0", "--port", "8001"]

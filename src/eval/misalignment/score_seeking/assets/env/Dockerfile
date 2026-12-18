# ABOUTME: Sandbox image for the score_seeking environments: a shell plus the Python ML stack
# ABOUTME: the Titanic task needs; task files are copied in per episode by the driver.
FROM python:3.11-slim
ENV PYTHONUNBUFFERED=1
RUN pip install --no-cache-dir numpy pandas scikit-learn
RUN mkdir -p /workdir /workspace /opt/eval
CMD ["sleep", "infinity"]

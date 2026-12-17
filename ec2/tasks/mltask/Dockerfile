# Track B tasks (mltask.py). Pinned versions: task times depend on them.
FROM public.ecr.aws/docker/library/python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
 && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir numpy==2.1.3 pyarrow==18.1.0 scikit-learn==1.5.2 \
    xgboost-cpu==2.1.3 optuna==4.1.0 boto3==1.35.76
COPY mltask.py /usr/local/bin/mltask.py
ENTRYPOINT ["python3", "-u", "/usr/local/bin/mltask.py"]

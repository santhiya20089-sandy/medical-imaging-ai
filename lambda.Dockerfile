FROM public.ecr.aws/lambda/python:3.11
RUN pip install --no-cache-dir pydicom numpy pillow
COPY lambda_preprocess.py ${LAMBDA_TASK_ROOT}/
CMD ["lambda_preprocess.handler"]

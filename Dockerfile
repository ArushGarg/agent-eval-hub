FROM python:3.12-slim
WORKDIR /app
COPY . .
RUN python -m unittest discover -s tests -v
CMD ["python", "main.py", "eval"]

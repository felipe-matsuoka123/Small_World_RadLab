FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py dicom_sender.py pipeline_ui.html reports_ui.html lab.css ./

ENV PYTHONUNBUFFERED=1
EXPOSE 8500

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8500"]

#!/usr/bin/env bash
# Azure App Service startup command that ACTIVATES local OCR by ensuring the
# Tesseract binary is present, then launches the web process exactly as the
# Procfile does. Installing Tesseract is BEST-EFFORT and can never block boot:
# if it fails, the app still starts and local OCR simply stays dormant (the code
# is a no-op without Tesseract). Samuel round-11 §1 — no paid AI, Tesseract is
# free/open-source.
#
# To use: set the App Service "Startup Command" to:  bash startup.sh
# (Trade-off: apt installs on each cold start, ~20–40s; for a durable setup bake
#  tesseract-ocr into a custom container image instead.)
if ! command -v tesseract >/dev/null 2>&1; then
  (apt-get update -y && apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-eng) >/dev/null 2>&1 || true
fi
exec gunicorn main:app -k uvicorn.workers.UvicornWorker --bind=0.0.0.0:8000 --workers=2

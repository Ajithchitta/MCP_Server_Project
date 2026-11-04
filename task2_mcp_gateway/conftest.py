import os

# gateway.py builds a module-level `app` for uvicorn; tests build their own via create_app().
os.environ.setdefault("GATEWAY_AUTOSTART", "0")

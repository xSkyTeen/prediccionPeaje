"""Entrypoint for running the Toll Flow Peru API + React Web App directly from PyCharm (`python main.py`)."""
import uvicorn

if __name__ == "__main__":
    print("🚀 Starting Toll Flow Peru (FastAPI + React UI) on http://127.0.0.1:8000")
    print("📊 Interactive Web App : http://127.0.0.1:8000")
    print("📘 OpenAPI Swagger Docs: http://127.0.0.1:8000/docs")
    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=True)

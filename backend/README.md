Run the FastAPI server

1) Install dependencies
   pip install -r requirements.txt

2) Start the dev server
   uvicorn backend.app.main:app --reload

3) Health check
   GET http://127.0.0.1:8000/health

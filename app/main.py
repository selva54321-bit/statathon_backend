from fastapi import FastAPI, Query
from app.model_loader import search_occupation

app = FastAPI(title="Occupation Search API")

@app.get("/")
def root():
    return {"message": "Occupation Search API is running!"}

@app.get("/search")
def search(query: str = Query(..., description="Search query"), k: int = 5):
    results = search_occupation(query, k)
    return {"query": query, "results": results}

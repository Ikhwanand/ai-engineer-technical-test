import uvicorn
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
import shutil
import os
from engine import ingest_pdf, get_rag_chain

app = FastAPI(title="Bank Mandiri RAG API")

# Ensure data directory exists
DATA_DIR = os.path.join(os.path.dirname(__file__), "../data")
os.makedirs(DATA_DIR, exist_ok=True)


class QueryRequest(BaseModel):
    question: str
    session_id: str


@app.post("/ingest")
async def ingest_file(file: UploadFile = File(...)):
    temp_path = os.path.join(DATA_DIR, file.filename)
    with open(temp_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    try:
        num_chunks = ingest_pdf(temp_path)
        return {"status": "success", "chunks_ingested": num_chunks}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/query")
async def query_rag(request: QueryRequest):
    try:
        rag_chain = get_rag_chain()
        # In a real app, you'd use request.session_id to fetch history from SQLite
        response = rag_chain.invoke({"input": request.question})
        print(f"DEBUG Response: {response}")

        # Extract metadata for debugging
        sources = [
            {"page": doc.metadata.get("page"), "content": doc.page_content[:200]}
            for doc in response.get("context", [])
        ]

        return {
            "answer": response.get("answer", "Maaf, saya tidak menemukan jawaban."),
            "sources": sources,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="localhost", port=8000, reload=True)

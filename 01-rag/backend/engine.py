# NVIDIA Multimodal RAG Engine
import os
from typing import List
from dotenv import load_dotenv
import fitz  # PyMuPDF
import base64
import requests
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings, ChatNVIDIA


load_dotenv()

NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY")
OCR_URL = "https://ai.api.nvidia.com/v1/cv/nvidia/nemotron-ocr-v1"


# Setup Vector Store
data_dir = os.path.join(os.path.dirname(__file__), "../data")
if not os.path.exists(data_dir):
    os.makedirs(data_dir)

DB_DIR = os.path.join(data_dir, "chroma_db")
# embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
embeddings = NVIDIAEmbeddings(
    model="nvidia/llama-3.2-nemoretriever-300m-embed-v1",
    truncate="NONE",
    api_key=os.getenv("NVIDIA_API_KEY"),
)


def get_vector_store():
    return Chroma(
        persist_directory=DB_DIR,
        embedding_function=embeddings,
        collection_name="mandiri_report",
    )


def ocr_page_nvidia(image_bytes: bytes) -> str:
    """Mengirim gambar ke NVIDIA Nemotron OCR API."""
    image_b64 = base64.b64encode(image_bytes).decode()

    # Payload sesuai spesifikasi NVIDIA
    payload = {
        "input": [{"type": "image_url", "url": f"data:image/png;base64,{image_b64}"}]
    }

    headers = {
        "Authorization": f"Bearer {NVIDIA_API_KEY}",
        "Accept": "application/json",
    }

    response = requests.post(OCR_URL, headers=headers, json=payload)
    if response.status_code != 200:
        print(f"OCR Error: {response.text}")
        return ""

    data = response.json()

    # Parsing berdasarkan struktur JSON NVIDIA Nemotron OCR v1
    all_text = []
    if "data" in data and len(data["data"]) > 0:
        detections = data["data"][0].get("text_detections", [])
        for det in detections:
            prediction = det.get("text_prediction", {})
            text = prediction.get("text", "")
            if text:
                all_text.append(text)

    return " ".join(all_text)


def ingest_pdf(file_path: str):
    """
    Mengonversi PDF ke Gambar, lalu OCR menggunakan NVIDIA Cloud.
    """
    doc = fitz.open(file_path)
    all_docs = []

    for page_num in range(len(doc)):
        page = doc.load_page(page_num)
        # Ubah halaman ke gambar (PNG)
        pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))  # Zoom 2x untuk akurasi
        img_bytes = pix.tobytes("png")

        # OCR dengan NVIDIA
        text = ocr_page_nvidia(img_bytes)

        if text.strip():
            all_docs.append(
                Document(
                    page_content=text,
                    metadata={"source": file_path, "page": page_num + 1},
                )
            )

    # Split teks hasil OCR
    if not all_docs:
        print("Peringatan: Tidak ada teks yang berhasil diekstrak dari PDF.")
        return 0

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    splits = text_splitter.split_documents(all_docs)

    if not splits:
        return 0

    # Simpan ke Chroma
    vectorstore = get_vector_store()
    vectorstore.add_documents(documents=splits)
    return len(splits)


def get_rag_chain():
    llm = ChatNVIDIA(
        model="nvidia/nemotron-3-super-120b-a12b",
        api_key=os.getenv("NVIDIA_API_KEY"),
        temperature=1,
        top_p=0.95,
        max_tokens=8192,
        reasoning_budget=16384,
        chat_template_kwargs={"enable_thinking": False},
    )
    vectorstore = get_vector_store()
    retriever = vectorstore.as_retriever(search_kwargs={"k": 5})

    system_prompt = (
        "You are an expert financial assistant. Use the following pieces of retrieved context "
        "from the Bank Mandiri 2025 Annual Report to answer the question. "
        "If you don't know the answer, say that you don't know. "
        "Keep the answer concise and professional. Mirror the language based on user question."
        "\n\n"
        "{context}"
    )

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt),
            ("human", "{input}"),
        ]
    )

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    # Rantai LCEL
    rag_chain = (
        {"context": retriever | format_docs, "input": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    # Wrapper agar tetap kompatibel dengan main.py
    class LegacyChainWrapper:
        def __init__(self, chain, retriever):
            self.chain = chain
            self.retriever = retriever

        def invoke(self, inputs):
            docs = self.retriever.invoke(inputs["input"])
            answer = self.chain.invoke(inputs["input"])
            return {"answer": answer, "context": docs}

    return LegacyChainWrapper(rag_chain, retriever)

# AI Engineer Technical Test: Financial Multimodal RAG & Computer Vision

## 📖 Overview
This repository contains the solution for an AI Engineer Technical Test, encompassing two advanced AI engineering tasks. The project demonstrates proficiency in building production-ready Retrieval-Augmented Generation (RAG) systems for complex financial documents and utilizing advanced Vision-Language Models (VLMs) for automated UI reconstruction.

---

## 🎯 Task 1: Multimodal Financial RAG (`01-rag/`)

### Objective
Build an intelligent assistant capable of answering questions based on the "Bank Mandiri 2025 Annual Report". Financial reports are notoriously difficult to parse due to complex tables, charts, and multi-column layouts.

### Architecture & Approach
To combat the limitations of standard PDF text extractors (like PyPDF), this pipeline employs a **Multimodal / OCR-first approach**:
1. **Document Ingestion:** The PDF is processed page-by-page using `PyMuPDF` (`fitz`), converting each page into a high-resolution image.
2. **Advanced OCR:** The images are sent to **NVIDIA Nemotron OCR v1** (`nvidia/nemotron-ocr-v1`). This specialized model accurately extracts text, preserving the reading order even in complex tables and graphs.
3. **Vectorization & Storage:** The extracted text is chunked using `RecursiveCharacterTextSplitter` and embedded using **NVIDIA's specialized retrieval model** (`nvidia/llama-3.2-nemoretriever-300m-embed-v1`). The embeddings are stored locally in **ChromaDB**.
4. **Retrieval & Generation:** A robust LangChain Expression Language (LCEL) chain handles user queries. It retrieves the top-K relevant chunks from ChromaDB and feeds them as context to a powerful LLM to generate concise, professional, and context-aware responses.
5. **System Design:** The backend is built with **FastAPI**, exposing endpoints for querying. The frontend provides a modern chat interface built with **Chainlit**.

---

## 🖼️ Task 2: Computer Vision PPT to HTML (`02-computer-vision/`)

### Objective
Automatically convert static presentation slides (images) into semantic, responsive HTML5 and Vanilla CSS.

### Pipeline & Approach
This task utilizes a dual-model synergy to ensure both visual accuracy and text fidelity:
1. **Text Extraction:** First, the slide image is processed by **NVIDIA Nemotron OCR v1** to get a highly accurate transcript of all text present on the slide.
2. **Visual Reasoning & Generation:** The original image AND the extracted OCR text are fed together into a massive, highly capable Vision-Language Model: **Qwen 3.5 397B** (`qwen/qwen3.5-397b-a17b`) hosted on NVIDIA NIM.
3. **Chain of Thought:** The model is invoked with `enable_thinking=True`, allowing it to deeply analyze the layout, colors, typography, and structure before generating the final code.
4. **Output:** The script sequentially outputs individual, self-contained `page_X.html` files containing semantic HTML5 and internal Vanilla CSS that closely mimics the original design.

---

## 🛠️ Technology Stack
* **Language:** Python 3.13
* **AI Orchestration:** LangChain (Core, LCEL), LangChain NVIDIA AI Endpoints
* **Models Used:**
  * NVIDIA Nemotron OCR v1 (`nvidia/nemotron-ocr-v1`)
  * Llama 3.2 Nemoretriever (`nvidia/llama-3.2-nemoretriever-300m-embed-v1`)
  * NVIDIA Nemotron-3 Super 120B / Qwen 3.5 397B Instruct
* **Backend:** FastAPI, Uvicorn, Pydantic
* **Frontend:** Chainlit
* **Vector Database:** ChromaDB
* **Document Processing:** PyMuPDF (`fitz`)

---

## 🚀 Setup & Installation

### 1. Prerequisites
* **Python 3.13+** installed.
* **uv** installed (recommended for extremely fast package management) or standard `pip`.
* An active **NVIDIA API Key** from the [NVIDIA API Catalog](https://build.nvidia.com/).

### 2. Environment Configuration
Create a `.env` file inside the `01-rag/backend/` directory and add your NVIDIA API key:
```env
NVIDIA_API_KEY=your_nvidia_api_key_here
```

### 3. Install Dependencies
It is highly recommended to use a virtual environment. You can install the exact dependencies frozen in the `requirements.txt`.

Using `uv` (as utilized in this project):
```bash
uv venv
# Activate the virtual environment
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate

# Install dependencies
uv pip install -r requirements.txt
```

---

## 💻 Running the Application

### Task 1: Running the Financial RAG Assistant

**Step 1: Start the FastAPI Backend**
Open a terminal, activate your virtual environment, and run:
```bash
cd 01-rag/backend
uvicorn main:app --reload
```
The backend API will be available at `http://localhost:8000`. It automatically handles the connection to ChromaDB and exposes the `/query` endpoint.

**Step 2: Start the Chainlit Frontend**
Open a **new** terminal window, activate your virtual environment, and run:
```bash
cd 01-rag/frontend
chainlit run app.py --port 8001
```
The chat interface will automatically open in your browser at `http://localhost:8001`. You can now ask complex financial questions regarding the annual report.

---

### Task 2: Running the PPT to HTML Converter

**Step 1: Prepare the Data**
Ensure the target slide images (`.jpg` or `.png`) are located in the root `data/` directory.

**Step 2: Execute the Script**
Open a terminal, activate your virtual environment, and run:
```bash
cd 02-computer-vision
python convert_ppt.py
```
The script will process each image sequentially. It will extract the OCR text, perform multimodal reasoning, and generate semantic HTML files (`page_1.html`, `page_2.html`, etc.) directly into the `02-computer-vision/` folder.

---

## 📂 Repository Structure

```text
ai-engineer-technical-test/
├── 01-rag/                      # Task 1: Multimodal RAG
│   ├── backend/
│   │   ├── engine.py            # Core LangChain LCEL pipeline & OCR ingestion
│   │   ├── main.py              # FastAPI application & endpoints
│   │   └── .env                 # Configuration & API Keys
│   └── frontend/
│       ├── app.py               # Chainlit chat interface frontend
│       └── chainlit.md          # Chainlit welcome screen configuration
├── 02-computer-vision/          # Task 2: PPT to HTML Pipeline
│   └── convert_ppt.py           # Automated VLM & OCR execution script
├── data/                        # Shared Data Assets
│   ├── Laporan Keuangan Bank Mandiri 2025.pdf
│   ├── chroma_db/               # Local vector database storage
│   └── Profile Image Studio..._page-0001.jpg (etc.)
├── README.md                    # Detailed Project documentation
└── requirements.txt             # Frozen Python dependencies
```

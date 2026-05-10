# AI Engineer Technical Test: Financial Multimodal RAG & Computer Vision

This project demonstrates an advanced AI engineering implementation focusing on two core tasks: a Multimodal Retrieval-Augmented Generation (RAG) pipeline for financial reports and a Computer Vision pipeline for reconstructing document layouts from images into code.

## 🚀 Features

### 1. Multimodal RAG Pipeline (`01-rag`)
An interactive financial assistant designed to analyze complex documents like the **Bank Mandiri 2025 Annual Report**.
- **Robust OCR:** Utilizes **NVIDIA Nemotron OCR v1** for high-precision text extraction from PDF pages converted to images.
- **Vector Storage:** Powered by **ChromaDB** with **NVIDIA Llama 3.2 Nemoretriever** embeddings.
- **Hybrid Inference:** Supports both local execution via **Ollama** and cloud-based reasoning via **NVIDIA NIM** (Qwen 3.5).
- **Interactive UI:** Built with **Chainlit** for a seamless chat experience and **FastAPI** for a high-performance backend.

### 2. Computer Vision: PPT to HTML (`02-computer-vision`)
An automated pipeline to convert presentation slides into clean, responsive code.
- **Visual Reasoning:** Leverages **Qwen 3.5 (397B)** via NVIDIA NIM to analyze slide layouts and styles.
- **Structure Reconstruction:** Combines OCR data with VLM reasoning to generate semantic **HTML5** and **Vanilla CSS**.
- **Responsive Design:** Produces professional-grade code that preserves the original visual hierarchy of the PPT.

## 🛠️ Technology Stack

- **Core:** Python 3.13+, FastAPI, Uvicorn
- **AI/ML:** LangChain, NVIDIA AI Endpoints (NIM), Ollama
- **Database:** ChromaDB
- **Frontend:** Chainlit
- **PDF Processing:** PyMuPDF (fitz)

## 📦 Installation & Setup

### 1. Prerequisites
- [Python 3.13+](https://www.python.org/downloads/)
- [NVIDIA API Key](https://build.nvidia.com/) (Required for OCR and NIM models)
- [Ollama](https://ollama.com/) (Optional, for local LLM execution)

### 2. Environment Configuration
Create a `.env` file in the `01-rag/backend/` directory:
```env
NVIDIA_API_KEY=your_nvidia_api_key_here
```

### 3. Install Dependencies
```bash
# It is recommended to use a virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 4. Running the Project

#### Task 1: RAG Pipeline
**Start Backend (FastAPI):**
```bash
cd 01-rag/backend
uvicorn main:app --reload
```
**Start Frontend (Chainlit):**
```bash
cd 01-rag/frontend
chainlit run app.py --port 8001
```

#### Task 2: CV Pipeline
**Run Conversion Script:**
```bash
cd 02-computer-vision
python convert_ppt.py
```

## 📂 Project Structure

```text
├── 01-rag/
│   ├── backend/        # FastAPI server & RAG engine
│   └── frontend/       # Chainlit UI
├── 02-computer-vision/
│   ├── convert_ppt.py  # Image-to-HTML conversion logic
│   └── data/           # Target slide images
├── data/               # Shared document assets
└── README.md           # Project documentation
```

## 📝 License
This project was developed as part of the AI Engineer Intern Technical Test.

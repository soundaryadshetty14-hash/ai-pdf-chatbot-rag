# AI PDF Chatbot using RAG

An AI-powered chatbot that allows users to upload PDF documents and ask questions based on the uploaded content using Retrieval Augmented Generation (RAG).

## Features
- Upload and process PDF documents
- Extract text from PDFs
- Generate embeddings for document retrieval
- Context-aware question answering
- FastAPI-based backend API

## Tech Stack
- Python
- FastAPI
- LangChain
- Vector Database (FAISS/Chroma)
- LLM API
- PDF Processing

## How It Works
1. User uploads a PDF
2. Document text is extracted and split into chunks
3. Embeddings are generated and stored
4. User query retrieves relevant chunks
5. LLM generates an answer using retrieved context

## Run Locally

Install dependencies:

pip install -r requirements.txt

Run application:

uvicorn main:app --reload

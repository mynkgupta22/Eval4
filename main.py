from multiprocessing import context
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import List
import uvicorn
import logging
import aiofiles
import os
import uuid
from langchain.embeddings import OpenAIEmbeddings
from langchain.vectorstores import FAISS
from langchain.text_splitter import CharacterTextSplitter
from langchain.document_loaders import PyPDFLoader, Docx2txtLoader, UnstructuredHTMLLoader
from langchain.chains import RetrievalQA
from langchain.chat_models import ChatOpenAI
from PIL import Image
import pytesseract
import numpy as np
import faiss
import tempfile
import fitz  # PyMuPDF
import docx2txt
import html2text
import PyPDF2
import io
import base64
import pandas as pd
import json
import re
from tabulate import tabulate
from dotenv import load_dotenv
load_dotenv()
from langchain.docstore.in_memory import InMemoryDocstore


# Initialize FastAPI app
app = FastAPI(title="Multimodal RAG System")

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# Initialize vector store and embeddings
vector_store = None
openai_api_key = os.getenv("OPENAI_API_KEY")
embeddings_model = OpenAIEmbeddings(openai_api_key=openai_api_key)
llm_model = ChatOpenAI(model='gpt-4o-mini', temperature=0, openai_api_key=openai_api_key)
text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
documents_metadata = {}
# Define request and response models
class DocumentUploadResponse(BaseModel):
    document_id: str
    message: str

class DocumentListResponse(BaseModel):
    documents: List[DocumentUploadResponse]

class QueryRequest(BaseModel):
    query: str

class QueryResponse(BaseModel):
    results: List[str]
    class Config:
        orm_mode = True

# Utility functions for document processing
async def save_upload_file(upload_file: UploadFile, destination: str) -> str:
    try:
        async with aiofiles.open(destination, 'wb') as out_file:
            content = await upload_file.read()
            await out_file.write(content)
        return destination
    except Exception as e:
        logger.error(f"Error saving uploaded file: {e}")
        raise HTTPException(status_code=500, detail="Failed to save uploaded file")
    

def extract_text_from_pdf(file_path: str) -> str:
    try:
        loader = PyPDFLoader(file_path)
        documents = loader.load()
        text = "\n".join([doc.page_content for doc in documents])
        return text
    except Exception as e:
        logger.error(f"Error extracting text from PDF: {e}")
        return ""
    
def extract_text_from_docx(file_path: str) -> str:
    try:
        text = docx2txt.process(file_path)
        return text
    except Exception as e:
        logger.error(f"Error extracting text from DOCX: {e}")
        return ""
    
def extract_text_from_html(file_path: str) -> str:  
    try:
        loader = UnstructuredHTMLLoader(file_path)
        documents = loader.load()
        text = "\n".join([doc.page_content for doc in documents])
        return text
    except Exception as e:
        logger.error(f"Error extracting text from HTML: {e}")
        return ""
    
def extract_text_from_image(file_path: str) -> str:
    try:
    

        #text = pytesseract.image_to_string(image)           
        
        image = Image.open(file_path)
        buffered = io.BytesIO()
        image.save(buffered, format="PNG")
        img_str = base64.b64encode(buffered.getvalue()).decode()
        text = ""

        if len(img_str) > 100000:
            for i in range(0, len(img_str), 100000):
                img_strs = img_str[i:i+100000]
                prompt = f"Extract all the text from the following base64 encoded image string:\n{img_strs}\n\nOnly provide the extracted text without any additional commentary."
                response = llm_model.invoke(prompt)
                print(f"Response for chunk {i//100000 + 1}: {response.content}")
                text += response.content

                if i + 100000 < len(img_str):
                    text += "\n"
                    break
        else:
            prompt = f"Extract all the text from the following base64 encoded image string:\n{img_str}\n\nOnly provide the extracted text without any additional commentary."
            response = llm_model.invoke(prompt)
            text += response.content    
      
        return text
    
    except Exception as e:
        logger.error(f"Error extracting text from image: {e}")
        return ""
    
def extract_tables_from_pdf(file_path: str) -> List[str]:
    try:
        doc = fitz.open(file_path)
        tables = []
        for page in doc:
            blocks = page.get_text("blocks")
            for b in blocks:
                if b[6] == 0:  # Check if block is text
                    text = b[4]
                    if re.search(r'\n', text):  # Simple heuristic for table detection
                        tables.append(text)
        return tables
    except Exception as e:
        logger.error(f"Error extracting tables from PDF: {e}")
        return []
    
def extract_tables_from_docx(file_path: str) -> List[str]:
    try:
        doc = docx2txt.process(file_path)
        tables = re.findall(r'\n(.*?)\n', doc, re.DOTALL)
        return tables
    except Exception as e:
        logger.error(f"Error extracting tables from DOCX: {e}")
        return []
    
def extract_tables_from_html(file_path: str) -> List[str]:
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            html_content = f.read()
        tables = pd.read_html(html_content)
        table_strs = [tabulate(table, headers='keys', tablefmt='grid') for table in tables]
        return table_strs
    except Exception as e:
        logger.error(f"Error extracting tables from HTML: {e}")
        return []
    
    
def process_document(file_path: str, file_type: str) -> str:
    text = ""
    tables = []
    if file_type == "pdf":
        text = extract_text_from_pdf(file_path)
        tables = extract_tables_from_pdf(file_path)
    elif file_type == "docx":
        text = extract_text_from_docx(file_path)
        tables = extract_tables_from_docx(file_path)
    elif file_type == "html":
        text = extract_text_from_html(file_path)
        tables = extract_tables_from_html(file_path)
    elif file_type in ["png", "jpg", "jpeg"]:
        text = extract_text_from_image(file_path)
    else:
        logger.warning(f"Unsupported file type: {file_type}")
    full_content = text + "\n".join(tables)
    return full_content

def embed_and_store(text: str, document_id: str):
    global vector_store
    try:
        chunks = text_splitter.split_text(text)
        if not chunks:
            logger.warning(f"No text chunks to embed for document {document_id}")
            return
        chunk_embeddings = embeddings_model.embed_documents(chunks)
        #Error embedding and storing text: FAISS.__init__() missing 2 required positional arguments: 'docstore' and 'index_to_docstore_id'
        if vector_store is None:
            dimension = len(chunk_embeddings[0])
            index = faiss.IndexFlatL2(dimension)
            vector_store = FAISS(embeddings_model.embed_query, index, docstore=InMemoryDocstore(), index_to_docstore_id={})
        vector_store.add_texts(chunks, metadatas=[{"document_id": document_id}] * len(chunks))    
   
    except Exception as e:
        logger.error(f"Error embedding and storing text: {e}")


# API Endpoints
@app.post("/documents/upload", response_model=DocumentUploadResponse)
async def upload_document(file: UploadFile = File(...)):    
    if file.content_type not in ["application/pdf", "application/vnd.openxmlformats-officedocument.wordprocessingml.document", "text/html", "image/png", "image/jpeg"]:
        raise HTTPException(status_code=400, detail="Unsupported file type")
    file_extension = file.filename.split(".")[-1].lower()
    document_id = str(uuid.uuid4())
    temp_dir = tempfile.gettempdir()
    file_path = os.path.join(temp_dir, f"{document_id}.{file_extension}")
    await save_upload_file(file, file_path)
    text_content = process_document(file_path, file_extension)
    if not text_content.strip():
        raise HTTPException(status_code=400, detail="No extractable content found in the document")
    embed_and_store(text_content, document_id)
    documents_metadata[document_id] = {"filename": file.filename, "content_type": file.content_type}
    return DocumentUploadResponse(document_id=document_id, message="Document processed and indexed successfully")


@app.get("/documents/", response_model=DocumentListResponse)
async def list_documents():
    documents = [DocumentUploadResponse(document_id=doc_id, message=meta["filename"]) for doc_id, meta in documents_metadata.items()]
    return DocumentListResponse(documents=documents)

# Effective RAG responses with proper citations
@app.post("/query", response_model=QueryResponse)
async def query_documents(request: QueryRequest):
    global vector_store
    if vector_store is None or vector_store.index.ntotal == 0:
        raise HTTPException(status_code=400, detail="No documents indexed yet")
    try:
        query_embedding = embeddings_model.embed_query(request.query)
        D, I = vector_store.index.search(np.array([query_embedding]), k=10)
        retrieved_chunks = [vector_store.docstore.search(vector_store.index_to_docstore_id[i]) for i in I[0] if i != -1]


        reranked_chunks = []
        for chunk in retrieved_chunks:
            if chunk:
                prompt = f"Context: {chunk.page_content}\nQuery: {request.query}\nRelevance Score (0-1):"
                score = llm_model.invoke(prompt)
                try:
                    relevance_score = float(re.search(r'(\d+(\.\d+)?)', score.content).group(1))
                except:
                    relevance_score = 0.0
                reranked_chunks.append((chunk, relevance_score))
        reranked_chunks.sort(key=lambda x: x[1], reverse=True)
        top_chunks = [chunk for chunk, score in reranked_chunks[:5]]

        context = "\n".join([chunk.page_content for chunk in top_chunks if chunk])
        prompt = f"Use the following context to answer the query along with the citation of the source chunk or document:\nContext: {context}\nQuery: {request.query}\nAnswer:"
        response = llm_model.invoke(prompt)
        return QueryResponse(results=[response.content])
    except Exception as e:
        logger.error(f"Error processing query: {e}")
        raise HTTPException(status_code=500, detail="Failed to process query")
    

@app.get("/health")
async def health_check():
    return JSONResponse(content={"status": "ok", "documents_indexed": len(documents_metadata)})


# Run the app
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)


    


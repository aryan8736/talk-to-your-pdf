from fastapi import FastAPI, File, UploadFile, HTTPException, Body
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import whisper
import shutil
import os
from typing import List, Dict
from dotenv import load_dotenv
import asyncio
import uuid

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_chroma import Chroma
from langchain.chains import RetrievalQA
import chromadb
import edge_tts

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    print("Warning: OPENAI_API_KEY not found in .env file.")

AUDIO_FILE_DIR = "audio_files"
UPLOADED_FILE_DIR = "uploaded_files"
CHROMA_DB_DIR = "chroma_db"
CHROMA_COLLECTION_NAME = "voice_rag_collection"

os.makedirs(AUDIO_FILE_DIR, exist_ok=True)
os.makedirs(UPLOADED_FILE_DIR, exist_ok=True)
os.makedirs(CHROMA_DB_DIR, exist_ok=True)

try:
    print("Loading Whisper model...")
    whisper_model = whisper.load_model("tiny.en")
    print("Whisper model loaded successfully.")
except Exception as e:
    print(f"Error loading Whisper model: {e}")
    whisper_model = None

embeddings_model = None
if OPENAI_API_KEY:
    try:
        print("Initializing OpenAI Embeddings...")
        embeddings_model = OpenAIEmbeddings(openai_api_key=OPENAI_API_KEY)
        print("OpenAI Embeddings initialized successfully.")
    except Exception as e:
        print(f"Error initializing OpenAI Embeddings: {e}")
else:
    print("Skipping OpenAI Embeddings initialization.")

chroma_client = chromadb.PersistentClient(path=CHROMA_DB_DIR)
vector_store = None
if embeddings_model:
    try:
        print(f"Initializing or getting Chroma collection: {CHROMA_COLLECTION_NAME}")
        vector_store = Chroma(
            client=chroma_client,
            collection_name=CHROMA_COLLECTION_NAME,
            embedding_function=embeddings_model
        )
        print(f"Chroma collection '{CHROMA_COLLECTION_NAME}' ready.")
    except Exception as e:
        print(f"Error initializing ChromaDB: {e}")
else:
    print("Skipping ChromaDB initialization.")

llm = None
if OPENAI_API_KEY:
    try:
        print("Initializing ChatOpenAI LLM...")
        # llm = ChatOpenAI(temperature=0.7, model_name="gpt-3.5-turbo", openai_api_key=OPENAI_API_KEY)
        llm = ChatOpenAI(temperature=0.2, model_name="gpt-4o", openai_api_key=OPENAI_API_KEY)
        print("ChatOpenAI LLM initialized successfully.")
    except Exception as e:
        print(f"Error initializing ChatOpenAI LLM: {e}")
else:
    print("Skipping ChatOpenAI LLM initialization.")

qa_chain = None
if vector_store and llm:
    try:
        print("Initializing RetrievalQA chain...")
        retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 3})
        qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=retriever,
            return_source_documents=True
        )
        print("RetrievalQA chain initialized successfully.")
    except Exception as e:
        print(f"Error initializing RetrievalQA chain: {e}")
else:
    print("Skipping RetrievalQA chain initialization.")

app = FastAPI(
    title="Talk To Your PDF",
    description="A voice-driven assistant for asking questions about uploaded PDF and text documents.",
    version="0.1.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

def get_document_loader(file_path: str, file_extension: str):
    if file_extension == ".pdf": return PyPDFLoader(file_path)
    elif file_extension == ".txt": return TextLoader(file_path)
    else: raise HTTPException(status_code=400, detail=f"Unsupported file type: {file_extension}")

def split_documents_into_chunks(documents: List) -> List:
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    return text_splitter.split_documents(documents)

@app.get("/")
async def root(): return {"message": "Welcome to Talk To Your PDF! Visit /docs for API details."}

@app.post("/speech-to-text/")
async def speech_to_text_endpoint(audio_file: UploadFile = File(...)):
    if not whisper_model: raise HTTPException(status_code=503, detail="Whisper model not loaded.")
    
    temp_input_audio_path = os.path.join(AUDIO_FILE_DIR, f"input_{uuid.uuid4()}.wav")
    try:
        with open(temp_input_audio_path, "wb") as buffer:
            shutil.copyfileobj(audio_file.file, buffer)
        result = whisper_model.transcribe(temp_input_audio_path, fp16=False)
        return {"transcription": result["text"]}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"STT error: {str(e)}")
    finally:
        if os.path.exists(temp_input_audio_path): os.remove(temp_input_audio_path)
        await audio_file.close()

@app.post("/upload-document/")
async def upload_document_and_embed(document_file: UploadFile = File(...)):
    if not embeddings_model or not vector_store:
        raise HTTPException(status_code=503, detail="Backend not fully initialized.")

    file_path = os.path.join(UPLOADED_FILE_DIR, document_file.filename)
    try:
        with open(file_path, "wb") as buffer: shutil.copyfileobj(document_file.file, buffer)
        loader = get_document_loader(file_path, os.path.splitext(file_path)[1].lower())
        documents = loader.load()
        chunks = split_documents_into_chunks(documents)
        if not chunks: return {"filename": document_file.filename, "message": "No chunks created.", "total_chunks_stored": 0}
        for i, chunk in enumerate(chunks):
            chunk.metadata["source_document"] = document_file.filename
            chunk.metadata["chunk_index"] = i
        vector_store.add_documents(chunks)
        return {"filename": document_file.filename, "message": "Document processed and embeddings stored.", "total_chunks_stored": len(chunks)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Doc processing error: {str(e)}")
    finally:
        await document_file.close()


@app.post("/query-text/")
async def query_text_endpoint(payload: Dict = Body(...)):
    query = payload.get("query")
    if not query: raise HTTPException(status_code=400, detail="No query provided.")
    if not qa_chain: raise HTTPException(status_code=503, detail="QA chain not initialized.")
    try:
        response = qa_chain.invoke({"query": query})
        answer = response.get("result", "No answer found.")
        sources_data = [{"content_preview": doc.page_content[:200] + "...", "metadata": doc.metadata} for doc in response.get("source_documents", [])]
        return {"answer": answer, "sources": sources_data}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Query processing error: {str(e)}")

TTS_VOICE = "en-US-AvaMultilingualNeural"

@app.post("/text-to-speech/")
async def text_to_speech_endpoint(payload: Dict = Body(...)):
    text_to_speak = payload.get("text")
    if not text_to_speak:
        raise HTTPException(status_code=400, detail="No text provided.")

    temp_output_audio_path = os.path.join(AUDIO_FILE_DIR, f"output_{uuid.uuid4()}.mp3")
    try:
        communicate = edge_tts.Communicate(text_to_speak, TTS_VOICE)
        await communicate.save(temp_output_audio_path)
        
        return FileResponse(
            path=temp_output_audio_path,
            media_type='audio/mpeg',
            filename=os.path.basename(temp_output_audio_path),
            headers={"Cache-Control": "no-cache, no-store, must-revalidate", "Pragma": "no-cache", "Expires": "0"}
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"TTS error: {str(e)}")

@app.post("/clear-memory/")
async def clear_memory():
    global vector_store
    global qa_chain
    
    if not vector_store:
        raise HTTPException(status_code=503, detail="Vector store not initialized.")
    
    try:
        print(f"Attempting to delete collection: {CHROMA_COLLECTION_NAME}")
        chroma_client.delete_collection(name=CHROMA_COLLECTION_NAME)
        print(f"Collection '{CHROMA_COLLECTION_NAME}' deleted successfully.")
        
        print(f"Recreating collection and vector store: {CHROMA_COLLECTION_NAME}")
        vector_store = Chroma(
            client=chroma_client,
            collection_name=CHROMA_COLLECTION_NAME,
            embedding_function=embeddings_model
        )
        
        # Re-initialize the QA chain with the new, empty retriever
        retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 3})
        qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=retriever,
            return_source_documents=True
        )
        print("Vector store and QA chain re-initialized successfully.")
        
        return {"message": f"Memory (collection '{CHROMA_COLLECTION_NAME}') cleared successfully."}
    except Exception as e:
        print(f"Error clearing memory: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to clear memory: {e}")

if __name__ == "__main__":
    print(f"Starting Uvicorn server on host 0.0.0.0 and port 8001...")
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8001,
        reload=True,
        log_level="info"
    )


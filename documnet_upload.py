from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
import os
import tempfile
import shutil
from langchain.document_loaders import (
    PyPDFLoader, TextLoader, CSVLoader,
    UnstructuredWordDocumentLoader, UnstructuredExcelLoader
)
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import OpenAIEmbeddings
from langchain.vectorstores import Chroma
from langchain.chains import ConversationalRetrievalChain
from langchain.llms import OpenAI
from langchain.memory import ConversationBufferMemory
import uuid

app = FastAPI(title="Document Upload AI Chatbot API")

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Request/Response models
class ChatRequest(BaseModel):
    session_id: str
    question: str

class ChatResponse(BaseModel):
    answer: str
    session_id: str

class UploadResponse(BaseModel):
    message: str
    session_id: str
    chunks_created: int

# Global storage for chat sessions
chat_sessions = {}

class DocumentChatSession:
    def __init__(self, session_id: str):
        self.session_id = session_id
        self.embeddings = OpenAIEmbeddings()
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )
        self.vectorstore = None
        self.chain = None
        self.memory = ConversationBufferMemory(
            memory_key="chat_history",
            return_messages=True
        )
        
    def load_document(self, file_path: str, filename: str):
        """Load document based on file extension"""
        file_extension = os.path.splitext(filename)[1].lower()
        
        loaders = {
            '.pdf': PyPDFLoader,
            '.txt': TextLoader,
            '.csv': CSVLoader,
            '.docx': UnstructuredWordDocumentLoader,
            '.xlsx': UnstructuredExcelLoader
        }
        
        if file_extension not in loaders:
            raise ValueError(f"Unsupported file type: {file_extension}")
            
        loader = loaders[file_extension](file_path)
        return loader.load()
    
    def process_documents(self, documents):
        """Process documents and create/update vectorstore"""
        texts = self.text_splitter.split_documents(documents)
        
        if self.vectorstore is None:
            # Create new vectorstore
            self.vectorstore = Chroma.from_documents(
                texts, 
                self.embeddings,
                persist_directory=f"./chroma_db_{self.session_id}"
            )
        else:
            # Add to existing vectorstore
            self.vectorstore.add_documents(texts)
        
        # Update retrieval chain
        self.chain = ConversationalRetrievalChain.from_llm(
            llm=OpenAI(temperature=0.7),
            retriever=self.vectorstore.as_retriever(search_kwargs={"k": 3}),
            memory=self.memory,
            return_source_documents=True
        )
        
        return len(texts)
    
    def chat(self, question: str):
        """Process chat question"""
        if self.chain is None:
            return "Please upload a document first."
            
        result = self.chain({"question": question})
        return result["answer"]

@app.post("/upload", response_model=UploadResponse)
async def upload_document(
    session_id: str,
    file: UploadFile = File(...)
):
    """Upload and process document"""
    try:
        # Create session if it doesn't exist
        if session_id not in chat_sessions:
            chat_sessions[session_id] = DocumentChatSession(session_id)
        
        session = chat_sessions[session_id]
        
        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix=file.filename) as tmp_file:
            shutil.copyfileobj(file.file, tmp_file)
            tmp_file_path = tmp_file.name
        
        # Load and process document
        documents = session.load_document(tmp_file_path, file.filename)
        chunks_created = session.process_documents(documents)
        
        # Clean up
        os.unlink(tmp_file_path)
        
        return UploadResponse(
            message=f"Successfully processed {file.filename}",
            session_id=session_id,
            chunks_created=chunks_created
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/chat", response_model=ChatResponse)
async def chat_with_documents(request: ChatRequest):
    """Chat with uploaded documents"""
    try:
        if request.session_id not in chat_sessions:
            raise HTTPException(status_code=404, detail="Session not found")
        
        session = chat_sessions[request.session_id]
        answer = session.chat(request.question)
        
        return ChatResponse(
            answer=answer,
            session_id=request.session_id
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/sessions/{session_id}/status")
async def get_session_status(session_id: str):
    """Get session status"""
    if session_id not in chat_sessions:
        return {"exists": False}
    
    session = chat_sessions[session_id]
    return {
        "exists": True,
        "has_documents": session.vectorstore is not None,
        "session_id": session_id
    }

@app.post("/sessions/create")
async def create_session():
    """Create new chat session"""
    session_id = str(uuid.uuid4())
    chat_sessions[session_id] = DocumentChatSession(session_id)
    return {"session_id": session_id}

@app.delete("/sessions/{session_id}")
async def delete_session(session_id: str):
    """Delete chat session"""
    if session_id in chat_sessions:
        # Clean up vectorstore files
        vectorstore_path = f"./chroma_db_{session_id}"
        if os.path.exists(vectorstore_path):
            shutil.rmtree(vectorstore_path)
        
        del chat_sessions[session_id]
        return {"message": "Session deleted"}
    
    raise HTTPException(status_code=404, detail="Session not found")

# Health check endpoint
@app.get("/health")
async def health_check():
    return {"status": "healthy"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
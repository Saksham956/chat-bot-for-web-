from fastapi import FastAPI, File, UploadFile, HTTPException, Form, Request, WebSocket
from fastapi.responses import JSONResponse, HTMLResponse, FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import os
import uuid
import json
from typing import Dict, List, Optional
import asyncio
from datetime import datetime
import shutil

# LangChain imports
from langchain_community.document_loaders import (
    PyPDFLoader, 
    TextLoader, 
    CSVLoader, 
    UnstructuredExcelLoader,
    UnstructuredWordDocumentLoader,
    UnstructuredMarkdownLoader,
    JSONLoader
)
from langchain.text_splitter import RecursiveCharacterTextSplitter
# Use DeepSeek for embeddings instead of OpenAI
try:
    from langchain_openai import OpenAIEmbeddings

    class DeepSeekEmbeddings(OpenAIEmbeddings):
        """Custom embeddings class that uses DeepSeek API key but OpenAI embeddings endpoint"""
        def __init__(self, **kwargs):
            # Use DeepSeek API key but with OpenAI embeddings endpoint
            # Since DeepSeek may not have embeddings endpoint, we use OpenAI's with DeepSeek key
            deepseek_key = os.getenv("DEEPSEEK_API_KEY")
            if not deepseek_key:
                print("⚠️ DEEPSEEK_API_KEY not found, falling back to simple text storage")
                raise ValueError("DeepSeek API key required")

            # Note: Using OpenAI embeddings endpoint with DeepSeek key
            # If this fails, we'll fall back to simple text storage
            super().__init__(
                api_key=deepseek_key,
                model="text-embedding-ada-002",
                **kwargs
            )

    print("✅ DeepSeek embeddings class available")

except ImportError:
    print("⚠️ OpenAI embeddings not available, using simple text storage only")
    DeepSeekEmbeddings = None
# Try to import the new Chroma, fallback to old one if needed
try:
    from langchain_chroma import Chroma
    print("✅ Using new langchain_chroma package")
except ImportError:
    try:
        from langchain_community.vectorstores import Chroma
        print("⚠️ Using deprecated langchain_community.vectorstores.Chroma")
    except ImportError:
        from langchain.vectorstores import Chroma
        print("⚠️ Using legacy langchain.vectorstores.Chroma")
from langchain_openai import ChatOpenAI 
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain.callbacks.streaming_aiter import AsyncIteratorCallbackHandler

# Tavily for web search
try:
    from tavily import TavilyClient
    TAVILY_AVAILABLE = True
except ImportError:
    TAVILY_AVAILABLE = False
    print(" Tavily not installed. Web search will not be available.")

# Environment variables
from dotenv import load_dotenv
load_dotenv()
from langchain.schema import HumanMessage
from pydantic import BaseModel

# Initialize FastAPI app
app = FastAPI(title="AI Chatbot with Document Processing", version="1.0.0")

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Replace with specific domains in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Pydantic models for chat
class ChatRequest(BaseModel):
    message: str
    include_search: Optional[bool] = False
    session_id: Optional[str] = "default"

class ChatResponse(BaseModel):
    response: str
    search_results: Optional[List[dict]] = None

# Session-isolated conversation storage
conversations = {}

class ChatSession:
    """Isolated chat session with its own conversation history"""
    def __init__(self, session_id: str):
        self.session_id = session_id
        self.messages = []
        self.created_at = datetime.now()
        self.last_activity = datetime.now()

    def add_message(self, role: str, content: str):
        """Add a message to this session's history"""
        message = {
            "role": role,
            "content": content,
            "timestamp": datetime.now().isoformat()
        }
        self.messages.append(message)
        self.last_activity = datetime.now()
        return message

    def get_conversation_context(self, max_messages: int = 10):
        """Get recent conversation context for this session only"""
        recent_messages = self.messages[-max_messages:] if len(self.messages) > max_messages else self.messages

        if not recent_messages:
            return ""

        context_parts = []
        for msg in recent_messages:
            role = "Human" if msg["role"] == "user" else "Assistant"
            context_parts.append(f"{role}: {msg['content']}")

        return "\n".join(context_parts)

    def clear_history(self):
        """Clear all conversation history for this session"""
        self.messages = []
        self.last_activity = datetime.now()

    def get_message_count(self):
        """Get total number of messages in this session"""
        return len(self.messages)

def get_or_create_session(session_id: str) -> ChatSession:
    """Get existing session or create new one with proper isolation"""
    if not session_id or session_id == "default":
        # Generate a new unique session ID if none provided or default used
        session_id = f"chat_{int(datetime.now().timestamp() * 1000)}_{uuid.uuid4().hex[:8]}"

    if session_id not in conversations:
        conversations[session_id] = ChatSession(session_id)
        print(f"🆕 Created new isolated chat session: {session_id}")

    return conversations[session_id]

# Mount static files
app.mount("/static_front", StaticFiles(directory="static_front"), name="static_front")

# Create necessary directories
os.makedirs("uploads", exist_ok=True)
os.makedirs("vectorstores", exist_ok=True)

# Configuration for API timeouts
DEEPSEEK_TIMEOUT = int(os.getenv("DEEPSEEK_TIMEOUT", "60"))  # Default 60 seconds
DEEPSEEK_RETRY_TIMEOUT = int(os.getenv("DEEPSEEK_RETRY_TIMEOUT", "90"))  # Default 90 seconds for retries
DEEPSEEK_MAX_RETRIES = int(os.getenv("DEEPSEEK_MAX_RETRIES", "3"))  # Default 3 retries

# Store document metadata
documents_db = {}

# Session-based document storage (inspired by documnet_upload.py)
document_sessions = {}

class DocumentSession:
    def __init__(self, session_id: str):
        self.session_id = session_id
        # Use DeepSeek embeddings instead of OpenAI
        try:
            self.embeddings = DeepSeekEmbeddings() if DeepSeekEmbeddings else None
        except Exception as e:
            print(f"⚠️ Failed to initialize DeepSeek embeddings: {e}")
            self.embeddings = None
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )
        self.documents = []
        self.vectorstore = None
        self.created_at = datetime.now()

    def add_document(self, document_id: str, filename: str, file_path: str):
        """Add a document to this session"""
        try:
            # Load document based on file extension
            file_extension = os.path.splitext(filename)[1].lower()

            if file_extension not in DOCUMENT_LOADERS:
                raise ValueError(f"Unsupported file type: {file_extension}")

            loader = DOCUMENT_LOADERS[file_extension](file_path)
            documents = loader.load()

            # Split documents into chunks
            texts = self.text_splitter.split_documents(documents)

            # Create or update vectorstore
            if self.vectorstore is None:
                self.vectorstore = Chroma.from_documents(
                    texts,
                    self.embeddings,
                    persist_directory=f"vectorstores/session_{self.session_id}"
                )
            else:
                self.vectorstore.add_documents(texts)

            # Store document info
            doc_info = {
                "id": document_id,
                "filename": filename,
                "chunks": len(texts),
                "added_at": datetime.now().isoformat()
            }
            self.documents.append(doc_info)

            return len(texts)

        except Exception as e:
            raise Exception(f"Error processing document: {str(e)}")

    def search_documents(self, query: str, k: int = 3):
        """Search through documents in this session"""
        if not self.vectorstore:
            return []

        try:
            docs = self.vectorstore.similarity_search(query, k=k)
            results = []

            for doc in docs:
                results.append({
                    "content": doc.page_content,
                    "metadata": doc.metadata
                })

            return results
        except Exception as e:
            print(f"❌ Error searching documents: {str(e)}")
            return []

# Initialize Tavily client for web search
tavily_client = None
tavily_error_count = 0
tavily_disabled_until = None

if TAVILY_AVAILABLE:
    tavily_api_key = os.getenv("TAVILY_API_KEY")
    if tavily_api_key:
        try:
            tavily_client = TavilyClient(api_key=tavily_api_key)
            print("✅ Tavily client initialized successfully")
        except Exception as e:
            print(f"❌ Error initializing Tavily client: {e}")
            tavily_client = None
    else:
        print("⚠️ TAVILY_API_KEY not found in environment variables")

# Configure API keys - Use DeepSeek instead of OpenAI
DEEPSEEK_API_KEY = os.environ.get("DEEPSEEK_API_KEY")
if DEEPSEEK_API_KEY:
    print("✅ DeepSeek API key configured")
    # Set as OpenAI key for compatibility with some libraries
    os.environ["OPENAI_API_KEY"] = DEEPSEEK_API_KEY
else:
    print("⚠️ DEEPSEEK_API_KEY not found - some features may not work")

# Document loader mapping
DOCUMENT_LOADERS = {
    ".pdf": lambda path: PyPDFLoader(path),
    ".txt": lambda path: TextLoader(path),
    ".csv": lambda path: CSVLoader(path),
    ".xlsx": lambda path: UnstructuredExcelLoader(path, mode="elements"),
    ".xls": lambda path: UnstructuredExcelLoader(path, mode="elements"),
    ".docx": lambda path: UnstructuredWordDocumentLoader(path),
    ".doc": lambda path: UnstructuredWordDocumentLoader(path),
    ".md": lambda path: UnstructuredMarkdownLoader(path),
    ".json": lambda path: JSONLoader(file_path=path, jq_schema='.', text_content=False)
}

# Routes
@app.get("/")
async def root():
    return FileResponse("static_front/chat.html")

@app.post("/chat")
async def chat_endpoint(request: ChatRequest):
    """Main chat endpoint with optional web search"""
    print(f"📩 Received message: '{request.message}' for session: {request.session_id}")

    if not request.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty")

    try:
        # Get or create isolated session
        session = get_or_create_session(request.session_id)

        print(f"📩 Received message: '{request.message}' for session: {session.session_id}")

        # Add user message to this session's isolated history
        session.add_message("user", request.message)

        search_results = None

        # Perform web search if requested
        if request.include_search and tavily_client:
            print(f"🔍 Performing web search for: '{request.message}'")
            search_results = await search_web(request.message)

        # Check if we have documents for RAG
        document_context = ""

        # Check both global documents_db and session-based documents
        if documents_db or (request.session_id in document_sessions and document_sessions[request.session_id].documents):
            if documents_db:
                print(f"📚 Found {len(documents_db)} global documents available for analysis")
            if request.session_id in document_sessions:
                session_docs = len(document_sessions[request.session_id].documents)
                print(f"📂 Found {session_docs} session documents available for analysis")

            try:
                # Check if user wants comprehensive analysis
                analysis_keywords = ['analyze', 'grammar', 'check', 'review', 'examine', 'full content', 'entire document', 'complete analysis']
                wants_full_analysis = any(keyword in request.message.lower() for keyword in analysis_keywords)

                if wants_full_analysis:
                    # Get full document content for comprehensive analysis
                    print("🔍 User wants comprehensive analysis - retrieving full document content")
                    doc_results = await get_full_document_content(request.session_id, max_chars=6000)
                    if doc_results:
                        document_context = f"\n\nFull document content for analysis:\n{doc_results}\n"
                        print(f"📖 Retrieved full document content: {len(doc_results)} characters")
                    else:
                        print("📄 No document content available for full analysis")
                else:
                    # Get relevant document content using RAG with session support
                    doc_results = await get_relevant_document_content(request.message, request.session_id)
                    if doc_results:
                        document_context = f"\n\nRelevant document content:\n{doc_results}\n"
                        print(f"📖 Retrieved relevant document context: {len(doc_results)} characters")
                    else:
                        print("📄 No relevant document content found for this query")
            except Exception as e:
                print(f"❌ Error retrieving document content: {str(e)}")

        # Prepare web search context
        search_context = ""
        if search_results:
            search_context = "\n\nCurrent web search results:\n"
            for i, result in enumerate(search_results[:3]):  # Use top 3 results
                search_context += f"{i+1}. {result['title']}\n{result['content'][:300]}...\n\n"

        # Get conversation history for this session only (excluding current message)
        conversation_context = ""
        if session.get_message_count() > 1:
            # Get context excluding the current message we just added
            all_messages = session.messages[:-1]  # Exclude current message
            recent_messages = all_messages[-6:] if len(all_messages) > 6 else all_messages
            for msg in recent_messages:
                role = "Human" if msg["role"] == "user" else "Assistant"
                conversation_context += f"{role}: {msg['content']}\n"

        # Create comprehensive prompt with all available context
        context_parts = []
        if conversation_context:
            context_parts.append(f"Previous conversation:\n{conversation_context}")
        if document_context:
            context_parts.append(f"Uploaded documents content:\n{document_context}")
        if search_context:
            context_parts.append(f"Web search results:\n{search_context}")

        if context_parts:
            full_context = "\n\n".join(context_parts)

            # Enhanced prompt for document analysis
            if document_context:
                # Check if user wants grammar checking
                if any(word in request.message.lower() for word in ['grammar', 'grammatical', 'spelling', 'errors', 'mistakes', 'check']):
                    prompt = f"""You are an expert grammar and language checker with access to the user's uploaded document content. Your task is to identify and correct grammar, spelling, and language errors.

{full_context}

User request: {request.message}

Instructions:
- Carefully read through the entire document content
- Identify grammar errors, spelling mistakes, punctuation issues, and language problems
- Provide specific corrections with explanations
- Point out sentence structure issues, word choice problems, and clarity improvements
- List errors in a clear, organized format
- Suggest improvements for better readability
- Reference specific lines or sections where errors occur

Please provide a comprehensive grammar and language analysis of the uploaded document."""
                else:
                    prompt = f"""You are a helpful AI assistant with access to the user's uploaded documents. You can analyze, summarize, and answer questions about the document content.

{full_context}

User question: {request.message}

Instructions:
- Analyze the uploaded document content carefully
- Provide specific insights based on the actual data/content
- If the user asks about data analysis, provide statistics, trends, or patterns you can identify
- For CSV files, analyze the data structure, key metrics, and insights
- For text documents, summarize key points and themes
- Always mention that you're analyzing their uploaded document(s)
- Be specific and reference actual content from the documents
- You have access to the full document content, so provide comprehensive analysis

Please provide a detailed response based on the document analysis."""
            else:
                prompt = f"""You are a helpful AI assistant with access to web search results and conversation context.

FORMATTING GUIDELINES:
- Structure your response in clear, well-organized paragraphs
- Use line breaks between different topics or sections
- Start new paragraphs for different points or ideas
- Use bullet points or numbered lists when listing items
- Make your responses easy to read and visually appealing
- Avoid long, single-paragraph responses

{full_context}

User question: {request.message}

Please provide a well-structured, helpful response using the available information."""
        else:
            prompt = f"""You are a helpful AI assistant.

FORMATTING GUIDELINES:
- Structure your response in clear, well-organized paragraphs
- Use line breaks between different topics or sections
- Start new paragraphs for different points or ideas
- Use bullet points or numbered lists when listing items
- Make your responses easy to read and visually appealing
- Avoid long, single-paragraph responses

Previous conversation:
{conversation_context}

User question: {request.message}

Please provide a well-structured, helpful response."""

        # Generate AI response using DeepSeek with timeout
        print("🤖 Calling DeepSeek API for response generation...")
        print(f"📝 Prompt length: {len(prompt)} characters")

        # Check DeepSeek API key
        deepseek_key = os.getenv("DEEPSEEK_API_KEY")
        if not deepseek_key:
            raise Exception("DEEPSEEK_API_KEY not found in environment variables")
        if deepseek_key.startswith("your-") or len(deepseek_key) < 10:
            raise Exception("DEEPSEEK_API_KEY appears to be invalid or placeholder")

        print(f"🔑 DeepSeek API key found: {deepseek_key[:8]}...")

        # Validate prompt length (DeepSeek has token limits)
        if len(prompt) > 12000:  # Rough character limit
            print("⚠️ Prompt too long, truncating...")
            prompt = prompt[:12000] + "\n\n[Content truncated for processing...]"

        llm_instance = ChatOpenAI(
            model='deepseek-chat',
            temperature=0.3,  # Lower temperature for faster responses
            max_tokens=1000,  # Limit response length
            timeout=60,  # Increased timeout to 60 seconds
            base_url="https://api.deepseek.com",
            api_key=deepseek_key,
            max_retries=3  # Increased retry logic
        )

        # Add timeout to the API call with increased timeout
        try:
            print("🔄 Sending request to DeepSeek API...")
            response = await asyncio.wait_for(
                asyncio.get_event_loop().run_in_executor(None, llm_instance.invoke, prompt),
                timeout=60.0  # Increased timeout to 60 seconds
            )
            ai_response = response.content
            print(f"✅ DeepSeek API call successful, response length: {len(ai_response)}")
        except asyncio.TimeoutError:
            print("❌ DeepSeek API timeout - trying with shorter prompt and longer timeout")
            # Try with a shorter prompt if timeout occurs
            if len(prompt) > 4000:
                short_prompt = prompt[:4000] + "\n\n[Prompt shortened due to timeout. Please provide a brief response.]"
                try:
                    # Create a new instance with even longer timeout for retry
                    retry_llm = ChatOpenAI(
                        model='deepseek-chat',
                        temperature=0.3,
                        max_tokens=800,  # Shorter response for retry
                        timeout=90,  # Even longer timeout for retry
                        base_url="https://api.deepseek.com",
                        api_key=deepseek_key,
                        max_retries=1
                    )
                    response = await asyncio.wait_for(
                        asyncio.get_event_loop().run_in_executor(None, retry_llm.invoke, short_prompt),
                        timeout=90.0  # 90 second timeout for retry
                    )
                    ai_response = response.content
                    print("✅ DeepSeek API call successful with shortened prompt and extended timeout")
                except Exception as retry_error:
                    print(f"❌ Retry also failed: {str(retry_error)}")
                    raise Exception("DeepSeek API is experiencing delays. Please try a shorter question or try again later.")
            else:
                # Try one more time with extended timeout for short prompts
                try:
                    retry_llm = ChatOpenAI(
                        model='deepseek-chat',
                        temperature=0.3,
                        max_tokens=800,
                        timeout=90,
                        base_url="https://api.deepseek.com",
                        api_key=deepseek_key,
                        max_retries=1
                    )
                    response = await asyncio.wait_for(
                        asyncio.get_event_loop().run_in_executor(None, retry_llm.invoke, prompt),
                        timeout=90.0
                    )
                    ai_response = response.content
                    print("✅ DeepSeek API call successful with extended timeout")
                except Exception as retry_error:
                    print(f"❌ Extended timeout retry failed: {str(retry_error)}")
                    raise Exception("DeepSeek API is experiencing delays. Please try again in a few moments.")
        except Exception as api_error:
            print(f"❌ DeepSeek API error: {str(api_error)}")
            print(f"❌ API Error type: {type(api_error).__name__}")
            # Provide more helpful error messages
            if "timeout" in str(api_error).lower():
                raise Exception("The AI service is taking too long to respond. Please try a shorter question.")
            elif "401" in str(api_error) or "unauthorized" in str(api_error).lower():
                raise Exception("API authentication failed. Please check your DeepSeek API key.")
            elif "429" in str(api_error) or "rate limit" in str(api_error).lower():
                raise Exception("API rate limit exceeded. Please wait a moment and try again.")
            else:
                raise Exception(f"AI service error: {str(api_error)}")
        print(f"✅ DeepSeek API response received: {len(ai_response)} characters")

        # Add AI response to session's conversation history
        session.add_message("assistant", ai_response)

        print(f"✅ Generated response: {ai_response[:100]}...")

        return ChatResponse(
            response=ai_response,
            search_results=search_results
        )

    except Exception as e:
        print(f"❌ Chat endpoint error: {str(e)}")
        print(f"❌ Error type: {type(e).__name__}")
        import traceback
        print(f"❌ Traceback: {traceback.format_exc()}")

        # Return a user-friendly error response instead of raising HTTP exception
        return ChatResponse(
            response=f"I apologize, but I encountered an error while processing your request. The error was: {str(e)}. Please try again or rephrase your question.",
            search_results=[]
        )

@app.get("/chat-stream")
async def chat_stream_get(message: str, session_id: str = "default", include_search: bool = False):
    """Streaming chat endpoint (GET version for EventSource)"""
    print(f"📩 Received streaming GET request: '{message}' for session: {session_id}")

    async def generate_stream():
        try:
            # Get or create isolated session
            session = get_or_create_session(session_id)

            # Add user message to session's conversation history
            session.add_message("user", message)

            search_results = None

            # Perform web search if requested
            if include_search and tavily_client:
                print(f"🔍 Performing web search for streaming: '{message}'")
                search_results = await search_web(message)

            # Prepare context for AI
            context = ""
            if search_results:
                context = "\n\nCurrent web search results:\n"
                for i, result in enumerate(search_results[:3]):  # Use top 3 results
                    context += f"{i+1}. {result['title']}\n{result['content'][:300]}...\n\n"

            # Get conversation history for context from session
            conversation_context = session.get_conversation_context(max_messages=6)

            # Create prompt with context
            if context:
                prompt = f"""You are a helpful AI assistant with access to current web search results.

FORMATTING GUIDELINES:
- Structure your response in clear, well-organized paragraphs
- Use line breaks between different topics or sections
- Start new paragraphs for different points or ideas
- Use bullet points or numbered lists when listing items
- Make your responses easy to read and visually appealing
- Avoid long, single-paragraph responses

Previous conversation:
{conversation_context}

Current web search results:
{context}

User question: {message}

Please provide a well-structured, helpful response using the search results and conversation context."""
            else:
                prompt = f"""You are a helpful AI assistant.

FORMATTING GUIDELINES:
- Structure your response in clear, well-organized paragraphs
- Use line breaks between different topics or sections
- Start new paragraphs for different points or ideas
- Use bullet points or numbered lists when listing items
- Make your responses easy to read and visually appealing
- Avoid long, single-paragraph responses

Previous conversation:
{conversation_context}

User question: {message}

Please provide a well-structured, helpful response."""

            # Create callback handler for streaming
            callback = AsyncIteratorCallbackHandler()

            # Create streaming LLM with DeepSeek (optimized)
            print("🤖 Calling DeepSeek API for streaming response...")
            streaming_llm = ChatOpenAI(
                model='deepseek-chat',
                streaming=True,
                callbacks=[callback],
                temperature=0.3,  # Lower temperature for faster responses
                max_tokens=800,   # Limit response length for speed
                timeout=60,       # Increased timeout to 60 seconds for streaming
                base_url="https://api.deepseek.com",
                api_key=os.getenv("DEEPSEEK_API_KEY")
            )

            # Start the LLM task with increased timeout
            task = asyncio.create_task(
                asyncio.wait_for(streaming_llm.ainvoke(prompt), timeout=60.0)  # Increased to 60 seconds
            )

            full_response = ""
            async for token in callback.aiter():
                full_response += token
                yield f"data: {token}\n\n"

            # Wait for the task to complete
            await task

            # Add AI response to session's conversation history
            session.add_message("assistant", full_response)

            print(f"✅ DeepSeek streaming completed: {len(full_response)} characters")
            yield "data: [DONE]\n\n"

        except Exception as e:
            print(f"❌ Streaming error: {str(e)}")
            yield f"data: Error: {str(e)}\n\n"
            yield "data: [DONE]\n\n"

    return StreamingResponse(generate_stream(), media_type="text/event-stream")

@app.post("/clear-history")
async def clear_history(request: dict):
    """Clear conversation history for a session"""
    session_id = request.get("session_id", "default")
    if session_id in conversations:
        # Properly call the clear_history method on the ChatSession object
        conversations[session_id].clear_history()
        print(f"🧹 Cleared conversation history for session: {session_id}")
    return {"status": "success", "message": f"History cleared for session {session_id}"}

@app.get("/health/search")
async def search_health():
    """Check web search service health"""
    global tavily_error_count, tavily_disabled_until

    status = {
        "tavily_available": tavily_client is not None,
        "error_count": tavily_error_count,
        "disabled_until": tavily_disabled_until.isoformat() if tavily_disabled_until else None,
        "status": "healthy"
    }

    if not tavily_client:
        status["status"] = "unavailable"
        status["message"] = "Tavily client not initialized"
    elif tavily_disabled_until:
        from datetime import datetime
        if datetime.now() < tavily_disabled_until:
            status["status"] = "temporarily_disabled"
            status["message"] = "Temporarily disabled due to repeated errors"
        else:
            status["status"] = "healthy"
            status["message"] = "Service recovered"
    elif tavily_error_count > 0:
        status["status"] = "degraded"
        status["message"] = f"Recent errors: {tavily_error_count}"
    else:
        status["message"] = "All systems operational"

    return status

@app.post("/upload-document")
async def upload_document(document: UploadFile = File(...)):
    """Upload and process document with session support"""
    # Use default session for now (can be enhanced later)
    session_id = "default"

    print(f"📤 Uploading document: {document.filename} to session: {session_id}")

    # Generate a unique ID for the document
    document_id = str(uuid.uuid4())
    
    # Get file extension
    file_extension = os.path.splitext(document.filename)[1].lower()
    
    # Check if file type is supported
    if file_extension not in DOCUMENT_LOADERS:
        raise HTTPException(status_code=400, detail=f"Unsupported file type: {file_extension}")
    
    # Save the uploaded file
    file_path = f"uploads/{document_id}{file_extension}"
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(document.file, buffer)
    
    # Process the document
    try:
        # Load and process the document
        vector_store_path = f"vectorstores/{document_id}"
        
        # Create document loader
        loader = DOCUMENT_LOADERS[file_extension](file_path)
        
        # Load documents
        documents = loader.load()
        
        # Split documents
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
        splits = text_splitter.split_documents(documents)
        
        # Create embeddings with DeepSeek fallback
        try:
            # Try DeepSeek embeddings first
            if DeepSeekEmbeddings:
                embedding = DeepSeekEmbeddings()
                vectorstore = Chroma.from_documents(
                    documents=splits,
                    embedding=embedding,
                    persist_directory=vector_store_path
                )
                vectorstore.persist()
                print("✅ Using DeepSeek embeddings")
            else:
                raise Exception("DeepSeek embeddings not available")
        except Exception as deepseek_error:
            print(f"⚠️ DeepSeek embeddings failed: {str(deepseek_error)}")
            print("🔄 Falling back to simple text storage...")

            # Fallback: Store document content as simple text for basic search
            vectorstore = None

            # Store document content in a simple format for text-based search
            simple_doc_content = "\n\n".join([doc.page_content for doc in splits])

            # Save to a simple text file for fallback search
            simple_storage_path = f"{vector_store_path}_simple.txt"
            with open(simple_storage_path, 'w', encoding='utf-8') as f:
                f.write(simple_doc_content)

            print("✅ Using simple text storage (no embeddings)")
        
        # Get file size
        file_size = os.path.getsize(file_path)
        
        # Store document metadata
        documents_db[document_id] = {
            "id": document_id,
            "filename": document.filename,
            "filetype": document.content_type,
            "filesize": file_size,
            "upload_date": datetime.now().isoformat(),
            "vector_store_path": vector_store_path,
            "num_chunks": len(splits)
        }
        
        # Add to session-based storage
        if session_id not in document_sessions:
            document_sessions[session_id] = DocumentSession(session_id)

        # Update session's vectorstore with the new document
        session = document_sessions[session_id]
        if session.vectorstore is None:
            session.vectorstore = vectorstore
        else:
            # Add documents to existing vectorstore
            session.vectorstore.add_documents(splits)

        # Add document info to session
        doc_info = {
            "id": document_id,
            "filename": document.filename,
            "chunks": len(splits),
            "added_at": datetime.now().isoformat()
        }
        session.documents.append(doc_info)

        print(f"📚 Added document to session {session_id}: {document.filename} ({len(splits)} chunks)")

        return {
            "document_id": document_id,
            "filename": document.filename,
            "filetype": document.content_type,
            "filesize": file_size,
            "chunks_created": len(splits),
            "session_id": session_id,
            "message": f"Document processed successfully. Created {len(splits)} chunks."
        }
    
    except Exception as e:
        print(f"❌ Error processing document {document.filename}: {str(e)}")
        print(f"❌ Error type: {type(e).__name__}")
        import traceback
        print(f"❌ Traceback: {traceback.format_exc()}")

        # Clean up on error
        if 'file_path' in locals() and os.path.exists(file_path):
            os.remove(file_path)

        raise HTTPException(status_code=500, detail=f"Error processing document: {str(e)}")

@app.delete("/delete-document/{document_id}")
async def delete_document(document_id: str):
    if document_id not in documents_db:
        raise HTTPException(status_code=404, detail="Document not found")
    
    # Get document info
    doc_info = documents_db[document_id]
    
    # Delete the file
    file_path = f"uploads/{document_id}{os.path.splitext(doc_info['filename'])[1]}"
    if os.path.exists(file_path):
        os.remove(file_path)
    
    # Delete the vector store
    vector_store_path = doc_info["vector_store_path"]
    if os.path.exists(vector_store_path):
        shutil.rmtree(vector_store_path)
    
    # Remove from database
    del documents_db[document_id]
    
    return {"message": "Document deleted successfully"}

@app.get("/documents")
async def get_documents():
    return {"documents": list(documents_db.values())}

@app.get("/test-document-content/{session_id}")
async def test_document_content(session_id: str = "default"):
    """Test endpoint to check if document content is accessible"""
    try:
        # Test full document content retrieval
        content = await get_full_document_content(session_id)

        return {
            "session_id": session_id,
            "has_content": len(content) > 0,
            "content_length": len(content),
            "content_preview": content[:500] + "..." if len(content) > 500 else content,
            "documents_db_count": len(documents_db),
            "session_docs_count": len(document_sessions[session_id].documents) if session_id in document_sessions else 0
        }
    except Exception as e:
        return {
            "error": str(e),
            "session_id": session_id,
            "documents_db_count": len(documents_db)
        }

@app.get("/sessions/{session_id}/status")
async def get_session_status(session_id: str):
    """Get document session status"""
    if session_id not in document_sessions:
        return {
            "exists": False,
            "session_id": session_id,
            "has_documents": False,
            "document_count": 0
        }

    session = document_sessions[session_id]
    return {
        "exists": True,
        "session_id": session_id,
        "has_documents": len(session.documents) > 0,
        "document_count": len(session.documents),
        "documents": session.documents,
        "created_at": session.created_at.isoformat()
    }

@app.get("/sessions/{session_id}/documents")
async def get_session_documents(session_id: str):
    """Get documents in a specific session"""
    if session_id not in document_sessions:
        raise HTTPException(status_code=404, detail="Session not found")

    session = document_sessions[session_id]
    return {
        "session_id": session_id,
        "documents": session.documents,
        "total_documents": len(session.documents)
    }

@app.post("/analyze-document")
async def analyze_document(request: dict):
    """Dedicated endpoint for document analysis"""
    query = request.get("query", "Analyze this document")
    session_id = request.get("session_id", "default")

    try:
        # Get document content
        doc_results = await get_relevant_document_content(query, session_id, max_chars=4000)

        if not doc_results:
            return {
                "error": "No documents found for analysis",
                "suggestion": "Please upload a document first"
            }

        # Create analysis prompt
        analysis_prompt = f"""You are a data analyst and document expert. Analyze the following document content and provide detailed insights.

Document Content:
{doc_results}

Analysis Query: {query}

Please provide:
1. Document Summary: Key points and main themes
2. Data Analysis: If it's a CSV/data file, provide statistics and insights
3. Key Findings: Important information or patterns
4. Recommendations: Actionable insights based on the content

Be specific and reference actual data/content from the document."""

        # Call DeepSeek API for analysis
        print("🤖 Calling DeepSeek API for document analysis...")
        llm_instance = ChatOpenAI(
            model='deepseek-chat',
            temperature=0.2,  # Lower temperature for more focused analysis
            max_tokens=1500,  # More tokens for detailed analysis
            timeout=90,  # Increased timeout for document analysis
            base_url="https://api.deepseek.com",
            api_key=os.getenv("DEEPSEEK_API_KEY"),
            max_retries=2  # Add retry logic
        )

        response = await asyncio.wait_for(
            asyncio.get_event_loop().run_in_executor(None, llm_instance.invoke, analysis_prompt),
            timeout=90.0  # Increased timeout to 90 seconds for document analysis
        )

        analysis_result = response.content
        print(f"✅ Document analysis completed: {len(analysis_result)} characters")

        return {
            "analysis": analysis_result,
            "document_length": len(doc_results),
            "session_id": session_id
        }

    except Exception as e:
        print(f"❌ Document analysis error: {str(e)}")
        return {
            "error": f"Analysis failed: {str(e)}",
            "suggestion": "Please try again or check if documents are properly uploaded"
        }





async def search_web(query: str, max_results: int = 5) -> List[dict]:
    """Perform web search using Tavily with improved error handling"""
    global tavily_error_count, tavily_disabled_until

    if not tavily_client:
        print("❌ Tavily client not available")
        return []

    # Check if Tavily is temporarily disabled due to repeated errors
    if tavily_disabled_until:
        from datetime import datetime
        if datetime.now() < tavily_disabled_until:
            print("⏰ Tavily temporarily disabled due to repeated errors. Skipping search.")
            return []
        else:
            # Re-enable Tavily
            tavily_disabled_until = None
            tavily_error_count = 0
            print("🔄 Re-enabling Tavily search after cooldown period")

    try:
        print(f"🔍 Performing web search for: '{query}'")

        # Add timeout and retry logic
        import asyncio
        from functools import partial

        # Wrap the synchronous tavily call in an async function with timeout
        loop = asyncio.get_event_loop()
        search_func = partial(
            tavily_client.search,
            query=query,
            max_results=max_results,
            include_answer=True,
            include_domains=None,
            exclude_domains=None
        )

        # Execute with timeout (10 seconds)
        search_response = await asyncio.wait_for(
            loop.run_in_executor(None, search_func),
            timeout=10.0
        )

        print(f"✅ Tavily search completed: {type(search_response)}")

        # Format search results
        results = []
        if 'results' in search_response:
            print(f"📊 Found {len(search_response['results'])} search results")
            for i, result in enumerate(search_response['results']):
                formatted_result = {
                    'title': result.get('title', ''),
                    'url': result.get('url', ''),
                    'content': result.get('content', ''),
                    'score': result.get('score', 0)
                }
                results.append(formatted_result)
                print(f"  Result {i+1}: {formatted_result['title'][:50]}...")
        else:
            print("❌ No 'results' key in search response")

        return results

    except asyncio.TimeoutError:
        print("❌ Web search timeout: Tavily API took too long to respond")
        tavily_error_count += 1
        _handle_tavily_error()
        return []
    except Exception as e:
        error_msg = str(e)
        tavily_error_count += 1

        if "502" in error_msg or "Bad Gateway" in error_msg:
            print("❌ Web search error: Tavily API is temporarily unavailable (502 Bad Gateway)")
        elif "503" in error_msg or "Service Unavailable" in error_msg:
            print("❌ Web search error: Tavily API service is temporarily unavailable")
        elif "timeout" in error_msg.lower():
            print("❌ Web search error: Request timeout - Tavily API is slow to respond")
        else:
            print(f"❌ Web search error: {error_msg}")

        _handle_tavily_error()
        return []

def _handle_tavily_error():
    """Handle Tavily errors and implement temporary disable logic"""
    global tavily_error_count, tavily_disabled_until

    if tavily_error_count >= 3:
        from datetime import datetime, timedelta
        tavily_disabled_until = datetime.now() + timedelta(minutes=5)
        print(f"🚫 Disabling Tavily for 5 minutes due to {tavily_error_count} consecutive errors")
        print("💡 Tip: Check your internet connection and Tavily API status")

async def get_relevant_document_content(query: str, session_id: str = "default", max_chars: int = 4000) -> str:
    """Get relevant content from uploaded documents using RAG with session support"""

    # Try session-based approach first
    if session_id in document_sessions:
        session = document_sessions[session_id]
        try:
            results = session.search_documents(query, k=5)
            if results:
                all_relevant_content = []
                for result in results:
                    content = result["content"][:500]  # Limit each chunk
                    metadata = result.get("metadata", {})
                    source = metadata.get("source", "Unknown document")
                    source_info = f"[From: {source}]"
                    all_relevant_content.append(f"{source_info}\n{content}")

                # Combine and limit total content
                combined_content = "\n\n".join(all_relevant_content)
                if len(combined_content) > max_chars:
                    combined_content = combined_content[:max_chars] + "..."

                return combined_content
        except Exception as e:
            print(f"❌ Error retrieving session document content: {str(e)}")

    # Fallback to old approach for backward compatibility
    if not documents_db:
        return ""

    try:
        # Combine content from all documents
        all_relevant_content = []

        for doc_info in documents_db.values():
            vector_store_path = doc_info["vector_store_path"]
            filename = doc_info["filename"]

            # Try vector store first with DeepSeek embeddings
            try:
                if DeepSeekEmbeddings:
                    embedding = DeepSeekEmbeddings()
                    vectorstore = Chroma(
                        persist_directory=vector_store_path,
                        embedding_function=embedding
                    )
                else:
                    raise Exception("DeepSeek embeddings not available")

                # Search for relevant content
                docs = vectorstore.similarity_search(query, k=3)

                for doc in docs:
                    content = doc.page_content[:500]  # Limit each chunk
                    source_info = f"[From: {filename}]"
                    all_relevant_content.append(f"{source_info}\n{content}")

            except Exception as vector_error:
                print(f"⚠️ Vector search failed for {filename}, trying simple text search...")

                # Fallback to simple text search
                simple_storage_path = f"{vector_store_path}_simple.txt"
                if os.path.exists(simple_storage_path):
                    try:
                        with open(simple_storage_path, 'r', encoding='utf-8') as f:
                            content = f.read()

                        # For analysis queries, return more content
                        analysis_keywords = ['analyze', 'grammar', 'check', 'review', 'examine', 'errors', 'mistakes']
                        wants_analysis = any(keyword in query.lower() for keyword in analysis_keywords)

                        if wants_analysis or len(content) <= 2000:
                            # Return substantial content for analysis
                            relevant_content = content[:2000] if len(content) > 2000 else content
                        else:
                            # Simple keyword search for specific queries
                            query_words = query.lower().split()
                            content_lower = content.lower()

                            if any(word in content_lower for word in query_words):
                                relevant_content = content[:1000]
                            else:
                                # If no keywords match, still return some content
                                relevant_content = content[:800]

                        source_info = f"[From: {filename}]"
                        all_relevant_content.append(f"{source_info}\n{relevant_content}")
                        print(f"✅ Retrieved {len(relevant_content)} characters from {filename}")

                    except Exception as read_error:
                        print(f"❌ Error reading simple storage for {filename}: {str(read_error)}")
                        # Try to return some basic info
                        all_relevant_content.append(f"[From: {filename}]\nDocument uploaded but content temporarily unavailable.")

        # Combine and limit total content
        combined_content = "\n\n".join(all_relevant_content)
        if len(combined_content) > max_chars:
            combined_content = combined_content[:max_chars] + "..."

        return combined_content

    except Exception as e:
        print(f"❌ Error retrieving document content: {str(e)}")
        return ""

async def get_full_document_content(session_id: str = "default", max_chars: int = 8000) -> str:
    """Get full content from uploaded documents for comprehensive analysis"""

    # Try session-based approach first
    if session_id in document_sessions:
        session = document_sessions[session_id]
        if session.documents:
            all_content = []
            for doc_info in session.documents:
                filename = doc_info["filename"]
                all_content.append(f"=== Document: {filename} ===")

                # Try to get content from simple storage
                for doc_id, global_doc_info in documents_db.items():
                    if global_doc_info["filename"] == filename:
                        vector_store_path = global_doc_info["vector_store_path"]
                        simple_storage_path = f"{vector_store_path}_simple.txt"

                        if os.path.exists(simple_storage_path):
                            try:
                                with open(simple_storage_path, 'r', encoding='utf-8') as f:
                                    content = f.read()
                                all_content.append(content[:4000])  # Increased limit per document
                                print(f"✅ Loaded {len(content)} characters from {filename}")
                                break
                            except Exception as e:
                                print(f"❌ Error reading {filename}: {str(e)}")
                                all_content.append("Error reading document content")

            # Combine all content
            combined_content = "\n\n".join(all_content)
            if len(combined_content) > max_chars:
                combined_content = combined_content[:max_chars] + "\n\n[Content truncated for analysis...]"

            return combined_content

    # Fallback to global documents
    if documents_db:
        all_content = []
        for doc_info in documents_db.values():
            filename = doc_info["filename"]
            vector_store_path = doc_info["vector_store_path"]

            all_content.append(f"=== Document: {filename} ===")

            # Try simple storage first
            simple_storage_path = f"{vector_store_path}_simple.txt"
            if os.path.exists(simple_storage_path):
                try:
                    with open(simple_storage_path, 'r', encoding='utf-8') as f:
                        content = f.read()
                    all_content.append(content[:4000])  # Increased limit per document
                    print(f"✅ Loaded {len(content)} characters from {filename}")
                except Exception as e:
                    print(f"❌ Error reading {filename}: {str(e)}")
                    all_content.append("Error reading document content")
            else:
                print(f"⚠️ Simple storage file not found: {simple_storage_path}")
                all_content.append(f"Document {filename} uploaded but content file not found")

        # Combine all content
        combined_content = "\n\n".join(all_content)
        if len(combined_content) > max_chars:
            combined_content = combined_content[:max_chars] + "\n\n[Content truncated for analysis...]"

        return combined_content

    return ""

async def process_rag_query(query: str) -> str:
    """Process a query using RAG with all available documents"""
    try:
        # Create a combined retriever from all vector stores
        if not documents_db:
            return "No documents available to search. Please upload documents first."
        
        # Get the first document's vector store (or implement more sophisticated retrieval)
        doc_id = next(iter(documents_db))
        vector_store_path = documents_db[doc_id]["vector_store_path"]
        
        # Load the vector store with DeepSeek embeddings
        if DeepSeekEmbeddings:
            embedding = DeepSeekEmbeddings()
            vectorstore = Chroma(
                persist_directory=vector_store_path,
                embedding_function=embedding
            )
        else:
            raise Exception("DeepSeek embeddings not available for RAG")
        
        # Create a retriever
        retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
        
        # Create a custom prompt template
        template = """
        You are an AI assistant that answers questions based on the provided documents.
        
        Format your responses in clear, well-structured paragraphs. Do not use asterisks or bullet points.
        Start each new topic with a new paragraph.
        
        Context information from documents:
        {context}
        
        Question: {question}
        
        Answer:
        """
        
        prompt = PromptTemplate(
            template=template,
            input_variables=["context", "question"]
        )
        
        # Create QA chain
        qa_chain = RetrievalQA.from_chain_type(
            llm=ChatOpenAI(temperature=0.7, model="gpt-3.5-turbo"),
            chain_type="stuff",
            retriever=retriever,
            chain_type_kwargs={"prompt": prompt}
        )
        
        # Get answer
        result = qa_chain.invoke({"query": query})
        
        return result["result"]
        
    except Exception as e:
        return f"Error processing query: {str(e)}"

async def process_rag_query_streaming(query: str):
    """Process a query using RAG with streaming response"""
    try:
        # Create a combined retriever from all vector stores
        if not documents_db:
            async def error_stream():
                yield "data: No documents available to search. Please upload documents first.\n\n"
                yield "data: [DONE]\n\n"
            return StreamingResponse(error_stream(), media_type="text/event-stream")
        
        # Get the first document's vector store (or implement more sophisticated retrieval)
        doc_id = next(iter(documents_db))
        vector_store_path = documents_db[doc_id]["vector_store_path"]
        
        # Load the vector store with DeepSeek embeddings
        if DeepSeekEmbeddings:
            embedding = DeepSeekEmbeddings()
            vectorstore = Chroma(
                persist_directory=vector_store_path,
                embedding_function=embedding
            )
        else:
            raise Exception("DeepSeek embeddings not available for streaming RAG")
        
        # Create a retriever
        retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
        
        # Get relevant documents
        docs = retriever.get_relevant_documents(query)
        
        # Format context from documents
        context = "\n\n".join([doc.page_content for doc in docs])
        
        # Create prompt with context
        prompt = f"""
        You are an AI assistant that answers questions based on the provided documents.
        
        Format your responses in clear, well-structured paragraphs. Do not use asterisks or bullet points.
        Start each new topic with a new paragraph.
        
        Context information from documents:
        {context}
        
        Question: {query}
        
        Answer:
        """
        
        # Create callback handler for streaming
        callback = AsyncIteratorCallbackHandler()
        
        # Create streaming LLM
        streaming_llm = ChatOpenAI(
            model='gpt-3.5-turbo',  # Use your preferred model
            streaming=True,
            callbacks=[callback],
            temperature=0.7,
            max_tokens=1000,
        )
        
        # Start generating response in the background
        task = asyncio.create_task(streaming_llm.ainvoke(prompt))
        
        async def token_stream():
            try:
                # Stream tokens as they're generated
                async for token in callback.aiter():
                    # Format for SSE
                    yield f"data: {token}\n\n"
                
                # Wait for completion
                await task
                
                # Signal end of stream
                yield "data: [DONE]\n\n"
                
            except Exception as e:
                error_msg = f"Error in streaming: {str(e)}"
                yield f"data: Error: {str(e)}\n\n"
                yield "data: [DONE]\n\n"
        
        return StreamingResponse(token_stream(), media_type="text/event-stream")
        
    except Exception as e:
        async def error_stream():
            yield f"data: Error processing query: {str(e)}\n\n"
            yield "data: [DONE]\n\n"
        return StreamingResponse(error_stream(), media_type="text/event-stream")

# Mount static files from /static path
app.mount("/static", StaticFiles(directory="static_front"), name="static")

if __name__ == "__main__":
    import uvicorn
    print("Starting server on http://127.0.0.1:8001")
    print("Open your browser and go to: http://127.0.0.1:8001")
    uvicorn.run(app, host="127.0.0.1", port=8001)





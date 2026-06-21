from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import RedirectResponse
from pydantic import BaseModel
from typing import Optional, List
import uvicorn
import os
import logging
from datetime import datetime

# LangChain imports
from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate
from langchain.schema.runnable import RunnablePassthrough
from langchain.schema.output_parser import StrOutputParser
from langchain.memory import ConversationBufferWindowMemory

# Tavily for web search
from tavily import TavilyClient

# Environment variables
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(title="AI Chatbot Backend", version="1.0.0")

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Replace with specific domains in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Pydantic models for request/response
class ChatRequest(BaseModel):
    message: str
    include_search: Optional[bool] = False

class ChatResponse(BaseModel):
    response: str
    search_results: Optional[List[dict]] = None
    timestamp: datetime = datetime.now()

# Initialize AI models and services
class ChatbotService:
    def __init__(self):
        # Initialize DeepSeek model
        self.deepseek_api_key = os.getenv("DEEPSEEK_API_KEY")
        self.tavily_api_key = os.getenv("TAVILY_API_KEY")

        if not self.deepseek_api_key:
            logger.error("DEEPSEEK_API_KEY not found in environment variables")
            print("WARNING: DEEPSEEK_API_KEY not found in environment variables")

        if not self.tavily_api_key:
            logger.error("TAVILY_API_KEY not found in environment variables")
            print("WARNING: TAVILY_API_KEY not found in environment variables")

        # Initialize ChatOpenAI with DeepSeek
        try:
            self.llm = ChatOpenAI(
                model='deepseek-chat',
                temperature=0.7,
                max_completion_tokens=500,
                base_url="https://api.deepseek.com",
                api_key=self.deepseek_api_key
            )
            print("✅ DeepSeek LLM initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize DeepSeek LLM: {e}")
            print(f" Error initializing DeepSeek LLM: {e}")
            self.llm = None

        # Initialize Tavily client for web search
        try:
            self.tavily_client = TavilyClient(api_key=self.tavily_api_key) if self.tavily_api_key else None
            if self.tavily_client:
                print(" Tavily client initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize Tavily client: {e}")
            print(f" Error initializing Tavily client: {e}")
            self.tavily_client = None

        # Create chat prompt template
        self.chat_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a helpful AI assistant. Provide accurate, informative, and conversational responses.
            If you have search results available, use them to provide up-to-date information.
            Be concise but thorough in your responses."""),
            ("human", "{user_input}")
        ])

        # Create search-enhanced prompt template
        self.search_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a helpful AI assistant with access to current web search results.
            Use the provided search results to answer the user's question with up-to-date, accurate information.

            Search Results:
            {search_results}

            Instructions:
            - Use the search results to provide current, factual information
            - Cite relevant information from the search results
            - If search results don't contain relevant information, say so
            - Be conversational and helpful"""),
            ("human", "{user_input}")
        ])

    async def search_web(self, query: str, max_results: int = 5) -> List[dict]:
        """Perform web search using Tavily"""
        print(f"🔍 Starting web search for: '{query}'")

        if not self.tavily_client:
            print("❌ Tavily client not available, skipping web search")
            logger.warning("Tavily API key not configured, skipping web search")
            return []

        try:
            print(f"📡 Making Tavily API call...")
            # Perform search
            search_response = self.tavily_client.search(
                query=query,
                memory=ConversationBufferWindowMemory(k=5),
                max_results=max_results,
                include_answer=True,
                include_domains=None,
                exclude_domains=None
            )

            print(f"✅ Tavily API response received: {type(search_response)}")
            print(f"📊 Response keys: {list(search_response.keys()) if isinstance(search_response, dict) else 'Not a dict'}")

            # Format search results
            results = []
            if 'results' in search_response:
                print(f"📝 Found {len(search_response['results'])} search results")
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

            print(f"🎯 Returning {len(results)} formatted results")
            return results

        except Exception as e:
            logger.error(f"Web search error: {str(e)}")
            print(f"❌ Web search error: {str(e)}")
            import traceback
            traceback.print_exc()
            return []

    async def generate_response(self, user_message: str, include_search: bool = False) -> tuple:
        """Generate AI response with optional web search"""
        print(f"🤖 Generating response for: '{user_message}' (search: {include_search})")
        search_results = None

        try:
            if include_search and self.tavily_client:
                print("🔍 Search requested and Tavily client available")
                # Perform web search
                search_results = await self.search_web(user_message)
                print(f"📊 Search results count: {len(search_results) if search_results else 0}")

                # Format search results for prompt
                search_context = "\n".join([
                    f"Title: {result['title']}\nURL: {result['url']}\nContent: {result['content'][:500]}...\n"
                    for result in search_results[:3]  # Use top 3 results
                ])

                # Create chain with search results
                chain = (
                    RunnablePassthrough.assign(
                        search_results=lambda x: search_context
                    )
                    | self.search_prompt
                    | self.llm
                    | StrOutputParser()
                )

                response = await chain.ainvoke({"user_input": user_message})

            elif self.llm:
                # Generate response without search
                chain = (
                    self.chat_prompt
                    | self.llm
                    | StrOutputParser()
                )

                response = await chain.ainvoke({"user_input": user_message})
            else:
                # Fallback if LLM is not available
                response = f"I'm sorry, but the AI service is currently unavailable. Your message was: '{user_message}'"

            return response, search_results

        except Exception as e:
            logger.error(f"AI response generation error: {str(e)}")
            print(f"AI response generation error: {str(e)}")
            return f"Error generating response: {str(e)}", None

# Initialize the chatbot service
chatbot_service = ChatbotService()

# API Routes
@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "timestamp": datetime.now(),
        "deepseek_configured": bool(chatbot_service.deepseek_api_key),
        "tavily_configured": bool(chatbot_service.tavily_api_key),
        "llm_available": bool(chatbot_service.llm),
        "search_available": bool(chatbot_service.tavily_client)
    }

@app.get("/config")
async def get_config():
    """Get configuration status"""
    return {
        "deepseek_configured": bool(chatbot_service.deepseek_api_key),
        "tavily_configured": bool(chatbot_service.tavily_api_key),
        "model": "deepseek-chat",
        "search_enabled": bool(chatbot_service.tavily_client)
    }

@app.post("/chat")
async def chat_endpoint(request: ChatRequest):
    """Main chat endpoint"""
    print(f"🔥 CHAT ENDPOINT HIT! Received message: '{request.message}' with search: {request.include_search}")  # Debug log

    if not request.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty")

    try:
        # Generate AI response using the chatbot service
        response, search_results = await chatbot_service.generate_response(
            user_message=request.message,
            include_search=request.include_search
        )

        print(f"Sending response: {response[:100]}...")  # Debug log

        return ChatResponse(
            response=response,
            search_results=search_results,
            timestamp=datetime.now()
        )

    except Exception as e:
        print(f"Chat endpoint error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

# Root redirect
@app.get("/")
async def root():
    return RedirectResponse(url="/chat.html")

# Mount static files (must be last)
app.mount("/", StaticFiles(directory="static_front", html=True), name="frontend")

if __name__ == "__main__":
    print("Starting server on http://127.0.0.1:8000")
    print("Open your browser and go to: http://127.0.0.1:8000")
    uvicorn.run(app, host="127.0.0.1", port=8000)  # Changed port from 8001 to 8000

memory = ConversationBufferWindowMemory(k=5)   


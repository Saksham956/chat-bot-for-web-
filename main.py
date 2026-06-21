from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List
import logging
from datetime import datetime
import asyncio

# LangChain imports
from langchain_openai import ChatOpenAI
from langchain.schema import HumanMessage, AIMessage
from langchain.prompts import ChatPromptTemplate
from langchain.schema.runnable import RunnablePassthrough
from langchain.schema.output_parser import StrOutputParser

# Tavily for web search
from tavily import TavilyClient

# Environment variables
from dotenv import load_dotenv
import os


# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(title="AI Chatbot Backend", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Replace with specific domains in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def read_root():
    return {"message": "Hello from FastAPI"}



# Pydantic models for request/response
class ChatMessage(BaseModel):
    message: str
    include_search: Optional[bool] = False
    max_tokens: Optional[int] = 500

class ChatResponse(BaseModel):
    response: str
    search_results: Optional[List[dict]] = None
    timestamp: datetime
    tokens_used: Optional[int] = None

class HealthResponse(BaseModel):
    status: str
    timestamp: datetime

# Initialize AI models and services
class ChatbotService:
    def __init__(self):
        # Initialize DeepSeek model
        self.deepseek_api_key = os.getenv("DEEPSEEK_API_KEY")
        self.tavily_api_key = os.getenv("TAVILY_API_KEY")
        
        if not self.deepseek_api_key:
            logger.error("DEEPSEEK_API_KEY not found in environment variables")
            
        if not self.tavily_api_key:
            logger.error("TAVILY_API_KEY not found in environment variables")
        
        # Initialize ChatOpenAI with DeepSeek
        self.llm = ChatOpenAI(
            model='deepseek-chat',
            temperature=0.7,
            max_completion_tokens=500,
            base_url="https://api.deepseek.com",
            api_key=self.deepseek_api_key
        )
        
        # Initialize Tavily client for web search
        self.tavily_client = TavilyClient(api_key=self.tavily_api_key) if self.tavily_api_key else None
        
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
        if not self.tavily_client:
            raise HTTPException(status_code=500, detail="Tavily API key not configured")
        
        try:
            # Perform search
            search_response = self.tavily_client.search(
                query=query,
                max_results=max_results,
                include_answer=True,
                include_domains=None,
                exclude_domains=None
            )
            
            # Format search results
            results = []
            if 'results' in search_response:
                for result in search_response['results']:
                    results.append({
                        'title': result.get('title', ''),
                        'url': result.get('url', ''),
                        'content': result.get('content', ''),
                        'score': result.get('score', 0)
                    })
            
            return results
            
        except Exception as e:
            logger.error(f"Web search error: {str(e)}")
            raise HTTPException(status_code=500, detail=f"Search failed: {str(e)}")

    async def generate_response(self, user_message: str, include_search: bool = False) -> tuple:
        """Generate AI response with optional web search"""
        search_results = None
        
        try:
            if include_search and self.tavily_client:
                # Perform web search
                search_results = await self.search_web(user_message)
                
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
                
            else:
                # Generate response without search
                chain = (
                    self.chat_prompt
                    | self.llm
                    | StrOutputParser()
                )
                
                response = await chain.ainvoke({"user_input": user_message})
            
            return response, search_results
            
        except Exception as e:
            logger.error(f"AI response generation error: {str(e)}")
            raise HTTPException(status_code=500, detail=f"AI response failed: {str(e)}")

# Initialize the chatbot service
chatbot_service = ChatbotService()

# API Routes
@app.get("/", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    return HealthResponse(
        status="healthy",
        timestamp=datetime.now()
    )

@app.post("/chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatMessage):
    """Main chat endpoint"""
    if not request.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty")
    
    try:
        # Generate AI response
        response, search_results = await chatbot_service.generate_response(
            user_message=request.message,
            include_search=request.include_search
        )
        
        return ChatResponse(
            response=response,
            search_results=search_results,
            timestamp=datetime.now()
        )
        
    except Exception as e:
        logger.error(f"Chat endpoint error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/search", response_model=dict)
async def search_endpoint(query: str, max_results: int = 5):
    """Standalone web search endpoint"""
    if not query.strip():
        raise HTTPException(status_code=400, detail="Search query cannot be empty")
    
    try:
        results = await chatbot_service.search_web(query, max_results)
        return {
            "query": query,
            "results": results,
            "timestamp": datetime.now()
        }
        
    except Exception as e:
        logger.error(f"Search endpoint error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/config")
async def get_config():
    """Get configuration status"""
    return {
        "deepseek_configured": bool(chatbot_service.deepseek_api_key),
        "tavily_configured": bool(chatbot_service.tavily_api_key),
        "model": "deepseek-chat",
        "search_enabled": bool(chatbot_service.tavily_client)
    }

if __name__ == "__main__":
    import uvicorn
    print("Starting server on http://127.0.0.1:8000")
    print("Open your browser and go to: http://127.0.0.1:8000")
    uvicorn.run(
        app,
        host="127.0.0.1",
        port=8000,
        reload=True,
        log_level="info"
    )

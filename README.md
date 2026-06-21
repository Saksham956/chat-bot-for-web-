# 🤖 Advanced AI Chatbot with Document Analysis & Web Search

A comprehensive full-stack AI chatbot application featuring document upload, analysis, web search, and advanced conversation management. Built with DeepSeek AI, Tavily search, and modern web technologies.

## ✨ Key Features

### 🧠 **AI & Conversation**
- **DeepSeek AI Integration**: Intelligent responses using DeepSeek's advanced language model
- **Session Isolation**: Each chat session maintains independent conversation history
- **Conversation Memory**: AI remembers context within each chat session
- **Streaming Responses**: Real-time response generation with typing indicators
- **Smart Response Formatting**: Well-structured responses with proper paragraphs

### 📄 **Document Processing & Analysis**
- **Multi-Format Support**: Upload and analyze PDF, DOCX, TXT, CSV, XLSX files
- **Document Chunking**: Intelligent text splitting for optimal processing
- **Vector Storage**: ChromaDB integration for semantic document search
- **RAG (Retrieval-Augmented Generation)**: AI answers questions based on uploaded documents
- **Fallback Text Storage**: Robust document handling with backup storage methods
- **Session-Based Document Management**: Documents isolated per chat session

### 🔍 **Web Search Integration**
- **Tavily API**: Real-time web search for current information
- **Smart Search Triggers**: Automatic search activation for relevant queries
- **Search Result Integration**: Seamlessly incorporates web results into responses
- **Selective Search**: Optimized for speed with keyword-based activation

### 💬 **User Interface & Experience**
- **Modern Responsive Design**: Mobile-friendly interface with clean aesthetics
- **Collapsible Sidebar**: Chat history management with easy navigation
- **Typing Indicators**: Animated 3-dot indicator when AI is thinking
- **File Upload Interface**: Drag-and-drop document upload with progress feedback
- **Chat History**: Persistent storage with localStorage backup
- **New Chat Sessions**: Easy creation of isolated conversation threads
- **Message Timestamps**: Track conversation timing
- **Error Handling**: Graceful error messages and fallback responses

### 🔧 **Technical Features**
- **FastAPI Backend**: High-performance async API with automatic documentation
- **CORS Support**: Cross-origin resource sharing for flexible deployment
- **Environment Configuration**: Secure API key management
- **Health Monitoring**: System status and configuration endpoints
- **Session Management**: Unique session IDs with proper isolation
- **Async Processing**: Non-blocking operations for better performance
- **Comprehensive Logging**: Detailed logging for debugging and monitoring

## 📁 Project Structure

```
├── 🎯 Core Application
│   ├── app.py                      # Main FastAPI backend with all features
│   ├── requirements.txt            # Python dependencies
│   └── README.md                   # This documentation
│
├── 🎨 Frontend (static_front/)
│   ├── chat.html                   # Main chat interface
│   ├── chat.css                    # Modern responsive styling
│   ├── chat.js                     # Interactive chat functionality
│   ├── index.html                  # Landing page
│   └── styles.css                  # Additional styling
│
├── 🔧 Backend Variants
│   ├── working_backend.py          # Simplified backend version
│   ├── simple_backend.py           # Basic backend for testing
│   ├── minimal_backend.py          # Minimal implementation
│   └── main.py                     # Alternative main entry point
│
├── 📄 Document Processing
│   ├── documnet_upload.py          # Document upload service
│   ├── uploads/                    # Uploaded files storage
│   └── vectorstores/               # Document vector databases
│
├── 🧪 Testing & Development
│   ├── test_session_isolation.py   # Session isolation tests
│   ├── test_typing_indicator.html  # UI component testing
│   └── llm.py                      # LLM utilities
│
└── 📦 Dependencies
    ├── venv/                       # Virtual environment
    └── __pycache__/                # Python cache files
```

## 🚀 Quick Start Guide

### 1. Prerequisites
- Python 3.8+ installed
- Git (optional, for cloning)

### 2. Installation

```bash
# Clone or download the repository
git clone <repository-url>
cd chatbot-for-web

# Create and activate virtual environment
python -m venv venv

# Activate virtual environment
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

# Install all dependencies
pip install -r requirements.txt
```

### 3. API Configuration

Create a `.env` file in the root directory:
```env
# Required: DeepSeek AI API Key
DEEPSEEK_API_KEY=your_deepseek_api_key_here

# Optional: Tavily Web Search API Key
TAVILY_API_KEY=your_tavily_api_key_here

# Optional: Server Configuration
PORT=8001
```

**Getting API Keys:**
- **DeepSeek**: Sign up at [DeepSeek Platform](https://platform.deepseek.com/)
- **Tavily**: Register at [Tavily API](https://tavily.com/) (optional for web search)

### 4. Running the Application

**Option 1: Full-Featured Application (Recommended)**
```bash
python app.py
```
- Runs on `http://127.0.0.1:8001`
- Includes all features: document upload, web search, session isolation

**Option 2: Simplified Version**
```bash
python working_backend.py
```
- Runs on `http://127.0.0.1:8000`
- Basic chat functionality without document upload

### 5. Access the Application
Open your browser and navigate to:
- **Full version**: `http://127.0.0.1:8001`
- **Simple version**: `http://127.0.0.1:8000`

## 🔌 API Endpoints

### Core Chat API
- `POST /chat` - Main chat endpoint with session isolation
- `GET /chat-stream` - Streaming chat responses (Server-Sent Events)
- `POST /clear-history` - Clear conversation history for a session

### Document Management
- `POST /upload-document` - Upload and process documents (PDF, DOCX, TXT, CSV, XLSX)
- `GET /documents` - List all uploaded documents
- `GET /sessions/{session_id}/status` - Get session document status
- `GET /sessions/{session_id}/documents` - Get documents in a session

### System & Health
- `GET /` - Main application (redirects to chat interface)
- `GET /health` - System health check
- `GET /health/search` - Web search service status
- `GET /config` - Configuration and API status

### Example API Usage

```javascript
// Send a chat message with session isolation
fetch('/chat', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
        message: "Analyze the uploaded document",
        include_search: false,
        session_id: "chat_123456789_abc"
    })
})

// Upload a document
const formData = new FormData();
formData.append('file', fileInput.files[0]);
formData.append('session_id', 'chat_123456789_abc');

fetch('/upload-document', {
    method: 'POST',
    body: formData
})

// Stream chat responses
const eventSource = new EventSource(
    `/chat-stream?message=${encodeURIComponent(message)}&session_id=${sessionId}`
);
eventSource.onmessage = (event) => {
    if (event.data === '[DONE]') {
        eventSource.close();
    } else {
        console.log('Token:', event.data);
    }
};
```

## ⚙️ Configuration

### Environment Variables
```env
# Required Configuration
DEEPSEEK_API_KEY=sk-your-deepseek-api-key    # DeepSeek AI API key

# Optional Configuration
TAVILY_API_KEY=tvly-your-tavily-key          # Web search functionality
PORT=8001                                     # Server port (default: 8001)

# Advanced Settings (Optional)
MAX_UPLOAD_SIZE=50MB                         # Maximum file upload size
VECTOR_STORE_PATH=./vectorstores             # Document storage location
UPLOAD_PATH=./uploads                        # File upload directory
```

### Supported File Formats
- **Documents**: PDF, DOCX, TXT
- **Spreadsheets**: CSV, XLSX
- **Maximum Size**: 50MB per file
- **Processing**: Automatic text extraction and chunking

### Performance Tuning
- **Streaming**: Enabled by default for real-time responses
- **Search Triggers**: Optimized keywords for web search activation
- **Session Cleanup**: Automatic cleanup of inactive sessions
- **Vector Storage**: ChromaDB for fast document retrieval

## 🛠️ Development

### Frontend Development
- **Main Files**: `static_front/chat.html`, `chat.css`, `chat.js`
- **Technology**: Vanilla JavaScript, CSS3, HTML5
- **Features**: Responsive design, real-time updates, file upload UI
- **No Build Process**: Direct file editing with instant updates

### Backend Development
- **Main File**: `app.py` (full-featured) or `working_backend.py` (simplified)
- **Framework**: FastAPI with async support
- **Auto-reload**: Server restarts automatically on file changes
- **API Documentation**: Available at `/docs` when server is running

### Adding New Features
1. **New Endpoints**: Add to `app.py` with proper async handling
2. **Document Loaders**: Extend `DOCUMENT_LOADERS` in `app.py`
3. **UI Components**: Add to `chat.js` and style in `chat.css`
4. **Session Features**: Utilize `ChatSession` class for isolation

### Testing
```bash
# Run session isolation tests
python test_session_isolation.py

# Test typing indicator
# Open test_typing_indicator.html in browser

# Manual API testing
curl -X POST "http://127.0.0.1:8001/chat" \
     -H "Content-Type: application/json" \
     -d '{"message": "Hello", "session_id": "test_session"}'
```

## 🔧 Troubleshooting

### Common Issues

**🚫 Backend Won't Start**
- Check Python version (3.8+ required)
- Verify all dependencies: `pip install -r requirements.txt`
- Ensure API keys are set in `.env` file
- Check port availability (default: 8001)

**🔑 API Key Errors**
- Verify DeepSeek API key format: `sk-...`
- Check API key permissions and quota
- Test API key with curl or Postman
- Ensure `.env` file is in root directory

**📄 Document Upload Issues**
- Check file size (max 50MB)
- Verify supported formats: PDF, DOCX, TXT, CSV, XLSX
- Ensure `uploads/` directory exists and is writable
- Check browser console for JavaScript errors

**🌐 Web Search Not Working**
- Tavily API key is optional but required for search
- Check Tavily API quota and permissions
- Search triggers on specific keywords only
- Fallback: Chat works without search functionality

**💾 Session Issues**
- Clear browser localStorage if sessions seem corrupted
- Check browser console for session ID generation
- Verify backend session isolation logs
- Use "New Chat" button to create fresh sessions

### Debug Mode
```bash
# Run with verbose logging
python app.py --debug

# Check system health
curl http://127.0.0.1:8001/health

# Monitor session status
curl http://127.0.0.1:8001/sessions/{session_id}/status
```

## 🏗️ Architecture

### System Overview
```
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│   Frontend      │    │    Backend       │    │   External APIs │
│                 │    │                  │    │                 │
│ • Chat UI       │◄──►│ • FastAPI Server │◄──►│ • DeepSeek AI   │
│ • File Upload   │    │ • Session Mgmt   │    │ • Tavily Search │
│ • Local Storage │    │ • Document Proc  │    │                 │
└─────────────────┘    └──────────────────┘    └─────────────────┘
                              │
                              ▼
                       ┌──────────────────┐
                       │   Data Storage   │
                       │                  │
                       │ • ChromaDB       │
                       │ • File System    │
                       │ • Vector Stores  │
                       └──────────────────┘
```

### Technology Stack
- **Frontend**: Vanilla JavaScript, CSS3, HTML5
- **Backend**: FastAPI (Python), Uvicorn ASGI server
- **AI/ML**: DeepSeek API, LangChain framework
- **Document Processing**: PyPDF, python-docx, pandas
- **Vector Database**: ChromaDB for semantic search
- **Web Search**: Tavily API integration
- **Storage**: File system + vector embeddings

### Key Design Patterns
- **Session Isolation**: Each chat maintains independent context
- **Async Processing**: Non-blocking operations throughout
- **Fallback Mechanisms**: Graceful degradation when services fail
- **Modular Architecture**: Separate concerns for maintainability

## 📊 Performance & Scalability

### Current Capabilities
- **Concurrent Users**: Supports multiple simultaneous sessions
- **Document Size**: Up to 50MB per file
- **Response Time**: ~2-5 seconds for typical queries
- **Memory Usage**: Efficient with document chunking and cleanup

### Optimization Features
- **Streaming Responses**: Real-time token generation
- **Smart Caching**: Vector embeddings cached for reuse
- **Selective Search**: Web search only when needed
- **Session Cleanup**: Automatic cleanup of inactive sessions

## 🔒 Security & Privacy

### Data Handling
- **Local Storage**: Chat history stored in browser only
- **File Processing**: Documents processed locally, not sent to external APIs
- **API Keys**: Securely managed through environment variables
- **Session Isolation**: Complete separation between user sessions

### Privacy Features
- **No Data Persistence**: Server doesn't store conversation history
- **Document Cleanup**: Uploaded files can be manually removed
- **Session Expiry**: Sessions automatically expire after inactivity

## 🚀 Deployment Options

### Local Development
```bash
python app.py  # Development server
```

### Production Deployment
```bash
# Using Uvicorn directly
uvicorn app:app --host 0.0.0.0 --port 8001 --workers 4

# Using Docker (create Dockerfile)
docker build -t ai-chatbot .
docker run -p 8001:8001 ai-chatbot

# Using cloud platforms
# Deploy to Heroku, Railway, or similar platforms
```

## 🤝 Contributing

### Development Setup
1. Fork the repository
2. Create a feature branch: `git checkout -b feature-name`
3. Make changes and test thoroughly
4. Submit a pull request with detailed description

### Code Style
- Follow PEP 8 for Python code
- Use meaningful variable names
- Add comments for complex logic
- Test new features before submitting

## 📝 License

This project is open source and available under the MIT License.

---

## 🎯 Future Roadmap

- [ ] **Multi-language Support**: Interface localization
- [ ] **Voice Integration**: Speech-to-text and text-to-speech
- [ ] **Advanced Analytics**: Usage statistics and insights
- [ ] **Plugin System**: Extensible functionality
- [ ] **Mobile App**: Native mobile applications
- [ ] **Team Collaboration**: Shared workspaces and documents
- [ ] **Advanced RAG**: Improved document understanding
- [ ] **Custom Models**: Support for additional AI models

---

**Built with ❤️ using DeepSeek AI, FastAPI, and modern web technologies.**
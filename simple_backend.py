from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

app = FastAPI()

# Allow frontend to talk to FastAPI
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  #  Use a specific domain in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class ChatRequest(BaseModel):
    message: str

@app.post("/chat")
async def chat_endpoint(request: ChatRequest):
    print(f"Received message: {request.message}")  # Debug log
    user_message = request.message
    bot_response = f"You said: {user_message}"
    print(f"Sending response: {bot_response}")  # Debug log
    return {"response": bot_response}  # Changed from "reply" to "response" to match frontend expectations

# Mount static files from the "static_front" directory
app.mount("/", StaticFiles(directory="static_front", html=True), name="frontend")

# Add a redirect from root to chat.html
@app.get("/")
async def root():
    from fastapi.responses import RedirectResponse
    return RedirectResponse(url="/chat.html")

if __name__ == "__main__":
    import uvicorn
    print("Starting server on http://127.0.0.1:8000")
    print("Open your browser and go to: http://127.0.0.1:8000")
    uvicorn.run(app, host="127.0.0.1", port=8000)



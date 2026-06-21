from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import RedirectResponse
from pydantic import BaseModel
import uvicorn

app = FastAPI()

# Allow frontend to talk to FastAPI
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class ChatRequest(BaseModel):
    message: str

@app.get("/")
async def root():
    return RedirectResponse(url="/chat.html")

@app.post("/chat")
async def chat_endpoint(request: ChatRequest):
    print(f"Received message: {request.message}")
    user_message = request.message
    bot_response = f"You said: {user_message}"
    print(f"Sending response: {bot_response}")
    return {"response": bot_response}

# Mount static files
app.mount("/", StaticFiles(directory="static_front", html=True), name="frontend")

if __name__ == "__main__":
    print("Starting server on http://127.0.0.1:8000")
    print("Open your browser and go to: http://127.0.0.1:8000")
    uvicorn.run(app, host="127.0.0.1", port=8000)

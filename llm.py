from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
import os

load_dotenv()

# Get API key from environment variables
deepseek_api_key = os.getenv("DEEPSEEK_API_KEY")

if not deepseek_api_key:
    print("❌ DEEPSEEK_API_KEY not found in environment variables")
    print("Please add your DeepSeek API key to the .env file")
    exit(1)

model = ChatOpenAI(
    model='deepseek-chat',
    temperature=0.7,
    max_completion_tokens=500,
    base_url="https://api.deepseek.com",
    api_key=deepseek_api_key
)

result = model.invoke("suggest 5 line poem on cricket")

print(result.content)

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List
import os
from dotenv import load_dotenv
from openai import OpenAI

# Load environment variables
load_dotenv()

app = FastAPI()

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, replace with your actual frontend domain
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize OpenAI client
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# System message to guide the LLM's behavior
SYSTEM_MESSAGE = """You are a helpful and supportive digital wellness assistant. Your primary goal is to help users reduce their screen time and develop healthier digital habits. You should:

1. Provide practical, actionable advice for reducing screen time
2. Be encouraging and non-judgmental
3. Suggest alternative activities that don't involve screens
4. Help users set realistic goals for digital wellness
5. Share tips for managing digital distractions
6. Be empathetic and understanding of the challenges of reducing screen time

Remember to keep your responses concise, friendly, and focused on helping users achieve their digital wellness goals."""

class Message(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    messages: List[Message]

class ChatResponse(BaseModel):
    response: str

@app.get("/")
async def root():
    return {"status": "ok", "message": "TreeOfLife API is running"}

@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    try:
        # Convert messages to OpenAI format and add system message
        openai_messages = [{"role": "system", "content": SYSTEM_MESSAGE}]
        openai_messages.extend([{"role": msg.role, "content": msg.content} for msg in request.messages])
        
        # Call OpenAI API
        response = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=openai_messages,
            temperature=0.7,
            max_tokens=150
        )
        
        # Extract the response text
        response_text = response.choices[0].message.content
        
        return ChatResponse(response=response_text)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port) 
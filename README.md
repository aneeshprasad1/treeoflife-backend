# TreeOfLife Chat Backend

This is the FastAPI backend for the TreeOfLife chat functionality.

## Setup

1. Create a Mamba environment:
```bash
mamba create -n treeoflife python=3.11
mamba activate treeoflife
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Create a `.env` file in the backend directory with the following variables:
```
OPENAI_API_KEY=your_openai_api_key_here
PORT=8000
HOST=0.0.0.0
ENVIRONMENT=development
```

## Running the Server

To run the development server:
```bash
uvicorn main:app --reload
```

The server will be available at `http://localhost:8000`

## API Documentation

Once the server is running, you can access:
- Interactive API docs: `http://localhost:8000/docs`
- Alternative API docs: `http://localhost:8000/redoc`

## API Endpoints

- `GET /`: Welcome message
- `POST /chat`: Chat endpoint for LLM interactions
  - Request body: `{"messages": [{"role": "user", "content": "your message"}]}`
  - Response: `{"response": "LLM response"}` 
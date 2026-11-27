from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(
    title="AI-Powered Codebase RAG Assistant",
    description="Backend API for the AI-Powered Codebase RAG Assistant.",
    version="0.1.0",
)

# Allow the local frontend dev server to make cross-origin requests.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def read_root():
    """Return a welcome message for the project."""
    return {"message": "Welcome to the AI-Powered Codebase RAG Assistant API"}


@app.get("/health")
def health_check():
    """Return the backend health status."""
    return {"status": "ok"}

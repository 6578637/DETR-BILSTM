from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from app.config import settings
from app.routers import auth, detection
from app.database.database import create_tables
import uvicorn

# Create FastAPI app
app = FastAPI(
    title="基于Transform的目标跟踪与违规检测系统API",
    description="基于Transform的目标跟踪与违规检测系统后端API",
    version="1.0.0",
    docs_url="/docs" if settings.DEBUG else None,
    redoc_url="/redoc" if settings.DEBUG else None,
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(auth.router, prefix=settings.API_V1_STR)
app.include_router(detection.router, prefix=f"{settings.API_V1_STR}/detection")

# Mount static files
app.mount("/static", StaticFiles(directory="static"), name="static")

# Health check endpoint
@app.get("/")
async def root():
    return {
        "message": "基于Transform的目标跟踪与违规检测系统API",
        "version": "1.0.0",
        "docs": "/docs" if settings.DEBUG else None,
        "status": "running"
    }


@app.get("/health")
async def health_check():
    return {"status": "healthy"}


# Startup event
@app.on_event("startup")
async def startup_event():
    """
    Initialize database tables on startup.
    """
    try:
        create_tables()
        print("Database tables initialized successfully")
    except Exception as e:
        print(f"Error initializing database tables: {e}")


if __name__ == "__main__":
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=8000,
        reload=settings.DEBUG,
        log_level="info" if settings.DEBUG else "warning"
    )

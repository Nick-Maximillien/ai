from fastapi import APIRouter
from app.monitor import snapshot

router = APIRouter()

@router.get("/engine/stats")
async def get_engine_stats():
    return snapshot()

"""File locations. Override with environment variables when deployed."""
import os
from pathlib import Path

ROOT = Path(os.environ.get("APP_ROOT", Path(__file__).resolve().parent.parent))
RESULTS = ROOT / "results"
DATA = ROOT / "data"
# the market listener's SQLite database (keep it on a volume in Docker)
LISTENER_DB = Path(os.environ.get("LISTENER_DB", DATA / "market_listener.db"))

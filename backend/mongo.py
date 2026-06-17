import os
from datetime import datetime

from dotenv import load_dotenv
from pymongo import MongoClient


load_dotenv()

MONGO_URI = os.getenv("MONGO_URI")
if not MONGO_URI:
    raise RuntimeError("MONGO_URI is not set. Please configure it in .env.")

_client = MongoClient(MONGO_URI)
_db = _client.get_default_database()


def get_db():
    return _db


def utc_now():
    return datetime.utcnow().isoformat()

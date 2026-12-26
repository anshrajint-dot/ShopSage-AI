"""SQLAlchemy tables. SQLite by default; set DATABASE_URL for PostgreSQL."""
import json, os
from pathlib import Path
from sqlalchemy import JSON, Column, DateTime, Float, ForeignKey, Integer, String, Text, create_engine, func
from sqlalchemy.orm import declarative_base, sessionmaker

ROOT = Path(__file__).resolve().parents[2]
engine = create_engine(os.getenv("DATABASE_URL", f"sqlite:///{ROOT/'backend'/'shopsage.db'}"))
Session = sessionmaker(engine)
Base = declarative_base()

class User(Base):
    __tablename__ = "users"
    id = Column(Integer, primary_key=True); name = Column(String(80)); budget = Column(Integer)

class Product(Base):
    __tablename__ = "products"
    id = Column(Integer, primary_key=True); name = Column(String(120)); category = Column(String(60))
    price = Column(Integer); description = Column(Text)

class Review(Base):
    __tablename__ = "reviews"
    id = Column(Integer, primary_key=True); product_id = Column(ForeignKey("products.id"), index=True)
    text = Column(Text); rating = Column(Integer); positive_prob = Column(Float)
    created_at = Column(DateTime, server_default=func.now())

class Interaction(Base):
    __tablename__ = "interactions"
    id = Column(Integer, primary_key=True); user_id = Column(ForeignKey("users.id"), index=True)
    product_id = Column(ForeignKey("products.id"))

class Recommendation(Base):
    __tablename__ = "recommendations"
    id = Column(Integer, primary_key=True); user_id = Column(Integer, index=True)
    items = Column(JSON); created_at = Column(DateTime, server_default=func.now())

def init(sentiment):
    Base.metadata.create_all(engine)
    with Session.begin() as s:
        if s.query(Product).first():
            return
        d = json.load(open(ROOT/"data/catalog.json"))
        s.add_all([User(**u) for u in d["users"]])
        s.add_all([Product(**p) for p in d["products"]]); s.flush()
        probs = sentiment.positive_probs([r["text"] for r in d["reviews"]])
        s.add_all([Review(**r, positive_prob=p) for r, p in zip(d["reviews"], probs)])
        s.add_all([Interaction(**x) for x in d["interactions"]])

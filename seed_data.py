import os
import duckdb
import pandas as pd
import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from sentence_transformers import SentenceTransformer
from config import DATA_DIR, DUCKDB_PATH, QDRANT_PATH, COLLECTION_NAME, EMBEDDING_MODEL

def seed_all():
    os.makedirs(DATA_DIR, exist_ok=True)

    # 1. Seed DuckDB with Sales & Inventory ERP tables
    con = duckdb.connect(DUCKDB_PATH)
    np.random.seed(42)

    regions = ["North", "South", "West", "East"]
    categories = ["Electronics", "Industrial Sensors", "Networking"]
    rows = []

    for month in range(1, 10):  # Jan to Sep 2026
        for region in regions:
            for cat in categories:
                base_rev = np.random.uniform(80000, 140000)
                discount = 0.08 if not (region == "North" and month >= 7) else 0.24
                freight_cost = 4500 if not (region == "North" and month >= 7) else 14200
                cogs = base_rev * 0.52
                net_rev = base_rev * (1 - discount)
                gross_profit = net_rev - cogs - freight_cost
                rows.append({
                    "month": f"2026-{month:02d}",
                    "quarter": f"Q{(month - 1)//3 + 1}",
                    "region": region,
                    "category": cat,
                    "gross_revenue": round(base_rev, 2),
                    "discount_rate": round(discount, 3),
                    "net_revenue": round(net_rev, 2),
                    "cogs": round(cogs, 2),
                    "freight_cost": round(freight_cost, 2),
                    "gross_profit": round(gross_profit, 2),
                    "margin_pct": round((gross_profit / net_rev) * 100, 2),
                })

    df_sales = pd.DataFrame(rows)
    con.execute("CREATE OR REPLACE TABLE sales_performance AS SELECT * FROM df_sales")
    con.close()

    # 2. Seed Local Qdrant with SOPs, Supplier Contracts & Strategy Memos
    docs = [
        {
            "id": 1,
            "source": "SOP-FIN-04: Discount Governance",
            "text": "Regional sales managers may authorize discounts up to 12% without VP approval. Discounts above 15% require offsetting volume commitments of at least 20% or margin protection rebates."
        },
        {
            "id": 2,
            "source": "LOG-2026-Q3: North Hub Freight Advisory",
            "text": "Effective July 2026, primary rail carrier delays in the North region forced emergency air-freight routing for Industrial Sensors and Electronics, increasing per-shipment logistics overhead by ~215%."
        },
        {
            "id": 3,
            "source": "STRAT-PLAYBOOK-09: Margin Recovery Levers",
            "text": "When regional gross margins drop below 25%, recommended interventions include: (1) capping promotional discounts at 12%, (2) shifting non-urgent replenishment to secondary ground LTL carriers (cuts freight cost by ~45%), and (3) bundling high-margin Networking accessories."
        }
    ]

    encoder = SentenceTransformer(EMBEDDING_MODEL)
    client = QdrantClient(path=QDRANT_PATH)
    client.recreate_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=384, distance=Distance.COSINE),
    )

    points = []
    for doc in docs:
        vec = encoder.encode(doc["text"]).tolist()
        points.append(PointStruct(id=doc["id"], vector=vec, payload=doc))

    client.upsert(collection_name=COLLECTION_NAME, points=points)
    client.close()
    print("Seeded DuckDB and Qdrant successfully.")

if __name__ == "__main__":
    seed_all()
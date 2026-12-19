"""Compute sentence embeddings for all 1,138 raw abstracts (order as in the JSON file). Needs sentence-transformers."""
import time
from pathlib import Path
import numpy as np, pandas as pd
from sentence_transformers import SentenceTransformer
HERE = Path(__file__).resolve().parent
df = pd.read_json(HERE / "data" / "classified_abstracts.json", dtype=str)
(HERE / "embeddings").mkdir(exist_ok=True)
for name in ["allenai-specter", "all-mpnet-base-v2"]:
    t = time.time()
    m = SentenceTransformer(name)
    E = m.encode(df["Abstract"].tolist(), batch_size=16, show_progress_bar=False, normalize_embeddings=True)
    np.save(HERE / "embeddings" / f"emb_{name}.npy", E)
    print(name, E.shape, round(time.time() - t), "s")

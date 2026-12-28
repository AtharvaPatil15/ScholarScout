"""Optional: keep the vectors in Pinecone (VECTOR_STORE=pinecone). Text stays local."""

import os

from .library import Library

BATCH = 200


def index_name() -> str:
    name = os.environ.get("PINECONE_INDEX", "").strip()
    if not name or not os.environ.get("PINECONE_API_KEY", "").strip():
        raise SystemExit("Set PINECONE_API_KEY and PINECONE_INDEX in .env.")
    return name


def open_index(dimension: int, client=None):
    from pinecone import Pinecone, ServerlessSpec

    client = client or Pinecone(api_key=os.environ["PINECONE_API_KEY"].strip())
    name = index_name()
    if not client.has_index(name):
        client.create_index(
            name=name,
            dimension=dimension,
            metric="cosine",
            spec=ServerlessSpec(
                cloud=os.environ.get("PINECONE_CLOUD", "aws"),
                region=os.environ.get("PINECONE_REGION", "us-east-1"),
            ),
        )
    return client.Index(name)


def push(library: Library, index) -> int:
    for start in range(0, len(library), BATCH):
        rows = library.vectors[start : start + BATCH]
        index.upsert(
            vectors=[{"id": str(start + n + 1), "values": row.tolist()} for n, row in enumerate(rows)]
        )
    return len(library)


class PineconeLibrary(Library):
    """The same search, with the by-meaning ranking answered by Pinecone."""

    def __init__(self, folder, index=None):
        super().__init__(folder)
        self.index = index or open_index(self.vectors.shape[1])

    def by_meaning(self, vector, limit=50):
        response = self.index.query(vector=list(map(float, vector)), top_k=limit)
        return [(int(m.id), float(m.score)) for m in response.matches if int(m.id) <= len(self)]

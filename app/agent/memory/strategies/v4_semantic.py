"""v4: reuse v3's write lifecycle and retrieve with local semantic embeddings."""

from app.agent.memory.manager import MemoryManager
from app.agent.memory.multi_view import MIN_COSINE, MultiViewMemoryRetriever
from app.agent.memory.strategies.v3_long_term import LongTermMemoryStrategy
from app.rag.embedders.local_bge import LocalBGEEmbedder


class SemanticMemoryStrategy(LongTermMemoryStrategy):
    name = "v4_semantic"

    def __init__(
        self,
        manager: MemoryManager,
        embedder: LocalBGEEmbedder,
        *,
        min_cosine: float = MIN_COSINE,
    ):
        super().__init__(manager)
        manager.retriever = MultiViewMemoryRetriever(
            manager.store, embedder, view="dense", min_cosine=min_cosine
        )

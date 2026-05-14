import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

from src.config import EMBEDDING_MODEL, FAISS_INDEX_TYPE, RAG_TOP_K
from src.db.database import get_transcript_for_meeting
from src.intelligence.llm_client import LLMClient
from src.intelligence.prompt_templates import build_rag_qa_prompt
from src.utils.logging_setup import get_logger

logger = get_logger(__name__)


class RAGEngine:
    def __init__(self):
        self.embedder = SentenceTransformer(EMBEDDING_MODEL)
        self.indexes = {}
        self.chunks = {}
        self.client = LLMClient()
        logger.info("RAG engine initialized (%s)", EMBEDDING_MODEL)

    def build_index(self, meeting_id):
        utterances = get_transcript_for_meeting(meeting_id)
        if not utterances:
            return

        texts = []
        chunk_list = []
        for u in utterances:
            text = u["text"].strip()
            if not text:
                continue
            texts.append(text)
            chunk_list.append({
                "speaker": u["speaker"],
                "start_time": u["start_time"],
                "end_time": u["end_time"],
                "text": text,
            })

        if not texts:
            return

        embeddings = self.embedder.encode(texts, normalize_embeddings=True).astype(np.float32)
        dim = embeddings.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(embeddings)
        self.indexes[meeting_id] = index
        self.chunks[meeting_id] = chunk_list
        logger.info("RAG index built for %s: %d chunks, dim=%d", meeting_id, len(chunk_list), dim)

    def query(self, meeting_id, question, k=None):
        if k is None:
            k = RAG_TOP_K
        if meeting_id not in self.indexes:
            self.build_index(meeting_id)
        if meeting_id not in self.indexes:
            return {"answer": "No transcript available for Q&A.", "sources": []}

        index = self.indexes[meeting_id]
        chunks = self.chunks[meeting_id]
        q_emb = self.embedder.encode([question], normalize_embeddings=True).astype(np.float32)
        scores, indices = index.search(q_emb, min(k, len(chunks)))

        retrieved = [chunks[i] for i in indices[0] if i >= 0 and i < len(chunks)]
        if not retrieved:
            return {"answer": "No relevant transcript chunks found.", "sources": []}

        system, user = build_rag_qa_prompt(question, retrieved)
        answer = self.client.generate(system, user)

        return {
            "answer": answer,
            "sources": retrieved,
        }

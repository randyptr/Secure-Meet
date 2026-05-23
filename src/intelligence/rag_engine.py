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
            # Include speaker name in embedding text for speaker-aware retrieval
            embed_text = f"{u['speaker']} said: {text}"
            texts.append(embed_text)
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

    def _detect_speaker(self, question, chunks):
        """Check if the question mentions a specific speaker name."""
        question_lower = question.lower()
        speakers = set(c["speaker"] for c in chunks)
        for speaker in speakers:
            if speaker.lower() in question_lower:
                return speaker
        return None

    def query(self, meeting_id, question, k=None):
        if k is None:
            k = RAG_TOP_K
        if meeting_id not in self.indexes:
            self.build_index(meeting_id)
        if meeting_id not in self.indexes:
            return {"answer": "No transcript available for Q&A.", "sources": []}

        index = self.indexes[meeting_id]
        chunks = self.chunks[meeting_id]

        # Check if question is about a specific speaker
        target_speaker = self._detect_speaker(question, chunks)

        if target_speaker:
            # Filter to only this speaker's chunks, search within those
            speaker_indices = [i for i, c in enumerate(chunks) if c["speaker"] == target_speaker]
            if speaker_indices:
                speaker_chunks = [chunks[i] for i in speaker_indices]
                # Build a temporary index for just this speaker
                speaker_texts = [f"{c['speaker']} said: {c['text']}" for c in speaker_chunks]
                speaker_embeddings = self.embedder.encode(speaker_texts, normalize_embeddings=True).astype(np.float32)
                speaker_index = faiss.IndexFlatIP(speaker_embeddings.shape[1])
                speaker_index.add(speaker_embeddings)

                q_emb = self.embedder.encode([question], normalize_embeddings=True).astype(np.float32)
                n_results = min(k, len(speaker_chunks))
                scores, indices = speaker_index.search(q_emb, n_results)
                retrieved = [speaker_chunks[i] for i in indices[0] if 0 <= i < len(speaker_chunks)]
            else:
                retrieved = []
        else:
            # Normal search across all chunks
            q_emb = self.embedder.encode([question], normalize_embeddings=True).astype(np.float32)
            scores, indices = index.search(q_emb, min(k, len(chunks)))
            retrieved = [chunks[i] for i in indices[0] if 0 <= i < len(chunks)]

        if not retrieved:
            return {"answer": "No relevant transcript chunks found.", "sources": []}

        system, user = build_rag_qa_prompt(question, retrieved)
        answer = self.client.generate(system, user)

        return {
            "answer": answer,
            "sources": retrieved,
        }

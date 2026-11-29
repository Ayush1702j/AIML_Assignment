"""
CardioGuard AI - Clinical Retrieval-Augmented Generation (RAG) Engine
Combines TF-IDF / Sublinear Vector Search with Clinical Knowledge Base Chunks
Provides Grounded Medical Synthesis and Optional Gemini API Integration
"""

import os
import re
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Default Knowledge Base Directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
KB_DIR = os.path.join(BASE_DIR, "knowledge_base")


class ClinicalRAGEngine:
    def __init__(self, kb_dir: str = KB_DIR):
        self.kb_dir = kb_dir
        self.chunks = []
        self.vectorizer = None
        self.chunk_matrix = None
        self.is_indexed = False
        self._build_index()

    def _build_index(self):
        """Load markdown files from knowledge base, chunk by headings, and build TF-IDF index."""
        if not os.path.exists(self.kb_dir):
            os.makedirs(self.kb_dir, exist_ok=True)
            return

        documents = []
        for fname in os.listdir(self.kb_dir):
            if fname.endswith(".md") or fname.endswith(".txt"):
                fpath = os.path.join(self.kb_dir, fname)
                try:
                    with open(fpath, "r", encoding="utf-8") as f:
                        text = f.read()
                    documents.append((fname, text))
                except Exception as e:
                    print(f"Error reading {fname}: {e}")

        # Chunk documents by Markdown H2 / H3 headers
        self.chunks = []
        for fname, doc_text in documents:
            doc_title = fname.replace("_", " ").replace(".md", "").title()
            sections = re.split(r'\n(?=##?\s+)', doc_text)
            for sec in sections:
                sec = sec.strip()
                if not sec:
                    continue
                # Extract header line
                lines = sec.split("\n")
                header_line = lines[0].replace("#", "").strip() if lines[0].startswith("#") else "General Guidelines"
                body = "\n".join(lines[1:]).strip() if len(lines) > 1 else sec
                if len(body) < 30:
                    continue
                
                chunk_dict = {
                    "doc_title": doc_title,
                    "file_name": fname,
                    "section": header_line,
                    "text": body,
                    "full_chunk": f"[{doc_title} | {header_line}]\n{body}"
                }
                self.chunks.append(chunk_dict)

        if not self.chunks:
            return

        # Vectorize chunks with sublinear TF and n-grams
        corpus = [c["full_chunk"] for c in self.chunks]
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            sublinear_tf=True,
            stop_words='english',
            min_df=1
        )
        self.chunk_matrix = self.vectorizer.fit_transform(corpus)
        self.is_indexed = True

    def retrieve(self, query: str, top_k: int = 3):
        """Retrieve the top-k most relevant knowledge chunks for a clinical/ML query."""
        if not self.is_indexed or not self.chunks:
            return []

        query_vec = self.vectorizer.transform([query])
        similarities = cosine_similarity(query_vec, self.chunk_matrix)[0]
        
        # Sort by similarity descending
        ranked_indices = np.argsort(similarities)[::-1][:top_k]
        results = []
        for idx in ranked_indices:
            score = float(similarities[idx])
            chunk = self.chunks[idx].copy()
            chunk["score"] = round(score, 4)
            chunk["score_pct"] = f"{round(score * 100, 1)}%"
            results.append(chunk)
        return results

    def _synthesize_local_response(self, query: str, retrieved_chunks: list, patient_context: dict = None) -> str:
        """Deterministic local clinical synthesis engine providing grounded explanations."""
        if not retrieved_chunks or retrieved_chunks[0]["score"] < 0.05:
            return (
                "### 🔍 Clinical Synthesis\n"
                "I searched the CardioGuard Clinical Knowledge Base, but could not find high-confidence "
                "guidelines directly addressing this query. Please check your query terms or try one of the "
                "preset clinical queries regarding blood pressure, cholesterol, angina types, or ML algorithms."
            )

        top_chunk = retrieved_chunks[0]
        top_section = top_chunk["section"]
        top_doc = top_chunk["doc_title"]

        response_parts = []
        response_parts.append(f"### 🩺 Grounded Clinical & Algorithmic Synthesis")
        response_parts.append(
            f"*Primary Source:* **{top_doc}** | *Section:* `{top_section}` (*Match Confidence: {top_chunk['score_pct']}*)\n"
        )

        # Synthesize key findings from top chunks
        response_parts.append("#### 📌 Key Evidentiary Findings:")
        for idx, chunk in enumerate(retrieved_chunks[:2]):
            preview = chunk["text"].split("\n")[0].strip()
            # Clean markdown bullets if present
            preview = re.sub(r'^[*\-#\s]+', '', preview)
            response_parts.append(f"- **{chunk['section']}:** {preview}")

        # Detailed Body extract
        body_extract = top_chunk["text"][:600]
        if len(top_chunk["text"]) > 600:
            body_extract += "..."
        response_parts.append(f"\n#### 📖 Comprehensive Guideline Context:\n> {body_extract.replace(chr(10), chr(10) + '> ')}\n")

        # Patient Context Integration if provided
        if patient_context:
            age = patient_context.get("age", 58)
            trestbps = patient_context.get("trestbps", 140)
            chol = patient_context.get("chol", 260)
            oldpeak = patient_context.get("oldpeak", 2.0)
            thal = patient_context.get("thal", 7.0)
            risk_prob = patient_context.get("risk_prob", 88.5)

            response_parts.append("#### 👤 Current Patient Correlation:")
            findings = []
            if trestbps >= 140:
                findings.append(f"• **Blood Pressure ({trestbps} mmHg):** Stage-2 Hypertension detected (AHA/ACC threshold $\\ge 140$). Dual pharmacological therapy recommended.")
            if chol >= 240:
                findings.append(f"• **Serum Cholesterol ({chol} mg/dl):** Hypercholesterolemia detected ($\\ge 240$ mg/dl). Significant atherogenic plaque acceleration.")
            if oldpeak >= 1.5:
                findings.append(f"• **Exercise ST Depression ({oldpeak} mm):** Clinically significant subendocardial ischemia ($\\ge 1.0$ mm threshold).")
            if thal == 7.0:
                findings.append(f"• **Nuclear Scintigraphy (thal=7.0):** Reversible myocardial perfusion defect. High urgency for coronary angiography.")

            if findings:
                response_parts.append("\n".join(findings))
                response_parts.append(f"\n*Overall Stratified Risk Score:* **{risk_prob:.1f}%** (High Priority Triage)")
            else:
                response_parts.append(f"Patient vitals (Age {age}, BP {trestbps} mmHg, Chol {chol} mg/dl) are within controlled ranges. Overall calculated risk: **{risk_prob:.1f}%**.")

        # Clinical Action Pathway / Conclusion
        response_parts.append(
            "\n#### ⚡ Recommended Clinical / Algorithmic Action Pathway:\n"
            "1. **Validation:** Cross-reference model probabilities across ensemble models (Random Forest and Gradient Boosting) to ensure agreement.\n"
            "2. **Safety Protocol:** False Negatives carry irreversible morbidity risks (>20x penalty). If risk probability exceeds 45%, maintain continuous telemetry and schedule cardiology consultation."
        )

        return "\n".join(response_parts)

    def generate_answer(self, query: str, patient_context: dict = None, api_key: str = None) -> dict:
        """
        Executes full RAG workflow:
        1. Retrieval of top-k knowledge base chunks.
        2. Synthesis using Gemini API if key is available, else local clinical engine.
        3. Returns answer and citation metadata.
        """
        retrieved_chunks = self.retrieve(query, top_k=3)

        # Attempt Gemini API synthesis if key is present
        api_key = api_key or os.getenv("GEMINI_API_KEY")
        if api_key:
            try:
                from google import genai
                from google.genai import types

                client = genai.Client(api_key=api_key)
                context_str = "\n\n".join([c["full_chunk"] for c in retrieved_chunks])
                patient_str = f"Current Patient Data: {patient_context}" if patient_context else "No active patient selected."

                prompt = f"""You are CardioGuard AI, a board-certified Clinical Decision Support Assistant.
Answer the following physician/academic question using the provided retrieved knowledge base context.

QUESTION:
{query}

PATIENT CONTEXT:
{patient_str}

RETRIEVED KNOWLEDGE BASE CONTEXT:
{context_str}

REQUIREMENTS:
- Ground your answer strictly in the retrieved clinical and machine learning guidelines.
- Quote or cite the specific sections and documents used.
- If patient context is provided, explain the specific diagnostic risks (e.g. Stage 2 HTN, ST depression, reversible thal defect).
- Structure your response cleanly with markdown headings, bullet points, and clinical actionable pathways.
"""
                response = client.models.generate_content(
                    model="gemini-2.5-flash",
                    contents=prompt
                )
                if response and response.text:
                    return {
                        "answer": response.text,
                        "retrieved_chunks": retrieved_chunks,
                        "engine_mode": "Gemini 2.5 Flash (Grounded RAG)"
                    }
            except Exception as e:
                # Fallback to local engine on any API error
                print(f"Gemini API generation failed, falling back to local engine: {e}")

        # Local deterministic synthesis
        local_answer = self._synthesize_local_response(query, retrieved_chunks, patient_context)
        return {
            "answer": local_answer,
            "retrieved_chunks": retrieved_chunks,
            "engine_mode": "Local Clinical Knowledge Synthesis Engine (Grounded TF-IDF Cosine Space)"
        }


# Singleton instance for quick access
rag_engine = ClinicalRAGEngine()

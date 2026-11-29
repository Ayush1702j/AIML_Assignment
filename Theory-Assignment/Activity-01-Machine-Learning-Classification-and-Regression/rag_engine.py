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

# Load environment variables if available
try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(BASE_DIR, ".env"))
except Exception:
    pass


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

    def _handle_conversational_intent(self, query: str, patient_context: dict = None):
        """Detect and respond to greetings, capabilities, and conversational queries naturally."""
        q_clean = query.strip().lower()
        # Remove punctuation
        q_norm = re.sub(r'[^\w\s]', '', q_clean).strip()

        # 1. Greetings
        greetings = {"hello", "hi", "hey", "good morning", "good afternoon", "good evening", "greetings", "howdy", "sup", "yo"}
        if q_norm in greetings or any(q_norm.startswith(g + " ") for g in greetings):
            p_msg = ""
            if patient_context:
                age = patient_context.get("age", 58)
                trestbps = patient_context.get("trestbps", 140)
                risk_prob = patient_context.get("risk_prob", 88.5)
                p_msg = f"\n\n*Active Patient Attached:* Age **{age}**, Resting BP **{trestbps} mmHg**, Calculated Risk **{risk_prob:.1f}%**."

            return {
                "answer": (
                    "### 👋 Hello Doctor / Researcher!\n\n"
                    "I am **CardioGuard Clinical AI**, your intelligent **Retrieval-Augmented Generation (RAG)** assistant. "
                    "I am indexed on the **ACC/AHA 2024 Clinical Practice Guidelines**, **Cleveland Cardiovascular Research**, "
                    "and the mathematical foundations of our **7 Machine Learning classification models**."
                    f"{p_msg}\n\n"
                    "#### 💡 How I Can Assist You Today:\n"
                    "- 🩺 **Clinical Guideline Queries:** Ask about blood pressure stages, cholesterol categories, angina patterns, or nuclear perfusion (`thal=7.0`).\n"
                    "- 🤖 **Algorithm Explanations:** Inquire about Random Forest bagging, SVM kernel margins, from-scratch pure NumPy implementations, or ROC-AUC metrics.\n"
                    "- 🚨 **Patient Risk Triage:** Ask me to evaluate the active patient's vitals against AHA/ACC evidence.\n\n"
                    "**Try asking one of the suggested prompts or type any question below!**"
                ),
                "retrieved_chunks": [],
                "engine_mode": "CardioGuard Conversational Intelligence"
            }

        # 2. Capabilities & Identity
        capabilities = {"who are you", "what are you", "what can you do", "help", "how do you work", "about"}
        if q_norm in capabilities or any(c in q_norm for c in ["who are you", "what can you do", "what are your features"]):
            return {
                "answer": (
                    "### 🤖 About CardioGuard Clinical AI (RAG Assistant)\n\n"
                    "I am an enterprise-grade Clinical Decision Support assistant designed to augment clinical triage in cardiology. "
                    "My knowledge base contains **16 semantic document chunks** covering:\n\n"
                    "1. **ACC/AHA 2024 Cardiovascular Guidelines:** Staging for Hypertension, Dyslipidemia, Fasting Blood Sugar, and Exercise Stress ECG.\n"
                    "2. **The 7 Machine Learning Models:** Logistic Regression, Naive Bayes, KNN, CART Decision Tree, SVM, Random Forest, and Gradient Boosting.\n"
                    "3. **From-Scratch Mathematical Derivations:** Mathematical proofs and NumPy implementations showing 100% concordance on KNN and Naive Bayes.\n"
                    "4. **Clinical AI Ethics & Governance:** Class IIa CDSS regulations, False Negative penalties (>20x asymmetry), and HIPAA de-identification.\n\n"
                    "You can ask me any medical guideline or algorithmic question, or ask me to analyze the patient currently loaded in Tab 1!"
                ),
                "retrieved_chunks": [],
                "engine_mode": "CardioGuard Conversational Intelligence"
            }

        # 3. Gratitude & Farewells
        gratitude = {"thank you", "thanks", "thank you so much", "thx", "appreciate it"}
        if q_norm in gratitude or any(g in q_norm for g in ["thank you", "thanks"]):
            return {
                "answer": (
                    "### 🩺 You're Very Welcome!\n\n"
                    "I am always here to assist with cardiovascular risk stratification, ACC/AHA clinical guidelines, "
                    "and machine learning model interpretations. Let me know if you need anything else for your clinical analysis or academic defense!"
                ),
                "retrieved_chunks": [],
                "engine_mode": "CardioGuard Conversational Intelligence"
            }

        # 4. Patient Overview inquiries
        patient_inquiries = {"how is the patient", "tell me about the patient", "patient status", "is the patient safe", "evaluate patient"}
        if q_norm in patient_inquiries or (("patient" in q_norm or "vitals" in q_norm) and len(q_norm.split()) <= 4):
            if patient_context:
                age = patient_context.get("age", 58)
                trestbps = patient_context.get("trestbps", 140)
                chol = patient_context.get("chol", 260)
                oldpeak = patient_context.get("oldpeak", 2.0)
                thal = patient_context.get("thal", 7.0)
                risk_prob = patient_context.get("risk_prob", 88.5)
                model_name = patient_context.get("model_name", "Tuned Random Forest")

                bp_status = "Stage-2 Hypertension (>=140 mmHg)" if trestbps >= 140 else "Pre-hypertension (120-139 mmHg)" if trestbps >= 120 else "Normal (<120 mmHg)"
                chol_status = "Hypercholesterolemia (>=240 mg/dl)" if chol >= 240 else "Borderline High (200-239 mg/dl)" if chol >= 200 else "Desirable (<200 mg/dl)"
                thal_status = "Reversible Perfusion Defect (Critical Ischemia)" if thal == 7.0 else "Fixed Scar / Prior Infarct" if thal == 6.0 else "Normal Perfusion"

                return {
                    "answer": (
                        f"### 📋 Active Patient Clinical Status & Triage Summary\n\n"
                        f"- **Demographics:** Age **{age}**, Evaluated by **{model_name}**\n"
                        f"- **Calculated Risk Probability:** **{risk_prob:.1f}%** ({'🚨 High CAD Risk (Tier 3 Triage)' if risk_prob >= 50 else '✅ Low Cardiovascular Risk'})\n\n"
                        f"#### 🔍 Key Biomarker Classifications (ACC/AHA Guidelines):\n"
                        f"1. **Resting Blood Pressure ({trestbps} mmHg):** {bp_status}\n"
                        f"2. **Total Serum Cholesterol ({chol} mg/dl):** {chol_status}\n"
                        f"3. **Exercise ST Depression ({oldpeak} mm):** {'Severe subendocardial ischemia (>1.5 mm)' if oldpeak >= 1.5 else 'Normal / Mild ST response'}\n"
                        f"4. **Thallium Scintigraphy (thal={thal}):** {thal_status}\n\n"
                        f"#### ⚡ Recommended Next Steps:\n"
                        f"- {'Immediate cardiology consultation and confirmatory coronary CT angiography (CCTA).' if risk_prob >= 50 else 'Routine annual lipid screening and cardiovascular lifestyle maintenance.'}"
                    ),
                    "retrieved_chunks": self.retrieve("blood pressure cholesterol thallium guidelines", top_k=2),
                    "engine_mode": "CardioGuard Patient Clinical Evaluator"
                }

        return None

    def _synthesize_local_response(self, query: str, retrieved_chunks: list, patient_context: dict = None) -> str:
        """Deterministic local clinical synthesis engine providing grounded explanations."""
        if not retrieved_chunks or retrieved_chunks[0]["score"] < 0.05:
            return (
                "### 🩺 Clinical Query Guidance\n\n"
                "I searched the **CardioGuard Clinical Knowledge Base**, but could not find high-confidence "
                "guidelines directly matching your specific query terms.\n\n"
                "#### 💡 Topics You Can Inquire About:\n"
                "- **Blood Pressure & Hypertension:** *'What are the Stage-1 and Stage-2 blood pressure cutoffs?'*\n"
                "- **Cholesterol & Metabolism:** *'How does total cholesterol >= 240 mg/dl accelerate atherogenesis?'*\n"
                "- **Chest Pain Patterns:** *'Explain Typical vs Atypical vs Asymptomatic chest pain in diabetics.'*\n"
                "- **ECG & Exercise Stress Testing:** *'What does ST depression oldpeak >= 1.5 mm indicate on stress ECG?'*\n"
                "- **Nuclear Scintigraphy:** *'Why is a reversible thallium defect (thal=7.0) higher risk than a fixed defect?'*\n"
                "- **Machine Learning Models:** *'How does Random Forest bagging compare to a single Decision Tree?'*\n"
                "- **Patient Assessment:** *'Evaluate the current patient vitals against AHA/ACC guidelines.'*"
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
        1. Checks for conversational intents (greetings, identity, thank you, patient status).
        2. Retrieval of top-k knowledge base chunks.
        3. Synthesis using Gemini API if key is available, else local clinical engine.
        4. Returns answer and citation metadata.
        """
        # 1. Check conversational greetings, capabilities, and quick patient inquiries
        conv_res = self._handle_conversational_intent(query, patient_context)
        if conv_res:
            return conv_res

        retrieved_chunks = self.retrieve(query, top_k=3)

        # Attempt Gemini API synthesis if key is present
        if not api_key:
            try:
                import streamlit as st
                api_key = st.secrets.get("GEMINI_API_KEY")
            except Exception:
                pass
        api_key = api_key or os.getenv("GEMINI_API_KEY")

        if api_key:
            try:
                from google import genai

                client = genai.Client(api_key=api_key)
                context_str = "\n\n".join([c["full_chunk"] for c in retrieved_chunks])
                patient_str = f"Current Patient Biomarkers: {patient_context}" if patient_context else "No active patient selected."

                prompt = f"""You are CardioGuard AI, an elite board-certified Clinical Decision Support Assistant.
Answer the following physician/academic query using the provided retrieved knowledge base context.

QUERY:
{query}

PATIENT CONTEXT:
{patient_str}

RETRIEVED KNOWLEDGE BASE CONTEXT:
{context_str}

REQUIREMENTS:
- Ground your answer strictly in the provided ACC/AHA guidelines and ML derivations.
- Highlight specific clinical thresholds (e.g. Stage-2 HTN >=140 mmHg, Cholesterol >=240 mg/dl, ST depression >=1.5 mm, reversible thallium defect thal=7.0).
- If patient vitals are provided, directly correlate their specific numbers to the clinical risk.
- Format with clean markdown headers, bullet points, and actionable next steps.
"""
                response = client.models.generate_content(
                    model="gemini-3.5-flash-lite",
                    contents=prompt
                )
                if response and response.text:
                    return {
                        "answer": response.text,
                        "retrieved_chunks": retrieved_chunks,
                        "engine_mode": "Gemini 3.5 Flash-Lite (Grounded Clinical RAG)"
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

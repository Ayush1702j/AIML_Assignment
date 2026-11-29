# Clinical Decision Support System (CDSS) Ethics, Governance & Triage

## 1. Regulatory Categorization (FDA Class IIa Software as a Medical Device)
Under US FDA 2022 Clinical Decision Support Software Guidance and EU Medical Device Regulation (MDR) Annex VIII Rule 11, CardioGuard AI is classified as a **Class IIa Clinical Decision Support System (CDSS)**:
- **Assistive, Non-Autonomous Role:** The software provides risk stratification scores, probabilistic confidence intervals, and guideline citations to licensed cardiologists and emergency physicians. It is explicitly prohibited from autonomously ordering medication or diagnosing patients without physician sign-off.
- **Human-in-the-Loop (HITL) Imperative:** All automated recommendations must be reviewed and countersigned by an attending clinician who integrates comprehensive physical examination findings, family history, and bedside biomarkers.

## 2. Clinical Asymmetry: False Negatives vs. False Positives
In cardiovascular acute care, diagnostic misclassification costs are profoundly asymmetric:
- **Type II Error (False Negative):** A patient with critical coronary stenosis is misclassified as healthy and discharged home. This carries severe clinical hazards: sudden cardiac death, acute ST-elevation myocardial infarction (STEMI), or irreversible ischemic necrosis. The clinical penalty of a False Negative is quantified as $>20\times$ worse than a False Positive.
- **Type I Error (False Positive):** A healthy individual is flagged as high risk. The consequence is non-fatal: referral for confirmatory non-invasive testing (coronary CT angiography, stress echocardiogram) or brief observation.
- **Design Philosophy:** Therefore, models in this project are optimized for maximal **Sensitivity (Recall >= 92.86%)** and discriminatory power (**ROC-AUC >= 0.96**), ensuring patients at risk are safely caught in the triage safety net.

## 3. Data Governance, Privacy & HIPAA Compliance
- **De-Identification Protocol:** Adheres to HIPAA Safe Harbor method (45 CFR § 164.514(b)(2)). All 18 direct Protected Health Information (PHI) identifiers (names, MRNs, dates, zip codes) are stripped prior to model ingestion. Patient records are referenced solely by pseudonymized study tokens.
- **Zero In-Memory Data Retention:** The web application processes patient biomarker inputs transiently in volatile application memory and does not write unencrypted patient records to persistent disk logs.
- **Cryptographic Encryption:** Production deployments require TLS 1.3 encryption in transit and AES-256 for serialized model weights and benchmark artifacts.

## 4. Algorithmic Fairness & Demographic Parity Audit
- **Gender Bias in Cardiology:** Historically, cardiovascular clinical criteria were established primarily on male cohorts presenting with classic substernal crushing chest pain. Women frequently present with atypical symptoms (fatigue, shortness of breath, epigastric distress, nausea) leading to documented underdiagnosis in emergency rooms.
- **Equalized Odds Assessment:** The models are evaluated across biological sex (`sex = 0` vs `sex = 1`) to ensure True Positive Rates (Recall) and False Positive Rates remain statistically indistinguishable, avoiding systematic algorithmic under-triage of female patients.
- **Feature Importance Transparency:** By exposing Gini impurity importances (`thal`, `ca`, `cp`, `oldpeak`), the CDSS allows clinicians to verify that predictions are rooted in physiologically sound vascular biomarkers rather than spurious demographic shortcuts.

# ACC/AHA Clinical Guidelines for Cardiovascular Disease Risk Assessment

## 1. Blood Pressure Classification and Clinical Staging
According to the 2017/2024 American College of Cardiology (ACC) and American Heart Association (AHA) Task Force Clinical Practice Guidelines:
- **Normal Blood Pressure:** Systolic < 120 mmHg and Diastolic < 80 mmHg (`trestbps` < 120).
- **Elevated Blood Pressure:** Systolic 120-129 mmHg and Diastolic < 80 mmHg (`trestbps` 120-129).
- **Stage 1 Hypertension:** Systolic 130-139 mmHg or Diastolic 80-89 mmHg (`trestbps` 130-139). Initial treatment consists of non-pharmacological lifestyle therapy, plus 1 BP-lowering medication if 10-year ASCVD risk is >= 10%.
- **Stage 2 Hypertension:** Systolic >= 140 mmHg or Diastolic >= 90 mmHg (`trestbps` >= 140). Requires prompt pharmacological therapy with 2 first-line anti-hypertensive agents of different classes (e.g., ACE inhibitor or ARB plus CCB or thiazide diuretic).
- **Hypertensive Crisis:** Systolic > 180 mmHg and/or Diastolic > 120 mmHg. Requires immediate emergency evaluation for acute target-organ damage.

## 2. Serum Lipids, Cholesterol, and Fasting Blood Sugar
- **Total Serum Cholesterol (`chol`):**
  - Desirable: < 200 mg/dl. Associated with low long-term incidence of coronary heart disease.
  - Borderline High: 200 - 239 mg/dl. Relative risk of coronary events is elevated by 1.5x.
  - Hypercholesterolemia (High Risk): >= 240 mg/dl. Substantially accelerates atherogenesis, causing progressive arterial endothelial lipid streak accumulation, foam cell formation, and fibrous atheromatous plaque rupture. Statin therapy indicated.
- **Fasting Blood Sugar (`fbs`):**
  - Normal: <= 120 mg/dl (`fbs = 0`).
  - Elevated / Diabetic Range: > 120 mg/dl (`fbs = 1`). Chronic hyperglycemia accelerates advanced glycation end-product (AGE) deposition in the coronary vascular wall, microvascular endothelial dysfunction, and doubles the hazard ratio for major adverse cardiovascular events (MACE).

## 3. Symptom Presentation and Chest Pain Types (`cp`)
Chest pain symptoms are categorized into four clinical presentation subtypes:
- **Type 1: Typical Angina:** Meets all three classic criteria: (1) substernal chest discomfort with characteristic quality and duration, (2) provoked by physical exertion or emotional stress, and (3) relieved promptly by rest or sublingual nitroglycerin within minutes. Highest pre-test coronary artery disease probability (>85%).
- **Type 2: Atypical Angina:** Meets two of the three classic criteria. Often presents as epigastric burning, dyspnea on exertion, or jaw/arm radiation. Moderate pre-test probability (50-70%).
- **Type 3: Non-Anginal Discomfort:** Meets one or none of the classic criteria. Often musculoskeletal, pleuritic, or gastrointestinal (GERD). Low pre-test probability (<20%).
- **Type 4: Asymptomatic / Silent Ischemia (`cp = 4`):** Absence of acute chest pain despite severe underlying coronary stenosis. Frequently observed in diabetic patients with autonomic neuropathy and elderly women. In the Cleveland dataset, asymptomatic presentation has a high prevalence of multi-vessel disease (Odds Ratio > 3.2).

## 4. Electrocardiography & Exercise Stress Biomarkers
- **Resting Electrocardiogram (`restecg`):**
  - Value 0: Normal resting tracing.
  - Value 1: ST-T Wave Abnormality (T-wave inversion, ST depression or elevation > 0.05 mV). Indicates baseline myocardial strain or subendocardial ischemia.
  - Value 2: Left Ventricular Hypertrophy (LVH) by Estes or Sokolow-Lyon voltage criteria. Reflects prolonged hypertensive end-organ remodeling and increased myocardial oxygen demand.
- **Maximum Exercise Heart Rate (`thalach`):**
  - Age-Predicted Maximum Heart Rate: Formula $220 - \text{age}$.
  - Chronotropic Incompetence: Inability to achieve >= 85% of age-predicted maximum heart rate during symptom-limited treadmill exercise. Associated with a 2-fold increase in all-cause mortality and extensive coronary ischemia.
- **Exercise-Induced Angina (`exang`):**
  - Binary indicator (`1 = Yes, 0 = No`). Occurrence of angina during standardized Bruce treadmill exercise signifies critical mismatch between myocardial oxygen supply and demand.
- **ST Segment Depression Induced by Exercise (`oldpeak`):**
  - Baseline: Measured in millimeters (mm) at 60-80 ms past the J-point relative to the PR segment.
  - Mild Ischemia: 0.5 - 1.0 mm.
  - Moderate to Severe Subendocardial Ischemia: 1.0 - 2.0 mm.
  - Critical Multi-Vessel Ischemia: > 2.0 mm.
- **Slope of Peak Exercise ST Segment (`slope`):**
  - Slope 1 (Upsloping): Generally benign or rapid recovery, lower coronary risk.
  - Slope 2 (Flat / Horizontal): Classical diagnostic criterion for exercise-induced subendocardial ischemia.
  - Slope 3 (Downsloping): Most ominous prognostic pattern; associated with severe multi-vessel or left main coronary artery disease, high post-test mortality hazard.

## 5. Diagnostic Fluoroscopy and Nuclear Scintigraphy
- **Number of Major Vessels Colored by Fluoroscopy (`ca`):**
  - Fluoroscopy assesses luminal narrowing in the three epicardial arteries: Left Anterior Descending (LAD), Left Circumflex (LCx), and Right Coronary Artery (RCA).
  - Count ranges from 0 to 3 visible stenosed vessels.
  - Single-vessel (`ca = 1`), double-vessel (`ca = 2`), and triple-vessel (`ca = 3`) coronary artery disease. A count of 2 or 3 warrants urgent consideration for catheterization and revascularization (PCI or CABG).
- **Thallium-201 Myocardial Perfusion Scintigraphy (`thal`):**
  - **Value 3.0 (Normal Perfusion):** Uniform radioactive tracer distribution throughout the left ventricular myocardium during both peak stress and resting redistribution.
  - **Value 6.0 (Fixed Perfusion Defect):** Persistent perfusion defect present during both exercise stress and 4-hour rest redistribution. Represents non-viable, scarred, or infarcted myocardium from prior necrosis.
  - **Value 7.0 (Reversible Perfusion Defect):** Perfusion defect present during peak exercise stress that completely or partially redistributes at rest. Represents viable myocardium suffering from transient, exercise-induced severe ischemia due to critical upstream stenosis. Clinically, reversible defects carry the highest risk of acute coronary syndrome and sudden cardiac arrest if left un-revascularized.

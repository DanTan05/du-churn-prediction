# CSCI323 — Modern Artificial Intelligence: Project Reference

## Quick Reference

| Field | Detail |
|---|---|
| **Course** | CSCI323 — Modern Artificial Intelligence |
| **Institution** | University of Wollongong Dubai (UOWD) |
| **Instructors** | Dr. Milan Dordevic, Dr. Abdullah El Nokiti, Ms. Asma Damankesh, Ms. Syama Kurungodathil |
| **Semester** | Spring 2026 |
| **Deadline** | 21 June 2026 @ 23:55 |
| **Team Size** | 5 members |
| **Submission** | Report (PDF/Word) + Presentation (PDF/PPTX) + Code (.zip or repo link) via LMS |

---

## 1. Chosen Project Topic

**Customer Churn Prediction for du (UAE Telecom)**

Predict which du telecom customers are likely to cancel their subscription using machine learning. The system enables proactive retention outreach, reducing revenue loss from customer attrition.

### Company: du (Emirates Integrated Telecommunications Company)

- Major UAE telecom provider operating in a duopoly market alongside e& (Etisalat)
- Publicly listed company — annual reports and subscriber data available on their investor relations page
- Research focus: subscriber retention challenges, competitive pressure, cost of acquisition vs retention

### Dataset

- **Primary:** IBM Telco Customer Churn dataset from Kaggle
  - Source: `https://www.kaggle.com/datasets/blastchar/telco-customer-churn` (classic, 7,043 rows, 21 columns)
  - Alternative expanded version: `https://www.kaggle.com/datasets/yeanzc/telco-customer-churn-ibm-dataset` (includes satisfaction scores, churn reasons, CLTV)
- **Target variable:** `Churn` (binary — Yes/No)
- **Key features:** customerID, gender, SeniorCitizen, Partner, Dependents, tenure, PhoneService, MultipleLines, InternetService, OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport, StreamingTV, StreamingMovies, Contract, PaperlessBilling, PaymentMethod, MonthlyCharges, TotalCharges
- **Justification for using public dataset:** Must clearly justify that the dataset authentically represents du's problem context. Preference is given to real company data, but public datasets are accepted with proper justification.

### AI Techniques to Implement

1. **Logistic Regression** — baseline model for comparison
2. **Random Forest** — ensemble method, provides feature importance
3. **XGBoost (Gradient Boosting)** — expected best performer on tabular data
4. **Neural Network (MLP)** — demonstrates deep learning knowledge from course

### Technology Stack

- **Language:** Python
- **Core libraries:** pandas, numpy, scikit-learn, xgboost, matplotlib, seaborn, tensorflow/keras
- **Demo app:** Streamlit
- **Version control:** GitHub
- **Development:** Jupyter Notebooks (exploration), .py modules (production code)

---

## 2. Project Requirements (from Course Description)

### 2.1 Three Core Aspects

#### Aspect 1: Motivation and Problem Definition

Clearly articulate the business problem and justify why AI is appropriate.

**Must include:**
- Detailed problem statement of du's churn challenge
- UAE telecom industry background and competitive landscape
- How du currently handles retention and its limitations
- Why manual/traditional approaches are insufficient
- Expected quantifiable and qualitative benefits
- Evidence of understanding stakeholder needs

**Deliverables:**
- 1–2 pages of narrative motivation
- Business impact assessment with success metrics
- Company profile and operational context overview

#### Aspect 2: Solution Implementation

Demonstrate technical expertise in selecting, implementing, and deploying the AI solution.

**Must include:**
- Technical requirements analysis (data, compute, infrastructure, security/privacy)
- Methodology: supervised learning (classification), justification for each model chosen
- Literature review and relevant research (8–12 sources)
- Comparison of alternative approaches considered
- Data preprocessing, cleaning, and feature engineering (documented pipeline)
- Dataset characteristics: size, distribution, quality issues, train/validation/test split strategy
- Architecture design and system diagrams
- Algorithm implementation with code walkthroughs
- Model training, hyperparameter tuning (GridSearchCV/RandomizedSearchCV), and validation
- Evaluation metrics: accuracy, precision, recall, F1-score, AUC-ROC, confusion matrix, precision-recall curve
- Comparison against baselines
- Error analysis and failure case identification

**Deliverables:**
- 3–4 pages of technical methodology
- Screenshots of implementation, data processing, and model training
- Code repository with clean, well-commented code
- Detailed algorithm explanation and pseudocode
- Performance evaluation results and comparisons
- System architecture and workflow diagrams

#### Aspect 3: Solution Evaluation and Lessons Learned

Critically evaluate effectiveness and reflect on learning.

**Must include:**
- Solution effectiveness: does it address the original business problem?
- Quantitative results: model performance metrics AND business impact
- Qualitative assessment: stakeholder feedback if available
- Comparison against objectives from Aspect 1
- Technical challenges encountered and resolutions
- Limitations: algorithmic, data-related, computational
- Resource constraints and trade-offs
- Ethical and compliance considerations (data privacy, bias, fairness)
- Deployment strategy recommendation
- Maintenance and monitoring plan
- Future enhancements
- Key insights from theory-to-practice experience
- Gaps between academic theory and industry practice
- What the team would do differently
- Business value estimation (cost savings, revenue preservation)
- Broader industry/societal implications
- Scalability to other companies or domains

**Deliverables:**
- 2–3 pages of critical evaluation and reflection
- Limitations and constraints discussion
- Recommendations for company adoption
- Lessons learned summary
- Future work and enhancement roadmap

---

## 3. Report Structure (Exact Required Format)

The report must follow this structure precisely:

### Section 1: Title Page
- Project title, team members, student IDs, submission date, instructor names

### Section 2: Executive Summary (½–1 page)
- High-level overview of problem, solution, key findings
- Business impact and recommendations
- Written for non-technical stakeholders

### Section 3: Table of Contents and List of Figures/Tables

### Section 4: Introduction and Motivation (1–2 pages)
- du and UAE telecom industry background
- Problem statement and significance
- Why AI is the appropriate solution
- Business objectives and success metrics

### Section 5: Literature Review (1–2 pages)
- Relevant research and industry practices for churn prediction
- Comparison of AI approaches (tree-based vs neural vs traditional)
- Theoretical foundation for selected methodology
- Every cited paper must connect to a project decision

### Section 6: Technical Requirements and Analysis (1 page)
- System requirements: Python, libraries, hardware
- Data requirements and availability
- Integration and scalability considerations

### Section 7: Solution Methodology and Implementation (3–4 pages)
- AI techniques selected and justified
- Data preprocessing and feature engineering pipeline
- Algorithm design and implementation architecture
- Model training, tuning, and validation procedures
- Screenshots and code samples

### Section 8: Results and Evaluation (2–3 pages)
- Model performance metrics and results tables
- Visual representations: ROC curves, confusion matrices, feature importance charts, precision-recall curves
- Model comparison table (all 4 models side by side)
- Business impact assessment with revenue calculations

### Section 9: Limitations, Challenges, and Constraints (1 page)
- Dataset represents US company, not UAE-specific
- Small dataset (7,043 rows) limits deep learning performance
- No customer service interaction logs, social media, or network quality data
- SMOTE-generated samples are synthetic
- No seasonal/temporal effects captured
- Ethical considerations: data privacy, bias in predictions, fairness across demographics

### Section 10: Conclusions and Discussion (1–2 pages)
- Summary of findings and contributions
- Achievement of stated objectives
- Key lessons learned
- Insights from industry engagement

### Section 11: Recommendations and Future Work (1 page)
- Deploy as monthly batch scoring integrated with du's CRM
- Incorporate call center data, app usage, network quality metrics
- A/B test retention offers on model-identified at-risk customers
- Real-time scoring pipeline for immediate intervention
- Broader application to e& or other regional telecoms

### Section 12: References (APA or IEEE format)
- Academic papers, textbooks, online resources
- Company documentation (du annual reports)
- Software/framework documentation

### Section 13: Appendices
- Full code listings and algorithms
- Detailed data preprocessing procedures
- Additional evaluation metrics and charts
- Company correspondence (outreach emails sent)

### Section 14: Demo
- Video recording of the Streamlit app and project walkthrough

---

## 4. Grading Rubric (100 points total)

| Criteria | Weight | Excellent (85–100) | Good (70–84) | Satisfactory (50–69) | Needs Improvement (<50) |
|---|---|---|---|---|---|
| **Quality of Project Design** | **30%** | Rigorous, innovative, well-executed design addressing real business problem | Clear and mostly sound project scope and methodology | Adequate design, lacks some depth or innovation | Unclear or poorly defined project scope |
| **Data Analysis and Implementation** | **30%** | Detailed, correct, and appropriate analytical methods; thorough implementation | Mostly correct analysis with minor issues; solid implementation | Basic analysis or partial implementation; functional but basic | Incomplete or flawed analysis; non-functional implementation |
| **Structure, Style, and Referencing** | **20%** | Professional layout, coherent writing, proper citations throughout | Mostly well-written, well-organized, proper referencing | Acceptable structure and tone; some citation issues | Poor organization, inconsistent style, inadequate referencing |
| **Findings, Discussion, and Impact** | **20%** | Thoughtful insights, strong conclusions, clear business impact | Relevant results with interpretation; meaningful discussion | Basic discussion of findings; limited impact assessment | Weak findings, vague conclusions, minimal discussion |

### Additional Assessment Factors
- **Presentation quality:** Clarity, engagement, time management, Q&A handling
- **Peer evaluation:** Team member contribution and collaboration (peer-assessed)
- **Code quality:** Organization, documentation, reproducibility, best practices

---

## 5. Code Repository Structure

```
telecom-churn-prediction/
├── data/
│   ├── raw/                        # Original downloaded CSV (gitignored)
│   └── processed/                  # Cleaned, engineered dataset
├── notebooks/
│   ├── 01_eda.ipynb                # Exploratory data analysis
│   ├── 02_preprocessing.ipynb      # Data cleaning and feature engineering
│   ├── 03_modeling.ipynb           # Model training and tuning
│   └── 04_evaluation.ipynb         # Full evaluation and comparison
├── src/
│   ├── data_preprocessing.py       # Reusable preprocessing functions
│   ├── feature_engineering.py      # Feature creation functions
│   ├── model_training.py           # Model training pipeline
│   └── evaluation.py               # Evaluation metrics and plotting
├── models/                         # Saved trained models (.pkl / .joblib)
├── app/
│   └── streamlit_app.py            # Interactive demo dashboard
├── reports/
│   ├── figures/                    # All saved plots and charts
│   └── diagrams/                   # Architecture and workflow diagrams
├── README.md                       # Setup instructions, dependencies, usage guide
├── requirements.txt                # All Python dependencies with versions
└── .gitignore
```

### Code Quality Standards (from rubric)
- Clear, meaningful variable and function names
- Comments explaining complex logic and design decisions
- Modular structure with separation of concerns
- No hardcoded paths or environment-specific configurations
- Unit tests or validation procedures where applicable
- requirements.txt with all dependencies
- README with full reproduction steps

---

## 6. Implementation Pipeline (Technical Detail)

### 6.1 Data Preprocessing
- Handle missing values in TotalCharges (blanks for zero-tenure customers)
- Label encode binary features (gender, partner, SeniorCitizen)
- One-hot encode multi-category features (Contract, PaymentMethod, InternetService)
- StandardScaler on numerical features (tenure, MonthlyCharges, TotalCharges)
- 80/20 stratified train/test split (random_state=42)
- SMOTE oversampling on training set only (never on test set)
- Also prepare class_weight='balanced' variant for comparison

### 6.2 Feature Engineering
- `charges_per_month_of_tenure` = TotalCharges / (tenure + 1)
- `services_count` = sum of all subscribed services
- `tenure_group` = bucketed tenure (0–12, 13–24, 25–48, 49+)
- `charge_to_service_ratio` = MonthlyCharges / services_count
- Interaction features: `monthly_contract × high_charges` flag

### 6.3 Models and Hyperparameter Tuning
- **Logistic Regression:** C, penalty, solver — GridSearchCV with 5-fold stratified CV
- **Random Forest:** n_estimators, max_depth, min_samples_split, class_weight — RandomizedSearchCV
- **XGBoost:** learning_rate, max_depth, n_estimators, scale_pos_weight, subsample — RandomizedSearchCV
- **Neural Network (MLP):** hidden layers (3), dropout rates, learning rate, epochs, batch size — manual tuning with validation split

### 6.4 Evaluation Metrics
- Confusion matrix (heatmap) for each model
- Classification report (precision, recall, F1 per class)
- ROC curve with AUC (all models on same plot)
- Precision-Recall curve (all models on same plot)
- Feature importance bar chart (from RF and XGBoost)
- Model comparison summary table
- Business impact: revenue saved calculation
- Error analysis: patterns in false negatives

### 6.5 Streamlit Demo App
- **Tab 1 — Individual Prediction:** Input customer attributes → churn probability with color-coded risk gauge + top 3 driving features
- **Tab 2 — Batch Analysis:** Upload CSV → predictions for all customers → summary dashboard with risk distribution and estimated revenue at risk

---

## 7. Presentation Requirements

- **Format:** 10–15 slides (PDF or PowerPoint)
- **Duration:** 12–15 minutes presentation + Q&A
- **Audience:** Mixed technical and non-technical

### Slide Structure
1. Title, team members, institution, date
2. Problem motivation — du's churn challenge with a compelling number
3. UAE telecom business context
4. Solution approach and methodology with architecture diagram
5. Dataset overview and key EDA findings
6. Model comparison results — ROC curve and comparison table
7. Feature importance with business interpretation
8. Streamlit demo screenshots
9. Business impact calculation and deployment recommendation
10. Limitations and lessons learned
11. Future work
12. Q&A

### Presentation Guidelines
- Clear, concise language for mixed audience
- Visual-heavy: diagrams, screenshots, charts, graphs
- Focus on key findings and business value
- Avoid dense text; use bullet points and visuals

---

## 8. Key Challenges and Mitigations

| Challenge | Mitigation |
|---|---|
| Class imbalance (churners are minority ~26%) | SMOTE on training set + class_weight='balanced' + evaluate with F1/recall, not accuracy |
| Dataset is US-based, not UAE | Justify in report that churn drivers are universal in telecom; discuss UAE-specific differences in limitations |
| Dataset is small (7,043 rows) | Keep models appropriately simple; deep NN will likely overfit — discuss this as a finding |
| Feature engineering choices are arbitrary | Justify every engineered feature with business logic or literature |
| Model comparison needs reasoning | Don't just pick highest number — explain why each model was chosen and what its strengths/weaknesses are |
| Temporal leakage risk | This dataset is cross-sectional (not time-series), so standard stratified split is appropriate — note this |
| Plagiarism detection (Turnitin + code similarity) | All code and analysis must be original; cite external sources; acknowledge libraries |

---

## 9. Literature Review Themes

Structure the review around these topics (8–12 sources total):

1. **Churn prediction approaches in telecom** (3–4 papers) — which ML algorithms perform best and why; ensemble methods typically outperform single models
2. **Feature importance in churn** (2–3 papers) — contract type, tenure, and complaints are consistently top predictors
3. **Class imbalance handling** (1–2 papers) — SMOTE, class weights, threshold tuning techniques
4. **Business impact of churn prediction** (1–2 sources) — ROI of predictive churn models; cost of acquisition vs retention; consulting/industry reports from McKinsey, Deloitte, etc.

Every cited paper must connect to a decision made in the project.

---

## 10. Business Impact Calculation Template

Use this framework in the Results section:

```
du subscriber base:           ~8 million (from annual report)
Industry monthly churn rate:  ~1.5–2%
Estimated monthly churners:   120,000–160,000
Average Revenue Per User:     ~AED 100/month (from annual report)
Annual revenue at risk:       AED 144M–192M

Model performance (test set):
- Recall on churn class:       X%
- Precision on churn class:    Y%

If du targets the top 1,000 model-identified at-risk customers monthly:
- Retention offer cost:        AED Z per customer
- Assumed retention success:   30%
- Customers retained:          300/month
- Revenue preserved:           300 × AED 100 × 12 = AED 360,000/year
- Net benefit:                 Revenue preserved − offer costs
```

This quantified impact is what scores full marks in the Findings/Impact criterion (20%).

---

## 11. Submission Checklist

- [ ] Project report (PDF or Word) following exact structure above
- [ ] Presentation deck (PDF or PowerPoint, 10–15 slides)
- [ ] Code repository (GitHub link or .zip file)
  - [ ] All notebooks run top-to-bottom without errors
  - [ ] README with setup instructions and dependencies
  - [ ] requirements.txt
  - [ ] Clean commit history (not a single dump)
  - [ ] Sample data included (or download instructions)
- [ ] Demo video recording
- [ ] All submissions uploaded to LMS before 21 June 2026 @ 23:55

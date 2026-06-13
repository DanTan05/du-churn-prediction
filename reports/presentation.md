# du Customer Churn Prediction
## Presentation Outline (12 slides, ~12–15 minutes)

> This is a slide-by-slide script. Copy each block into PowerPoint / Google Slides.
> Speaker notes are below each slide outline.

---

## Slide 1 — Title

```
Customer Churn Prediction for du
A Machine Learning Approach to Subscriber Retention in the UAE Telecom Market

Team:  Danish Tanwar · Mohammed Asim · Abdul Bari · Ahmed Hassan

CSCI323 — Modern AI · University of Wollongong Dubai · Spring 2026
Instructors: Dr. Milan Dordevic · Dr. Abdullah El Nokiti · Ms. Asma Damankesh · Ms. Syama Kurungodathil

21 June 2026
```

**Speaker notes:** Quick introductions. State the business problem in one sentence. Move on quickly — the substance is later.

---

## Slide 2 — Why this matters

**Headline:** du loses up to **AED 192 M / year** to customer churn — and most of it is preventable.

- du operates in a saturated UAE duopoly market with ~8 M subscribers
- Industry monthly churn: 1.5–2.0 % → ~140 000 customers leaving every month
- Acquiring a new subscriber costs **5–7×** retaining an existing one
- Current retention is **reactive** — most interventions happen *after* the customer has decided to leave

**The opportunity:** Predict churn *before* it happens. Target retention spend at the customers actually at risk.

**Speaker notes:** Anchor on the AED number — it's what executives respond to. Source: du annual report + Bain/Reichheld classics. Mention that even a 1 % reduction in monthly churn rate is worth ~AED 100 M annually.

---

## Slide 3 — UAE Telecom Context

- **Market structure:** regulated duopoly — du and e& (Etisalat)
- **Mobile penetration:** > 200 % (TRA UAE)
- **Expatriate-driven population** → high baseline mobility
- **Number portability:** customer can switch carriers in days, not months
- **Competitive pressure:** matched-promotion cycles between du and e&

**Implication:** Even a small retention edge converts into outsized share-of-wallet.

**Speaker notes:** Set the scene — why telecom in the UAE is harder than in markets with multiple competitors. Quick mention of expatriate visa-cycle churn (which our dataset doesn't capture — flag for limitations slide).

---

## Slide 4 — Solution Approach

**[ARCHITECTURE DIAGRAM — `reports/diagrams/architecture.png`]**

```
CRM data ─┐
          ├─► Preprocessing ─► Feature engineering ─► Models ─► Risk scores ─► Retention campaigns
Billing ──┤    (clean +        (5 new features)       (4 trained)    (top decile)
          │     encode)
Services ─┘
```

**ML lineup — 4 models compared:**
1. **Logistic Regression** — interpretable baseline
2. **Random Forest** — robust ensemble, feature importance
3. **XGBoost** — expected best performer on tabular data
4. **MLP Neural Network** — deep-learning control

**Speaker notes:** Don't dwell on the diagram. The point is: standard supervised classification pipeline, four models for direct comparison, output is per-customer probabilities.

---

## Slide 5 — Dataset & Key EDA Findings

**Dataset:** IBM Telco Customer Churn (Kaggle) — 7 043 customers, 20 features, binary `Churn` target

**Used as a public proxy for du** — same problem structure (contract / tenure / services / billing). Real du data not publicly available; differences discussed under Limitations.

**[FIGURE — `reports/figures/eda_categorical_churn_rates.png`]**

**Top findings from EDA:**
- **26.5 % churn rate** — moderate imbalance, drives our choice of F1/recall + SMOTE
- **Month-to-month customers churn at ~43 %** vs **3 % for two-year contracts** — single strongest signal
- **Fibre-optic customers churn at ~42 %** despite paying more — possible service-quality issue
- **Customers without bundled security/support** churn far more — bundling protects against churn
- **Gender shows no signal** — kept for completeness, expected zero importance

**Speaker notes:** Show the heatmap, narrate the top two findings. Get to the modelling slide quickly — don't lose the audience on EDA.

---

## Slide 6 — Methodology Highlights

**Preprocessing:**
- Stratified 80/20 split (`random_state=42`)
- StandardScaler on numerics, OneHotEncoder on categoricals
- SMOTE oversampling — training set only (never on test)

**Five engineered features:**
| Feature | Why |
|---|---|
| `charges_per_month_of_tenure` | Decouples spend intensity from tenure length |
| `services_count` | Bundling raises switching cost |
| `tenure_group` | Captures non-linear early-churn cliff |
| `charge_to_service_ratio` | Detects "paying a lot for little" dissatisfaction |
| `monthly_contract_high_charges` | Interaction flag — highest-risk segment |

**Hyperparameter tuning:** GridSearchCV (LR) + RandomizedSearchCV (RF, XGB) + Keras early stopping (MLP), all 5-fold stratified CV on **F1**

**Speaker notes:** Don't read out the table — point at it, highlight one (e.g., `services_count`) as an example of business-motivated engineering, move on.

---

## Slide 7 — Model Comparison Results

**[FIGURE — `reports/figures/roc_curves_comparison.png`]**

| Model | F1 | Recall | ROC-AUC |
|---|---|---|---|
| **Logistic Regression** | 0.618 | **0.786** | **0.843** |
| Random Forest | 0.589 | 0.631 | 0.830 |
| XGBoost | 0.592 | 0.594 | 0.837 |
| MLP | **0.621** | 0.695 | 0.836 |

**The interpretable baseline wins on the metric that matters most.** Logistic Regression has the **highest recall (0.786)** — catches 79 % of churners vs 59–70 % for the more complex models.

**Why this matters:** in retention, missing a real churner (a false negative) costs full ARPU; a wasted offer on a non-churner only costs the offer amount. **Recall ≫ precision for our business case.**

**Speaker notes:** This is the counter-intuitive slide that demonstrates rigour. Don't hide it — examiners reward honesty. Note the literature support (Vafeiadis 2015). Note that all four models cluster within 1 point on ROC-AUC, but the recall gap is real.

---

## Slide 8 — Feature Importance: What Actually Drives Churn

**[FIGURE — `reports/figures/feature_importance_xgboost.png`]**

**Top 5 drivers (XGBoost):**
1. **Contract type — Month-to-month** (by a large margin)
2. **Tenure** (months as customer)
3. **MonthlyCharges** (price sensitivity)
4. **Fibre-optic internet** (service-quality proxy)
5. **Electronic-check payment** (lower commitment to auto-pay)

**Business interpretations — direct actions:**
- Migrate month-to-month customers to fixed-term plans (single biggest lever)
- Investigate fibre service quality where churn is concentrated
- Push customers off electronic check onto auto-pay

**Speaker notes:** This is where the model becomes actionable. Connect each feature to a retention play. Mention SHAP as a more rigorous future enhancement.

---

## Slide 9 — Streamlit Demo

**[SCREENSHOT — Tab 1: Individual Prediction with risk gauge]**

**[SCREENSHOT — Tab 2: Batch upload with risk distribution dashboard]**

**Features:**
- Single-customer scoring with **color-coded risk gauge**
- **Top 3 driving features** per prediction — interpretability built-in
- **Batch CSV upload** → per-customer scores + aggregate risk dashboard
- **Estimated annual revenue at risk** based on the batch input

**Run live (~2 min demo)** — *or* play the demo video here if connectivity is uncertain.

**Speaker notes:** If running live, have the dataset CSV ready to upload and a single-customer profile pre-thought-out. If video — start with single prediction, show one high-risk + one low-risk customer, switch to batch, show the histogram.

---

## Slide 10 — Business Impact: The AED Number

| Inputs | Value |
|---|---|
| du subscriber base | ~8 000 000 |
| Industry monthly churn rate | 1.75 % |
| ARPU | AED 100 / month |
| **Annual revenue at risk** | **AED 168 M** |

| Deployment scenario | Value |
|---|---|
| Top at-risk customers targeted / month | 1 000 |
| Model precision (fraction who are real churners) | 56 % → ~560 actual churners |
| Retention success rate (assumed) | 30 % |
| Retention offer cost / customer | AED 75 |
| Customers retained per year | **2 016** |
| Revenue preserved (24-mo lifetime × ARPU) | **AED 4.84 M** |
| Offer cost (annual) | AED 0.90 M |
| **Net annual benefit** | **AED 3.94 M** |
| **ROI on retention spend** | **~437 %** |

**Conservative assumption:** Only top 1 000 customers / month targeted — that's < 0.013 % of du's subscriber base. Scaling to top 5 000 (still < 0.1 %) multiplies the dollar benefit ~5×.

**Speaker notes:** Lead with the net benefit number — AED 3.9 M annually. Then point out it's conservative — top 1,000 only. Mention that the actual du ARPU may be higher than our AED 100 estimate, so this is a lower bound.

---

## Slide 11 — Limitations & Lessons Learned

**Limitations:**
- Dataset is **US-based**, not UAE — universal churn drivers (contract, tenure, billing) generalise; **UAE-specific factors** (Ramadan seasonality, expatriate visa cycles, TRA regulations) are absent
- **Small dataset (7 K rows)** — limits deep-learning performance
- **No customer-service interaction logs** — universally a top churn signal in the literature
- **SMOTE samples are synthetic** — possible artefacts
- **Cross-sectional snapshot** — no temporal / drift information

**Lessons learned:**
1. Data quality preprocessing > algorithm choice — half our effort was getting data right
2. Hyperparameter tuning has sharp diminishing returns — coarse tuning captures most of the gain
3. Metric choice matters more than model choice — accuracy hides the imbalance story
4. **Interpretability is a deliverable** — model believability requires it, not just accuracy

**Speaker notes:** Be upfront about limitations — examiners reward honesty. Position the lessons as senior-team-style reflections, not student observations.

---

## Slide 12 — Future Work & Recommendation

**Immediate recommendation:** Deploy XGBoost as a **monthly batch-scoring job** integrated with du's CRM. A/B test retention offers on the top-decile to measure incremental lift.

**Data-enrichment roadmap (priority order):**
1. Customer-service complaint logs
2. Network-quality KPIs per region/device
3. App-usage telemetry
4. Time-series feature deltas (month-over-month changes)
5. Competitor-promotion calendar

**Modelling roadmap:**
- **SHAP** integration for proper per-prediction explanations
- **Threshold optimisation** for expected business value (not just F1)
- **Sequential models** (LSTM / transformer) when 6+ months of behavioural history is available
- **Real-time scoring** via REST endpoint for in-session retention offers
- **Causal-uplift modelling** — predict *response* to offer, not just churn likelihood

**Broader scope:** The pipeline is dataset-agnostic — can be retargeted to e&, or to other subscription industries (insurance, banking, SaaS).

**Speaker notes:** End with the next-steps story — what we'd do with another semester or a real du engagement. Causal-uplift is a great line to close on.

---

## Slide 13 — Q & A

> "Thank you. Happy to take questions."

**Anticipated questions + prepared answers:**

- *"Why didn't the MLP outperform XGBoost?"* — Dataset size. Deep learning needs 10×+ more data to consistently beat gradient boosting on tabular features.
- *"Why F1 and not accuracy?"* — Class imbalance. A model that always predicts "no churn" scores 73.5 % accuracy and is useless.
- *"How would you measure deployment success?"* — A/B test on the top-decile customers; measure incremental retention vs holdout group; convert to AED.
- *"What about fairness across demographics?"* — Gender feature shows ~0 difference in churn rate (EDA). For deployment, we'd run a formal fairness audit before going live.
- *"Why is XGBoost the recommendation, not Random Forest?"* — Marginally better F1 and ROC-AUC, plus faster inference and natively handles missing values for production data.

---

## Notes on slide design

- **Headers on top of slides, not buried inside boxes** — examiners scan for narrative
- **Maximum 6 lines of text per slide** — anything more goes in speaker notes
- **Charts on white background**, large axis fonts (the figures saved at DPI 200 already work for projection)
- **Consistent colour palette** — use du brand colours if known, else: navy + orange-red for accents
- **Page number + course code in footer** — looks professional

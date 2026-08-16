# Mental Health Hybrid AI System

> A cost-efficient Hybrid AI prototype for mental health complaint triage, explainable urgency classification, and risk-aware LLM escalation.

The Mental Health Hybrid AI System is a Streamlit-based research and portfolio prototype that explores how local machine learning and cloud-based large language models can work together in a mental health screening workflow.

Rather than sending every complaint directly to an LLM, the application first uses a lightweight local classifier to estimate urgency as `Low`, `Medium`, or `High`. Cases that are higher-risk, uncertain, or matched by safety rules are escalated to an LLM for a more detailed, structured response.

This architecture is designed to reduce unnecessary API calls while preserving deeper analysis for cases that require additional attention.

> [!WARNING]
> This project is not a medical device, diagnostic system, crisis service, or replacement for a licensed mental health professional. Its outputs must not be used as final clinical decisions.

## Project Objectives

This project was created to explore:

- Hybrid AI architecture for healthcare-related applications
- Cost-efficient routing in LLM-powered systems
- Fast local inference for preliminary decision support
- Text-based urgency classification for mental health complaints
- Explainable AI for local text-classification results
- Safety overrides for potentially urgent complaints
- FinOps monitoring for AI API usage
- Streamlit-based prototyping for applied AI products

## System Architecture

The application uses a two-stage inference pipeline.

```text
Mental health complaint
          │
          ▼
Local ML classifier
TF-IDF + Logistic Regression
          │
          ├── Low urgency + sufficient confidence + no safety trigger
          │        └── Local result only
          │
          └── Medium/High urgency, low confidence, or safety trigger
                   └── LLM escalation
                          ├── Complaint summary
                          ├── Risk indicators
                          └── Suggested follow-up actions
```

### Stage 1: Local ML Screening

Every submitted complaint is processed locally using:

- TF-IDF vectorization
- Logistic Regression classification
- Three urgency labels: `Low`, `Medium`, and `High`

This stage does not require an external API call. It returns the predicted class, confidence score, class-probability distribution, and feature contributions used for the explainability display.

### Stage 2: LLM Escalation

The system escalates a complaint when at least one of the following conditions is met:

- The predicted urgency is `Medium`
- The predicted urgency is `High`
- The classifier confidence is below the configured threshold
- A crisis-related safety keyword is detected

For escalated cases, the LLM produces a structured response containing:

- A concise complaint summary
- Identified risk factors or warning signs
- Suggested follow-up actions

These responses are informational outputs for a prototype workflow and are not clinical diagnoses or treatment plans.

## Key Features

- Three-level mental health complaint urgency classification
- Local TF-IDF and Logistic Regression inference
- Hybrid routing between the local classifier and cloud LLM
- Confidence-based escalation
- Rule-based safety override for crisis-related keywords
- Explainable feature-contribution display
- Groq API integration using Llama 3.1 8B
- Structured JSON responses from the LLM
- Token usage and estimated API cost monitoring
- Cost-saving estimates from locally handled requests
- Session-level routing history
- Model performance and training-metadata dashboard
- Interactive Streamlit interface

## Application Pages

### Clinical Triage

The main page accepts a mental health complaint and:

1. Predicts its urgency with the local classifier.
2. Displays the class-probability distribution.
3. Shows the classifier confidence.
4. Presents explainable feature contributions.
5. Evaluates the Hybrid AI routing rules.
6. Handles the result locally or escalates it to the LLM.
7. Displays a structured response for escalated cases.

### FinOps & Analytics

This page monitors routing and API efficiency, including:

- Total analysis requests
- Requests handled locally
- Requests escalated to the LLM
- Recorded API usage and estimated cost
- Estimated savings from local inference
- Session routing history

Cost values are estimates and depend on the configured model, token accounting, and current provider pricing.

### Model Evaluation

This page loads the saved training metadata and displays:

- Test accuracy
- Macro precision, recall, and F1-score
- Best cross-validation score
- Classification report
- Selected hyperparameters
- Dataset and training information

## Hybrid Routing Logic

The routing decision can be summarized as:

```python
if crisis_keyword_detected:
    route_to_llm()
elif predicted_urgency in {"Medium", "High"}:
    route_to_llm()
elif confidence_score < confidence_threshold:
    route_to_llm()
else:
    use_local_result()
```

The safety rule is evaluated independently of the classifier so that a low-confidence or incorrectly classified complaint can still be escalated when a predefined warning phrase is detected.

> [!NOTE]
> LLM escalation does not guarantee a correct or clinically safe response. A production system would require deterministic crisis handling, human review, clinical governance, and extensively validated safety controls.

## Model Training

Train the local classifier with:

```bash
python train.py
```

The training pipeline performs:

1. Dataset loading
2. Removal of missing complaint and label values
3. Stratified train-test splitting
4. TF-IDF text vectorization
5. Logistic Regression classification
6. Class balancing
7. Hyperparameter tuning with `GridSearchCV`
8. Stratified K-Fold cross-validation
9. Evaluation on the held-out test set
10. Model serialization as a `.pkl` file
11. Training-metadata export as JSON

## Model Performance

Based on the saved model metadata:

| Metric | Score |
| --- | ---: |
| Accuracy | 84.13% |
| Macro Precision | 84.28% |
| Macro Recall | 84.14% |
| Macro F1-Score | 84.06% |
| Best Cross-Validation Macro F1 | 88.37% |

### Dataset Summary

| Item | Value |
| --- | ---: |
| Total samples | 312 |
| Training samples | 249 |
| Testing samples | 63 |
| Data source | Synthetic, LLM-augmented data |

> [!IMPORTANT]
> These metrics describe performance on a small synthetic dataset. They must not be interpreted as evidence of clinical validity, safety, generalizability, or real-world effectiveness.

## Technology Stack

| Area | Technologies |
| --- | --- |
| Application | Python, Streamlit |
| Machine learning | Scikit-learn, TF-IDF, Logistic Regression |
| Model persistence | Joblib |
| Data processing | Pandas, NumPy |
| Cloud AI | Groq API, Llama 3.1 8B |
| Visualization | Plotly, Matplotlib |

## Project Structure

```text
mental-health-hybrid-ai/
├── app.py
├── train.py
├── requirements.txt
├── README.md
├── .env.example
├── .gitignore
├── data/
│   ├── Mental_Health_FAQ.csv
│   └── Mental_Health_Synthetic_Complaints.csv
├── models/
│   ├── urgency_classifier_pipeline.pkl
│   └── model_metadata.json
└── notebook/
    ├── model_exploration.ipynb
    └── training_model.ipynb
```

## Installation

### 1. Clone the repository

Replace the repository URL below with the actual GitHub repository URL if necessary.

```bash
git clone https://github.com/your-username/mental-health-hybrid-ai.git
cd mental-health-hybrid-ai
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
venv\Scripts\activate
```

Activate it on macOS or Linux:

```bash
source venv/bin/activate
```

### 3. Install the dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure the environment

Create `.env` from the provided example file.

Windows PowerShell:

```powershell
Copy-Item .env.example .env
```

macOS or Linux:

```bash
cp .env.example .env
```

Add your Groq API key:

```env
GROQ_API_KEY=your_groq_api_key_here
```

> [!CAUTION]
> Never commit `.env` or expose your API key publicly. Ensure that `.env` is included in `.gitignore`.

## Running the Application

Start the Streamlit application with:

```bash
streamlit run app.py
```

Streamlit will provide a local address that you can open in a web browser. The application contains three primary sections:

- Clinical Triage
- FinOps & Analytics
- Model Evaluation

## Safety Disclaimer

This project is provided exclusively for educational, research, demonstration, and portfolio purposes.

It is not:

- A medical device
- A diagnostic or treatment system
- A substitute for a psychologist, psychiatrist, counselor, physician, or other qualified professional
- A crisis-intervention or emergency-response service
- Validated for use in real clinical workflows

If you or another person may be in immediate danger, may act on thoughts of self-harm or suicide, or is experiencing a mental health emergency, contact the appropriate local emergency service or a qualified crisis professional immediately. Do not rely on this application for emergency assistance.

All predictions and generated recommendations may be incomplete, inaccurate, biased, or unsafe. They require independent review by qualified professionals and must never be treated as final clinical decisions.

## Limitations

- The training dataset is synthetic and is not validated clinical data.
- The dataset is small and may not represent real populations or language patterns.
- The model has not been clinically validated or certified.
- Test metrics may overestimate real-world performance.
- Urgency predictions may be incorrect.
- Crisis detection is based on limited rule-based keyword matching.
- The classifier may miss indirect, multilingual, misspelled, or context-dependent warning signs.
- LLM responses may contain inaccurate, fabricated, or unsafe information.
- Explainable feature contributions do not constitute clinical explanations.
- Cost-saving estimates may differ from actual provider billing.
- The prototype does not currently provide production-grade privacy, authentication, auditing, or regulatory controls.

Real-world deployment would require clinical validation, representative datasets, privacy and security engineering, bias and fairness testing, human oversight, regulatory review, continuous monitoring, and formal incident-response procedures.

## Future Improvements

- [ ] Evaluate with anonymized, ethically sourced, and clinically validated data
- [ ] Improve crisis detection using context-aware safety models
- [ ] Add multilingual and code-switching support
- [ ] Perform subgroup, bias, robustness, and calibration testing
- [ ] Add human-in-the-loop review and escalation workflows
- [ ] Strengthen prompt safety, output validation, and deterministic guardrails
- [ ] Add persistent and privacy-conscious data storage
- [ ] Add authentication and role-based access control
- [ ] Implement audit logs and model-version tracking
- [ ] Add monitoring for drift, failures, and unsafe outputs
- [ ] Create deployment-ready configuration
- [ ] Integrate only with professionally governed triage workflows

## Responsible Development

Any future development involving real users or health-related data should follow data-minimization principles. Avoid storing identifiable complaints by default, obtain appropriate consent, define retention policies, encrypt sensitive data, and involve qualified mental health and privacy professionals before testing outside a controlled research environment.

## Author

Created as a personal AI and machine learning portfolio project focused on Hybrid AI architecture, mental health triage simulation, explainable classification, and cost-efficient LLM routing.

## License

No license has been specified yet. Until a license is added, all rights remain reserved by the author.

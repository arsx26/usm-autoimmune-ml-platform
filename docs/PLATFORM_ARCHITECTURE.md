# USM Autoimmune ML Platform — Architecture Overview

> Also branded **MyAria-i** ("Autoimmune Research AI Platform") in `frontend/package.json`.
> This document is the source of truth for the platform's architecture, data flow, and security model. A rendered, interactive version of the flowchart lives at [`docs/architecture-flowchart.html`](./architecture-flowchart.html).

---

## 1. What this platform does

MyAria-i is a clinical machine-learning platform for **autoimmune disease research**, covering the full lifecycle from raw data ingestion to trained model, prediction, explanation, and clinician-facing chat:

1. **Ingest** structured (CSV/Excel lab data) and unstructured (scanned lab reports, OCR'd documents) patient/disease data.
2. **Clean & explore** data through an EDA workbench, data-quality checks, and preprocessing pipelines (missing values, encoding, normalization, outlier handling).
3. **Label** records (manual, rule-based, or auto-labeling) against disease categories.
4. **Train** an ensemble of 13 classical ML algorithms (XGBoost, LightGBM, CatBoost, Random Forest, SVM, etc.) stacked under a logistic-regression meta-learner, with Optuna hyperparameter tuning.
5. **Predict** disease classification for new patients (single, batch, or dataset-driven), with confidence scores and SHAP-based explainability.
6. **Explain** results in natural language via **Dr. Myra**, a Gemma-based clinical chat assistant.
7. **Govern** all of the above with JWT auth, RBAC, audit logging, and rate limiting.

---

## 2. Tech stack at a glance

| Layer | Technology |
|---|---|
| Frontend | React 18 + Vite, React Router v6, Axios, Tailwind CSS, Radix UI, Recharts, Framer Motion |
| Backend | FastAPI (Python, ASGI/Uvicorn) |
| Database | PostgreSQL 15, SQLAlchemy 2.0 ORM, Alembic migrations |
| Object storage | MinIO (S3-compatible) — trained model binaries & metadata |
| ML — tabular | XGBoost, LightGBM, CatBoost, RF, GBM, SVM, KNN, MLP, LDA, Ridge, AdaBoost, Decision Tree, Logistic Regression → `StackingEnsemble` meta-learner; Optuna tuning; SHAP explainability |
| ML — conversational | Gemma-4-E4B ("Dr. Myra"), CPU-only inference |
| ML — OCR/vision | Qwen3-VL-2B-Instruct (document/lab-report ingestion) |
| Auth | JWT (access + refresh), OAuth2 password flow, bcrypt hashing |
| Infra | Docker Compose (dev) / Docker Compose + nginx reverse proxy (prod), GPU passthrough, Tailscale-VPN-gated ports |

---

## 3. User journey — login to end of session

This is the flow an actual user follows through the platform, from opening the app to logging out — as opposed to the system/data architecture in the sections below. Routes reflect `frontend/src/App.jsx`.

```mermaid
flowchart TD
    Start(["User opens app"]) --> Check{"Valid access<br/>token in localStorage?"}
    Check -->|No| Login["/login<br/>Login Page"]
    Check -->|Yes| Dashboard

    Login --> Submit["Enter credentials<br/>POST /auth/login"]
    Submit --> Valid{"Valid?"}
    Valid -->|No| LoginErr["Show error<br/>(invalid credentials)"] --> Login
    Valid -->|Yes| Tokens["Store access + refresh tokens<br/>redirect to /"]
    Tokens --> Dashboard

    Login -.->|"New user"| Signup["/signup<br/>Sign Up Page"] --> Login
    Login -.->|"Forgot password"| Forgot["/forgot-password"] --> Login

    Dashboard["/dashboard (Mission Control)<br/>overview: recent jobs, datasets, quick actions"]
    Dashboard --> Choice{"What does the<br/>user want to do?"}

    subgraph DataPrep["Data Preparation"]
        DP1["/data-preparation<br/>Data Pipeline Page — upload CSV/Excel<br/>or scanned documents"]
        DP2["/data-cleaning<br/>Data Cleaning Page"]
        DP3["/data-catalog<br/>Data Catalog — browse uploaded datasets"]
        DP4["/ml-preparation/:id<br/>ML Preparation Queue"]
        DP1 --> DP2 --> DP4
        DP3 --> DP4
    end

    subgraph EDA["Explore & Label"]
        E1["/eda-workbench/:id<br/>EDA Workbench — univariate/bivariate,<br/>outliers, quality report"]
        E2["/data-quality/:id<br/>Data Quality Detail"]
        E3["Labeling workflow<br/>(manual / rule-based / auto-label)"]
        E1 --> E2 --> E3
    end

    subgraph Modeling["Model Training"]
        M1["/training<br/>Training Jobs Page — start/monitor jobs"]
        M2["/tuning<br/>Hyperparameter Tuning (Optuna)"]
        M3["/models<br/>Model Registry"]
        M4["/model-comparison<br/>Model Comparison"]
        M1 --> M2 --> M3 --> M4
    end

    subgraph Predict["Prediction"]
        P1["/classifier<br/>Patient Classifier — single prediction"]
        P2["/batch-prediction<br/>Batch Prediction — dataset-driven"]
        P3["/predictions-history<br/>Predictions History"]
        P1 --> P3
        P2 --> P3
    end

    subgraph Insight["Explainability & Insight"]
        I1["/scorecard<br/>Clinical Scorecard"]
        I2["/explainability<br/>Model Explainability (SHAP)"]
        I3["/features<br/>Feature Importance"]
        I4["ChatbotWidget<br/>Ask Dr. Myra to explain a result"]
        I1 --> I2 --> I3
        I2 -.-> I4
    end

    subgraph Ops["Monitoring & Account"]
        O1["/experiments<br/>Experiment Log"]
        O2["/compute<br/>Compute Monitor (GPU/CPU load)"]
        O3["/repository<br/>Data Repository"]
        O4["/profile<br/>User Profile & sessions"]
    end

    Choice -->|"Upload / prep data"| DataPrep
    Choice -->|"Explore / label data"| EDA
    Choice -->|"Train a model"| Modeling
    Choice -->|"Predict for a patient"| Predict
    Choice -->|"Understand a result"| Insight
    Choice -->|"Monitor / manage account"| Ops

    DataPrep --> EDA
    EDA --> Modeling
    Modeling --> Predict
    Predict --> Insight

    DataPrep -.->|"back to overview"| Dashboard
    EDA -.->|"back to overview"| Dashboard
    Modeling -.->|"back to overview"| Dashboard
    Predict -.->|"back to overview"| Dashboard
    Insight -.->|"back to overview"| Dashboard
    Ops -.->|"back to overview"| Dashboard

    Dashboard --> LogoutChoice{"Session ends?"}
    LogoutChoice -->|"Continue working"| Choice
    LogoutChoice -->|"Logout"| Logout["POST /auth/logout<br/>clear tokens"]
    LogoutChoice -->|"Token expires,<br/>refresh fails"| ForceLogout["Auto-redirect to /login"]
    Logout --> SessionEnd(["Session ended"])
    ForceLogout --> SessionEnd
```

The dashboard is the always-reachable hub: every functional area loops back to it, and the natural task order is **Data Preparation → Explore & Label → Model Training → Prediction → Explainability/Insight**, though users can jump to any area directly (e.g. return to Predictions History without retraining).

---

## 4. System architecture (Mermaid)

```mermaid
flowchart TB
    subgraph Client["Client"]
        Browser["Browser<br/>(React 18 + Vite SPA)"]
    end

    subgraph FE["Frontend Layer"]
        Router["React Router v6<br/>ProtectedRoute guard"]
        Pages["Pages: Dashboard · Data Pipeline · EDA Workbench<br/>Training Jobs · Model Registry · Batch Prediction<br/>Predictions History · Scorecard · Explainability<br/>Patient Classifier · Admin"]
        Chat["ChatbotWidget<br/>(Dr. Myra UI)"]
        ApiClient["Axios client (api.js)<br/>Bearer token + auto-refresh on 401"]
    end

    subgraph Proxy["Reverse Proxy (prod only)"]
        Nginx["nginx :8080<br/>routes /api/v1/* -> fastapi<br/>everything else -> frontend"]
    end

    subgraph BE["Backend — FastAPI (app/main.py)"]
        MW["Middleware:<br/>CORS allow-list · RateLimitMiddleware · AuditLoggingMiddleware"]
        AuthR["/api/v1/auth<br/>register · login · refresh · logout · sessions"]
        IngestR["/api/v1/flexible, /upload, /unstructured<br/>data ingestion + OCR pipeline"]
        EdaR["/api/v1/eda<br/>EDA & preprocessing"]
        LabelR["/api/v1/labeling<br/>manual · rule-based · auto"]
        TrainR["/api/v1/ml (training.py)<br/>train base models, ensemble, full pipeline"]
        InferR["/api/v1/ml (inference.py)<br/>predict · batch · ensemble · by-dataset"]
        ExplainR["/api/v1/ml (explainability.py)<br/>SHAP explain + Dr. Myra /chat"]
        ScoreR["/api/v1/ml (scorecard.py)<br/>clinical scorecard + model comparison"]
        AdminR["/api/v1/admin, /categories, /patients<br/>administration, RBAC-gated"]
    end

    subgraph Services["Service Layer (app/services)"]
        MLInfer["MLInferenceService<br/>loads model+metadata, feature pipeline, predict_proba"]
        SHAP["SHAPExplainerService"]
        Gemma["GemmaConversationalService<br/>Dr. Myra — Gemma-4-E4B, CPU-only<br/>hardcoded guardrails vs LLM output"]
        Qwen["QwenOCRService<br/>Qwen3-VL-2B — document OCR"]
        FlexPipe["Flexible ingestion pipeline<br/>file_parser · column_mapper · data_transformer"]
        MinIOSvc["MinIOService client"]
    end

    subgraph MLCore["ML Core (app/ml)"]
        BaseModels["13 base algorithms<br/>(XGBoost, LightGBM, CatBoost, RF, SVM, ...)"]
        Ensemble["StackingEnsemble<br/>meta-learner: Logistic Regression"]
        FeatEng["FeatureEngineeringPipeline<br/>from_config().transform()"]
    end

    subgraph Data["Data & Storage"]
        Postgres[("PostgreSQL 15<br/>users · patients · diagnoses · datasets<br/>training_jobs · ocr_jobs · predictions · audit_logs")]
        MinIO[("MinIO (S3-compatible)<br/>trained model binaries (.pkl) + metadata JSON")]
        FS[("Local volumes<br/>/data /models /logs")]
    end

    Browser --> Router --> Pages
    Pages --> ApiClient
    Chat --> ApiClient
    ApiClient -->|"HTTPS/relative /api/v1/*"| Nginx
    Nginx --> MW
    ApiClient -.->|"dev: direct :8001"| MW

    MW --> AuthR & IngestR & EdaR & LabelR & TrainR & InferR & ExplainR & ScoreR & AdminR

    IngestR --> FlexPipe
    IngestR --> Qwen
    TrainR --> BaseModels --> Ensemble
    TrainR --> MinIOSvc
    InferR --> MLInfer --> FeatEng
    MLInfer --> MinIOSvc
    ExplainR --> SHAP
    ExplainR --> Gemma
    Gemma -.->|"context: prediction + SHAP"| MLInfer

    AuthR --> Postgres
    IngestR --> Postgres
    EdaR --> Postgres
    LabelR --> Postgres
    TrainR --> Postgres
    InferR --> Postgres
    ScoreR --> Postgres
    AdminR --> Postgres
    MinIOSvc --> MinIO
    Qwen --> FS
    Gemma --> FS
```

---

## 5. End-to-end prediction flow

```mermaid
sequenceDiagram
    actor U as Clinician/Researcher
    participant FE as React Frontend
    participant API as FastAPI (/api/v1/ml)
    participant Infer as MLInferenceService
    participant M as MinIO (models+metadata)
    participant DB as PostgreSQL
    participant SHAP as SHAP Explainer
    participant Myra as Dr. Myra (Gemma)

    U->>FE: Enter/select patient data
    FE->>API: POST /predict (Bearer JWT)
    API->>API: Auth check, rate limit, audit log
    API->>Infer: predict_single(data, model_name, version)
    Infer->>M: Load model binary + metadata
    Infer->>Infer: FeatureEngineeringPipeline.transform()
    Infer->>Infer: Apply scaler, align feature columns
    Infer->>Infer: predict_proba() (single/ensemble/stacking)
    Infer->>DB: Persist ModelPrediction record
    Infer-->>API: class, probabilities, confidence
    API-->>FE: Prediction result JSON
    FE-->>U: Show prediction + confidence

    opt Explain result
        FE->>API: POST /explain (same input)
        API->>SHAP: compute_shap_values()
        SHAP-->>FE: Waterfall / top-feature contributions
    end

    opt Ask Dr. Myra
        FE->>API: POST /ml/chat (message + prediction context)
        API->>Myra: chat(message, context)
        Myra->>Myra: Guardrail check (identity / tech-stack refusal)
        Myra-->>API: Natural-language explanation
        API-->>FE: Chat response
    end
```

---

## 6. Data ingestion → training pipeline

```mermaid
flowchart LR
    A["Upload CSV/Excel<br/>or scanned document"] --> B{"Structured or<br/>Unstructured?"}
    B -->|Structured| C["Flexible import service<br/>file_parser -> column_mapper -> data_transformer"]
    B -->|Unstructured| D["Qwen3-VL OCR<br/>-> enhanced_ner<br/>-> unstructured_to_tabular_service"]
    C --> E["Preview & Staging<br/>(ImportPreviewStaging)"]
    D --> E
    E --> F["EDA Workbench<br/>univariate/bivariate, outliers, quality report"]
    F --> G["Preprocessing<br/>missing values, encode, normalize, winsorize"]
    G --> H["Labeling<br/>manual / rule-based / auto-label"]
    H --> I["Dataset Versioning<br/>(dataset_schemas, DatasetVersion)"]
    I --> J["Training Job<br/>train/base-model, train/ensemble, train/full-pipeline"]
    J --> K["13 base models<br/>+ Optuna tuning"]
    K --> L["StackingEnsemble<br/>meta-learner"]
    L --> M["Model + metadata<br/>saved to MinIO, versioned"]
    M --> N["Ready for /predict"]
```

---

## 7. Authentication & security flow

```mermaid
flowchart TB
    L["POST /auth/login<br/>(OAuth2 password form)"] --> V{"Credentials valid?<br/>bcrypt check"}
    V -->|No| R1["401 Unauthorized"]
    V -->|Yes| T["Issue Access Token (JWT, 60min)<br/>+ Refresh Token (7 days, stored in DB)"]
    T --> Store["Frontend stores tokens in localStorage"]
    Store --> Req["Subsequent requests:<br/>Authorization: Bearer &lt;access_token&gt;"]
    Req --> MW1["CORS allow-list check"]
    MW1 --> MW2["RateLimitMiddleware<br/>per-path, per-IP sliding window"]
    MW2 --> MW3["AuditLoggingMiddleware<br/>logs to audit_logs / data_access_logs"]
    MW3 --> Dep["get_current_user()<br/>verify JWT sig, check RevokedToken blacklist,<br/>check token_version matches User"]
    Dep --> Role{"require_role() /<br/>require_admin?"}
    Role -->|Insufficient| R2["403 Forbidden"]
    Role -->|OK| Handler["Route handler executes"]

    Req -->|"401 (expired)"| Refresh["POST /auth/refresh"]
    Refresh --> RotCheck{"Refresh token valid<br/>& not revoked?"}
    RotCheck -->|Yes| Rotate["Revoke old, issue new pair"]
    RotCheck -->|No| Logout["Clear tokens, redirect /login"]
    Rotate --> Store

    Logout2["POST /auth/logout-all"] --> Bump["Bump user.token_version<br/>-> invalidates ALL existing access tokens"]
```

---

## 8. Database entity overview

```mermaid
erDiagram
    USERS ||--o{ REFRESH_TOKENS : issues
    USERS ||--o{ PATIENTS : creates
    USERS ||--o{ TRAINING_JOBS : starts
    USERS ||--o{ AUDIT_LOGS : generates
    PATIENTS ||--o{ DIAGNOSES : has
    PATIENTS ||--o{ LAB_RESULTS_FLEXIBLE : has
    PATIENTS ||--o{ DISEASE_SPECIFIC_DATA : has
    DIAGNOSES }o--o{ DIAGNOSIS_CATEGORY_MAPPINGS : maps_to
    DIAGNOSIS_CATEGORY_MAPPINGS }o--|| DIM_DISEASE_CATEGORIES : references
    DATASETS ||--o{ EDA_REPORTS : generates
    DATASETS ||--o{ DATASET_SCHEMAS : versioned_by
    UPLOADED_FILES ||--o{ DATA_INGESTION_AUDIT : tracked_by
    TRAINING_JOBS ||--o{ MODEL_PREDICTIONS : produces
    LAB_TEST_DEFINITIONS ||--o{ LAB_RESULTS_FLEXIBLE : defines
    USERS ||--o{ OCR_JOBS : submits
```

**Note:** Postgres holds relational/job metadata only. Trained model binaries and their feature-pipeline metadata live in **MinIO**, referenced by name/version — not stored as DB blobs.

---

## 9. Key architectural caveats (worth knowing before extending the platform)

- **Dual schema management**: both SQLAlchemy `Base.metadata.create_all()` (on every app startup) and Alembic migrations manage the schema. Raw SQL bootstrap scripts in `init-db/` and `migrations/` are currently disabled in `docker-compose.yml`. This can cause schema drift — prefer adding new tables via Alembic revisions, not by relying on `create_all`.
- **Dr. Myra is CPU-only**: the GPU 4-bit-quantized path caused hallucinated output (unresolved root cause — likely a missing module in the manual `device_map`) and was reverted (see commits `29fdd72`, `5c977bd`, `a457c2b`). GPU is currently only exercised by Qwen OCR and tabular model training.
- **No real task queue**: despite README language ("Celery-ready"), background work (training jobs, OCR jobs) runs via FastAPI `BackgroundTasks` + a startup daemon thread, not Celery/Redis. Job state is polled from Postgres.
- **Rate limiting is in-memory**: `RateLimitMiddleware` uses a per-process sliding window, so limits are not shared across multiple backend replicas. A role-based `RateLimitByUser` class exists but is not wired into the app.
- **VPN-gated by default**: dev-stack ports bind to a Tailscale IP, not `0.0.0.0` — the platform is not publicly reachable unless explicitly reconfigured. Postgres SSL is disabled ("Sprint 1 development" — must be enabled before any public-facing production deployment).
- **Insecure defaults**: `app/core/config.py` ships placeholder secrets (`change-this-secret-key`, `minioadmin`/`minioadmin`) as fallbacks — these must be overridden via `.env` in any real deployment.
- **Stray/legacy files**: `models/frontend/` and `nginx/frontend/` are duplicate copies of the frontend tree, not real services. Several frontend pages have unused `_OLD`/`_NEW`/`_UPDATED` variants not wired into routing. `upload_multiformat.py` is defined but not mounted. These should be excluded from any diagram and are candidates for cleanup.

---

## 10. How to read/extend the flowchart

The Mermaid diagrams above are the **canonical, version-controlled** source — GitHub, GitLab, and most Markdown viewers render Mermaid natively, so this file stays readable without any extra tooling.

For a more visual, presentation-friendly version, open [`architecture-flowchart.html`](./architecture-flowchart.html) in a browser — it renders the same system diagram, prediction sequence, ingestion pipeline, and auth flow with color-coded layers (frontend / backend / ML / data / security) and zoom/pan support.

When the platform changes:
1. Update the relevant Mermaid block(s) in this file first (it's the source of truth).
2. Copy the same diagram source into `architecture-flowchart.html`'s corresponding `<pre class="mermaid">` block.
3. Keep §9 ("caveats") current — this section is what prevents new contributors from re-introducing already-known footguns.

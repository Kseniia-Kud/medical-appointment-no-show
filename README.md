# Medical Appointment No-Show Prediction

Capstone 1 project for [ML Zoomcamp 2026](https://github.com/DataTalksClub/machine-learning-zoomcamp).
A machine learning model that predicts, at booking time, whether a patient will miss a medical appointment,
served as a web service in Docker and deployable to Kubernetes.

## Problem description

About one in five booked appointments ends in a **no-show**. An empty slot is wasted clinic time and delays care
for patients who could have used it. Clinics cannot call every patient, but they can call some of them.

This project predicts, for every booked appointment, the probability that the patient will not come. The prediction
is available at the moment of booking (it uses only information known at that time), so a clinic can:

- send an extra reminder (SMS or phone call) to patients with a high predicted risk, instead of reminding everybody;
- pay special attention to appointments booked far in advance, which are the riskiest.

The target is binary: `no_show = 1` if the patient missed the appointment, otherwise `0`.
The model must be used **only to send reminders**, never to refuse or deprioritise service (see
[Limitations](#limitations-and-ethical-notes)).

## Dataset

[Medical Appointment No Shows](https://www.openml.org/d/43439) (OpenML 43439, originally from Kaggle):
110,527 appointments in public clinics of one Brazilian city, April-June 2016. License: CC BY-NC-SA 4.0.

| Column | Meaning |
|---|---|
| `ScheduledDay`, `AppointmentDay` | when the appointment was booked / when it takes place |
| `Age`, `Gender` | patient age and gender |
| `Neighbourhood` | neighbourhood of the clinic |
| `Scholarship` | enrolled in the Bolsa Familia welfare programme |
| `Hipertension`, `Diabetes`, `Alcoholism`, `Handcap` | health flags (`Handcap` is a level from 0 to 4) |
| `SMS_received` | an SMS reminder was sent |
| `No-show` | **target**: `Yes` if the patient did not come |

The dataset is downloaded automatically from OpenML by `train.py` and the notebook, and cached in `data/`.
Column names such as `Hipertension` and `Handcap` keep the spelling of the original dataset.

## Key findings (EDA)

Full analysis: [`notebook.ipynb`](notebook.ipynb).

- **Class imbalance:** 20.2% of appointments are no-shows, so plain accuracy is misleading (always answering
  "will come" gives about 80%). The main metric is **ROC AUC**; precision and recall of the no-show class are secondary.
- **Waiting time is the strongest signal.** About 5% of same-day appointments are missed, against 30-37% of
  appointments booked more than two weeks ahead.
- **SMS reminders look harmful but are not (Simpson's paradox).** Overall, patients who got an SMS miss more
  appointments (27.6% vs 16.7%), because SMS is mostly sent for appointments booked far ahead (mean wait 19 vs 6 days).
  Within every waiting-time group, patients with an SMS miss *fewer* appointments. This is observational data, so the
  effect should not be read as causal.
- Gender makes almost no difference (20.3% vs 20.0%); scholarship holders miss slightly more (23.7% vs 19.8%).
- **Data cleaning:** removed 1 row with a negative age, 5 rows with age 115 (data-entry errors) and 5 rows where the
  appointment is earlier than the booking. 110,516 rows remain.

## Models and results

Features: age, days between booking and appointment (`days_wait`), weekday of the appointment, gender,
neighbourhood, handicap level, scholarship, hypertension, diabetes, alcoholism, SMS received.

Four model families were trained and tuned with `RandomizedSearchCV` (5-fold stratified cross-validation, ROC AUC)
on 80% of the data; the other 20% is a test set that was used once at the end.

| Model | Cross-validated ROC AUC |
|---|---|
| **Random forest** | **0.740** |
| Gradient boosting | 0.738 |
| Decision tree | 0.726 |
| Logistic regression | 0.662 |

**Final model: random forest** (`n_estimators=100`, `max_depth=18`, `min_samples_leaf=11`, `max_features=0.3`).

| Test set | Value |
|---|---|
| ROC AUC | 0.738 |
| Threshold (chosen from out-of-fold predictions, best F1) | 0.24 |
| Precision / recall of the no-show class | 0.33 / 0.71 |
| Share of appointments flagged | 43% |

At this threshold the model catches 71% of real no-shows by flagging 43% of appointments. A flagged patient is
about 1.6 times more likely to miss the appointment than a random one (precision 0.33 vs a base rate of 20%).

## Project structure

```
.
├── notebook.ipynb          # data preparation, EDA, feature importance, model selection and tuning
├── features.py             # feature engineering shared by training and serving
├── train.py                # trains the final model and saves it to model.bin
├── predict.py              # FastAPI web service
├── test_service.py         # sends example requests to a running service
├── sample_request.json     # example request body
├── pyproject.toml, uv.lock # dependencies (managed with uv)
├── .python-version         # Python 3.11
├── Dockerfile              # builds an image with the model trained inside it
├── k8s/                    # Kubernetes manifests (Deployment, Service, HorizontalPodAutoscaler)
└── data/                   # dataset cache (see data/README.md)
```

## How to run

### 1. Set up the environment

The project uses [uv](https://docs.astral.sh/uv/) (install it from the linked page). Python 3.11 is installed by uv automatically.

```bash
git clone https://github.com/Kseniia-Kud/medical-appointment-no-show.git
cd medical-appointment-no-show
uv sync
```

`uv sync` creates a virtual environment in `.venv` and installs the exact versions from `uv.lock`.
You can activate it (`.venv\Scripts\activate` on Windows, `source .venv/bin/activate` on Linux/macOS) or
simply prefix commands with `uv run`, as below.

### 2. Notebook

```bash
uv run jupyter lab
```

Open `notebook.ipynb` and run it from top to bottom (it takes a few minutes; the dataset is downloaded
automatically from OpenML).

### 3. Train the model

```bash
uv run python train.py
```

This downloads the data on the first run (cached in `data/medical_appointments.csv`), cleans it, trains the final random
forest, prints the test metrics and saves the model to `model.bin`.

### 4. Run the web service locally

```bash
uv run uvicorn predict:app --host 0.0.0.0 --port 9696
```

Interactive documentation: http://localhost:9696/docs. In a second terminal:

```bash
uv run python test_service.py
```

Or send a request yourself (PowerShell):

```powershell
Invoke-RestMethod -Method Post -Uri http://localhost:9696/predict -ContentType "application/json" -InFile sample_request.json
```

or with curl (`curl.exe` on Windows):

```bash
curl -X POST http://localhost:9696/predict -H "Content-Type: application/json" -d @sample_request.json
```

Example response:

```json
{"no_show_probability": 0.31, "will_miss": true, "threshold": 0.24}
```

(The numbers depend on the trained model.) Request fields: `gender` (`F`/`M`), `scheduled_day`, `appointment_day`,
`age` (0-110), `neighbourhood`, `scholarship`, `hipertension`, `diabetes`, `alcoholism`, `sms_received` (0 or 1)
and `handcap` (0-4). `GET /health` returns `{"status": "ok"}`.

### 5. Docker

The image installs the locked dependencies and trains the model during the build, so the build needs
the dataset (copied from `data/` if it is there, otherwise downloaded).

```bash
docker build -t no-show-predictor:1.0 .
docker run -it --rm -p 9696:9696 no-show-predictor:1.0
```

Then run `uv run python test_service.py` in another terminal.

### 6. Kubernetes (local cluster with kind)

Requires [Docker](https://docs.docker.com/get-docker/), [kind](https://kind.sigs.k8s.io/) and
[kubectl](https://kubernetes.io/docs/tasks/tools/).

```bash
kind create cluster --name no-show
kind load docker-image no-show-predictor:1.0 --name no-show
kubectl apply -f k8s/deployment.yaml -f k8s/service.yaml -f k8s/hpa.yaml
kubectl get pods                       # wait until the pod is Running and READY 1/1
kubectl port-forward service/no-show-predictor 9696:80
```

In another terminal: `uv run python test_service.py`.

![Test of the service running in Kubernetes](docs/kubernetes-test.png)

The manifests in [`k8s/`](k8s/) define a Deployment (readiness and liveness probes on `/health`, CPU and memory
requests and limits), a ClusterIP Service (port 80 to 9696) and a HorizontalPodAutoscaler (1 to 3 replicas at 50% CPU;
it needs metrics-server in the cluster). To remove the cluster: `kind delete cluster --name no-show`.

## Limitations and ethical notes

- The data come from one region and three months in 2016 and may not transfer to other clinics.
- The model uses age, gender and neighbourhood. It should be used **only to send reminders** to patients at higher risk,
  never to refuse, delay or deprioritise care.
- The SMS effect is observational: messages were not sent at random.
- The dataset has no patient identifier, so repeated visits by the same patient cannot be taken into account.
- The best random-forest settings are close to the edges of the searched ranges, so a wider search might improve the result slightly.

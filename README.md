# agent-detection-robustness

Course project for DATA_SCI 8420 (Cloud and HPC), University of Missouri.

**Question:** does a classifier that separates AI-agent browsing sessions from human ones still work
when the agents try to imitate people, or when the agent model was never seen in training?

## Plan

- One row per browsing session: server-request features joined with in-page behavior
  (mouse movement, clicks, key timing, scrolling).
- Train a logistic regression baseline and neural models.
- Hold out one agent model or one evasion level per run and report ROC-AUC, F1 and agent recall.
- Run every model/holdout combination as a Kubernetes Job on NRP Nautilus, with code and
  results on a persistent volume.

## Layout

```text
agent-detection-robustness/
├─ README.md
├─ requirements.txt
└─ main.py          # entry point: trains a baseline and prints holdout metrics
```

## Run

```bash
pip install -r requirements.txt
python main.py                 # synthetic demo data
python main.py --data sessions.csv --holdout-level 4
```

`main.py` runs on synthetic data until the session data is added. The data comes from the
DATA_SCI 8080 "Detective Agent" case study (Team07) and is not included in this repository.

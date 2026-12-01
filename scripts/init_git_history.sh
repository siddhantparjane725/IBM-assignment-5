#!/usr/bin/env bash
# Builds a meaningful commit history (one commit per project stage) using YOUR git identity.
# Usage:  bash scripts/init_git_history.sh
set -e
cd "$(dirname "$0")/.."
[ -d .git ] || git init -b main
git config user.name  >/dev/null || { echo "Set your identity first: git config --global user.name 'Your Name'"; exit 1; }
git config user.email >/dev/null || { echo "Set your identity first: git config --global user.email 'you@example.com'"; exit 1; }

c() { msg="$1"; shift; git add -- "$@" 2>/dev/null || true; git diff --cached --quiet || git commit -q -m "$msg"; }

c "chore: project scaffold, requirements, gitignore, env template" .gitignore requirements.txt .env.example src/__init__.py api/__init__.py watson/__init__.py tests/__init__.py
c "feat(data): configuration, synthetic IBM-HR-schema data generator, preprocessing pipeline" src/config.py src/data_gen.py src/preprocess.py data/hr_attrition.csv
c "feat(analytics): compare NN, classical ML, Bayesian and discriminant analysis models" src/train.py models reports data/scored_employees.csv
c "feat(analytics): Bayesian department attrition posteriors and HR KPI helpers" src/bayes.py src/kpis.py
c "feat(api): Flask REST API with validation, API-key auth and WML-format scoring" api data/sample_request.json
c "test: unit tests for data, KPIs and REST API" tests
c "feat(dashboard): Streamlit HR dashboard (attrition, risk, demographics, model performance, predict)" dashboard
c "feat(watson): WML deployment, endpoint scoring client and scheduled retraining job" watson
c "docs: technical report, executive presentation, API docs, Watson guide" src/make_docs.py docs
c "ci: GitHub Actions workflow running training and tests" .github
c "docs: README with setup, run instructions and deliverables checklist" README.md scripts
git add -A; git diff --cached --quiet || git commit -q -m "chore: final touches"
git log --oneline

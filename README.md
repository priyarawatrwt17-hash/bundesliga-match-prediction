# Bundesliga Match Prediction Dashboard

Streamlit portfolio application using a bundled SQLite database and a trained Elo-based Logistic Regression model.

## Files
- `app.py` — Streamlit application
- `bundesliga.db` — SQLite database containing `bundesliga_matches`, `bundesliga_predictions`, and `evaluation_summary`
- `bundesliga_final_model.pkl` — saved StandardScaler + LogisticRegression pipeline
- `requirements.txt` — Python dependencies

## Run locally
Open a terminal in this folder and run:

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Database
The application reads from the SQLite database `bundesliga.db` using Python's built-in `sqlite3` module. No separate database server or credentials are required.

## Deployment
The SQLite database file must be included in the GitHub repository alongside `app.py` and the model. This works for a read-only historical dataset on Streamlit Community Cloud. Changes written to the local SQLite file on a hosted instance may not persist across restarts/redeployments; use a managed database if persistent user-generated writes are later required.

## Model features
The saved model expects, in this order:
1. `home_elo`
2. `away_elo`
3. `elo_difference`
4. `elo_difference_home_adv`

Elo settings used to reconstruct current team ratings:
- Initial Elo: 1500
- K-factor: 20
- Home advantage in Elo updates: 60
- Home-advantage feature adjustment: 65

Historical data currently ends on 17 May 2026. Prediction probabilities are estimates, not guarantees.

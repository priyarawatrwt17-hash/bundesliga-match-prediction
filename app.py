import os
import sqlite3
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, confusion_matrix, classification_report,
    precision_recall_fscore_support
)

# -------------------- CONFIG --------------------
st.set_page_config(
    page_title="Bundesliga Match Predictor",
    page_icon="⚽",
    layout="wide"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_FILE = os.path.join(BASE_DIR, "bundesliga.db")
MODEL_FILE = os.path.join(BASE_DIR, "bundesliga_final_model.pkl")

FEATURES = [
    "home_elo",
    "away_elo",
    "elo_difference",
    "elo_difference_home_adv"
]
LABELS = ["Away Win", "Draw", "Home Win"]
INITIAL_ELO = 1500
K_FACTOR = 20
HOME_ADVANTAGE_UPDATE = 60
HOME_ADVANTAGE_FEATURE = 65

# -------------------- LOAD FILES --------------------
@st.cache_resource
def load_model():
    return joblib.load(MODEL_FILE)

@st.cache_data
def load_data():
    # SQLite database is bundled with the app; read-only connection is sufficient.
    uri = f"file:{DB_FILE}?mode=ro"
    with sqlite3.connect(uri, uri=True) as conn:
        matches = pd.read_sql_query("SELECT * FROM bundesliga_matches", conn)
        predictions = pd.read_sql_query("SELECT * FROM bundesliga_predictions", conn)
        summary = pd.read_sql_query("SELECT * FROM evaluation_summary", conn)

    matches["match_date"] = pd.to_datetime(matches["match_date"], errors="coerce")
    predictions["match_date"] = pd.to_datetime(predictions["match_date"], errors="coerce")

    matches = matches.dropna(subset=[
        "match_date", "home_team", "away_team", "home_goals", "away_goals", "result"
    ]).copy()
    predictions = predictions.dropna(subset=[
        "match_date", "home_team", "away_team", "result", "predicted_result"
    ]).copy()
    return matches, predictions, summary

# -------------------- ELO ENGINE --------------------
@st.cache_data
def calculate_elo(matches):
    """Rebuild pre-match Elo features and final ratings chronologically."""
    ordered = matches.sort_values(["match_date", "match_id"]).copy()
    ratings = {}
    rows = []

    for row in ordered.itertuples(index=False):
        home = row.home_team
        away = row.away_team

        home_rating = ratings.get(home, INITIAL_ELO)
        away_rating = ratings.get(away, INITIAL_ELO)

        difference = home_rating - away_rating
        rows.append({
            "match_id": row.match_id,
            "home_elo": home_rating,
            "away_elo": away_rating,
            "elo_difference": difference,
            "elo_difference_home_adv": difference + HOME_ADVANTAGE_FEATURE
        })

        expected_home = 1 / (
            1 + 10 ** ((away_rating - (home_rating + HOME_ADVANTAGE_UPDATE)) / 400)
        )
        expected_away = 1 - expected_home

        if row.result == "Home Win":
            actual_home, actual_away = 1.0, 0.0
        elif row.result == "Away Win":
            actual_home, actual_away = 0.0, 1.0
        else:
            actual_home, actual_away = 0.5, 0.5

        ratings[home] = home_rating + K_FACTOR * (actual_home - expected_home)
        ratings[away] = away_rating + K_FACTOR * (actual_away - expected_away)

    feature_frame = pd.DataFrame(rows, index=ordered.index)
    return ratings, feature_frame

# -------------------- LOAD APP DATA --------------------
try:
    model = load_model()
    matches, predictions, summary = load_data()
    current_ratings, elo_features = calculate_elo(matches)
except Exception as exc:
    st.error(f"Could not load the project files: {exc}")
    st.info("Keep app.py, the model PKL and all three CSV files in the same folder.")
    st.stop()

# Check model-feature compatibility before prediction.
if list(getattr(model, "feature_names_in_", FEATURES)) != FEATURES:
    st.error("The saved model feature names do not match the app feature definitions.")
    st.write("Model expects:", list(getattr(model, "feature_names_in_", [])))
    st.write("App provides:", FEATURES)
    st.stop()

# -------------------- SIDEBAR --------------------
st.sidebar.title("⚽ Bundesliga Analytics")
st.sidebar.caption("Machine Learning Match Forecasting")
page = st.sidebar.radio(
    "Navigate",
    ["Project Overview", "Historical Analysis", "Match Predictor",
     "Model Performance", "Prediction History"]
)
st.sidebar.divider()
st.sidebar.caption("Model: StandardScaler + Logistic Regression")
st.sidebar.caption(f"Historical data: {len(matches):,} matches")

# -------------------- HELPERS --------------------
def metric_from_summary(metric_name, fallback):
    found = summary.loc[summary["Metric"].astype(str).str.lower() == metric_name.lower(), "Value"]
    return float(found.iloc[0]) if len(found) else fallback

def make_figure():
    fig, ax = plt.subplots(figsize=(8, 4.5))
    return fig, ax

# -------------------- PAGE 1: OVERVIEW --------------------
if page == "Project Overview":
    st.title("Bundesliga Match Prediction Dashboard")
    st.markdown(
        "An end-to-end football analytics project using historical Bundesliga results, "
        "Elo team ratings and a trained machine-learning classifier."
    )

    accuracy = accuracy_score(predictions["result"], predictions["predicted_result"]) * 100
    total_matches = len(predictions)
    correct = int((predictions["result"] == predictions["predicted_result"]).sum())
    latest_date = matches["match_date"].max()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Model Accuracy", f"{accuracy:.2f}%")
    c2.metric("Evaluation Matches", f"{total_matches:,}")
    c3.metric("Correct Predictions", f"{correct:,}")
    c4.metric("Teams in Dataset", f"{len(set(matches.home_team) | set(matches.away_team)):,}")

    st.subheader("Project summary")
    st.write(
        "The application estimates whether a selected home team will win, the match will "
        "end in a draw, or the away team will win. The saved model uses four pre-match "
        "Elo-based features."
    )

    left, right = st.columns(2)
    with left:
        st.markdown("**Machine-learning workflow**")
        st.markdown(
            "1. Historical match data\n"
            "2. Chronological Elo rating calculation\n"
            "3. Four pre-match model features\n"
            "4. StandardScaler + Logistic Regression\n"
            "5. Three-class outcome probabilities"
        )
    with right:
        st.markdown("**Data coverage**")
        st.write(f"First match: {matches.match_date.min():%d %b %Y}")
        st.write(f"Latest match: {latest_date:%d %b %Y}")
        st.write(f"Historical matches: {len(matches):,}")
        st.write("Latest team ratings are calculated from the available historical data.")

    st.info(
        "Interpretation: 45.63% is the measured accuracy on the supplied 1,898-match "
        "evaluation file. It is not a guarantee of future prediction accuracy."
    )

# -------------------- PAGE 2: HISTORICAL ANALYSIS --------------------
elif page == "Historical Analysis":
    st.title("Historical Match Analysis")

    seasons = sorted(matches["season"].dropna().unique().tolist())
    chosen_seasons = st.multiselect("Select season(s)", seasons, default=seasons[-5:] if len(seasons) > 5 else seasons)
    view = matches[matches["season"].isin(chosen_seasons)] if chosen_seasons else matches.iloc[0:0]

    if view.empty:
        st.warning("Select at least one season.")
        st.stop()

    result_counts = view["result"].value_counts().reindex(LABELS, fill_value=0)
    c1, c2, c3 = st.columns(3)
    c1.metric("Matches", f"{len(view):,}")
    c2.metric("Average home goals", f"{view.home_goals.mean():.2f}")
    c3.metric("Average away goals", f"{view.away_goals.mean():.2f}")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Match outcomes")
        fig, ax = make_figure()
        result_counts.plot(kind="bar", ax=ax)
        ax.set_xlabel("Result")
        ax.set_ylabel("Matches")
        ax.tick_params(axis="x", rotation=0)
        st.pyplot(fig)
        plt.close(fig)

    with col2:
        st.subheader("Goals by season")
        goals = view.groupby("season")[["home_goals", "away_goals"]].mean()
        fig, ax = make_figure()
        goals.plot(kind="line", marker="o", ax=ax)
        ax.set_xlabel("Season")
        ax.set_ylabel("Average goals per match")
        ax.legend(["Home goals", "Away goals"])
        st.pyplot(fig)
        plt.close(fig)

    st.subheader("Recent historical matches")
    st.dataframe(
        view.sort_values("match_date", ascending=False)[
            ["match_date", "home_team", "away_team", "home_goals", "away_goals", "result"]
        ].head(30),
        use_container_width=True,
        hide_index=True
    )

# -------------------- PAGE 3: MATCH PREDICTOR --------------------
elif page == "Match Predictor":
    st.title("Predict a Bundesliga Match")
    st.write("Choose the home and away teams to estimate the three possible match outcomes.")

    teams = sorted(set(matches["home_team"].dropna()) | set(matches["away_team"].dropna()))
    col1, col2 = st.columns(2)
    with col1:
        home_team = st.selectbox("Home team", teams, index=teams.index("FC Bayern München") if "FC Bayern München" in teams else 0)
    with col2:
        away_default = next((i for i, t in enumerate(teams) if t != home_team), 0)
        away_team = st.selectbox("Away team", teams, index=away_default)

    if home_team == away_team:
        st.warning("Please select two different teams.")
    else:
        home_elo = current_ratings.get(home_team, INITIAL_ELO)
        away_elo = current_ratings.get(away_team, INITIAL_ELO)
        elo_diff = home_elo - away_elo

        feature_row = pd.DataFrame([{
            "home_elo": home_elo,
            "away_elo": away_elo,
            "elo_difference": elo_diff,
            "elo_difference_home_adv": elo_diff + HOME_ADVANTAGE_FEATURE
        }], columns=FEATURES)

        st.subheader("Pre-match team ratings")
        a, b, c = st.columns(3)
        a.metric(f"{home_team} Elo", f"{home_elo:.1f}")
        b.metric(f"{away_team} Elo", f"{away_elo:.1f}")
        c.metric("Elo difference", f"{elo_diff:+.1f}")

        if st.button("Predict Match Result", type="primary", use_container_width=True):
            probabilities = model.predict_proba(feature_row)[0]
            predicted_class = model.classes_[int(np.argmax(probabilities))]
            probability_map = dict(zip(model.classes_, probabilities))

            st.success(f"Predicted outcome: {predicted_class}")
            st.subheader("Outcome probabilities")
            p1, p2, p3 = st.columns(3)
            p1.metric("Home Win", f"{probability_map.get('Home Win', 0)*100:.1f}%")
            p2.metric("Draw", f"{probability_map.get('Draw', 0)*100:.1f}%")
            p3.metric("Away Win", f"{probability_map.get('Away Win', 0)*100:.1f}%")

            prob_frame = pd.DataFrame({
                "Outcome": ["Home Win", "Draw", "Away Win"],
                "Probability": [
                    probability_map.get("Home Win", 0),
                    probability_map.get("Draw", 0),
                    probability_map.get("Away Win", 0)
                ]
            })
            st.bar_chart(prob_frame.set_index("Outcome"))

            st.caption(
                f"Ratings are based on matches through {matches.match_date.max():%d %b %Y}. "
                "Probabilities are model estimates, not certainties."
            )

# -------------------- PAGE 4: MODEL PERFORMANCE --------------------
elif page == "Model Performance":
    st.title("Model Performance")

    y_true = predictions["result"].astype(str)
    y_pred = predictions["predicted_result"].astype(str)
    accuracy = accuracy_score(y_true, y_pred) * 100

    c1, c2, c3 = st.columns(3)
    c1.metric("Accuracy", f"{accuracy:.2f}%")
    c2.metric("Correct", f"{(y_true == y_pred).sum():,}")
    c3.metric("Incorrect", f"{(y_true != y_pred).sum():,}")

    st.subheader("Confusion matrix")
    cm = confusion_matrix(y_true, y_pred, labels=LABELS)
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=LABELS, yticklabels=LABELS, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Classification report")
    report = classification_report(
        y_true, y_pred, labels=LABELS, output_dict=True, zero_division=0
    )
    report_df = pd.DataFrame(report).transpose().round(3)
    st.dataframe(report_df, use_container_width=True)

    st.subheader("Model details")
    st.write("Algorithm: Logistic Regression")
    st.write("Preprocessing: StandardScaler")
    st.write("Features used:", FEATURES)
    st.write("Classes:", list(model.classes_))

    st.warning(
        "The Draw class has weaker recall than the other classes. This is an important "
        "model limitation to discuss in the project presentation."
    )

# -------------------- PAGE 5: PREDICTION HISTORY --------------------
elif page == "Prediction History":
    st.title("Prediction History")
    history = predictions.copy()
    history["correct"] = history["result"] == history["predicted_result"]

    col1, col2 = st.columns(2)
    with col1:
        outcome_filter = st.selectbox("Filter by actual result", ["All"] + LABELS)
    with col2:
        correctness_filter = st.selectbox("Prediction status", ["All", "Correct", "Incorrect"])

    if outcome_filter != "All":
        history = history[history["result"] == outcome_filter]
    if correctness_filter == "Correct":
        history = history[history["correct"]]
    elif correctness_filter == "Incorrect":
        history = history[~history["correct"]]

    st.metric("Records displayed", f"{len(history):,}")
    st.dataframe(
        history.sort_values("match_date", ascending=False),
        use_container_width=True,
        hide_index=True
    )

    csv = history.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download filtered predictions (CSV)",
        data=csv,
        file_name="bundesliga_prediction_history.csv",
        mime="text/csv"
    )

st.sidebar.divider()
st.sidebar.caption("Bundesliga Match Prediction | Portfolio Project")

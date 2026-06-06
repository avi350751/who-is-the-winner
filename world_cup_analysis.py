"""Analyze historical World Cup data and predict the 2026 tournament.

Inputs
------
train.csv
    Team-level observations from previous World Cups, including stage labels.
test.csv
    The 48-team 2026 prediction set with the same predictor columns.

Outputs
-------
outputs/python-analysis/world_cup_2026_predictions.csv
outputs/python-analysis/model_validation.csv
outputs/python-analysis/world_cup_2026_summary.txt
outputs/python-analysis/sports_analytics_dashboard.html

The implementation intentionally uses only pandas and NumPy. It fits
regularized logistic ranking models, validates them by leaving out one complete
World Cup edition at a time, and calibrates probabilities to the 2026
tournament funnel: 8 quarter-finalists, 4 semi-finalists, 2 finalists, and
1 champion.
"""

from __future__ import annotations

import argparse
import html
import math
from pathlib import Path

import numpy as np
import pandas as pd


TARGETS = {
    "quarter_finalist": 8,
    "semi_finalist": 4,
    "finalist": 2,
    "winner": 1,
}
L2_CANDIDATES = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
STAGE_TEMPERATURES = {
    "quarter_finalist": 1.2,
    "semi_finalist": 1.5,
    "finalist": 2.0,
    "winner": 2.5,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Predict World Cup 2026 team performance from historical data."
    )
    parser.add_argument("--train", type=Path, default=Path("train.csv"))
    parser.add_argument("--test", type=Path, default=Path("test.csv"))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/python-analysis"),
    )
    return parser.parse_args()


def validate_inputs(train: pd.DataFrame, test: pd.DataFrame) -> None:
    predictors = {
        "version",
        "team",
        "continent",
        "is_host",
        "goals_scored_last_4y",
        "goals_received_last_4y",
        "wins_last_4y",
        "losses_last_4y",
        "draws_last_4y",
        "world_cup_titles_before",
        "squad_total_market_value_eur",
        "fifa_rank_pre_tournament",
        "fifa_points_pre_tournament",
        "squad_avg_age",
        "world_cup_participations_before",
        "groups_passed_before",
        "quarterfinals_before",
        "semifinals_before",
        "finals_before",
    }
    required_train = predictors | set(TARGETS)
    missing_train = sorted(required_train - set(train.columns))
    missing_test = sorted(predictors - set(test.columns))
    if missing_train or missing_test:
        raise ValueError(
            f"Missing columns. train={missing_train or 'none'}, "
            f"test={missing_test or 'none'}"
        )
    if train["version"].nunique() < 2:
        raise ValueError("Training data must contain at least two World Cup editions.")
    if test["team"].duplicated().any():
        duplicates = test.loc[test["team"].duplicated(), "team"].tolist()
        raise ValueError(f"Duplicate teams in prediction data: {duplicates}")


def engineer_features(
    frame: pd.DataFrame,
    reference: pd.DataFrame,
) -> tuple[np.ndarray, list[str]]:
    """Create standardized football features using training-only statistics."""

    market_median = reference["squad_total_market_value_eur"].median()

    def build(df: pd.DataFrame) -> pd.DataFrame:
        wins = df["wins_last_4y"].astype(float)
        losses = df["losses_last_4y"].astype(float)
        draws = df["draws_last_4y"].astype(float)
        matches = (wins + losses + draws).clip(lower=1)
        goals_for = df["goals_scored_last_4y"].astype(float)
        goals_against = df["goals_received_last_4y"].astype(float)
        market = df["squad_total_market_value_eur"].astype(float)
        participations = df["world_cup_participations_before"].astype(float)
        groups_passed = df["groups_passed_before"].astype(float)
        age = df["squad_avg_age"].astype(float)

        features = pd.DataFrame(index=df.index)
        features["is_host"] = df["is_host"].astype(float)
        features["goals_for_per_match"] = goals_for / matches
        features["goals_against_per_match"] = goals_against / matches
        features["goal_difference_per_match"] = (
            goals_for - goals_against
        ) / matches
        features["win_rate"] = wins / matches
        features["loss_rate"] = losses / matches
        features["log_market_value"] = np.log1p(market.fillna(market_median))
        features["market_value_missing"] = market.isna().astype(float)
        features["fifa_rank_strength"] = 1 / np.sqrt(
            df["fifa_rank_pre_tournament"].astype(float).clip(lower=1)
        )
        features["fifa_points"] = df["fifa_points_pre_tournament"].astype(float)
        features["age"] = age
        features["age_prime_distance"] = (age - 27.3).abs()
        features["titles"] = df["world_cup_titles_before"].astype(float)
        features["participations"] = participations
        features["group_conversion"] = groups_passed / participations.clip(lower=1)
        features["quarterfinal_history"] = df["quarterfinals_before"].astype(float)
        features["semifinal_history"] = df["semifinals_before"].astype(float)
        features["final_history"] = df["finals_before"].astype(float)
        return pd.concat(
            [
                features,
                pd.get_dummies(df["continent"], prefix="continent", dtype=float),
            ],
            axis=1,
        )

    reference_features = build(reference)
    features = build(frame).reindex(
        columns=reference_features.columns,
        fill_value=0.0,
    )
    means = reference_features.mean(axis=0)
    standard_deviations = reference_features.std(axis=0, ddof=0).replace(0, 1)
    standardized = (features - means) / standard_deviations
    matrix = np.column_stack(
        [np.ones(len(standardized)), standardized.to_numpy(dtype=float)]
    )
    return matrix, ["Intercept", *standardized.columns.tolist()]


def sigmoid(values: np.ndarray) -> np.ndarray:
    values = np.clip(values, -35, 35)
    return 1 / (1 + np.exp(-values))


def fit_logistic(
    matrix: np.ndarray,
    labels: np.ndarray,
    l2_penalty: float,
    max_iterations: int = 35,
) -> np.ndarray:
    """Fit class-balanced L2 logistic regression with Newton updates."""

    rows, columns = matrix.shape
    positives = max(float(labels.sum()), 1.0)
    negatives = max(float(rows - labels.sum()), 1.0)
    sample_weights = np.where(
        labels == 1,
        rows / (2 * positives),
        rows / (2 * negatives),
    )
    coefficients = np.zeros(columns)
    coefficients[0] = math.log((positives + 0.5) / (negatives + 0.5))

    penalty = np.eye(columns) * l2_penalty
    penalty[0, 0] = 1e-7

    for _ in range(max_iterations):
        probabilities = sigmoid(matrix @ coefficients)
        curvature = sample_weights * np.maximum(
            probabilities * (1 - probabilities),
            1e-5,
        )
        gradient = (
            matrix.T @ (sample_weights * (probabilities - labels))
            + penalty @ coefficients
        )
        hessian = matrix.T @ (matrix * curvature[:, None]) + penalty
        try:
            step = np.linalg.solve(hessian, gradient)
        except np.linalg.LinAlgError:
            step = np.linalg.pinv(hessian) @ gradient
        coefficients -= step
        if np.max(np.abs(step)) < 1e-6:
            break
    return coefficients


def auc_score(labels: np.ndarray, scores: np.ndarray) -> float:
    positives = scores[labels == 1]
    negatives = scores[labels == 0]
    if not len(positives) or not len(negatives):
        return 0.5
    comparisons = positives[:, None] - negatives[None, :]
    return float(
        (np.sum(comparisons > 0) + 0.5 * np.sum(comparisons == 0))
        / comparisons.size
    )


def precision_at_k(labels: np.ndarray, scores: np.ndarray, k: int) -> float:
    top_indices = np.argsort(-scores)[:k]
    return float(labels[top_indices].mean())


def select_penalty(
    train: pd.DataFrame,
    target: str,
    slots: int,
) -> dict[str, float]:
    """Leave out one entire edition at a time to select regularization."""

    editions = sorted(train["version"].unique())
    best: dict[str, float] | None = None

    for penalty in L2_CANDIDATES:
        fold_precision: list[float] = []
        all_labels: list[float] = []
        all_scores: list[float] = []

        for edition in editions:
            fit_rows = train.loc[train["version"] != edition]
            validation_rows = train.loc[train["version"] == edition]
            fit_matrix, _ = engineer_features(fit_rows, fit_rows)
            validation_matrix, _ = engineer_features(validation_rows, fit_rows)
            fit_labels = fit_rows[target].astype(float).to_numpy()
            validation_labels = validation_rows[target].astype(float).to_numpy()
            coefficients = fit_logistic(fit_matrix, fit_labels, penalty)
            scores = validation_matrix @ coefficients

            fold_precision.append(
                precision_at_k(validation_labels, scores, slots)
            )
            all_labels.extend(validation_labels.tolist())
            all_scores.extend(scores.tolist())

        mean_precision = float(np.mean(fold_precision))
        model_auc = auc_score(np.asarray(all_labels), np.asarray(all_scores))
        selection_score = mean_precision + 0.08 * model_auc
        result = {
            "target": target,
            "tournament_slots": slots,
            "selected_l2": penalty,
            "edition_cv_precision_at_k": mean_precision,
            "edition_cv_auc": model_auc,
            "selection_score": selection_score,
        }
        if best is None or selection_score > best["selection_score"]:
            best = result

    assert best is not None
    return best


def standardize_scores(scores: np.ndarray, temperature: float) -> np.ndarray:
    standard_deviation = scores.std()
    if standard_deviation == 0:
        return np.zeros_like(scores)
    return (scores - scores.mean()) / (standard_deviation * temperature)


def calibrate_to_count(scores: np.ndarray, expected_count: int) -> np.ndarray:
    """Shift logits until probabilities sum to the tournament slot count."""

    low = -float(scores.max()) - 50
    high = -float(scores.min()) + 50
    for _ in range(100):
        midpoint = (low + high) / 2
        total = sigmoid(scores + midpoint).sum()
        if total > expected_count:
            high = midpoint
        else:
            low = midpoint
    return sigmoid(scores + (low + high) / 2)


def calibrate_conditional(
    base_probabilities: np.ndarray,
    scores: np.ndarray,
    expected_count: int,
) -> np.ndarray:
    """Calculate P(stage) = P(previous stage) * P(stage | previous)."""

    low = -float(scores.max()) - 50
    high = -float(scores.min()) + 50
    for _ in range(100):
        midpoint = (low + high) / 2
        total = (base_probabilities * sigmoid(scores + midpoint)).sum()
        if total > expected_count:
            high = midpoint
        else:
            low = midpoint
    return base_probabilities * sigmoid(scores + (low + high) / 2)


def classify_tournament(predictions: pd.DataFrame) -> pd.DataFrame:
    """Enforce exactly 8 QF, 4 SF, 2 finalist, and 1 champion labels."""

    predictions = predictions.copy()
    quarterfinalists = predictions.nlargest(8, "quarter_final_probability")
    semifinalists = quarterfinalists.assign(
        selection_score=quarterfinalists["semi_final_probability"]
        + 0.2 * quarterfinalists["quarter_final_probability"]
    ).nlargest(4, "selection_score")
    finalists = semifinalists.assign(
        selection_score=semifinalists["final_probability"]
        + 0.15 * semifinalists["semi_final_probability"]
    ).nlargest(2, "selection_score")
    champion = finalists.assign(
        selection_score=finalists["title_probability"]
        + 0.1 * finalists["final_probability"]
    ).nlargest(1, "selection_score").iloc[0]["team"]

    qf_teams = set(quarterfinalists["team"])
    sf_teams = set(semifinalists["team"])
    finalist_teams = set(finalists["team"])

    def label(row: pd.Series) -> str:
        if row["team"] == champion:
            return "CHAMPION"
        if row["team"] in finalist_teams:
            return "FINALIST"
        if row["team"] in sf_teams:
            return "SEMI-FINALIST"
        if row["team"] in qf_teams:
            return "QUARTER-FINALIST"
        if row["quarter_final_probability"] >= 0.18:
            return "DARK HORSE"
        return "GROUP / R32 RISK"

    predictions["performance_call"] = predictions.apply(label, axis=1)
    return predictions


def build_predictions(
    train: pd.DataFrame,
    test: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    validation_rows: list[dict[str, float]] = []
    raw_scores: dict[str, np.ndarray] = {}

    train_matrix, _ = engineer_features(train, train)
    test_matrix, _ = engineer_features(test, train)

    for target, slots in TARGETS.items():
        validation = select_penalty(train, target, slots)
        validation_rows.append(validation)
        coefficients = fit_logistic(
            train_matrix,
            train[target].astype(float).to_numpy(),
            validation["selected_l2"],
        )
        raw_scores[target] = test_matrix @ coefficients

    stage_probabilities: dict[str, np.ndarray] = {}
    stage_probabilities["quarter_finalist"] = calibrate_to_count(
        standardize_scores(
            raw_scores["quarter_finalist"],
            STAGE_TEMPERATURES["quarter_finalist"],
        ),
        TARGETS["quarter_finalist"],
    )
    previous_target = "quarter_finalist"
    for target in ("semi_finalist", "finalist", "winner"):
        stage_probabilities[target] = calibrate_conditional(
            stage_probabilities[previous_target],
            standardize_scores(raw_scores[target], STAGE_TEMPERATURES[target]),
            TARGETS[target],
        )
        previous_target = target

    predictions = pd.DataFrame(
        {
            "team": test["team"],
            "continent": test["continent"],
            "fifa_rank": test["fifa_rank_pre_tournament"].astype(int),
            "squad_value_eur": test["squad_total_market_value_eur"],
            "quarter_final_probability": stage_probabilities["quarter_finalist"],
            "semi_final_probability": stage_probabilities["semi_finalist"],
            "final_probability": stage_probabilities["finalist"],
            "title_probability": stage_probabilities["winner"],
        }
    )
    predictions["model_score"] = 100 * (
        0.42 * predictions["quarter_final_probability"]
        + 0.28 * predictions["semi_final_probability"]
        + 0.18 * predictions["final_probability"]
        + 0.12 * predictions["title_probability"]
    )
    predictions = classify_tournament(predictions)
    predictions = predictions.sort_values(
        "model_score",
        ascending=False,
    ).reset_index(drop=True)
    predictions.insert(0, "power_rank", np.arange(1, len(predictions) + 1))
    return predictions, pd.DataFrame(validation_rows)


def tournament_summary(predictions: pd.DataFrame) -> dict[str, object]:
    champion = predictions.loc[
        predictions["performance_call"] == "CHAMPION"
    ].iloc[0]
    runner_up = predictions.loc[
        predictions["performance_call"] == "FINALIST"
    ].iloc[0]
    semifinalists = predictions.loc[
        predictions["performance_call"].isin(
            ["CHAMPION", "FINALIST", "SEMI-FINALIST"]
        ),
        "team",
    ].tolist()
    quarterfinalists = predictions.loc[
        predictions["performance_call"].isin(
            ["CHAMPION", "FINALIST", "SEMI-FINALIST", "QUARTER-FINALIST"]
        ),
        "team",
    ].tolist()
    dark_horses = predictions.loc[
        predictions["performance_call"] == "DARK HORSE",
        "team",
    ].head(5).tolist()
    return {
        "champion": champion["team"],
        "champion_probability": float(champion["title_probability"]),
        "runner_up": runner_up["team"],
        "semifinalists": semifinalists,
        "quarterfinalists": quarterfinalists,
        "dark_horses": dark_horses,
    }


def write_text_summary(
    output_path: Path,
    train: pd.DataFrame,
    predictions: pd.DataFrame,
    summary: dict[str, object],
) -> None:
    lines = [
        "WORLD CUP 2026 PREDICTION",
        "=" * 30,
        f"Historical editions analyzed: {', '.join(map(str, sorted(train.version.unique())))}",
        f"Historical team-edition rows: {len(train)}",
        f"2026 teams assessed: {len(predictions)}",
        "",
        f"Champion: {summary['champion']} "
        f"({summary['champion_probability']:.1%} title probability)",
        f"Runner-up: {summary['runner_up']}",
        f"Semi-finalists: {', '.join(summary['semifinalists'])}",
        f"Quarter-finalists: {', '.join(summary['quarterfinalists'])}",
        f"Dark horses: {', '.join(summary['dark_horses'])}",
        "",
        "Method: regularized logistic ranking with leave-one-edition-out",
        "validation and conditional probability calibration to an 8-4-2-1",
        "tournament funnel.",
    ]
    output_path.write_text("\n".join(lines), encoding="utf-8")


def probability_bar(value: float, color: str) -> str:
    width = max(1.0, min(100.0, value * 100))
    return (
        '<div class="bar-shell"><div class="bar" '
        f'style="width:{width:.1f}%;background:{color}"></div>'
        f'<span>{value:.1%}</span></div>'
    )


def write_dashboard(
    output_path: Path,
    predictions: pd.DataFrame,
    validation: pd.DataFrame,
    summary: dict[str, object],
) -> None:
    top = predictions.head(12)
    table_rows = []
    for row in top.itertuples(index=False):
        table_rows.append(
            "<tr>"
            f"<td>{row.power_rank}</td>"
            f"<td><strong>{html.escape(row.team)}</strong></td>"
            f"<td>{html.escape(row.continent)}</td>"
            f"<td>{probability_bar(row.quarter_final_probability, '#20d9ff')}</td>"
            f"<td>{probability_bar(row.semi_final_probability, '#b7f34a')}</td>"
            f"<td>{probability_bar(row.title_probability, '#ff4fa3')}</td>"
            f'<td><span class="tag">{html.escape(row.performance_call)}</span></td>'
            "</tr>"
        )

    validation_rows = "".join(
        "<tr>"
        f"<td>{html.escape(row.target.replace('_', ' ').title())}</td>"
        f"<td>{int(row.tournament_slots)}</td>"
        f"<td>{row.edition_cv_precision_at_k:.1%}</td>"
        f"<td>{row.edition_cv_auc:.1%}</td>"
        "</tr>"
        for row in validation.itertuples(index=False)
    )
    dashboard = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>World Cup 2026 Sports Analytics</title>
<style>
  :root {{ --navy:#071426; --surface:#132c4b; --cyan:#20d9ff;
    --lime:#b7f34a; --pink:#ff4fa3; --text:#f7fafc; --muted:#91a6bc; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; padding:32px; color:var(--text); background:var(--navy);
    font-family:Arial, sans-serif; }}
  .wrap {{ max-width:1280px; margin:auto; }}
  h1 {{ margin:0; font-size:34px; }} .sub {{ color:var(--cyan); }}
  .cards {{ display:grid; grid-template-columns:repeat(4,1fr); gap:14px;
    margin:28px 0; }}
  .card {{ padding:20px; background:var(--surface); border:1px solid #29415d; }}
  .card small {{ color:var(--muted); font-weight:bold; }} .card b {{
    display:block; margin-top:8px; font-size:24px; color:var(--lime); }}
  section {{ margin-top:24px; padding:20px; background:#0e223d; }}
  table {{ width:100%; border-collapse:collapse; background:white; color:#172b3a; }}
  th,td {{ padding:10px; border-bottom:1px solid #d7e1ea; text-align:left; }}
  th {{ color:white; background:var(--surface); }}
  .bar-shell {{ position:relative; height:24px; min-width:120px; background:#eaf2f8; }}
  .bar {{ height:100%; opacity:.85; }} .bar-shell span {{ position:absolute;
    inset:4px 6px auto auto; font-weight:bold; font-size:13px; }}
  .tag {{ font-size:12px; font-weight:bold; }}
  .note {{ color:var(--muted); line-height:1.5; }}
  @media(max-width:850px) {{ .cards {{ grid-template-columns:1fr 1fr; }}
    body {{ padding:16px; }} table {{ font-size:12px; }} }}
</style>
</head>
<body><div class="wrap">
  <h1>WORLD CUP 2026 | SPORTS ANALYTICS</h1>
  <p class="sub">Historical signal. Tournament logic. One bold forecast.</p>
  <div class="cards">
    <div class="card"><small>TITLE PICK</small><b>{html.escape(str(summary["champion"]))}</b></div>
    <div class="card"><small>RUNNER-UP</small><b>{html.escape(str(summary["runner_up"]))}</b></div>
    <div class="card"><small>TITLE PROBABILITY</small><b>{summary["champion_probability"]:.1%}</b></div>
    <div class="card"><small>FIELD SIZE</small><b>{len(predictions)} teams</b></div>
  </div>
  <section>
    <h2>Top Contenders</h2>
    <table><thead><tr><th>#</th><th>Team</th><th>Continent</th>
      <th>Quarter-final</th><th>Semi-final</th><th>Title</th><th>Call</th>
    </tr></thead><tbody>{''.join(table_rows)}</tbody></table>
  </section>
  <section>
    <h2>Tournament Calls</h2>
    <p><b>Semi-finalists:</b> {html.escape(", ".join(summary["semifinalists"]))}</p>
    <p><b>Quarter-finalists:</b> {html.escape(", ".join(summary["quarterfinalists"]))}</p>
    <p><b>Dark horses:</b> {html.escape(", ".join(summary["dark_horses"]))}</p>
  </section>
  <section>
    <h2>Cross-Edition Validation</h2>
    <table><thead><tr><th>Target</th><th>Slots</th><th>Precision@K</th>
      <th>AUC</th></tr></thead><tbody>{validation_rows}</tbody></table>
    <p class="note">Each validation fold leaves out one complete historical
    World Cup edition. Probabilities are calibrated conditionally so reaching
    a later round always requires reaching the previous round.</p>
  </section>
</div></body></html>"""
    output_path.write_text(dashboard, encoding="utf-8")


def main() -> None:
    args = parse_args()
    train = pd.read_csv(args.train)
    test = pd.read_csv(args.test)
    validate_inputs(train, test)

    predictions, validation = build_predictions(train, test)
    summary = tournament_summary(predictions)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    predictions.to_csv(
        args.output_dir / "world_cup_2026_predictions.csv",
        index=False,
    )
    validation.to_csv(
        args.output_dir / "model_validation.csv",
        index=False,
    )
    write_text_summary(
        args.output_dir / "world_cup_2026_summary.txt",
        train,
        predictions,
        summary,
    )
    write_dashboard(
        args.output_dir / "sports_analytics_dashboard.html",
        predictions,
        validation,
        summary,
    )

    print(f"Champion prediction: {summary['champion']}")
    print(f"Runner-up prediction: {summary['runner_up']}")
    print(f"Semi-finalists: {', '.join(summary['semifinalists'])}")
    print(f"Quarter-finalists: {', '.join(summary['quarterfinalists'])}")
    print(f"Outputs written to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()

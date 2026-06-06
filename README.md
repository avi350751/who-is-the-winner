# World Cup 2026 Performance Analytics

A machine learning system that analyzes historical World Cup data to predict team performance and tournament outcomes for the 2026 FIFA World Cup.

## Project Overview

This project uses regularized logistic regression models trained on historical World Cup data to predict probabilities for each team reaching different tournament stages:
- **Quarter-finalist** (8 teams)
- **Semi-finalist** (4 teams)
- **Finalist** (2 teams)
- **Tournament winner** (1 team)

The system employs rigorous cross-validation (leave-one-out by World Cup edition) and probability calibration to provide accurate, reliable predictions for the 2026 tournament.

## Key Features

- **Comprehensive Feature Engineering**: 20+ engineered features including:
  - Recent performance metrics (goals, wins, losses over last 4 years)
  - FIFA rankings and points
  - Squad market value (log-scaled)
  - Squad age metrics (average and distance from prime age 27.3)
  - Historical World Cup performance
  - Geographic/continental indicators
  - Home advantage indicator

- **Regularized Logistic Ranking Models**: Fits separate L2-regularized models for each tournament stage with hyperparameter tuning

- **Robust Validation**: Leave-one-out cross-validation across complete World Cup editions ensures reliable out-of-sample performance estimates

- **Probability Calibration**: Temperature-scaled probability adjustments for each tournament stage to match expected distributions

## Project Structure

```
.
├── train.csv                              # Historical World Cup team data (training set)
├── test.csv                               # 2026 tournament teams (prediction set)
├── world_cup_analysis.py                  # Main analysis and prediction pipeline
├── build_dashboard.mjs                    # Node.js script to build Excel dashboard
├── main.py                                # Entry point
├── pyproject.toml                         # Python project configuration
└── outputs/
    ├── python-analysis/
    │   ├── world_cup_2026_predictions.csv       # Predicted probabilities for each team and stage
    │   ├── model_validation.csv                 # Cross-validation performance metrics
    │   ├── world_cup_2026_summary.txt           # Text summary of predictions and insights
    │   └── sports_analytics_dashboard.html      # Interactive HTML visualization dashboard
    └── world-cup-2026/
        └── World_Cup_2026_Sports_Analytics.xlsx # Excel workbook with detailed analysis
```

## Data Requirements

### Input Files

**train.csv** - Historical World Cup data with columns:
- Team and competition metadata (`team`, `version`, `continent`, `is_host`)
- Recent performance (`goals_scored_last_4y`, `goals_received_last_4y`, `wins_last_4y`, `losses_last_4y`, `draws_last_4y`)
- Squad information (`squad_total_market_value_eur`, `squad_avg_age`, `fifa_rank_pre_tournament`, `fifa_points_pre_tournament`)
- Historical World Cup achievements (`world_cup_titles_before`, `world_cup_participations_before`, `groups_passed_before`, `quarterfinals_before`, `semifinals_before`, `finals_before`)
- Target labels (`quarter_finalist`, `semi_finalist`, `finalist`, `winner`)

**test.csv** - 2026 tournament teams with same predictor columns as train.csv (no target labels)

## Usage

### Prerequisites

- Python 3.12+
- Dependencies: pandas, NumPy (optional: Node.js for Excel workbook generation)

### Running the Analysis

```bash
# Run with default CSV files and output directory
python world_cup_analysis.py

# Custom input/output paths
python world_cup_analysis.py --train path/to/train.csv --test path/to/test.csv --output-dir outputs/results
```

### Output Files

1. **world_cup_2026_predictions.csv**
   - Predicted probabilities for each of the 48 teams
   - Columns: team, quarter_finalist, semi_finalist, finalist, winner
   - Probabilities sum to expected number of teams at each stage

2. **model_validation.csv**
   - Cross-validation metrics for each stage model
   - Includes loss values and regularization coefficients tested

3. **world_cup_2026_summary.txt**
   - Human-readable summary of predictions
   - Top teams by win probability
   - Key insights and patterns

4. **sports_analytics_dashboard.html**
   - Interactive visualization of predictions
   - Charts and tables for exploring team probabilities

## Technical Details

### Model Architecture

For each tournament stage, the system:
1. Encodes teams using 20+ engineered features
2. Standardizes features using training set statistics
3. Trains L2-regularized logistic regression with candidates: 0.25, 0.5, 1.0, 2.0, 4.0, 8.0
4. Selects best regularization via cross-validation
5. Applies stage-specific temperature scaling (1.2 to 2.5) for probability calibration

### Dependencies

- **pandas**: Data manipulation and analysis
- **NumPy**: Numerical computations
- **Node.js** (optional): Excel workbook generation via build_dashboard.mjs

## Project Metadata

- **Version**: 0.1.0
- **Python**: >=3.12
- **License**: See project documentation

## Notes

- The analysis intentionally uses only pandas and NumPy for transparency and reproducibility
- All features are engineered using training set statistics only (preventing data leakage)
- Models are validated using complete World Cup editions, not individual matches
- Probabilities are calibrated to the specific 2026 tournament structure (48 teams, 8 quarter-finalists, etc.)

## Author

Created for sports analytics and machine learning prediction modeling.

"""
Generate synthetic student productivity dataset (demonstration data).

NOTE: This dataset contains realistic synthetic records generated for initial
development, testing, and demonstration purposes only. Replace `dataset.csv`
with real student survey data (matching `dataset_template.csv`) and re-run
`train_model.py` to retrain the model on real observations.
"""

import numpy as np
import pandas as pd

OUTPUT_FILE = "dataset.csv"
NUM_RECORDS = 500
RANDOM_SEED = 42


def generate_synthetic_data(num_records: int = NUM_RECORDS, seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Create a realistic synthetic dataset of daily student habits and productivity scores."""
    rng = np.random.default_rng(seed)

    # Generate realistic student daily habit features within valid input ranges
    sleep_hours = np.round(np.clip(rng.normal(loc=7.0, scale=1.5, size=num_records), 2.5, 12.0) * 2) / 2
    study_hours = np.round(np.clip(rng.normal(loc=4.5, scale=2.2, size=num_records), 0.0, 14.0) * 2) / 2
    mobile_usage = np.round(np.clip(rng.normal(loc=3.5, scale=1.8, size=num_records), 0.0, 12.0) * 2) / 2
    exercise_minutes = np.clip(np.round(rng.normal(loc=35, scale=25, size=num_records) / 5) * 5, 0, 180).astype(int)

    # Stress tends to rise slightly with poor sleep or heavy screen time, plus individual variation
    base_stress = 5.5 - 0.35 * (sleep_hours - 7.0) + 0.25 * (mobile_usage - 3.5) + rng.normal(0, 2.0, num_records)
    stress_level = np.clip(np.round(base_stress), 1, 10).astype(int)

    # Motivation varies across students and relates moderately to lower stress and regular exercise
    base_motivation = 6.2 - 0.25 * (stress_level - 5.0) + 0.015 * exercise_minutes + rng.normal(0, 2.0, num_records)
    motivation_level = np.clip(np.round(base_motivation), 1, 10).astype(int)

    # Compute realistic productivity score (0-100) with nonlinear effects + natural noise
    # Optimal sleep is around 7.5-8.5 hours; too little or excessive sleep lowers focus
    sleep_effect = 20.0 - 2.6 * np.abs(sleep_hours - 7.8) ** 1.3
    sleep_effect = np.clip(sleep_effect, -5.0, 20.0)

    # Productive study effect with diminishing returns past ~8 hours (fatigue)
    study_effect = 26.0 * (1.0 - np.exp(-0.32 * study_hours)) - np.maximum(0.0, study_hours - 9.0) * 1.5

    # Excessive mobile usage reduces focus and effective study quality
    mobile_penalty = 2.8 * mobile_usage + 0.25 * np.maximum(0.0, mobile_usage - 4.0) ** 2

    # Regular physical activity improves energy and cognitive clarity (diminishing returns past 60m)
    exercise_effect = 11.0 * np.minimum(exercise_minutes, 90) / 60.0

    # High stress reduces performance; high motivation boosts consistency
    stress_penalty = 2.3 * (stress_level - 1)
    motivation_effect = 2.6 * motivation_level

    # Natural human variation and unmeasured factors (noise)
    noise = rng.normal(loc=0.0, scale=4.5, size=num_records)

    raw_score = (
        28.0
        + sleep_effect
        + study_effect
        + exercise_effect
        + motivation_effect
        - mobile_penalty
        - stress_penalty
        + noise
    )
    productivity_score = np.round(np.clip(raw_score, 0.0, 100.0), 1)

    df = pd.DataFrame(
        {
            "sleep_hours": sleep_hours,
            "study_hours": study_hours,
            "mobile_usage": mobile_usage,
            "exercise_minutes": exercise_minutes,
            "stress_level": stress_level,
            "motivation_level": motivation_level,
            "productivity_score": productivity_score,
        }
    )
    return df


def main() -> None:
    df = generate_synthetic_data()
    df.to_csv(OUTPUT_FILE, index=False)
    print(f"Generated {len(df)} synthetic demonstration records in '{OUTPUT_FILE}'.")
    print("Note: This is synthetic demonstration data. Replace with real student survey data when available.")
    print(df.describe().round(2))


if __name__ == "__main__":
    main()

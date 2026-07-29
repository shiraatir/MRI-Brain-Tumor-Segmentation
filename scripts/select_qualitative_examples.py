# Authors:
# Shira Atir, ID: 209166701
# Roni Dvir, ID: 206628646

"""
Select objective qualitative examples from the final test results.

The script does not rerun either model and does not modify any
test-set decisions. It only reads the saved per-volume metrics.
"""

from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

COMPARISON_PATH = (
    PROJECT_ROOT
    / "results"
    / "tables"
    / "test_model_comparison_by_volume.csv"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "results"
    / "tables"
    / "qualitative_example_selection.csv"
)


def select_best_available_row(
    table: pd.DataFrame,
    score_column: str,
    ascending: bool,
    excluded_volume_ids: set[int],
) -> pd.Series:
    """Select the best remaining row according to one score."""

    available = table[
        ~table["volume_id"].isin(
            excluded_volume_ids
        )
    ]

    if available.empty:
        raise RuntimeError(
            "No unused test volumes remain."
        )

    return (
        available
        .sort_values(
            score_column,
            ascending=ascending,
        )
        .iloc[0]
    )


def create_selection_row(
    category: str,
    row: pd.Series,
    explanation: str,
) -> dict:
    """Convert one selected volume into an output row."""

    return {
        "category": category,
        "volume_id": int(row["volume_id"]),
        "baseline_dice": float(
            row["baseline_dice"]
        ),
        "unet_dice": float(
            row["unet_dice"]
        ),
        "baseline_iou": float(
            row["baseline_iou"]
        ),
        "unet_iou": float(
            row["unet_iou"]
        ),
        "dice_difference_unet_minus_baseline": float(
            row["dice_difference"]
        ),
        "selection_explanation": explanation,
    }


def main() -> None:
    if not COMPARISON_PATH.exists():
        raise FileNotFoundError(
            f"Comparison table not found: "
            f"{COMPARISON_PATH}"
        )

    table = pd.read_csv(
        COMPARISON_PATH
    )

    required_columns = {
        "volume_id",
        "baseline_dice",
        "baseline_iou",
        "unet_dice",
        "unet_iou",
    }

    missing_columns = (
        required_columns
        - set(table.columns)
    )

    if missing_columns:
        raise ValueError(
            "Missing required columns: "
            f"{sorted(missing_columns)}"
        )

    table = table.copy()

    # High only when both methods achieve relatively high Dice.
    table["both_well_score"] = table[
        ["baseline_dice", "unet_dice"]
    ].min(axis=1)

    # Low only when even the better method performs poorly.
    table["both_poor_score"] = table[
        ["baseline_dice", "unet_dice"]
    ].max(axis=1)

    table["dice_difference"] = (
        table["unet_dice"]
        - table["baseline_dice"]
    )

    selected_rows = []
    used_volume_ids: set[int] = set()

    # 1. Best available case for both methods.
    both_well = select_best_available_row(
        table=table,
        score_column="both_well_score",
        ascending=False,
        excluded_volume_ids=used_volume_ids,
    )

    used_volume_ids.add(
        int(both_well["volume_id"])
    )

    selected_rows.append(
        create_selection_row(
            category="both_models_performed_well",
            row=both_well,
            explanation=(
                "Highest minimum Dice across the "
                "two methods."
            ),
        )
    )

    # 2. Worst available case for both methods.
    both_poor = select_best_available_row(
        table=table,
        score_column="both_poor_score",
        ascending=True,
        excluded_volume_ids=used_volume_ids,
    )

    used_volume_ids.add(
        int(both_poor["volume_id"])
    )

    selected_rows.append(
        create_selection_row(
            category="both_models_performed_poorly",
            row=both_poor,
            explanation=(
                "Lowest maximum Dice across the "
                "two methods."
            ),
        )
    )

    # 3. Largest U-Net improvement over the baseline.
    unet_better = select_best_available_row(
        table=table,
        score_column="dice_difference",
        ascending=False,
        excluded_volume_ids=used_volume_ids,
    )

    used_volume_ids.add(
        int(unet_better["volume_id"])
    )

    selected_rows.append(
        create_selection_row(
            category="unet_good_baseline_poor",
            row=unet_better,
            explanation=(
                "Largest positive Dice improvement "
                "of U-Net over the baseline."
            ),
        )
    )

    # 4. Search for a genuine baseline-better case.
    baseline_better_candidates = table[
        (
            table["dice_difference"] < 0
        )
        & (
            ~table["volume_id"].isin(
                used_volume_ids
            )
        )
    ]

    if not baseline_better_candidates.empty:
        baseline_better = (
            baseline_better_candidates
            .sort_values(
                "dice_difference",
                ascending=True,
            )
            .iloc[0]
        )

        category = (
            "baseline_good_unet_poor"
        )

        explanation = (
            "Largest Dice advantage of the "
            "baseline over U-Net."
        )

        genuine_baseline_better_case = True

    else:
        baseline_better = (
            table[
                ~table["volume_id"].isin(
                    used_volume_ids
                )
            ]
            .sort_values(
                "dice_difference",
                ascending=True,
            )
            .iloc[0]
        )

        category = (
            "closest_case_to_baseline_advantage"
        )

        explanation = (
            "No test volume had a higher baseline "
            "Dice than U-Net. This is the remaining "
            "volume with the smallest U-Net advantage."
        )

        genuine_baseline_better_case = False

    selected_rows.append(
        create_selection_row(
            category=category,
            row=baseline_better,
            explanation=explanation,
        )
    )

    selection_table = pd.DataFrame(
        selected_rows
    )

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    selection_table.to_csv(
        OUTPUT_PATH,
        index=False,
    )

    print("Selected qualitative examples")
    print("=============================")
    print(
        selection_table.to_string(
            index=False,
            float_format=lambda value: (
                f"{value:.4f}"
            ),
        )
    )

    print()
    print(
        "Genuine baseline-better case:",
        genuine_baseline_better_case,
    )

    print()
    print("Saved:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
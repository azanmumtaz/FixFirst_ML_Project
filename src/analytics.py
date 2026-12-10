import pandas as pd


def build_review_level_summary(
    predictions: pd.DataFrame,
    review_key: str = "_review_row",
) -> pd.DataFrame:
    """Aggregate aspect mentions by unique input review row.

    A review is counted once per aspect, regardless of how many clauses
    mention that aspect. A review is considered negative/complaint-related
    for an aspect if any of its clauses has negative or conflict sentiment.
    """
    columns = [
        "category",
        "total_mentions",
        "negative_mentions",
        "negative_rate",
    ]
    if predictions.empty:
        return pd.DataFrame(columns=columns)

    required = {review_key, "category", "sentiment"}
    missing = required.difference(predictions.columns)
    if missing:
        raise ValueError(
            f"Missing required prediction columns: {sorted(missing)}"
        )

    review_mentions = predictions[[review_key, "category"]].drop_duplicates()
    negative_mentions = (
        predictions[
            predictions["sentiment"].isin(["negative", "conflict"])
        ][[review_key, "category"]]
        .drop_duplicates()
    )

    total_counts = (
        review_mentions.groupby("category").size().rename("total_mentions")
    )
    negative_counts = (
        negative_mentions.groupby("category").size().rename("negative_mentions")
    )

    summary = (
        total_counts.to_frame()
        .join(negative_counts, how="left")
        .fillna({"negative_mentions": 0})
        .reset_index()
    )
    summary["negative_mentions"] = summary["negative_mentions"].astype(int)
    summary["negative_rate"] = (
        summary["negative_mentions"] / summary["total_mentions"]
    )

    return summary.sort_values(
        ["negative_mentions", "total_mentions"],
        ascending=[False, False],
    ).reset_index(drop=True)

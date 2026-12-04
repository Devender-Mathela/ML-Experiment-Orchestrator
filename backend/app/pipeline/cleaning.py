"""Step 3-4: text cleaning (pandas + rapidfuzz) and duplicates."""
import pandas as pd
from rapidfuzz import fuzz, process

# Text columns with at most this many distinct values are treated as "category-like"
MAX_UNIQUE_FOR_TEXT_CHECK = 50


def find_text_column(df: pd.DataFrame, target: str | None, hint: str = "city") -> str | None:
    """Pick the primary text column to fuzzy-match (prefers a column named like `hint`)."""
    for c in df.columns:
        if c != target and hint in c.lower() and not pd.api.types.is_numeric_dtype(df[c]):
            return c
    return None


def find_text_columns(
    df: pd.DataFrame,
    target: str | None = None,
    max_unique: int = MAX_UNIQUE_FOR_TEXT_CHECK,
) -> list[str]:
    """Return all low-cardinality non-numeric feature columns suitable for canonical cleaning."""
    cols: list[str] = []
    for c in df.columns:
        if c != target and not pd.api.types.is_numeric_dtype(df[c]):
            if df[c].nunique(dropna=True) <= max_unique:
                cols.append(c)
    return cols


def basic_clean(s: pd.Series) -> pd.Series:
    return s.astype("string").str.strip().str.lower()


def suggest_canonical(s: pd.Series, threshold: int = 80) -> list[str]:
    """Propose a canonical list: most frequent spellings first; rare typos near an existing entry are skipped."""
    counts = basic_clean(s).dropna().value_counts()
    canonical: list[str] = []
    for value in counts.index:
        if not canonical or process.extractOne(value, canonical, scorer=fuzz.ratio)[1] < threshold:
            canonical.append(value)
    return canonical


def map_to_canonical(s: pd.Series, canonical: list[str], threshold: int = 80) -> pd.Series:
    """Fix typos: each value becomes the closest canonical name (or stays as is if nothing is close)."""
    cleaned = basic_clean(s)

    def fix(v):
        if pd.isna(v) or not canonical:
            return v
        hit = process.extractOne(v, canonical, scorer=fuzz.ratio)
        return hit[0] if hit and hit[1] >= threshold else v

    return cleaned.map(fix)


def preview_canonical_changes(s: pd.Series, canonical: list[str], threshold: int = 80) -> list[dict]:
    """Preview which raw non-null values will change under canonical mapping, without mutating data."""
    raw = s.dropna().astype(str)
    mapped = map_to_canonical(raw, canonical, threshold=threshold)
    changes: list[dict] = []
    pairs = pd.DataFrame({"raw": raw.values, "cleaned": mapped.astype(str).values})
    changed = pairs[pairs["raw"] != pairs["cleaned"]]
    for (r_val, c_val), count in changed.value_counts().items():
        changes.append({"raw": r_val, "cleaned": c_val, "count": int(count)})
    return changes


def drop_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    return df.drop_duplicates().reset_index(drop=True)

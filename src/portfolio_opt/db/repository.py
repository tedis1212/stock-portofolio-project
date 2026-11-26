"""All reads and writes against the database (the "repository" pattern).

Rest of the code never writes SQL; it calls these functions. That keeps SQL in
one place and makes the pipeline testable against an in-memory SQLite DB.

``UPSERT_PRICES_SQL`` is a complete, worked example. Write the other SQL
statements yourself following the same pattern (``INSERT ... ON CONFLICT``).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date, datetime

import pandas as pd
from sqlalchemy import Date, DateTime, Engine, bindparam, text

# --------------------------------------------------------------------------- #
# Worked example: an idempotent upsert. Works on Postgres and SQLite >= 3.24.
# Re-running the same day's ingest updates rows instead of duplicating them.
# ":name" placeholders are bound parameters (never build SQL with f-strings:
# that is how SQL injection happens).
# --------------------------------------------------------------------------- #
UPSERT_PRICES_SQL = """
INSERT INTO prices (date, ticker, open, high, low, close, adj_close, volume)
VALUES (:date, :ticker, :open, :high, :low, :close, :adj_close, :volume)
ON CONFLICT (date, ticker) DO UPDATE SET
    open      = excluded.open,
    high      = excluded.high,
    low       = excluded.low,
    close     = excluded.close,
    adj_close = excluded.adj_close,
    volume    = excluded.volume
"""

PRICE_COLUMNS = ["date", "ticker", "open", "high", "low", "close", "adj_close", "volume"]
_PRICE_FLOAT_COLUMNS = ["open", "high", "low", "close", "adj_close"]
# Columns load_prices may pivot (the name is interpolated into SQL, so it is whitelisted).
_PIVOTABLE_COLUMNS = frozenset(PRICE_COLUMNS) - {"date", "ticker"}

UPSERT_WEIGHTS_SQL = """
INSERT INTO portfolio_weights (as_of_date, ticker, strategy, weight, run_id)
VALUES (:as_of_date, :ticker, :strategy, :weight, :run_id)
ON CONFLICT (as_of_date, ticker, strategy) DO UPDATE SET
    weight = excluded.weight,
    run_id = excluded.run_id
"""

WEIGHT_SUM_TOLERANCE = 1e-6

_MODEL_RUN_COLUMNS = [
    "run_id",
    "as_of_date",
    "model_name",
    "git_sha",
    "params_json",
    "train_start",
    "train_end",
    "n_train_rows",
    "cv_metrics_json",
]

UPSERT_PREDICTIONS_SQL = """
INSERT INTO predictions (as_of_date, target_date, ticker, model_name, predicted_return, run_id)
VALUES (:as_of_date, :target_date, :ticker, :model_name, :predicted_return, :run_id)
ON CONFLICT (as_of_date, ticker, model_name) DO UPDATE SET
    target_date      = excluded.target_date,
    predicted_return = excluded.predicted_return,
    run_id           = excluded.run_id
"""

PREDICTION_COLUMNS = [
    "as_of_date",
    "target_date",
    "ticker",
    "model_name",
    "predicted_return",
    "run_id",
]


def _to_date(value: object) -> date:
    """Normalise a date-like value (str, datetime, Timestamp, date) to ``datetime.date``."""
    return pd.Timestamp(value).date()


def _optional_float(value: object) -> float | None:
    return None if pd.isna(value) else float(value)


def _optional_int(value: object) -> int | None:
    return None if pd.isna(value) else int(value)


@dataclass(frozen=True)
class ModelRun:
    """Metadata for one trained model = one row in ``model_runs``."""

    run_id: str
    as_of_date: date
    model_name: str
    git_sha: str | None
    params_json: str
    train_start: date
    train_end: date
    n_train_rows: int
    cv_metrics_json: str | None = None
    created_at: datetime | None = None


def upsert_prices(engine: Engine, prices: pd.DataFrame) -> int:
    """Insert or update daily prices.

    Args:
        engine: Database engine.
        prices: LONG-format DataFrame with exactly ``PRICE_COLUMNS``
            (one row per date x ticker), as returned by ``data.ingest.fetch_prices``.

    Returns:
        Number of rows sent to the database.

    Notes:
        - Values are cast to plain Python ``float``/``int``/``date`` (numpy types
          sometimes confuse DB drivers) and NaN becomes NULL.
        - Passing a list of dicts to ``execute`` = executemany, all in one transaction.
    """
    if prices.empty:
        return 0

    missing = set(PRICE_COLUMNS) - set(prices.columns)
    if missing:
        raise ValueError(f"prices is missing columns: {sorted(missing)}")

    records = [
        {
            "date": _to_date(row.date),
            "ticker": str(row.ticker),
            **{col: _optional_float(getattr(row, col)) for col in _PRICE_FLOAT_COLUMNS},
            "volume": _optional_int(row.volume),
        }
        for row in prices[PRICE_COLUMNS].itertuples(index=False)
    ]

    statement = text(UPSERT_PRICES_SQL).bindparams(bindparam("date", type_=Date))
    with engine.begin() as conn:
        conn.execute(statement, records)
    return len(records)


def get_last_price_date(engine: Engine, ticker: str | None = None) -> date | None:
    """Return the most recent date stored in ``prices`` (optionally for one ticker).

    Args:
        engine: Database engine.
        ticker: If given, restrict to this ticker.

    Returns:
        The max date, or ``None`` if the table (or ticker) has no rows yet.
        (Postgres returns a ``date``, SQLite a string; both are normalised to ``date``.)
    """
    sql = "SELECT MAX(date) FROM prices"
    params: dict[str, str] = {}
    if ticker is not None:
        sql += " WHERE ticker = :ticker"
        params["ticker"] = ticker

    with engine.connect() as conn:
        value = conn.execute(text(sql), params).scalar()
    return None if value is None else _to_date(value)


def load_prices(
    engine: Engine,
    tickers: list[str] | None = None,
    start: date | None = None,
    column: str = "adj_close",
) -> pd.DataFrame:
    """Load prices as a WIDE DataFrame: index = date, columns = tickers.

    Args:
        engine: Database engine.
        tickers: Tickers to load (``None`` = all).
        start: Earliest date to load (``None`` = all history).
        column: Which price column to pivot (``adj_close`` by default).

    Returns:
        DataFrame indexed by a sorted ``DatetimeIndex`` named ``date``, one column
        per ticker, values = ``column``.

    Raises:
        ValueError: If ``column`` is not a numeric price column. It is interpolated
            into the SQL, so it is whitelisted rather than trusted.

    Notes:
        - No forward-filling here: missing values are a data-quality signal
          handled in features/ (and validate.py).
    """
    if column not in _PIVOTABLE_COLUMNS:
        raise ValueError(f"column must be one of {sorted(_PIVOTABLE_COLUMNS)}, got {column!r}")

    sql = f"SELECT date, ticker, {column} AS value FROM prices"
    conditions: list[str] = []
    params: dict[str, object] = {}
    binds = []
    if tickers is not None:
        conditions.append("ticker IN :tickers")
        params["tickers"] = list(tickers)
        binds.append(bindparam("tickers", expanding=True))
    if start is not None:
        conditions.append("date >= :start")
        params["start"] = _to_date(start)
        binds.append(bindparam("start", type_=Date))
    if conditions:
        sql += " WHERE " + " AND ".join(conditions)
    sql += " ORDER BY date, ticker"

    with engine.connect() as conn:
        long = pd.read_sql(text(sql).bindparams(*binds), conn, params=params)

    wide = long.pivot(index="date", columns="ticker", values="value")
    # SQLite returns strings (-> "us") and Postgres date objects (-> "s"): pin one unit
    # so both databases yield identical frames (pandas 3's default resolution is "us").
    wide.index = pd.DatetimeIndex(pd.to_datetime(wide.index), name="date").as_unit("us")
    wide.columns.name = "ticker"
    return wide.sort_index().astype(float)


def save_model_run(engine: Engine, run: ModelRun) -> None:
    """Insert one row into ``model_runs``.

    Args:
        engine: Database engine.
        run: Metadata of the trained model.

    Steps:
        1. Write an ``INSERT INTO model_runs (...) VALUES (:run_id, ...)`` statement.
        2. Execute it with ``dataclasses.asdict(run)`` as parameters (drop
           ``created_at`` if None so the column DEFAULT applies).

    Pitfalls:
        - ``run_id`` is a fresh ``uuid.uuid4().hex`` each run, so a plain INSERT
          (not an upsert) is correct here.
    """
    params = asdict(run)
    params["as_of_date"] = _to_date(run.as_of_date)
    params["train_start"] = _to_date(run.train_start)
    params["train_end"] = _to_date(run.train_end)
    params["n_train_rows"] = int(run.n_train_rows)
    columns = list(_MODEL_RUN_COLUMNS)
    binds = [bindparam(c, type_=Date) for c in ("as_of_date", "train_start", "train_end")]
    if run.created_at is None:
        params.pop("created_at")  # let the column DEFAULT apply
    else:
        columns.append("created_at")
        binds.append(bindparam("created_at", type_=DateTime))

    sql = (
        f"INSERT INTO model_runs ({', '.join(columns)}) "
        f"VALUES ({', '.join(':' + c for c in columns)})"
    )
    with engine.begin() as conn:
        conn.execute(text(sql).bindparams(*binds), params)


def save_predictions(engine: Engine, predictions: pd.DataFrame) -> int:
    """Upsert forecasts into ``predictions``.

    Args:
        engine: Database engine.
        predictions: Long DataFrame with columns ``as_of_date, target_date,
            ticker, model_name, predicted_return, run_id``.

    Returns:
        Number of rows written.

    Steps:
        1. Write an upsert like ``UPSERT_PRICES_SQL`` with conflict target
           ``(as_of_date, ticker, model_name)`` updating ``predicted_return``,
           ``target_date`` and ``run_id``.
        2. Convert to records (dates as ``date`` objects, floats as ``float``) and
           executemany inside ``engine.begin()``.
    """
    if predictions.empty:
        return 0

    missing = set(PREDICTION_COLUMNS) - set(predictions.columns)
    if missing:
        raise ValueError(f"predictions is missing columns: {sorted(missing)}")
    if predictions["predicted_return"].isna().any():
        raise ValueError("predictions contain NaN predicted_return values")

    records = [
        {
            "as_of_date": _to_date(row.as_of_date),
            "target_date": _to_date(row.target_date),
            "ticker": str(row.ticker),
            "model_name": str(row.model_name),
            "predicted_return": float(row.predicted_return),
            "run_id": None if pd.isna(row.run_id) else str(row.run_id),
        }
        for row in predictions[PREDICTION_COLUMNS].itertuples(index=False)
    ]
    statement = text(UPSERT_PREDICTIONS_SQL).bindparams(
        bindparam("as_of_date", type_=Date), bindparam("target_date", type_=Date)
    )
    with engine.begin() as conn:
        conn.execute(statement, records)
    return len(records)


def save_weights(
    engine: Engine,
    weights: pd.Series,
    as_of_date: date,
    strategy: str,
    run_id: str | None,
) -> int:
    """Upsert portfolio weights for one strategy and day.

    Args:
        engine: Database engine.
        weights: Series indexed by ticker, values sum to 1.
        as_of_date: Market date the weights are for.
        strategy: e.g. ``"mean_variance"`` or ``"equal_weight"``.
        run_id: ``model_runs.run_id`` of the model that produced the forecast
            (``None`` for strategies that use no model, like equal weight).

    Returns:
        Number of rows written.

    Raises:
        ValueError: If any weight is missing or the weights do not sum to 1. An
            invalid portfolio is never stored. (A ``ValueError`` rather than an
            ``assert``, because ``python -O`` strips asserts.)
    """
    if weights.empty or weights.isna().any():
        raise ValueError(f"weights for {strategy!r} are empty or contain NaN")
    total = float(weights.sum())
    if abs(total - 1.0) > WEIGHT_SUM_TOLERANCE:
        raise ValueError(f"weights for {strategy!r} sum to {total:.8f}, expected 1")

    day = _to_date(as_of_date)
    records = [
        {
            "as_of_date": day,
            "ticker": str(ticker),
            "strategy": strategy,
            "weight": float(weight),
            "run_id": run_id,
        }
        for ticker, weight in weights.items()
    ]
    statement = text(UPSERT_WEIGHTS_SQL).bindparams(bindparam("as_of_date", type_=Date))
    with engine.begin() as conn:
        conn.execute(statement, records)
    return len(records)

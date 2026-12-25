"""Detecta reclamaciones que ninguna de las cinco normas resuelve, para escalarlas.

Hay pocos casos etiquetados, así que se aprende de una señal indirecta: el motivo y el submotivo
que eligió cada consumidor. Unos casi nunca tienen norma aplicable (le cerraron la cuenta) y otros
casi siempre (un cargo no autorizado). Los dudosos no se usan. Al predecir solo hace falta el texto.
"""

from pathlib import Path

import joblib
import numpy as np
import polars as pl

from complaints_copilot import baseline, embeddings
from complaints_copilot.data import PROCESSED

MODEL_PATH = Path("models/coverage.joblib")
ALPHA = 0.1
# Elegido con los casos de desarrollo: detecta la mayoría de los casos sin norma con pocos avisos
# de más. Es bajo porque es peor citar una norma que no corresponde que escalar de más.
THRESHOLD = 0.25

CARD, CHECKING, PREPAID = "Credit card", "Checking or savings account", "Prepaid card"
TRANSFER = "Money transfer, virtual currency, or money service"
LOAN = "Payday loan, title loan, personal loan, or advance loan"
STUDENT, VEHICLE, MORTGAGE = "Student loan", "Vehicle loan or lease", "Mortgage"

# Reglas (producto, comienzo del motivo, comienzo del submotivo); "" vale para cualquiera.
Rule = tuple[str, str, str]
WITHOUT_LAW: list[Rule] = [
    (CHECKING, "Closing an account", ""),
    (CHECKING, "Opening an account", "Unable to open"),
    (CHECKING, "Opening an account", "Didn't receive terms"),
    (CHECKING, "Managing an account", "Cashing a check"),
    (CHECKING, "Managing an account", "Problem accessing"),
    (CARD, "Closing your account", ""),
    (CARD, "Other features", "Problem with rewards"),
    (CARD, "Other features", "Problem with customer"),
    (CARD, "Advertising", "Didn't receive"),
    (CARD, "Trouble using your card", "Can't use card"),
    (CARD, "Getting a credit card", "Delay"),
    (TRANSFER, "Trouble accessing funds", ""),
    (TRANSFER, "Managing, opening", ""),
    (TRANSFER, "Problem with customer", ""),
    (TRANSFER, "Confusing or misleading", ""),
    (STUDENT, "Dealing with your lender", ""),
    (STUDENT, "Struggling", ""),
    (VEHICLE, "Repossession", ""),
    (VEHICLE, "Struggling", ""),
    (VEHICLE, "Problems at the end", "Unable to receive"),
    (VEHICLE, "Managing the loan", "Problem with additional"),
    (LOAN, "Struggling", ""),
    (LOAN, "Problem with additional", ""),
    (PREPAID, "Trouble using the card", ""),
    (PREPAID, "Problem getting a card", ""),
    ("Debt or credit management", "", ""),
]
WITH_LAW: list[Rule] = [
    ("Debt collection", "", ""),
    ("Credit reporting or other personal consumer reports", "", ""),
    ("", "Incorrect information on your report", ""),
    ("", "Problem with a company's investigation", ""),
    ("", "Improper use of your report", ""),
    (CARD, "Problem with a purchase", ""),
    (CARD, "Fees or interest", ""),
    (CARD, "Problem when making", ""),
    (CARD, "Getting a credit card", "Card opened without"),
    (CARD, "Getting a credit card", "Application denied"),
    (CHECKING, "Problem with a lender", "Transaction was not"),
    (CHECKING, "Problem with a lender", "Can't stop"),
    (CHECKING, "Managing an account", "Problem using a debit"),
    (CHECKING, "Opening an account", "Account opened without"),
    (TRANSFER, "Fraud or scam", ""),
    (TRANSFER, "Unauthorized", ""),
    (TRANSFER, "Money was not available", ""),
    (MORTGAGE, "Trouble during payment", ""),
    (MORTGAGE, "Struggling", ""),
    (MORTGAGE, "Closing on", ""),
    (PREPAID, "Problem with a purchase", ""),
    (PREPAID, "Unexpected", ""),
    (LOAN, "Can't stop", ""),
    (LOAN, "Confusing", ""),
    (LOAN, "Charged fees", ""),
]


def matches(rules: list[Rule]) -> pl.Expr:
    return pl.any_horizontal(
        (pl.col("product") == product if product else pl.lit(True))
        & pl.col("issue").fill_null("").str.starts_with(issue)
        & pl.col("sub_issue").fill_null("").str.starts_with(sub_issue)
        for product, issue, sub_issue in rules
    )


def weak_labels(df: pl.DataFrame) -> pl.Series:
    """Verdadero si el motivo no suele tener norma, falso si suele tenerla y nulo si es dudoso."""
    return df.select(
        pl.when(matches(WITHOUT_LAW)).then(True).when(matches(WITH_LAW)).then(False)
        .alias("without_law")
    ).to_series()


def without_law_probability(model, vectors: np.ndarray) -> np.ndarray:
    return model.predict_proba(vectors)[:, list(model.classes_).index(True)]


def main() -> None:
    train = pl.read_parquet(PROCESSED).filter(pl.col("split") == "train")
    labels = weak_labels(train)
    used = labels.is_not_null().to_numpy()
    y = labels.drop_nulls().to_numpy().astype(bool)
    model = baseline.fit(ALPHA, embeddings.load_split(train, "train")[used], y)
    if model.n_iter_.max() >= model.max_iter:
        raise ValueError("El entrenamiento no converge")
    joblib.dump(model, MODEL_PATH)
    print(f"Sin norma: {y.sum():,} | con norma: {(~y).sum():,} | dudosas: {(~used).sum():,}")


if __name__ == "__main__":
    main()

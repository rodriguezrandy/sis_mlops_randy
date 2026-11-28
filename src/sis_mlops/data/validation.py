"""Reglas de calidad sobre el agregado mensual, con reporte JSON."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from sis_mlops.exceptions import DataValidationError
from sis_mlops.logging_config import get_logger
from sis_mlops.settings import AppConfig

logger = get_logger(__name__)


@dataclass
class CheckResult:
    name: str
    passed: bool
    severity: str  # "error" | "warning"
    detail: dict[str, Any] = field(default_factory=dict)


@dataclass
class ValidationReport:
    checks: list[CheckResult]
    n_rows: int
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    @property
    def passed(self) -> bool:
        return all(c.passed for c in self.checks if c.severity == "error")

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "n_rows": self.n_rows,
            "created_at": self.created_at,
            "checks": [asdict(c) for c in self.checks],
        }

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")


def _periods(df: pd.DataFrame) -> pd.Series:
    year = pd.to_numeric(df["ano"], errors="coerce")
    month = pd.to_numeric(df["mes"], errors="coerce")
    valid = year.notna() & month.between(1, 12)
    return pd.to_datetime(
        {"year": year[valid].astype(int), "month": month[valid].astype(int), "day": 1}
    )


def validate(df: pd.DataFrame, config: AppConfig) -> ValidationReport:
    target = config.data.target
    required = list(dict.fromkeys([*config.data.group_columns, target]))
    checks: list[CheckResult] = []

    missing = [c for c in required if c not in df.columns]
    checks.append(CheckResult("required_columns", not missing, "error", {"missing": missing}))
    if missing:
        return ValidationReport(checks, len(df))

    checks.append(CheckResult("not_empty", len(df) > 0, "error", {"rows": len(df)}))

    null_ratio = {c: round(float(df[c].isna().mean()), 6) for c in required}
    worst = max(null_ratio.values()) if null_ratio else 0.0
    checks.append(
        CheckResult(
            "null_ratio",
            worst <= config.validation.max_null_ratio,
            "error",
            {"max_allowed": config.validation.max_null_ratio, "by_column": null_ratio},
        )
    )

    numeric = pd.to_numeric(df[target], errors="coerce")
    invalid_src = int(df.get("n_objetivo_invalido", pd.Series(dtype=float)).sum())
    checks.append(
        CheckResult(
            "target_numeric",
            bool(numeric.notna().all()),
            "error",
            {"non_numeric_rows": int(numeric.isna().sum()), "invalid_source_values": invalid_src},
        )
    )
    checks.append(
        CheckResult("target_non_negative", bool((numeric.dropna() >= 0).all()), "error",
                    {"negative_rows": int((numeric < 0).sum())})
    )

    dup = int(df.duplicated(subset=config.data.group_columns).sum())
    checks.append(CheckResult("no_duplicates", dup == 0, "error", {"duplicated_keys": dup}))

    niveles = sorted(df["nivel_eess"].dropna().astype(str).str.strip().unique().tolist())
    unknown = [n for n in niveles if n not in config.data.valid_niveles]
    checks.append(
        CheckResult("nivel_eess_domain", not unknown, "warning", {"values": niveles, "unknown": unknown})
    )

    periods = _periods(df)
    if periods.empty:
        checks.append(CheckResult("temporal_coverage", False, "error", {"reason": "sin periodos"}))
    else:
        unique = pd.DatetimeIndex(periods.unique()).sort_values()
        expected = pd.date_range(unique.min(), unique.max(), freq="MS")
        gaps = [d.strftime("%Y-%m") for d in expected.difference(unique)]
        checks.append(
            CheckResult(
                "temporal_coverage",
                len(unique) >= config.validation.min_periods,
                "error",
                {
                    "start": unique.min().strftime("%Y-%m"),
                    "end": unique.max().strftime("%Y-%m"),
                    "n_periods": len(unique),
                    "min_required": config.validation.min_periods,
                },
            )
        )
        checks.append(CheckResult("temporal_continuity", not gaps, "warning", {"missing_months": gaps}))

    report = ValidationReport(checks, len(df))
    for c in checks:
        log = logger.info if c.passed else (logger.error if c.severity == "error" else logger.warning)
        log("  [%s] %s", "OK" if c.passed else c.severity.upper(), c.name)
    return report


def validate_or_raise(df: pd.DataFrame, config: AppConfig, report_path: Path) -> ValidationReport:
    report = validate(df, config)
    report.save(report_path)
    logger.info("Reporte de validación: %s", report_path)
    if not report.passed and config.validation.fail_on_error:
        failed = [c.name for c in report.checks if not c.passed and c.severity == "error"]
        raise DataValidationError(f"Validación fallida: {failed}. Ver {report_path}")
    return report

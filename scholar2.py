"""
feature_validation.py
Validates request features against the schema saved by train_model.py.
Run second: python src/feature_validation.py
"""

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List


class FeatureValidationError(Exception):
    def __init__(self, errors: List[Dict[str, str]]):
        self.errors = errors
        super().__init__(json.dumps(errors, indent=2))


@dataclass
class ValidationResult:
    is_valid: bool
    cleaned_features: Dict[str, Any] = field(default_factory=dict)
    errors: List[Dict[str, str]] = field(default_factory=list)


class FeatureValidator:
    def __init__(self, schema_path: str):
        with open(schema_path) as f:
            metadata = json.load(f)
        self.feature_order: List[str] = metadata["feature_order"]
        self.schema: Dict[str, Dict[str, Any]] = metadata["feature_schema"]

    def _check_type(self, name: str, value: Any, expected: str) -> Any:
        try:
            if expected == "int":
                return int(value)
            if expected == "float":
                return float(value)
            return value
        except (TypeError, ValueError):
            raise ValueError(f"cannot cast to {expected}")

    def validate(self, payload: Dict[str, Any]) -> ValidationResult:
        errors: List[Dict[str, str]] = []
        cleaned: Dict[str, Any] = {}

        for name in self.feature_order:
            if name not in payload:
                errors.append({"field": name, "error": "missing required feature"})

        extra = set(payload.keys()) - set(self.feature_order)
        for name in extra:
            errors.append({"field": name, "error": "unexpected field not in schema"})

        for name in self.feature_order:
            if name not in payload:
                continue
            value = payload[name]
            rule = self.schema[name]

            if value is None:
                errors.append({"field": name, "error": "null value not allowed"})
                continue

            try:
                value = self._check_type(name, value, rule["dtype"])
            except ValueError as e:
                errors.append({"field": name, "error": str(e)})
                continue

            if not (rule["min"] <= value <= rule["max"]):
                errors.append({
                    "field": name,
                    "error": f"value {value} out of range [{rule['min']}, {rule['max']}]",
                })
                continue

            cleaned[name] = value

        return ValidationResult(
            is_valid=len(errors) == 0,
            cleaned_features=cleaned,
            errors=errors,
        )

    def validate_or_raise(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        result = self.validate(payload)
        if not result.is_valid:
            raise FeatureValidationError(result.errors)
        return result.cleaned_features


if __name__ == "__main__":
    validator = FeatureValidator("model/metadata_1.0.0.json")

    good = {
        "income": 75000,
        "age": 34,
        "credit_score": 710,
        "loan_amount": 20000,
        "employment_years": 5,
    }
    bad = {
        "income": 75000,
        "age": 200,
        "credit_score": "N/A",
        "loan_amount": 20000,
        "zip_code": "90210",
    }

    print("--- Valid payload ---")
    print(validator.validate(good))

    print("\n--- Invalid payload ---")
    result = validator.validate(bad)
    print(f"is_valid: {result.is_valid}")
    for err in result.errors:
        print(f"  - {err['field']}: {err['error']}")
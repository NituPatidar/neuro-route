"""Safe deterministic Python calculation tool (AST-based, no arbitrary code execution)."""

from __future__ import annotations

import ast
import json
import math
import operator
import re
import time
from typing import Any

from backend.components.base import ComponentCapabilities, ComponentResult, ComputationalComponent
from backend.core.classifier import FINANCIAL_DURATION, FINANCIAL_PRINCIPAL, FINANCIAL_RATE, arithmetic_matches, calculation_text

_NUM = r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
_PERCENT_OF = re.compile(rf"({_NUM})\s*(?:%|percent(?:age)?\b)\s+of\s+({_NUM})", re.I)
_PERCENT_CHANGE = re.compile(rf"\bpercentage\s+(increase|decrease)\s+from\s+({_NUM})\s+to\s+({_NUM})", re.I)
_LIST_OPERATION = re.compile(r"\b(average|mean|sum|total)\s+of\s+", re.I)
_LIST_VALUES = re.compile(r"[+-]?\d+(?:\.\d+)?(?:\s*(?:,\s*(?:and\s+)?|\band\s+)[+-]?\d+(?:\.\d+)?)+", re.I)
_WORD_OPERATORS = {"plus": "+", "minus": "-", "times": "*", "divided by": "/"}


class CalculationInputError(ValueError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def _parse_number(value: str) -> float:
    return _ensure_finite(float(value.replace(",", "")))


def _normalize_expression(expression: str) -> str:
    cleaned = expression.strip().translate(_UNICODE_OP_TRANSLATION).replace("^", "**")
    cleaned = re.sub(r"(?<=\d)\s+(plus|minus|times|divided\s+by)\s+(?=[+-]?\d)",
                     lambda match: _WORD_OPERATORS[" ".join(match[1].lower().split())], cleaned, flags=re.I)
    # Commas within function calls are argument separators. Grouped literals
    # are accepted outside call parentheses, including ordinary math grouping.
    scopes: list[bool] = []
    pieces: list[str] = []
    for token in re.finditer(r"(?<!\d)\d{1,3}(?:,\d{3})+(?!\d)|[()]|[^()]", cleaned):
        part = token[0]
        if part == "(":
            scopes.append(bool((scopes and scopes[-1]) or re.search(r"[A-Za-z_]\w*\s*$", cleaned[:token.start()])))
        elif part == ")" and scopes:
            scopes.pop()
        elif "," in part and len(part) > 1 and not (scopes and scopes[-1]):
            part = part.replace(",", "")
        pieces.append(part)
    return "".join(pieces)


def _bounded_power(base: float, exponent: float) -> float:
    if abs(exponent) > 1000:
        raise ValueError("Exponent magnitude exceeds safe limit (1000).")
    return float(pow(base, exponent))


def render_calculation_working(metadata: dict[str, Any]) -> str | None:
    """Render only operations and values already checked at the evidence boundary."""
    kind = metadata.get("kind")
    value = metadata.get("numeric_result")
    if kind == "compound_interest":
        return (
            "Formula: A = P × (1 + r/n)^(n × t); interest = A − P.\n"
            f"Substitution: A = {metadata['formula']} = {metadata['total_amount']:,.2f}.\n"
            f"Interest: {metadata['total_amount']:,.2f} − {metadata['principal']:,.2f} = {metadata['interest']:,.2f}."
        )
    if kind == "simple_interest":
        return (
            "Formula: interest = P × r × t; total = P + interest.\n"
            f"Substitution: interest = {metadata['formula']} = {metadata['interest']:,.2f}.\n"
            f"Total: {metadata['principal']:,.2f} + ({metadata['interest']:,.2f}) = {metadata['total_amount']:,.2f}."
        )
    if kind in {"arithmetic", "percentage"}:
        return f"Substitution: {metadata['formula']}; result = {value:g}."
    if kind in {"average", "total"}:
        values = metadata["operands"]
        numerator = " + ".join(f"({number:g})" for number in values)
        expression = f"({numerator}) / {len(values)}" if kind == "average" else numerator
        return f"Substitution: {expression}; result = {value:g}."
    if kind == "percentage_change":
        operands = metadata["operands"]
        start, end = operands["start"], operands["end"]
        terms = (end, start) if operands["direction"] == "increase" else (start, end)
        return f"Substitution: ({terms[0]:g} − ({terms[1]:g})) / {start:g} × 100; result = {value:g}%."
    if kind == "percent":
        return f"Substitution: {metadata['operands']['percent']:g} / 100; result = {value:g}."
    return None

_BINARY_OPS: dict[type[ast.operator], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS: dict[type[ast.unaryop], Any] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_SAFE_FUNCS: dict[str, Any] = {
    "sqrt": math.sqrt,
    "abs": abs,
    "round": round,
    "floor": math.floor,
    "ceil": math.ceil,
    "log": math.log,
    "log10": math.log10,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "pow": pow,
    "min": min,
    "max": max,
}

_SAFE_CONSTS: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
}

# Explicit Unicode operator translation to avoid encoding ambiguities across platforms.
_UNICODE_OP_TRANSLATION = str.maketrans(
    {
        "\u00d7": "*",  # multiplication sign ×
        "\u2715": "*",  # multiplication X ✕
        "\u2716": "*",  # heavy multiplication X ✖
        "\u22c5": "*",  # dot operator ⋅
        "\u2219": "*",  # bullet operator ∙
        "\u00f7": "/",  # division sign ÷
        "\u2215": "/",  # division slash ∕
        "\u2044": "/",  # fraction slash ⁄
        "\u2212": "-",  # minus sign −
        "\u2013": "-",  # en dash –
        "\u2014": "-",  # em dash —
    }
)


def _ensure_finite(value: float, context_label: str = "Calculation") -> float:
    if not math.isfinite(value):
        raise ValueError(f"{context_label} produced a non-finite result.")
    return float(value)



def detect_financial_requested_fields(query: str) -> list[str]:
    """Identify whether the query requests interest, total amount, or both."""
    lower = " ".join((query or "").lower().split())

    interest_pattern = r"(?:compound\s+|simple\s+)?interest"

    amount_pattern = (
        r"(?:(?:total|final|accumulated|ending|maturity)\s+)*"
        r"(?:amount|balance|value|maturity)"
    )

    connector = r"(?:and|&|as\s+well\s+as|plus)"

    # Detect requests for both results, in either word order.
    has_explicit_both = bool(
        re.search(
            rf"\b{interest_pattern}\s+{connector}\s+"
            rf"(?:the\s+)?{amount_pattern}\b"
            rf"(?!\s+of\s+interest)"
            rf"|"
            rf"\b{amount_pattern}\s+{connector}\s+"
            rf"(?:the\s+)?{interest_pattern}\b",
            lower,
        )
    )

    if has_explicit_both:
        return ["interest", "total_amount"]

    # Preserve explicit requests for both results.
    if re.search(
        rf"\bboth\b.*\b{interest_pattern}\b.*"
        rf"\b{amount_pattern}\b"
        rf"|"
        rf"\bboth\b.*\b{amount_pattern}\b.*"
        rf"\b{interest_pattern}\b",
        lower,
    ):
        return ["interest", "total_amount"]

    # Distinguish the amount of interest from the final balance.
    asks_amount_of_interest = bool(
        re.search(
            rf"\bamount\s+of\s+{interest_pattern}\b",
            lower,
        )
    )

    asks_total = bool(
        re.search(
            r"\b(?:(?:total|final|accumulated|ending|maturity)"
            r"\s+)+(?:amount|balance|value)\b"
            r"|\btotal\s+payable\b"
            r"|\b(?:what\s+is|find|calculate|compute|determine)"
            r"\s+(?:the\s+)?(?:total|final)\b"
            r"|\b(?:what\s+is|find|calculate|compute|determine)"
            r"\s+(?:the\s+)?amount\b"
            r"(?!\s+of\s+(?:simple\s+|compound\s+)?interest\b)",
            lower,
        )
    )

    asks_interest = asks_amount_of_interest or bool(
        re.search(
            r"\b(?:only\s+(?:the\s+)?interest"
            r"|interest\s+only"
            r"|interest\s+(?:earned|accrued|payable|amount)"
            r"|how\s+much\s+interest)\b",
            lower,
        )
    )

    if asks_total and asks_interest:
        return ["interest", "total_amount"]

    if asks_total:
        return ["total_amount"]

    return ["interest"]


def safe_eval_math(expression: str) -> float:
    """Safely evaluate a mathematical expression AST without calling eval() or exec()."""
    if len(expression) > 300:
        raise ValueError("Mathematical expression is too long.")
    cleaned = _normalize_expression(expression)

    node = ast.parse(cleaned, mode="eval")

    def _eval(n: ast.AST) -> float:
        if isinstance(n, ast.Expression):
            return _ensure_finite(_eval(n.body))
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
            return _ensure_finite(float(n.value))
        if isinstance(n, ast.Name) and n.id in _SAFE_CONSTS:
            return _ensure_finite(float(_SAFE_CONSTS[n.id]))
        if isinstance(n, ast.BinOp) and type(n.op) in _BINARY_OPS:
            left = _eval(n.left)
            right = _eval(n.right)
            if isinstance(n.op, ast.Pow):
                return _ensure_finite(_bounded_power(left, right))
            return _ensure_finite(float(_BINARY_OPS[type(n.op)](left, right)))
        if isinstance(n, ast.UnaryOp) and type(n.op) in _UNARY_OPS:
            return _ensure_finite(float(_UNARY_OPS[type(n.op)](_eval(n.operand))))
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in _SAFE_FUNCS:
            if n.keywords:
                raise ValueError("Keyword arguments are not supported in math functions.")
            args = [_eval(arg) for arg in n.args]
            if n.func.id == "pow":
                return _ensure_finite(_bounded_power(*args))
            return _ensure_finite(float(_SAFE_FUNCS[n.func.id](*args)))
        raise ValueError(f"Unsupported syntax in mathematical expression: {ast.dump(n)}")

    return _ensure_finite(_eval(node))


class CalculatorComponent(ComputationalComponent):
    """Deterministic calculator for arithmetic, percentages, and financial interest queries."""

    def capabilities(self) -> ComponentCapabilities:
        return ComponentCapabilities(
            name="calculator",
            component_type="tool",
            description="Deterministic AST math & financial formula executor.",
            supports_tokens=False,
        )

    def is_available(self) -> tuple[bool, str | None]:
        return True, None

    def _try_financial_interest(self, query: str) -> dict[str, Any] | None:
        lower = query.lower()
        # is_compound = "compound interest" in lower
        # is_simple = "simple interest" in lower
        
        is_simple = bool(
            re.search(
                r"\bsimple\s+interest\b"
                r"|\bnon[-\s]?compounding\s+interest\b",
                lower,
            )
        )

        is_compound = not is_simple and bool(
            re.search(
                r"\bcompound\s+interest\b"
                r"|\bcompounded\b"
                r"|\bcompounding\b",
                lower,
            )
        )
        if not (is_compound or is_simple):
            return None

        lower = lower.translate(_UNICODE_OP_TRANSLATION)
        if re.search(r"\b(?:each|multiple|several|(?:both|two|three|[2-9]|\d{2,})\s+accounts)\b", lower):
            raise CalculationInputError("ambiguous_calculation_inputs", "Submit one account or financial scenario at a time.")
        principal_matches = list(FINANCIAL_PRINCIPAL.finditer(lower))
        rates = list(FINANCIAL_RATE.finditer(lower))
        durations = list(FINANCIAL_DURATION.finditer(lower))
        if any(len(matches) > 1 for matches in (principal_matches, rates, durations)):
            raise CalculationInputError("ambiguous_calculation_inputs", "Supply one principal, one rate and one duration.")
        if not principal_matches or not rates or not durations:
            raise CalculationInputError("missing_calculation_inputs", "Supply the principal, interest rate and duration.")
        principal = _parse_number(principal_matches[0][1] + principal_matches[0][2])
        rate_pct = _parse_number(rates[0][1])
        if re.match(r"\s+(?:monthly|weekly|daily|quarterly|per\s+(?:month|week|day|quarter))\b", lower[rates[0].end():]):
            raise CalculationInputError("unsupported_calculation_domain", "Supply an annual interest rate.")
        time_val = _parse_number(durations[0][1])
        unit = durations[0][2]
        years = time_val / 12.0 if unit.startswith("mo") else time_val
        if principal < 0 or years < 0:
            raise CalculationInputError("unsupported_calculation_domain", "Principal and duration must be nonnegative.")

        n = 1
        if is_compound:
            frequencies = {
                "daily": 365, "weekly": 52, "monthly": 12, "quarterly": 4,
                "semiannual": 2, "semiannually": 2, "semi-annual": 2, "semi-annually": 2,
                "half-yearly": 2, "annually": 1, "yearly": 1,
            }
            schedule = re.findall(r"\b(?:compounded|compounding)\s+([\w-]+)", lower)
            if any(word not in frequencies and word not in {"for", "at", "on"} for word in schedule):
                raise CalculationInputError("unsupported_calculation_domain", "Specify a supported compounding schedule.")
            explicit = {frequencies[word] for word in schedule if word in frequencies}
            implicit = {value for word, value in frequencies.items()
                        if value != 1 and re.search(rf"\b{word}\b", lower)}
            possible = explicit or implicit
            if len(possible) > 1:
                raise CalculationInputError("ambiguous_calculation_inputs", "Specify one compounding schedule.")
            n = next(iter(possible), 1)

        r = rate_pct / 100.0
        if is_compound:
            if 1.0 + r / n <= 0 or n * years > 10000:
                raise CalculationInputError("unsupported_calculation_domain", "The compound growth base must be positive and the period count bounded.")
            amount = _ensure_finite(principal * ((1.0 + r / n) ** (n * years)), "Compound amount")
            interest = _ensure_finite(amount - principal, "Compound interest")
            formula = f"{principal} * (1 + {r}/{n})^({n} * {years:g})"
            kind = "compound_interest"
        else:
            interest = _ensure_finite(principal * r * years, "Simple interest")
            amount = _ensure_finite(principal + interest, "Simple amount")
            formula = f"{principal} * {r} * {years:g}"
            kind = "simple_interest"

        rounded_interest = round(interest, 2)
        rounded_amount = round(amount, 2)
        requested_fields = detect_financial_requested_fields(query)
        requested_results = {
            field: (rounded_amount if field == "total_amount" else rounded_interest)
            for field in requested_fields
        }
        primary_field = "total_amount" if "total_amount" in requested_fields and len(requested_fields) == 1 else (
            "total_amount" if "total_amount" in requested_fields else "interest"
        )

        return {
            "kind": kind,
            "principal": principal,
            "rate_percent": rate_pct,
            "duration_value": time_val,
            "duration_unit": "months" if unit.startswith("mo") else "years",
            "years": round(years, 6),
            "compounding_per_year": n if is_compound else 1,
            "interest": rounded_interest,
            "total_amount": rounded_amount,
            "precision": 2,
            "requested_fields": requested_fields,
            "requested_results": requested_results,
            "primary_result_field": primary_field,
            "formula": formula,
            "numeric_result": requested_results[primary_field],
        }

    def _try_percentage(self, query: str) -> dict[str, Any] | None:
        m = _PERCENT_OF.search(query)
        if not m:
            return None
        pct = float(m.group(1).replace(",", ""))
        base = float(m.group(2).replace(",", ""))
        val = _ensure_finite((pct / 100.0) * base, "Percentage calculation")
        rounded = int(val) if val.is_integer() else round(val, 6)
        return {
            "kind": "percentage",
            "formula": f"({pct} / 100) * {base}",
            "precision": 6,
            "numeric_result": float(rounded),
            "operands": {"percent": pct, "base": base},
        }

    def _extract_expression(self, query: str, *, search_only: bool = False) -> str | None:
        cleaned = query.strip()
        cleaned = re.sub(
            r"^(?:calculate|compute|evaluate|solve|what\s+is|find)\s+",
            "",
            cleaned,
            flags=re.IGNORECASE,
        ).strip().rstrip("?.!")

        # If the cleaned query itself parses as a math expression, propagate math errors (e.g. non-finite)
        # rather than slicing a bogus substring out of it.
        cleaned_expr = _normalize_expression(cleaned)
        if re.search(r"\b(?:and|also|then)\b", cleaned, re.I):
            parts = re.split(r"\b(?:and|also|then)\b", cleaned, flags=re.I)
            expressions = [self._extract_expression(part, search_only=True) for part in parts]
            present = [expression for expression in expressions if expression is not None]
            if len(present) > 1:
                raise CalculationInputError("unsupported_multiple_operations", "Submit each calculation separately.")
        if not search_only:
            try:
                parsed = ast.parse(cleaned_expr, mode="eval")
                if isinstance(parsed.body, (ast.Tuple, ast.BoolOp)):
                    raise CalculationInputError("unsupported_multiple_operations", "Submit each calculation separately.")
                safe_eval_math(cleaned)
                return cleaned
            except SyntaxError:
                pass

        normalized_query = re.sub(
            r"(?<=\d)\s+(plus|minus|times|divided\s+by)\s+(?=[+-]?\d)",
            lambda match: _WORD_OPERATORS[" ".join(match[1].lower().split())], query, flags=re.I,
        )
        expr_matches = re.findall(
            r"(?:(?:sqrt|abs|round|floor|ceil|log10|log|sin|cos|tan|pow|min|max)\s*\([^()]+\)|"
            r"(?<![A-Za-z0-9_])[\d\.\,\(\)\s\+\-\u2212\u2013]+(?:[eE][+-]?\d+)?(?:[\+\-\*/\^\u00d7\u00f7\u2212\u2013\u2715\u22c5\u2219\u2215\u2044%]+[\d\.\,\(\)\s]+(?:[eE][+-]?\d+)?)+)",
            normalized_query,
            flags=re.IGNORECASE,
        )

        if len(expr_matches) > 1:
            raise CalculationInputError("unsupported_multiple_operations", "Submit each calculation separately.")
        for candidate in (match.strip() for match in expr_matches if match.strip()):
            safe_eval_math(candidate)
            return candidate
        return None

    def _calculate(self, query: str, *, search_only: bool) -> tuple[str, dict[str, Any]]:
        normalized = query.translate(_UNICODE_OP_TRANSLATION)
        percentages = list(_PERCENT_OF.finditer(normalized))
        changes = list(_PERCENT_CHANGE.finditer(normalized))
        lists = list(_LIST_OPERATION.finditer(normalized))
        financial = bool(re.search(r"\b(?:interest|compounded|compounding)\b", normalized, re.I))
        if sum(map(len, (percentages, changes, lists))) + int(financial) > 1:
            raise CalculationInputError("unsupported_multiple_operations", "Submit each calculation separately.")
        if financial or percentages or changes or lists:
            residual = normalized
            if percentages or changes:
                identified = (percentages or changes)[0]
                residual = normalized[:identified.start()] + " " + normalized[identified.end():]
            if arithmetic_matches(residual):
                raise CalculationInputError("unsupported_multiple_operations", "Submit each calculation separately.")
        explicit_operations = re.findall(r"\b(?:calculate|compute|evaluate|solve|work\s+out)\b", normalized, re.I)
        if len(explicit_operations) > 1:
            raise CalculationInputError("unsupported_multiple_operations", "Submit each calculation separately.")

        if financial:
            fin = self._try_financial_interest(normalized)
            if fin is None:
                raise CalculationInputError("missing_calculation_inputs", "Specify simple or compound interest, principal, rate and duration.")
            return (
                f"{fin['kind'].replace('_', ' ').title()}: "
                f"Interest = {fin['interest']:,.2f}, Total Amount = {fin['total_amount']:,.2f} "
                f"(Principal={fin['principal']:,.2f}, Rate={fin['rate_percent']}%, "
                f"Years={fin['years']:g}, Compounding={fin['compounding_per_year']}x/yr)",
                fin,
            )
        if percentages:
            pct = self._try_percentage(normalized)
            return f"Result: {pct['numeric_result']:g} (Formula: {pct['formula']})", pct
        if changes:
            direction, old_text, new_text = changes[0].groups()
            old, new = _parse_number(old_text), _parse_number(new_text)
            sign = 1 if direction.lower() == "increase" else -1
            if old <= 0 or (new - old) * sign < 0:
                raise CalculationInputError("unsupported_calculation_domain", "Use a positive starting value and the matching change direction.")
            value = round(_ensure_finite(sign * (new - old) / old * 100), 6)
            return f"Result: {value:g}%", {
                "kind": "percentage_change", "operands": {"start": old, "end": new, "direction": direction.lower()},
                "precision": 6, "numeric_result": value,
            }
        if lists:
            values_match = _LIST_VALUES.match(normalized, lists[0].end())
            if not values_match or re.match(r"\s*(?:,|and\s+[+\d-]|[*/^]|[+-]\s*\d)", normalized[values_match.end():], re.I):
                raise CalculationInputError("missing_calculation_inputs", "Supply an explicit list of numbers.")
            operands = [_parse_number(item) for item in re.findall(r"[+-]?\d+(?:\.\d+)?", values_match[0])]
            if len(operands) > 100:
                raise CalculationInputError("unsupported_calculation_domain", "Supply at most 100 list values.")
            is_average = lists[0][1].lower() in {"average", "mean"}
            total = math.fsum(operands)
            value = round(_ensure_finite(total / len(operands) if is_average else total), 6)
            return f"Result: {value:g}", {
                "kind": "average" if is_average else "total", "operands": operands,
                "precision": 6, "numeric_result": value,
            }
        if re.search(r"\b(?:median|ratio\s+of|product\s+of|percentage\s+(?:increase|decrease))\b", normalized, re.I):
            raise CalculationInputError("parse_error", "The requested operation or input format is unsupported.")
        single_percentage = re.fullmatch(
            rf"\s*(?:(?:what\s+is|calculate|compute)\s+)?({_NUM})\s*(?:%|percent)[.?!]?\s*", normalized, re.I,
        )
        if single_percentage:
            percent = _parse_number(single_percentage[1])
            value = _ensure_finite(percent / 100)
            return f"Result: {value:g}", {
                "kind": "percent", "operands": {"percent": percent}, "precision": 6, "numeric_result": value,
            }
        expr = self._extract_expression(query, search_only=search_only)
        if expr is None:
            raise CalculationInputError("parse_error", "Supply a supported mathematical expression.")
        result = safe_eval_math(expr)
        formatted = int(result) if result.is_integer() else round(result, 6)
        return f"Result: {formatted} (Expression: {expr})", {
            "kind": "arithmetic", "formula": expr, "precision": 6, "numeric_result": float(formatted),
        }

    @classmethod
    def validated_evidence(cls, query: str, output: str, metadata: object) -> dict[str, Any] | None:
        """Re-derive the canonical result and require matching typed operands and fields."""
        if not isinstance(metadata, dict):
            return None
        try:
            detected = calculation_text(query)
            expected_output, expected = cls()._calculate(detected, search_only=detected != query)
        except (ArithmeticError, ValueError, TypeError, SyntaxError):
            return None
        # Canonical JSON comparison distinguishes booleans from numeric values,
        # rejects non-finite values and verifies nested requested result fields.
        try:
            actual = {key: metadata[key] for key in expected}
            matches = output == expected_output and (
                json.dumps(actual, sort_keys=True, allow_nan=False)
                == json.dumps(expected, sort_keys=True, allow_nan=False)
            )
            return expected if matches else None
        except (KeyError, ValueError, TypeError, OverflowError):
            return None

    def execute(self, context: dict[str, Any]) -> ComponentResult:
        original = str(context.get("query", ""))
        detected = str(context.get("calculation_detection_text", calculation_text(original)))
        started = time.perf_counter()
        metadata: dict[str, Any] = {}
        output = ""
        code = message = None
        try:
            output, metadata = self._calculate(detected, search_only=detected != original)
        except CalculationInputError as exc:
            code, message = exc.code, str(exc)
        except (ArithmeticError, ValueError, TypeError, SyntaxError):
            code, message = "calculation_error", "The expression could not be evaluated in the supported numerical domain."
        return ComponentResult(
            component_name="calculator",
            status="failed" if code else "completed",
            output_text=output,
            latency_ms=round((time.perf_counter() - started) * 1000, 2),
            provider="local_python",
            model_name="ast_calculator",
            cost_status="not_applicable",
            metadata=metadata,
            error_code=code,
            error_message=message,
        )

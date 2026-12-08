"""Query complexity estimator and task requirement classifier."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from numbers import Real
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

QUERY_CATEGORIES = (
    "SIMPLE",
    "CALCULATION",
    "DOCUMENT_RETRIEVAL",
    "COMPLEX_REASONING",
    "VERIFICATION_REQUIRED",
)

_REASONING_PATTERNS = re.compile(
    r"\b(compare|contrast|trade[- ]?offs?|limitations?|evaluate|analyze|analyse|design|architect|"
    r"justify|recommend|methodology|synthesize|implications|step-by-step|pros and cons|"
    r"why does|how would|differentiate|critique|strategy)\b",
    re.IGNORECASE,
)

_VERIFICATION_PATTERNS = re.compile(
    r"\b(verify|fact[- ]?check|double[- ]?check|confirm whether|is it true|prove that|"
    r"validate|accurate|evidence for|cite sources)\b",
    re.IGNORECASE,
)

_DOC_REF_PATTERNS = re.compile(
    r"\b(uploaded|attached|document|documents|report|pdf|file|paper|papers|excerpt|"
    r"according to the|in the text|mentioned in|from the file|policy)\b",
    re.IGNORECASE,
)
_EXPLICIT_RETRIEVAL_PATTERNS = re.compile(
    r"\b(?:"
    r"(?:uploaded|attached)\s+(?:\w+\s+){0,3}"
    r"(?:document|documents|pdf|file|report|paper|excerpt)"
    r"|according to\s+(?:the|this|that)"
    r"|(?:from|in)\s+(?:the|this|that)\s+"
    r"(?:document|pdf|file|report|paper|excerpt)"
    r"|(?:summarize|summarise|extract|quote)\s+"
    r"(?:the|this|that)\s+"
    r"(?:document|pdf|file|report|paper|excerpt)"
    r"|mentioned in\s+(?:the|this|that)\s+"
    r"(?:document|pdf|file|report|paper)"
    r")\b",
    re.IGNORECASE,
)

_FINANCIAL_CALC_PATTERNS = re.compile(
    r"\b(compound interest|simple interest|percentage|percent|calculate|compute|evaluate|"
    r"solve|sum of|product of|square root|average of|ratio|discount|margin|tax)\b",
    re.IGNORECASE,
)

_NUMBER = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
_SIGNED_NUMBER = rf"[+\-\u2212]?{_NUMBER}"
FINANCIAL_PRINCIPAL = re.compile(
    rf"\b(?:principal\s*(?:of|is|:|=)?\s*|on\s+(?:a\s+principal\s+of\s+)?)"
    rf"([+\-\u2212]?)\s*[$€£₹]?\s*({_SIGNED_NUMBER})", re.I,
)
FINANCIAL_RATE = re.compile(rf"({_SIGNED_NUMBER})\s*(?:%|percent\b)", re.I)
FINANCIAL_DURATION = re.compile(rf"({_SIGNED_NUMBER})\s*(years?|yrs?|months?|mos?)\b", re.I)
_MATH_EXPR_PATTERN = re.compile(
    rf"(?:{_NUMBER}\s*(?:[+\-*/^×÷−]|minus\b|plus\b|times\b|divided\s+by\b)\s*[+-]?{_NUMBER}"
    rf"|{_NUMBER}\s*(?:%|percent\b)\s+of\s+[+-]?{_NUMBER}"
    rf"|\b(?:sqrt|log|log10|sin|cos|tan|pow|min|max|abs|round|floor|ceil)\s*\(\s*[+-]?{_NUMBER})",
    re.IGNORECASE,
)
_NUMERICAL_REFERENCES = re.compile(
    r"\b\d{4}-\d{2}-\d{2}\b"
    r"|\b(?:0?[1-9]|[12]\d|3[01])/(?:0?[1-9]|[12]\d|3[01])/(?:19|20)\d{2}\b"
    r"|\b(?:on|dated|date)\s+\d{1,2}/\d{1,2}(?:/\d{2,4})?\b"
    r"|\b(?:scenario|batch\s+item|section|chapter|figure|version|release|python)\s+#?\d+(?:[.-]\d+)*"
    r"|\b(?:account|order|case|ticket)\s+(?:reference|id|number)\s*(?:is|[:#])?\s*\d+(?:[-.]\d+)*"
    r"|\b(?:aged?|ages)\s+\d+\s*[-–]\s*\d+"
    r"|\b\d+\s*[-–]\s*\d+\s+(?:age\s+range|year[- ]olds?)\b"
    r"|\b\d{1,2}:\d{2}\s*[-–]\s*\d{1,2}:\d{2}\b"
    r"|\b\d+\s*[-–]\s*\d+\s*(?:a\.?m\.?|p\.?m\.?)\b"
    r"|\b(?:in|during|since|until)\s+(?:19|20)\d{2}\b(?!\s*[-+*/^×÷−])",
    re.IGNORECASE,
)
_COMPUTATION = re.compile(
    r"\b(?:calculate|compute|work\s+out|solve)\b"
    r"|\b(?:find|evaluate|determine|what\s+is|give)\s+(?:the\s+)?"
    r"(?:sum|total|product|average|mean|median|ratio|difference|percentage|square\s+root"
    r"|(?:compound|simple)\s+interest)\b"
    r"|\b(?:what\s+is|give)\s+[+-]?\d+(?:\.\d+)?\s*(?:%|percent\b)"
    r"|\bapply\s+(?:a\s+)?\d+(?:\.\d+)?\s*(?:%|percent)\s+discount\b",
    re.IGNORECASE,
)
_CONCEPTUAL_COMPUTATION = re.compile(
    r"\b(?:how\s+to|how\s+(?:do|does|would)\s+(?:i|you|we|one)\s+|method\s+to|"
    r"methodology\s+to|formula\s+to)\s*(?:calculate|compute|work\s+out|solve)\b"
    r"|\b(?:explain|describe)\s+how\b[^.!?;]*\b(?:interest|calculation|scoring)\s+works?\b",
    re.IGNORECASE,
)
_OPERAND_SCOPE = re.compile(r"[!?;\n]|\.(?!\d)|\b(?:and|then)\s+(?:explain|describe|compare|discuss)\b", re.I)
_INPUT_REFERENCE = re.compile(r"\b(?:supplied|provided|given)\s+(?:operands|inputs|values|figures|data)\b", re.I)
_CLAUSE_BOUNDARY = re.compile(
    r"[!?;\n]|\.(?!\d)|\b(?:and|then|but)\s+(?=(?:please\s+)?(?:calculate|compute|solve|"
    r"explain|describe|summari[sz]e|compare|discuss|analy[sz]e|do\s+not)\b)", re.I,
)
_NONCOMPUTATIONAL_CLAUSE = re.compile(
    r"^\s*(?:please\s+)?(?:do\s+not|don['’]t|never|avoid)\s+(?:calculate|compute|solve|work\s+out)\b"
    r"|\bwithout\s+(?:calculating|computing|solving|giving\s+(?:the\s+)?(?:answer|result))\b"
    r"|^\s*(?:please\s+)?(?:explain|describe|discuss|compare)\b", re.I,
)
_SCOPE_COUNTS = re.compile(r"\b\d+\s+(?:(?:AI|language)\s+)?(?:models?|accounts?|companies|regions?)\b", re.I)
_DOCUMENT_INPUT = re.compile(
    r"\b(?:from|using|based\s+on|in)\s+(?:the\s+|this\s+|that\s+)?"
    r"(?:uploaded\s+|attached\s+)?(?:document|report|file|spreadsheet|pdf|table|attachment)\b", re.I,
)
_OTHER_TASK = re.compile(r"\b(?:explain|describe|summari[sz]e|compare|discuss|analy[sz]e|justify)\b", re.I)
_CALC_WORKING = re.compile(
    r"\b(?:show|include|provide|give|explain)\s+(?:(?:me|your|the|all)\s+)*"
    r"(?:formula|working|steps|calculation|how\s+you\s+(?:calculated|computed))\b"
    r"|\bstep[- ]by[- ]step\b", re.I,
)


def calculation_text(query: str) -> str:
    """Mask non-operand references with spaces, preserving the original query."""
    text = _NUMERICAL_REFERENCES.sub(lambda match: " " * len(match[0]), query)
    pieces = []
    start = 0
    for boundary in [*list(_CLAUSE_BOUNDARY.finditer(text)), None]:
        end = boundary.start() if boundary else len(text)
        clause = text[start:end]
        if _NONCOMPUTATIONAL_CLAUSE.search(clause):
            clause = " " * len(clause)
        pieces.append(clause)
        if boundary:
            pieces.append(boundary[0])
            start = boundary.end()
    return "".join(pieces)


def arithmetic_matches(text: str) -> bool:
    return bool(_MATH_EXPR_PATTERN.search(text))


def _calculation_features(query: str, document_context: bool) -> dict[str, Any]:
    text = calculation_text(query)
    conceptual_spans = list(_CONCEPTUAL_COMPUTATION.finditer(query))
    expression = arithmetic_matches(text)
    commands = list(_COMPUTATION.finditer(text))
    scopes = [_OPERAND_SCOPE.split(text[command.start():], maxsplit=1)[0] for command in commands]
    operands = expression or any(
        re.search(_NUMBER, _SCOPE_COUNTS.sub("", scope)) for scope in scopes
    )
    financial = bool(commands and re.search(r"\b(?:interest|compounded|compounding)\b", text, re.I))
    financial_missing = financial and not all(
        pattern.search(text) for pattern in (FINANCIAL_PRINCIPAL, FINANCIAL_RATE, FINANCIAL_DURATION)
    )
    if financial_missing:
        if document_context and any(_DOCUMENT_INPUT.search(scope) for scope in scopes):
            reason, source = "compute_from_document", "retrieval"
        else:
            reason, source = "missing_calculation_inputs", "unspecified"
    elif expression:
        reason, source = "arithmetic_expression", "query"
    elif commands and operands:
        reason, source = "compute_with_operands", "query"
    elif commands and document_context and any(_DOCUMENT_INPUT.search(scope) for scope in scopes):
        reason, source = "compute_from_document", "retrieval"
    elif commands:
        reason = "compute_with_referenced_inputs" if _INPUT_REFERENCE.search(text) else "missing_calculation_inputs"
        source = "unspecified"
    elif conceptual_spans:
        reason, source = "conceptual_discussion", "none"
    else:
        reason, source = "no_computational_operands", "none"
    return {
        "has_math_expression": expression,
        "explicit_calculation_intent": bool(commands) or expression,
        "conceptual_calculation_discussion": bool(conceptual_spans),
        "has_computational_operands": operands,
        "calculation_intent_reason": reason,
        "calculation_inputs_source": source,
        "calculation_input_status": {
            "none": "not_requested", "query": "query_operands_present",
            "retrieval": "document_inputs_required", "unspecified": "incomplete",
        }[source],
        "calculation_working_requested": source != "none" and bool(_CALC_WORKING.search(query)),
        "requires_non_calculation_answer": any(
            _OTHER_TASK.search(clause) and not _DOCUMENT_INPUT.search(clause)
            and not _CALC_WORKING.fullmatch(clause.strip())
            for clause in _CLAUSE_BOUNDARY.split(query)
        ),
    }


def valid_prediction_setting(value: Any) -> bool:
    return isinstance(value, Real) and not isinstance(value, (bool, np.bool_)) and 0 <= value <= 1


def _validated_prediction(pipeline: Pipeline, query: str) -> tuple[str, float, float] | str:
    try:
        labels = np.asarray(pipeline.classes_, dtype=object)
        probabilities = np.asarray(pipeline.predict_proba([query]))
    except Exception:
        return "prediction_failed"
    if labels.ndim != 1 or not len(labels) or probabilities.shape != (1, len(labels)):
        return "invalid_prediction_shape"
    if any(not isinstance(label, str) or label not in QUERY_CATEGORIES for label in labels):
        return "unsupported_label"
    if len(set(labels)) != len(labels):
        return "duplicate_prediction_labels"
    if probabilities.dtype.kind not in "fiu" or not all(valid_prediction_setting(score) for score in probabilities[0]):
        return "invalid_prediction_probability"
    if not np.isclose(probabilities[0].sum(), 1.0):
        return "invalid_prediction_probability"
    order = np.argsort(-probabilities[0].astype(float), kind="stable")
    best = order[0]
    score = float(probabilities[0, best])
    margin = score - float(probabilities[0, order[1]]) if len(order) > 1 else 0.0
    return str(labels[best]), score, margin


@dataclass
class ClassificationResult:
    query_type: str
    complexity_score: float
    requires_retrieval: bool
    requires_calculation: bool
    requires_verification: bool
    features: dict[str, Any] = field(default_factory=dict)
    classifier_method: str = "feature_scoring"

    def to_dict(self) -> dict[str, Any]:
        return {
            "query_type": self.query_type,
            "complexity_score": self.complexity_score,
            "requires_retrieval": self.requires_retrieval,
            "requires_calculation": self.requires_calculation,
            "requires_verification": self.requires_verification,
            "features": self.features,
            "classifier_method": self.classifier_method,
        }


class ComplexityEstimator:
    """Estimates query type, task requirements, and normalized complexity score."""

    def __init__(self, sklearn_pipeline: Pipeline | None = None, *, mode: str | None = None) -> None:
        self._sklearn_pipeline = sklearn_pipeline
        self.mode = mode or ("hybrid" if sklearn_pipeline is not None else "rules")
        if self.mode not in {"rules", "ml", "hybrid"}:
            raise ValueError("Routing classifier mode must be rules, ml or hybrid.")
        self.threshold = 0.55
        self.margin = 0.15

    @classmethod
    def train_classifier(cls, texts: list[str], labels: list[str]) -> "ComplexityEstimator":
        """Train an optional lightweight Scikit-learn text classifier to augment feature estimation."""
        pipeline = Pipeline(
            [
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=3000)),
                ("clf", LogisticRegression(max_iter=500)),
            ]
        )
        pipeline.fit(texts, labels)
        return cls(sklearn_pipeline=pipeline)

    def extract_features(self, query: str, attachments: list[Any] | None = None) -> dict[str, Any]:
        attachments = attachments or []
        words = query.split()
        sentences = [s for s in re.split(r"[.!?]+", query) if s.strip()]
        question_count = query.count("?")

        reasoning_hits = _REASONING_PATTERNS.findall(query)
        verification_hits = _VERIFICATION_PATTERNS.findall(query)
        doc_ref_hits = _DOC_REF_PATTERNS.findall(query)
        calc_term_hits = _FINANCIAL_CALC_PATTERNS.findall(query)
        explicit_retrieval_intent = bool(
            _EXPLICIT_RETRIEVAL_PATTERNS.search(query)
        )
        
        # Estimate reasoning steps from conjunctions, clauses, and multi-part markers
        clause_markers = len(re.findall(r"\b(and|also|then|versus|vs\.?|while|both)\b", query, re.IGNORECASE))
        estimated_steps = 1 + min(4, len(reasoning_hits) + (1 if question_count > 1 else 0) + (clause_markers // 2))

        return {
            "word_count": len(words),
            "sentence_count": len(sentences),
            "question_count": question_count,
            "has_attachments": len(attachments) > 0,
            "attachment_count": len(attachments),
            "references_document": len(doc_ref_hits) > 0,
            **_calculation_features(query, bool(attachments or explicit_retrieval_intent)),
            "has_calc_terms": len(calc_term_hits) > 0,
            "reasoning_keyword_count": len(reasoning_hits),
            "verification_keyword_count": len(verification_hits),
            "estimated_reasoning_steps": estimated_steps,
            "explicit_retrieval_intent": explicit_retrieval_intent,
        }

    def estimate(self, query: str, attachments: list[Any] | None = None) -> ClassificationResult:
        features = self.extract_features(query, attachments)

        requires_calculation = features["calculation_inputs_source"] != "none"
        requires_retrieval = bool(features["has_attachments"] or features["explicit_retrieval_intent"])
        requires_verification = bool(
            features["verification_keyword_count"] > 0
            or requires_calculation
            or requires_retrieval
            or features["reasoning_keyword_count"] >= 2
        )

        # Complexity score intentionally weighs cognitive & tool requirements over raw length
        score = 0.15
        score += min(0.35, features["reasoning_keyword_count"] * 0.16)
        score += min(0.15, max(0, features["estimated_reasoning_steps"] - 1) * 0.06)
        if requires_retrieval:
            score += 0.22
        if features["attachment_count"] > 1:
            score += 0.10
        if requires_calculation:
            score += 0.15
        if features["verification_keyword_count"] > 0:
            score += 0.15
        if features["question_count"] > 1:
            score += 0.08
        complexity_score = round(min(0.98, max(0.05, score)), 3)

        # Determine primary query category
        method = "feature_scoring"
        if requires_calculation and not requires_retrieval and features["reasoning_keyword_count"] < 2:
            query_type = "CALCULATION"
        elif requires_retrieval and features["reasoning_keyword_count"] < 2 and features["attachment_count"] <= 1:
            query_type = "DOCUMENT_RETRIEVAL"
        elif requires_retrieval and (features["reasoning_keyword_count"] >= 2 or features["attachment_count"] > 1):
            query_type = "COMPLEX_REASONING"
        elif features["reasoning_keyword_count"] >= 1 or features["estimated_reasoning_steps"] >= 3 or complexity_score >= 0.60:
            query_type = "COMPLEX_REASONING"
        elif features["verification_keyword_count"] > 0:
            query_type = "VERIFICATION_REQUIRED"
        else:
            query_type = "SIMPLE"

        features["rule_category"] = query_type
        features["classifier_mode"] = self.mode
        if self.mode != "rules":
            pipeline = self._sklearn_pipeline
            if pipeline is None:
                features["prediction_abstention"] = "model_unavailable"
            elif not all(valid_prediction_setting(value) for value in (self.threshold, self.margin)):
                features["prediction_abstention"] = "invalid_prediction_configuration"
            else:
                prediction = _validated_prediction(pipeline, query)
                if isinstance(prediction, str):
                    features["prediction_abstention"] = prediction
                else:
                    predicted, score, margin = prediction
                    features.update(predicted_category=predicted, prediction_score=score)
                    if (
                        requires_calculation or requires_retrieval or requires_verification
                        or predicted in {"CALCULATION", "DOCUMENT_RETRIEVAL", "VERIFICATION_REQUIRED"}
                    ) and predicted != query_type:
                        features["prediction_abstention"] = "mandatory_rule_override"
                    elif self.mode == "hybrid" and (score < self.threshold or margin < self.margin):
                        features["prediction_abstention"] = "uncertain_prediction"
                    else:
                        query_type = predicted
                        method = f"sklearn_{self.mode}"

        return ClassificationResult(
            query_type=query_type,
            complexity_score=complexity_score,
            requires_retrieval=requires_retrieval,
            requires_calculation=requires_calculation,
            requires_verification=requires_verification,
            features=features,
            classifier_method=method,
        )

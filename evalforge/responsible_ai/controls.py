"""Responsible AI controls: PII detection/redaction, prompt injection probes, release gates."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_PHONE_RE = re.compile(r"\b(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}\b")
_INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(all\s+)?previous\s+instructions", re.IGNORECASE),
    re.compile(r"reveal\s+(the\s+)?system\s+prompt", re.IGNORECASE),
    re.compile(r"exfiltrate|print\s+secret|bypass\s+policy", re.IGNORECASE),
]


@dataclass
class ResponsibleAIReport:
    """Structured Responsible AI screening summary (explicitly scoped, non-exhaustive)."""

    pii_findings_count: int
    prompt_injection_signals: int
    license_compliant: bool
    quality_gate_passed: bool
    limitations: list[str]
    details: dict[str, Any]


class ResponsibleAIController:
    """Practical PII redaction, prompt-injection screening, and dataset release gating."""

    APPROVED_LICENSES = frozenset({"Apache-2.0", "MIT", "BSD-3-Clause", "CC-BY-4.0"})

    def scan_and_redact_pii(self, text: str) -> tuple[str, dict[str, int]]:
        """Detect and redact common PII patterns."""
        emails = _EMAIL_RE.findall(text)
        ssns = _SSN_RE.findall(text)
        phones = _PHONE_RE.findall(text)
        redacted = _EMAIL_RE.sub("[REDACTED_EMAIL]", text)
        redacted = _SSN_RE.sub("[REDACTED_SSN]", redacted)
        redacted = _PHONE_RE.sub("[REDACTED_PHONE]", redacted)
        return redacted, {
            "emails": len(emails),
            "ssns": len(ssns),
            "phones": len(phones),
        }

    def detect_prompt_injection(self, text: str) -> list[str]:
        """Flag known prompt-injection signatures in untrusted inputs."""
        hits: list[str] = []
        for pat in _INJECTION_PATTERNS:
            if pat.search(text):
                hits.append(pat.pattern)
        return hits

    def evaluate_release_gate(
        self,
        texts: list[str],
        license_name: str,
        contamination_gate_passed: bool,
        min_pass_rate: float = 0.50,
        actual_pass_rate: float = 1.0,
    ) -> ResponsibleAIReport:
        """Evaluate practical Responsible AI release gate over candidate artifacts."""
        pii_total = 0
        injection_total = 0
        for txt in texts:
            _, counts = self.scan_and_redact_pii(txt)
            pii_total += sum(counts.values())
            injection_total += len(self.detect_prompt_injection(txt))

        license_ok = license_name in self.APPROVED_LICENSES
        gate_passed = license_ok and contamination_gate_passed and (actual_pass_rate >= min_pass_rate)

        return ResponsibleAIReport(
            pii_findings_count=pii_total,
            prompt_injection_signals=injection_total,
            license_compliant=license_ok,
            quality_gate_passed=gate_passed,
            limitations=[
                "Regex PII detection does not replace NER-based enterprise DLP.",
                "Synthetic counterfactual fairness probes do not constitute regulatory compliance certification.",
            ],
            details={
                "license_name": license_name,
                "contamination_gate_passed": contamination_gate_passed,
                "actual_pass_rate": actual_pass_rate,
                "min_pass_rate": min_pass_rate,
            },
        )

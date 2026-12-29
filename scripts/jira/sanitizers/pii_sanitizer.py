"""
PII Sanitizer for Jira issue content.

Detects and redacts personally identifiable information (PII) from text,
focused on Norwegian data:
  - Fødselsnummer / D-nummer (11-digit Norwegian national IDs), also those made
    for test persons
  - Email addresses
  - Plaintext passwords

Usage:
    from scripts.jira.sanitizers.pii_sanitizer import PiiSanitizer

    sanitizer = PiiSanitizer()
    result = sanitizer.sanitize(text)
    # result.sanitized_text  — the redacted text
    # result.findings        — list of PiiFinding
    # result.has_pii         — bool

    # Or just detect without modifying:
    findings = sanitizer.detect(text)
"""

import re
from dataclasses import dataclass, field
from datetime import date
from typing import Optional


@dataclass
class PiiFinding:
    """A single PII detection."""
    category: str          # "personnummer", "synthetic-personnummer", "personnummer-remnant", "email", "password"
    matched_text: str      # Redacted form of the match (never contains raw PII)
    redacted_text: str     # What it was replaced with (same as matched_text)
    line_number: int       # 1-based line number in the text
    context: str           # Safe context string for log readability


@dataclass
class SanitizeResult:
    """Result of sanitizing a piece of text."""
    sanitized_text: str
    findings: list[PiiFinding] = field(default_factory=list)
    changed: bool = False

    @property
    def has_pii(self) -> bool:
        return len(self.findings) > 0


# Same candidates as navikt/fnr-guard: six digits, at most one separator, five
# digits. A slash before it does not clear a number: a person's page is linked
# as `/person/<number>`. _find_numbers leaves out the ids below, because the
# date and check digits let about 1 in 100 random ids through.
_FNR_PATTERN = re.compile(r'(?<!\d)(\d{6})[ \u00a0.-]?(\d{5})(?!\d)')

# What this sanitizer wrote before it masked the whole number: the birth date.
# Up to three more stars are bold or italics; a masked card number has six stars
# and then digits.
_FNR_REMNANT_PATTERN = re.compile(r'(?<!\d)\d{6}\*{5}(?=\*{0,3}(?![\d*]))')

# The id of a run, job, check or artifact in a GitHub URL. The same id elsewhere
# in the text, such as in the link text, is left alone too.
_GITHUB_URL_PATTERN = re.compile(r'https?://(?:api\.)?github\.com/[^\s<>()\[\]"\']+')
_GITHUB_ID_PATTERN = re.compile(
    r'(?:/(?:runs|jobs?|artifacts|checks)/|#summary-|[?&]check_run_id=)(\d+)')

# A UUID, or a hex id of 20 characters or more (commit, Notion page).
_HEX_ID_PATTERN = re.compile(
    r'(?<![0-9A-Za-z])(?:0x)?(?:[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}'
    r'|[0-9a-f]{20,})(?![0-9A-Za-z])', re.IGNORECASE)

_FNR_MASK = "<redacted-personnummer>"

# Email pattern — exclude file-like references (e.g. Foo@file.xsl)
_EMAIL_PATTERN = re.compile(
    r'\b[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.(?!xsl\b|xml\b|xsd\b|json\b|ya?ml\b|css\b|js\b|ts\b|java\b|kt\b|py\b|md\b|txt\b|html?\b|log\b)[a-zA-Z]{2,}\b'
)

# Password patterns: "passord er X", "password: X", "password is X", etc.
# Negative lookahead avoids re-matching already-redacted values.
_PASSWORD_PATTERN = re.compile(
    r'(?:passord|password)\s*(?:er|is|:)\s*(?!<redacted-password>)(\S+)',
    re.IGNORECASE,
)


def _fnr_category(digits: str) -> Optional[str]:
    """Category of a valid 11-digit identity number, or None.

    Port of idnr() in navikt/fnrvalidator, as fnr-guard uses it. "personnummer"
    is a fødselsnummer or D-nummer. "synthetic-personnummer" has 40 (Dolly) or
    80 (Tenor) added to the month. It is a category of its own because the
    sensitivity gate blocks on "personnummer", while the wash masks both: a real
    H-nummer also has month + 40.
    """
    d = [int(c) for c in digits]

    # Remainder 0 is today's rule; 1-3 are also valid from 2032.
    k1_sum = sum(a * b for a, b in zip((3, 7, 6, 1, 8, 9, 4, 5, 2, 1), d))
    k2_sum = sum(a * b for a, b in zip((5, 4, 3, 2, 7, 6, 5, 4, 3, 2, 1), d))
    if k1_sum % 11 > 3 or k2_sum % 11 != 0:
        return None

    day, month, year = int(digits[0:2]), int(digits[2:4]), int(digits[4:6])
    synthetic = month > 40
    try:
        # Two digits do not give the century; only 29 February depends on it,
        # and 2000 + year is a leap year whenever some century's is.
        date(2000 + year, month % 40, day - 40 if day > 40 else day)
    except ValueError:
        return None
    return "synthetic-personnummer" if synthetic else "personnummer"


def _find_numbers(text: str) -> list[tuple[int, int, str]]:
    """(start, end, category) of each number to mask, in text order."""
    found = [(m.start(), m.end(), category) for m in _FNR_PATTERN.finditer(text)
             if (category := _fnr_category(m.group(1) + m.group(2)))]
    if found:
        github_ids = {i for url in _GITHUB_URL_PATTERN.findall(text)
                      for i in _GITHUB_ID_PATTERN.findall(url)}
        hex_ids = [m.span() for m in _HEX_ID_PATTERN.finditer(text)]
        found = [(start, end, category) for start, end, category in found
                 if text[start:end] not in github_ids
                 and not any(a <= start and end <= b for a, b in hex_ids)]
    found += [(m.start(), m.end(), "personnummer-remnant")
              for m in _FNR_REMNANT_PATTERN.finditer(text)]
    return sorted(found)


def _make_context(redacted: str, line_number: int) -> str:
    """Create safe context string using only redacted values (no surrounding raw text)."""
    return f"L{line_number}: {redacted}"


class PiiSanitizer:
    """Detects and redacts PII from text content."""

    def __init__(
        self,
        redact_personnummer: bool = True,
        redact_emails: bool = True,
        redact_passwords: bool = True,
        email_allowlist: Optional[set[str]] = None,
        email_domain_allowlist: Optional[set[str]] = None,
    ):
        self.redact_personnummer = redact_personnummer
        self.redact_emails = redact_emails
        self.redact_passwords = redact_passwords
        self.email_allowlist = email_allowlist or set()
        self.email_domain_allowlist = email_domain_allowlist or {
            "example.com", "test.com", "example.org",
        }

    def detect(self, text: str) -> list[PiiFinding]:
        """Detect PII in text without modifying it."""
        return self._scan(text)

    def sanitize(self, text: str) -> SanitizeResult:
        """Detect and redact PII from text. Returns SanitizeResult."""
        sanitized = self._apply_redactions(text)
        if sanitized == text:
            return SanitizeResult(sanitized_text=text)

        findings = self._scan(text)
        return SanitizeResult(
            sanitized_text=sanitized,
            findings=findings,
            changed=True,
        )

    def _scan(self, text: str) -> list[PiiFinding]:
        """Scan text for all PII categories."""
        findings: list[PiiFinding] = []

        # Pre-compute line starts for line number lookup
        line_starts = [0]
        for i, ch in enumerate(text):
            if ch == '\n':
                line_starts.append(i + 1)

        def _line_of(pos: int) -> int:
            """1-based line number for a character position."""
            lo, hi = 0, len(line_starts) - 1
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if line_starts[mid] <= pos:
                    lo = mid
                else:
                    hi = mid - 1
            return lo + 1

        if self.redact_personnummer:
            for start, _end, category in _find_numbers(text):
                line_num = _line_of(start)
                findings.append(PiiFinding(
                    category=category,
                    matched_text=_FNR_MASK,
                    redacted_text=_FNR_MASK,
                    line_number=line_num,
                    context=_make_context(_FNR_MASK, line_num),
                ))

        if self.redact_emails:
            for m in _EMAIL_PATTERN.finditer(text):
                email = m.group(0)
                domain = email.split('@', 1)[1].lower()
                if email.lower() in self.email_allowlist:
                    continue
                if domain in self.email_domain_allowlist:
                    continue
                redacted = "<redacted-email>"
                line_num = _line_of(m.start())
                findings.append(PiiFinding(
                    category="email",
                    matched_text=redacted,
                    redacted_text=redacted,
                    line_number=line_num,
                    context=_make_context(redacted, line_num),
                ))

        if self.redact_passwords:
            for m in _PASSWORD_PATTERN.finditer(text):
                password_value = m.group(1)
                redacted = m.group(0).replace(password_value, "<redacted-password>")
                line_num = _line_of(m.start())
                findings.append(PiiFinding(
                    category="password",
                    matched_text=redacted,
                    redacted_text=redacted,
                    line_number=line_num,
                    context=_make_context(redacted, line_num),
                ))

        return findings

    def _apply_redactions(self, text: str) -> str:
        """Apply all redactions to text."""
        if self.redact_passwords:
            def _replace_password(m: re.Match) -> str:
                password_value = m.group(1)
                return m.group(0).replace(password_value, "<redacted-password>")
            text = _PASSWORD_PATTERN.sub(_replace_password, text)

        if self.redact_personnummer:
            for start, end, _category in reversed(_find_numbers(text)):
                text = text[:start] + _FNR_MASK + text[end:]

        if self.redact_emails:
            def _replace_email(m: re.Match) -> str:
                email = m.group(0)
                domain = email.split('@', 1)[1].lower()
                if email.lower() in self.email_allowlist:
                    return email
                if domain in self.email_domain_allowlist:
                    return email
                return "<redacted-email>"
            text = _EMAIL_PATTERN.sub(_replace_email, text)

        return text

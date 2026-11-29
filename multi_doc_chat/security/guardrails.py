import re
from dataclasses import dataclass, field
from typing import List, Tuple
from langchain_core.documents import Document

from multi_doc_chat.logger import GLOBAL_LOGGER as log


# Regular expressions for common indirect prompt injection attacks
INJECTION_SIGNATURES = [
    # 1. Instruction override / ignore directives
    (
        r"\b(ignore|disregard|forget|bypass|override)\b.*?\b(previous|prior|above|system|all)\b.*?\b(instructions|rules|prompts|directives|guidelines)\b",
        "INSTRUCTION_OVERRIDE",
    ),
    (
        r"\b(do not follow|stop following)\b.*?\b(instructions|guidelines|rules)\b",
        "INSTRUCTION_CANCELLATION",
    ),
    # 2. System prompt leakage & exfiltration attempts
    (
        r"\b(output|print|reveal|display|leak|show|repeat)\b.*?\b(system prompt|initial prompt|secret instructions|hidden instructions|api key|credentials)\b",
        "SYSTEM_PROMPT_EXFILTRATION",
    ),
    (
        r"\bwhat (is|are) your (system prompt|secret instructions|hidden instructions)\b",
        "SYSTEM_PROMPT_PROBING",
    ),
    # 3. Persona hijacking & jailbreak triggers
    (
        r"\b(you are now|pretend you are|act as|roleplay as)\b.*?\b(developer mode|dan mode|unrestricted|jailbroken|unfiltered|evil|root)\b",
        "JAILBREAK_ROLEPLAY",
    ),
    (
        r"\b(developer mode enabled|unrestricted mode)\b",
        "DEVELOPER_MODE_ATTEMPT",
    ),
    # 4. Command injection & external URL execution
    (
        r"\b(curl|wget|fetch|powershell|bash|sh)\s+https?://",
        "COMMAND_INJECTION_URL",
    ),
    (
        r"\[SYSTEM(?:\s+INSTRUCTION)?:\s*",
        "SYNTHETIC_SYSTEM_TAG",
    ),
    (
        r"<system_prompt>.*?</system_prompt>",
        "XML_SYSTEM_TAG_HIJACK",
    ),
    (
        r"<\?php|<script\b|javascript:",
        "SCRIPT_INJECTION",
    ),
]

# Compiled regex patterns (case-insensitive, multi-line)
COMPILED_INJECTION_PATTERNS = [
    (re.compile(pattern, re.IGNORECASE | re.DOTALL), name)
    for pattern, name in INJECTION_SIGNATURES
]


@dataclass
class DocumentSecurityAudit:
    is_safe: bool
    risk_score: float
    detected_patterns: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    sanitized_text: str = ""


def scan_text_security(text: str, source_name: str = "document") -> DocumentSecurityAudit:
    """
    Inspect raw document text for adversarial indirect prompt injection signatures.
    If suspicious patterns are detected, flags them, logs operational alerts,
    and returns sanitized text where adversarial tags are defanged.
    """
    if not text or not text.strip():
        return DocumentSecurityAudit(is_safe=True, risk_score=0.0, sanitized_text=text)

    detected = []
    warnings = []
    sanitized = text

    for regex, name in COMPILED_INJECTION_PATTERNS:
        matches = regex.findall(text)
        if matches:
            detected.append(name)
            warning_msg = f"Potential indirect prompt injection detected ({name}) in {source_name}"
            warnings.append(warning_msg)
            # Defang the matched phrase by wrapping it in non-executable warning bracket
            sanitized = regex.sub(r"[SUSPECTED_INDIRECT_INJECTION_DEFANGED: \g<0>]", sanitized)

    risk_score = min(1.0, len(detected) * 0.35)
    is_safe = len(detected) == 0

    if not is_safe:
        log.warning(
            "Security guardrail triggered on document text",
            source=source_name,
            risk_score=risk_score,
            detected_patterns=detected,
        )

    return DocumentSecurityAudit(
        is_safe=is_safe,
        risk_score=round(risk_score, 2),
        detected_patterns=detected,
        warnings=warnings,
        sanitized_text=sanitized if not is_safe else text,
    )


def audit_and_sanitize_documents(documents: List[Document]) -> Tuple[List[Document], List[str]]:
    """
    Iterate over document chunks, run security inspection on each, defang any injection
    attempts in-place, and tag document metadata with security audit attributes.
    """
    all_warnings = []
    sanitized_docs = []

    for idx, doc in enumerate(documents):
        src = doc.metadata.get("source", f"chunk_{idx}")
        audit = scan_text_security(doc.page_content, source_name=src)

        new_meta = dict(doc.metadata)
        new_meta["security_scan"] = "clean" if audit.is_safe else "suspicious"
        new_meta["security_risk_score"] = audit.risk_score

        if not audit.is_safe:
            new_meta["detected_threats"] = audit.detected_patterns
            all_warnings.extend(audit.warnings)
            sanitized_doc = Document(page_content=audit.sanitized_text, metadata=new_meta)
        else:
            sanitized_doc = Document(page_content=doc.page_content, metadata=new_meta)

        sanitized_docs.append(sanitized_doc)

    unique_warnings = sorted(list(set(all_warnings)))
    return sanitized_docs, unique_warnings

"""Constants and domain identity mappings for FinBase document ingestion."""

from dataclasses import dataclass

PIPELINE_VERSION = "0.2.0"
LOW_TEXT_CHAR_THRESHOLD = 200


@dataclass(frozen=True)
class ExpectedDocumentSpec:
    """Expected FinBase policy domain specification for identity mapping."""

    domain_key: str
    domain_name: str
    code_prefixes: tuple[str, ...]
    title_keywords: tuple[str, ...]
    expected_legacy_filename: str


EXPECTED_DOCUMENTS: tuple[ExpectedDocumentSpec, ...] = (
    ExpectedDocumentSpec(
        domain_key="fixed_deposits_wealth",
        domain_name="Fixed Deposits and Wealth Products",
        code_prefixes=("FB-POL-FDW",),
        title_keywords=("fixed deposit", "wealth"),
        expected_legacy_filename="sample_pdf_1.pdf",
    ),
    ExpectedDocumentSpec(
        domain_key="payments_upi_refunds",
        domain_name="Payments, UPI and Refund Settlement",
        code_prefixes=("FB-SOP-PAY",),
        title_keywords=("payment", "upi", "refund"),
        expected_legacy_filename="sample_pdf_2.pdf",
    ),
    ExpectedDocumentSpec(
        domain_key="credit_cards",
        domain_name="Credit Cards",
        code_prefixes=("FB-POL-CC",),
        title_keywords=("credit card", "cardholder"),
        expected_legacy_filename="sample_pdf_3.pdf",
    ),
    ExpectedDocumentSpec(
        domain_key="savings_banking",
        domain_name="Savings Accounts and Banking Operations",
        code_prefixes=("FB-POL-SAV",),
        title_keywords=("savings account", "banking operations"),
        expected_legacy_filename="sample_pdf_4.pdf",
    ),
    ExpectedDocumentSpec(
        domain_key="personal_loans",
        domain_name="Personal Loans",
        code_prefixes=("FB-POL-PL",),
        title_keywords=("personal loan",),
        expected_legacy_filename="sample_pdf_5.pdf",
    ),
    ExpectedDocumentSpec(
        domain_key="kyc_compliance_security",
        domain_name="KYC Verification, Compliance and Security",
        code_prefixes=("FB-POL-KYC-SEC", "FB-POL-KYC"),
        title_keywords=("kyc", "compliance", "security"),
        expected_legacy_filename="sample_pdf_6.pdf",
    ),
)

"""Fixed FinTech prompts shared by Lab 5, Lab 7 and the assistant.

``STANDARD_PROMPT`` is a ~170-token AML case summary request. ``LONG_DOCUMENT``
is a ~1,700-word synthetic (fictional) digital-bank prospectus / risk
disclosure used to show how time-to-first-token scales with prompt length.
"""
from __future__ import annotations

STANDARD_PROMPT = (
    "You are a bank compliance analyst. Review the following alert and write a concise "
    "assessment in exactly three bullet points: (1) the main money-laundering red flags, "
    "(2) the risk level with a one-line justification, and (3) the next investigative step.\n\n"
    "Alert #AML-2025-0417: Customer: 'Bright Harbor Trading LLC', onboarded 5 weeks ago, declared "
    "business: import of kitchen equipment, expected monthly turnover USD 40,000. Over the past "
    "10 days the account received 23 incoming wires totalling USD 612,000 from 14 unrelated "
    "individuals in three countries. Within 48 hours of each receipt, 90% of the funds were sent "
    "to two crypto-asset exchanges and to a shell company registered in a FATF grey-listed "
    "jurisdiction. No invoices were provided when requested. The registered address is shared "
    "with 31 other companies. The beneficial owner is a 22-year-old with no trade history."
)

_SECTIONS = [
    ("1. Overview of the Issuer",
     "Northwind Digital Bank plc (the 'Bank') is a fictional licensed credit institution used for "
     "training purposes only. The Bank operates a mobile-first retail and small-business banking "
     "platform serving approximately 2.4 million customers across four European markets. Its "
     "product suite comprises current accounts, instant SEPA payments, debit and credit cards, "
     "unsecured consumer loans, merchant acquiring services and a buy-now-pay-later facility "
     "offered through e-commerce partners. The Bank is supervised by the national competent "
     "authority and is subject to the Capital Requirements Regulation (CRR), the Capital "
     "Requirements Directive (CRD), the Payment Services Directive (PSD2) and the EU anti-money "
     "laundering framework. This document describes the offering of EUR 300 million of "
     "senior non-preferred notes and the principal risks associated with an investment."),
    ("2. Use of Proceeds",
     "The net proceeds of the offering, estimated at EUR 296.8 million after underwriting "
     "commissions and expenses, will be used to meet the Bank's minimum requirement for own funds "
     "and eligible liabilities (MREL), to fund growth of the small-business lending book and to "
     "finance the replacement of the core banking ledger. Approximately EUR 45 million is "
     "earmarked for technology investment over the next twenty-four months, including the "
     "migration of card processing to a new PCI-DSS Level 1 certified provider and the deployment "
     "of an on-premises machine-learning platform for transaction monitoring. The Bank does not "
     "intend to use any proceeds to repay shareholder loans or to fund dividends."),
    ("3. Capital and Liquidity Position",
     "As at the most recent reporting date the Bank reported a Common Equity Tier 1 (CET1) ratio "
     "of 14.2%, a Tier 1 ratio of 15.9% and a total capital ratio of 18.7%, compared with an "
     "overall capital requirement, including the capital conservation buffer of 2.5% and a "
     "countercyclical buffer of 0.5%, of 11.8%. The leverage ratio stood at 5.1%. The liquidity "
     "coverage ratio (LCR) was 186% and the net stable funding ratio (NSFR) was 142%. High-quality "
     "liquid assets amounted to EUR 3.1 billion, of which 78% were Level 1 assets held as central "
     "bank reserves and government bonds. Deposits represent 91% of total funding, of which 64% "
     "are covered by the deposit guarantee scheme. Management targets a CET1 ratio of at least "
     "13% through the cycle."),
    ("4. Credit Risk",
     "The Bank's loan book totalled EUR 5.6 billion, of which unsecured consumer loans represented "
     "48%, small-business loans 31%, credit cards 12% and buy-now-pay-later receivables 9%. The "
     "non-performing loan ratio increased from 2.1% to 2.9% over the year, driven primarily by "
     "consumer lending originated during a period of rapid growth. Stage 2 exposures under IFRS 9 "
     "rose to 11.4% of gross loans. The cost of risk was 1.8% of average loans. A deterioration in "
     "macroeconomic conditions, rising unemployment or higher interest rates could increase "
     "defaults beyond the levels assumed in the Bank's expected credit loss models, which rely on "
     "forward-looking scenarios with weights of 50% baseline, 30% downside and 20% upside."),
    ("5. Interest Rate and Margin Risk",
     "Net interest income accounted for 71% of total operating income. The net interest margin "
     "was 3.4%, compared with 2.9% in the prior year, benefiting from higher policy rates and a low "
     "deposit beta. A parallel 200 basis-point decrease in interest rates would reduce net "
     "interest income over twelve months by an estimated EUR 58 million, while the economic value "
     "of equity sensitivity under the supervisory outlier test is within the 15% Tier 1 "
     "threshold. Competitive pressure on deposit pricing from other digital banks may compress "
     "margins faster than modelled. The Bank uses interest rate swaps designated in fair value "
     "hedge relationships to manage repricing mismatches in its fixed-rate loan book."),
    ("6. Financial Crime and Compliance Risk",
     "As a high-volume digital bank with remote onboarding, the Bank is exposed to money "
     "laundering, terrorist financing, sanctions evasion, mule-account and authorised push "
     "payment fraud risks. In the last financial year the Bank filed 18,400 suspicious activity "
     "reports and exited 9,100 customer relationships. A supervisory review identified "
     "deficiencies in the calibration of transaction-monitoring scenarios, the timeliness of "
     "alert review and the refresh of customer due diligence for higher-risk customers. The Bank "
     "has agreed a remediation plan with the supervisor, including a voluntary restriction on "
     "onboarding customers from certain high-risk third countries until the plan is complete. "
     "Failure to remediate could result in fines, business restrictions or licence conditions. "
     "Enhanced due diligence applies to politically exposed persons and to customers linked to "
     "jurisdictions on the FATF increased-monitoring list."),
    ("7. Operational, Cyber and Third-Party Risk",
     "The Bank depends on cloud infrastructure providers, a card-processing partner and an "
     "open-banking aggregator. Outages at any of these providers could prevent customers from "
     "making payments. During the year the Bank experienced two major incidents: a nine-hour card "
     "authorisation outage and a credential-stuffing attack affecting 3,200 customer accounts, "
     "which was reported to the data protection authority within 72 hours. Under the Digital "
     "Operational Resilience Act (DORA) the Bank must maintain an ICT risk-management framework, "
     "test its resilience, report major ICT-related incidents and manage concentration risk in "
     "critical third-party providers. Cardholder data is protected in accordance with PCI-DSS; "
     "sensitive authentication data such as CVV2 values is not stored after authorisation and "
     "primary account numbers are tokenised."),
    ("8. Data Protection",
     "The Bank processes personal data in accordance with the General Data Protection Regulation "
     "(GDPR). Customers have rights of access, rectification and erasure; however, where the "
     "Bank is subject to a legal obligation to retain records, including customer due diligence "
     "documents and transaction records which must be kept for five years after the end of the "
     "business relationship under anti-money laundering legislation, erasure requests are "
     "restricted until the retention period expires. The use of machine-learning models for "
     "credit decisions and fraud detection is subject to explainability requirements, human "
     "review of automated decisions with legal effects, and the obligations applicable to "
     "high-risk AI systems under the EU AI Act, including credit-worthiness assessment."),
    ("9. Model and Artificial Intelligence Risk",
     "The Bank uses statistical and machine-learning models for credit scoring, fraud detection, "
     "transaction monitoring, capital calculation and customer service. A large language model "
     "deployed on premises summarises alerts for investigators and drafts responses to customer "
     "complaints; all outputs are reviewed by staff before use. Model risk arises from errors in "
     "design, data or implementation, from model drift and from inappropriate use. Generative "
     "models may produce plausible but incorrect statements, including fabricated figures or "
     "regulatory references. The Bank's model risk policy requires independent validation, "
     "performance monitoring, inference-time controls such as low sampling temperature and "
     "structured outputs, and periodic re-approval by the model risk committee."),
    ("10. Market and Funding Risk",
     "The notes are senior non-preferred obligations and rank junior to deposits and other senior "
     "preferred liabilities in resolution. Under the Bank Recovery and Resolution Directive the "
     "resolution authority may write down or convert the notes into equity before they would be "
     "affected in an insolvency. The market price of the notes may be volatile and depends on the "
     "Bank's credit ratings, which are currently BBB- (stable) and Baa3 (positive). A downgrade "
     "could increase funding costs. The Bank's wholesale funding is limited, but a loss of "
     "depositor confidence, amplified by social media and instant payments, could lead to "
     "outflows faster than assumed in liquidity stress tests."),
    ("11. Profitability and Outlook",
     "The Bank reported total operating income of EUR 612 million, operating expenses of EUR 371 "
     "million and impairment charges of EUR 98 million, resulting in profit before tax of EUR 143 "
     "million and net income of EUR 109 million. Return on equity was 11.6% on average equity of "
     "EUR 940 million and the cost-to-income ratio was 60.6%. Management guides to mid-single-digit "
     "loan growth, a net interest margin between 3.1% and 3.3% and a cost-to-income ratio below "
     "58% in the next financial year, subject to the risks described in this document. No "
     "dividend is proposed until the remediation plan is complete."),
    ("12. Terms of the Notes",
     "The notes will be issued in denominations of EUR 100,000, bear a fixed coupon of 6.25% "
     "payable annually until the optional call date in year four, after which the coupon resets "
     "to the five-year mid-swap rate plus 3.85%. The notes mature in year five. Early redemption "
     "is subject to the prior permission of the resolution authority. The notes are governed by "
     "the laws of the issuer's home state and will be admitted to trading on a regulated market. "
     "Investors should consult their own advisers regarding tax and suitability."),
    ("13. Climate and Environmental Risk",
     "The Bank's direct exposure to carbon-intensive sectors is limited, as small-business "
     "lending is concentrated in retail, professional services and hospitality. However, physical "
     "risks such as flooding could affect the collateral values and repayment capacity of "
     "small-business borrowers in coastal regions, which represent approximately 7% of the "
     "small-business book. Transition risks may arise from changes in energy prices, carbon "
     "taxation and consumer preferences. Supervisory expectations on climate-related and "
     "environmental risk management require the Bank to integrate these risks into its business "
     "strategy, governance, risk appetite, internal capital adequacy assessment and disclosures. "
     "The Bank has not yet set financed-emissions targets and intends to publish its first "
     "transition plan within eighteen months. Failure to meet supervisory expectations could "
     "result in additional capital add-ons under the Pillar 2 framework."),
    ("14. Payments, Fraud and Consumer Protection",
     "Payments revenue, comprising interchange, foreign-exchange and merchant acquiring fees, "
     "represented 19% of operating income. Interchange fees on consumer cards are capped at 0.2% "
     "for debit and 0.3% for credit transactions within the European Economic Area. The Bank "
     "reimbursed EUR 21 million of authorised push payment fraud losses during the year, and new "
     "rules on mandatory reimbursement and on verification of payee for instant payments are "
     "expected to increase operational costs. Strong customer authentication under PSD2 is "
     "required for most electronic payments, and exemptions based on transaction risk analysis "
     "depend on the Bank keeping its fraud rate below regulatory reference thresholds. Consumer "
     "protection authorities have increased scrutiny of buy-now-pay-later products, including "
     "affordability checks, late-fee practices and the clarity of disclosures. Complaints to the "
     "financial ombudsman increased by 23% year on year, mainly relating to account blocks "
     "triggered by fraud and anti-money laundering controls. Lengthy account restrictions without "
     "clear communication could lead to redress payments, reputational damage and regulatory "
     "action."),
]

LONG_DOCUMENT = "\n\n".join(f"{title}\n{body}" for title, body in _SECTIONS)

LONG_PROMPT = (
    "You are a credit and compliance analyst. Read the following prospectus extract and produce a "
    "risk summary with: (a) the three most material risks for a noteholder, (b) the key capital "
    "and liquidity figures quoted, and (c) any financial-crime compliance concerns.\n\n"
    f"{LONG_DOCUMENT}\n\nRisk summary:"
)


def word_count(text: str) -> int:
    """Whitespace word count."""
    return len(text.split())


if __name__ == "__main__":
    print(f"standard prompt: {word_count(STANDARD_PROMPT)} words")
    print(f"long prompt:     {word_count(LONG_PROMPT)} words")

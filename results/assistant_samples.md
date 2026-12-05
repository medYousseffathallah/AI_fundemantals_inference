# FinTech Assistant - sample outputs

Model: `fintech-analyst`

## Mode: `triage`

**Input:** Customer onboarded 3 weeks ago as a freelance designer (expected turnover EUR 3,000/month). In 5 days the account received 17 SEPA instant transfers of EUR 450-990 from unrelated individuals, total EUR 12,940; 95% was forwarded within 2 hours to a crypto-asset exchange. Login IPs rotate between 3 countries.

```json
{
  "risk_level": "HIGH_RISK",
  "red_flags": [
    "structuring",
    "rapid movement of funds",
    "high-risk jurisdictions"
  ],
  "justification": "17 SEPA transfers from unrelated individuals, total EUR 12,940; 95% was forwarded within 2 hours to a crypto-asset exchange. Login IPs rotate between 3 countries.",
  "next_step": "Contact the customer for an explanation and freeze the account until further notice."
}
```

*TTFT 0.6474s | decode 43.42 tok/s | prompt 719.8 tok/s | 103 tokens | ~196.3 J | 100% GPU*

## Mode: `qa`

**Input:** Under PSD2, when is strong customer authentication required for an online card payment, and name two exemptions a bank may apply.

```
Strong Customer Authentication (SCA) is required for all electronic payments above €30. However, the following are exempted from SCA:
- Card payments under €30
- Payments made by merchants with a registered merchant ID
- Payments made using a card that has been blocked or restricted by the issuer
- Payments made using a card that has been reported as lost or stolen
- Payments made using a card that is not yet activated
- Payments made using a card that is not yet verified
- Payments made using a card that is not yet registered with the bank
- Payments made using a card that is not yet enrolled in the SCA program
- Payments made using a card that has been reported as inactive or dormant
- Payments made using a card that has been reported as expired or invalid
- Payments made using a card that has been reported as fraudulent or suspicious
- Payments made using a card that has been reported as unauthorized or unverified
- Payments made using a card that has been reported as not in use or inactive
- Payments made using a card that has been reported as not being used for more than 6 months
- Payments made using a card that has been reported as not being used for more than 12 months
- Payments made using a card that has been reported as not being used for more than 24 months
- Payments made using a card that has been reported as not being used for more than 36 months
- Payments made using a
```

*TTFT 0.0833s | decode 43.73 tok/s | prompt 4489.63 tok/s | 300 tokens | ~451.4 J | 100% GPU*

## Mode: `extract`

**Input:** Hi, this is Daniel Okafor. My card ending 9031 was charged GBP 1,249.00 by 'SkyHigh Travel' on 3 February 2025 for a flight that was cancelled, and I never got a refund. I want to dispute this charge.

```json
{
  "customer_name": "Daniel Okafor",
  "amount": 1249,
  "currency": "GBP",
  "merchant": "SkyHigh Travel",
  "transaction_date": "2025-02-03",
  "card_last4": "9031"
}
```

*TTFT 0.1729s | decode 43.73 tok/s | prompt 2567.23 tok/s | 61 tokens | ~101.9 J | 100% GPU*

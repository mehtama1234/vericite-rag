# NIST AI Risk Management Framework (AI RMF 1.0)

## Overview and Scope

The NIST Artificial Intelligence Risk Management Framework (AI RMF 1.0, published January 2023 as NIST AI 100-1) is a voluntary, rights-preserving, non-sector-specific guidance document designed to help organizations design, develop, deploy, and use AI systems responsibly. It structures AI risk management around socio-technical lifecycles rather than treating models as isolated software artifacts.

## Core Functions

The AI RMF Core is organized into four interdependent functions: Govern, Map, Measure, and Manage.

### Govern

Govern is a cross-cutting function that is infused throughout AI risk management and enables the other three functions. It establishes organizational policies, accountability structures, risk tolerances, legal and regulatory compliance mappings, and workforce diversity and training programs. Leadership must define clear roles for AI actors, establish escalation paths for incidents, and maintain third-party vendor oversight throughout the model supply chain.

### Map

Map establishes the context to frame risks related to an AI system. Teams document the intended purpose, deployment environment, stakeholder expectations, and potential negative impacts before and during development. Mapping explicitly catalogues data provenance, model assumptions, system boundaries, and failure modes under out-of-distribution inputs.

### Measure

Measure employs quantitative, qualitative, or mixed-method tools, techniques, and methodologies to analyze, assess, benchmark, and monitor AI risk and related impacts. Measurement activities include independent red-teaming, subgroup disaggregation tests, calibration checks, robustness stress testing, and continuous post-deployment telemetry. Metrics must be tied to the trustworthiness characteristics identified during the Map phase.

### Manage

Manage allocates risk resources to mapped and measured risks on a regular basis and as defined by the Govern function. Risk treatment options include mitigation, transfer, avoidance, or documented acceptance. Manage also defines incident response playbooks, rollback triggers, model decommissioning procedures, and feedback loops from affected end users.

## Trustworthiness Characteristics

NIST AI RMF 1.0 defines seven characteristics of trustworthy AI systems:

1. **Valid and Reliable**: Accuracy, robustness, and generalizability across expected and edge-case operational conditions. Validity is a necessary foundation; an invalid system cannot be considered trustworthy.
2. **Safe**: AI systems should not, under defined conditions, lead to a state in which human life, health, property, or the environment is endangered.
3. **Secure and Resilient**: Systems must withstand adversarial attacks such as data poisoning, evasion, and model extraction, and recover gracefully from unexpected disruptions.
4. **Accountable and Transparent**: Clear documentation of training data, evaluation results, limitations, and decision provenance enables meaningful oversight by operators and affected individuals.
5. **Explainable and Interpretable**: Explainability describes the mechanisms underlying an AI output, while interpretability captures the meaning of an output in the context of its designed functional purpose.
6. **Privacy-Enhanced**: Safeguards such as data minimization, differential privacy, and access controls protect personal autonomy and prevent unauthorized memorization or leakage.
7. **Fair with Harmful Bias Managed**: Organizations must address systemic, computational, and human-cognitive biases across the full lifecycle, not merely via post-hoc statistical parity adjustments.

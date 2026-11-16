# AETERNA - HIPAA and GDPR Compliance Checklist

This document provides a high-level checklist for ensuring that the AETERNA application complies with the Health Insurance Portability and Accountability Act (HIPAA) and the General Data Protection Regulation (GDPR). This is not an exhaustive list and should be reviewed by a qualified legal professional.

## 1. Data Governance and Management

- [ ] **Data Classification:** All data should be classified according to its sensitivity (e.g., Public, Internal, Confidential, Restricted).
- [ ] **PHI/PII Identification:** Clearly identify all Protected Health Information (PHI) under HIPAA and Personal Identifiable Information (PII) under GDPR.
- [ ] **Data Minimization:** Collect and process only the data that is absolutely necessary for the intended purpose.
- [ ] **Data Retention Policy:** Define and implement a data retention policy that specifies how long data is stored and when it is deleted.
- [ ] **Data Processing Agreements (DPAs):** Ensure that DPAs are in place with all third-party vendors that process PHI/PII.

## 2. Security Safeguards

- [ ] **Access Control:** Implement role-based access control (RBAC) to ensure that users can only access the data they are authorized to see.
- [ ] **Encryption:** All PHI/PII must be encrypted both in transit (e.g., using TLS) and at rest (e.g., using AES-256).
- [ ] **Audit Logging:** Maintain detailed audit logs of all access to and modifications of PHI/PII.
- [ ] **Secure Development Lifecycle (SDL):** Integrate security into all phases of the software development lifecycle.
- [ ] **Vulnerability Management:** Regularly scan for and remediate vulnerabilities in the application and infrastructure.
- [ ] **Breach Notification Plan:** Have a clear plan in place for responding to and reporting data breaches in accordance with HIPAA and GDPR requirements.

## 3. User Rights and Consent

- [ ] **Lawful Basis for Processing:** Ensure that there is a lawful basis for all data processing activities under GDPR (e.g., consent, contract, legitimate interest).
- [ ] **Informed Consent:** Obtain explicit and informed consent from users before collecting and processing their PHI/PII.
- [ ] **Right to Access:** Provide users with a mechanism to access their data and obtain a copy of it.
- [ ] **Right to Rectification:** Allow users to correct any inaccurate or incomplete data.
- [ ] **Right to Erasure (Right to be Forgotten):** Provide a mechanism for users to request the deletion of their data.
- [ ] **Data Portability:** Allow users to obtain and reuse their data for their own purposes across different services.
- [ ] **Privacy Policy:** Maintain a clear and comprehensive privacy policy that is easily accessible to users.

## 4. Model Governance and Explainability (XAI)

- [ ] **Model Transparency:** Document the purpose, inputs, outputs, and logic of all machine learning models.
- [ ] **Bias Detection and Mitigation:** Regularly test models for bias and implement strategies to mitigate it.
- [ ] **Explainable AI (XAI):** Provide users with clear and understandable explanations for model-driven decisions, as implemented with the SHAP module.
- [ ] **Right to Human Review:** For high-stakes decisions, provide users with the right to have a human review the automated decision.

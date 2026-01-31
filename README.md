# Legislative Dissonance: A Game-Theoretic Audit of Global AI Policy

**By:** Aazmir Ahmed Bhatti

## Abstract
As Artificial Intelligence regulation matures, distinct geopolitical strategic fingerprints are emerging. This project applies forensic linguistics and game theory (SHAP) to mathematically audit the divergent priorities of the **European Union** (Rights-Based), the **United States** (Security-Based), and **Pakistan** (Growth-Based).

By modeling legal texts as high dimensional data, I utilize XGBoost classifiers and Shapley Additive Explanations to isolate the specific vocabulary that drives regulatory classification in each jurisdiction. This work aligns with recent research on *Relational Dissonance* and *Network Pluralism*, offering a computational metric for legislative intent.

## 1. Theoretical Framework: Explainable AI and Democratic Accountability
In the context of AI in Democracy, transparency is not merely a technical requirement but a political necessity. As governments increasingly deploy algorithmic systems to categorize risk and enforce policy, the black box nature of these models poses a threat to due process. Explainable AI (XAI) serves as a forensic tool to dismantle this opacity. By applying game-theoretic methods such as Shapley Additive Explanations (SHAP), we can mathematically attribute a model’s decision to specific input features.

For this project, I apply XAI not to a neural network, but to the law itself. By training classifiers to distinguish between legal frameworks (EU, US, Pakistan) and then explaining *why* the model made those distinctions, I expose the "Legislative Dissonance" the gap between a law’s stated goals and its underlying semantic bias. This approach transforms XAI from a debugging tool into a mechanism for democratic accountability, allowing us to audit the vocabulary of power.

## 2. Key Findings: The Strategic Fingerprint
To visualize macro-level divergence, I computed the Regulatory Fingerprint of each jurisdiction by normalizing keyword density across five strategic vectors.

<img width="3000" height="3000" alt="global_radar_comparison" src="https://github.com/user-attachments/assets/f0112ad8-56aa-4963-8c21-ae065852b41c" />

**Figure 1: The Regulatory Fingerprint.** A radar chart comparing the normalized keyword density across five strategic vectors for the EU, USA, and Pakistan. The visualization reveals distinct governance models: the European Union (Blue) exhibits a structural bias toward **Regulation** and **Rights**, confirming its focus on ex-ante compliance. The United States (Red) demonstrates a unilateral focus on **Security**, framing AI primarily through the lens of defense and executive oversight. In contrast, Pakistan (Green) represents a global south profile, with a semantic emphasis on **Innovation** and **Infrastructure**, prioritizing adoption and ecosystem growth over restrictive control.

## 3. Forensic Deep-Dive: SHAP Analysis
Using TreeExplainer, I calculated the marginal log-odds contribution (Shapley Values) for every token in the legislative corpus. The following Beeswarm plots reveal the trigger words that define each legal system.

### 3.1 European Union: The Bureaucracy of Risk
<img width="2272" height="2268" alt="shap_EU" src="https://github.com/user-attachments/assets/58cd7dec-b625-41d0-8c16-b2f1ff4b7821" />

**Figure 2a: Forensic Vocabulary of the EU AI Act.** The beeswarm plot identifies the tokens with the highest positive Shapley values for the European dataset. The dominance of modal verbs such as *shall* and *ensure*, alongside terms like *prohibited* and *risk*, mathematically confirms the Act's prescriptive nature. The model relies on these obligation markers to classify text as European, reflecting a governance style built on rigid legal constraints.

### 3.2 United States: The Securitization of AI
<img width="2278" height="2268" alt="shap_USA" src="https://github.com/user-attachments/assets/bbbb3b4b-3c40-4738-a6fc-9dfd99270f92" />

**Figure 2b: Forensic Vocabulary of US Executive Order 14110.** The analysis reveals that US policy is linguistically defined by the Executive Branch. Terms such as *secretary*, *order*, *federal*, and *intelligence* are the primary drivers of classification. Unlike the EU's focus on "risk," the US framework is driven by "agency," indicating a regulatory approach enforced through federal oversight and national security mandates rather than parliamentary legislation.

### 3.3 Pakistan: The Aspirational Framework
<img width="2274" height="2268" alt="shap_Pakistan" src="https://github.com/user-attachments/assets/8edf4dc6-6c77-4c07-af91-5bf357ad20a3" />

**Figure 2c: Forensic Vocabulary of Pakistan’s National AI Policy.** The SHAP values for the Pakistan dataset diverge sharply from the Global North. High-impact tokens include *adoption*, *awareness*, *talent*, and *ecosystem*. The absence of punitive vocabulary (e.g., *prohibited*, *penalty*) and the prevalence of developmental terms quantifies a growth first strategy, characteristic of an emerging economy seeking to leverage AI for digital transformation rather than containment.

## 4. Theoretical Alignment
This project directly implements concepts from the Telos Lab's 2025-2026 research agenda:

* **Relational Dissonance:** Just as Gulay & Coupette (2026) identify dissonance in human-AI interaction, this project identifies **Legislative Dissonance**—the semantic gap between a law's stated neutral purpose and its actual classification bias. link: https://arxiv.org/abs/2509.15836
* **Network Pluralism:** This project adds a **Semantic Layer** to the lab's "Multi-Perspective Modeling" (Pünder & Coupette, 2025). By treating legal tokens as game-theoretic players, we provide a feature-importance view that complements traditional citation-network analysis.
* **Principled Evaluations:** SHAP was selected over simpler proxies (LIME) because it satisfies the axioms of *efficiency* and *symmetry*, ensuring a rigorous audit of democratic legislation (Coupette et al., 2025).

## 5. References

**Research Publications**
1.  Gulay, E., Picco, E., Glerean, E., & Coupette, C. (2026). *Relational Dissonance in Human-AI Interactions: The Case of Knowledge Work*. ACM CHI Conference on Human Factors in Computing (CHI).
2.  Pünder, T., & Coupette, C. (2025). *The Power of Network Pluralism: Multi-Perspective Modeling of Heterogeneous Legal Document Networks*. arXiv preprint arXiv:2512.05679.
3.  Coupette, C., Wayland, J., Simons, E., & Rieck, B. (2025). *No Metric to Rule Them All: Toward Principled Evaluations of Graph-Learning Datasets*. International Conference on Machine Learning (ICML).
4.  Lundberg, S. M., & Lee, S. I. (2017). *A Unified Approach to Interpreting Model Predictions*. Advances in Neural Information Processing Systems.

**Legal Frameworks**
5.  *Regulation (EU) 2024/1689 of the European Parliament and of the Council laying down harmonised rules on artificial intelligence (Artificial Intelligence Act)*. Official Journal of the European Union.
6.  *Executive Order 14110: Safe, Secure, and Trustworthy Development and Use of Artificial Intelligence*. The White House (October 30, 2023).
7.  *National Artificial Intelligence Policy (Draft)*. Ministry of IT & Telecom, Government of Pakistan (2023).

## 6. Reproduction

**Prerequisites**
```bash
pip install shap xgboost scikit-learn matplotlib beautifulsoup4 pypdf "numpy<2.0"

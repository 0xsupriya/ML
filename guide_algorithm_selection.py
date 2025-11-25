"""
🎯 ALGORITHM SELECTION GUIDE
How to choose the right ML algorithm for your problem
"""

print("=" * 70)
print("🎯 HOW TO CHOOSE THE RIGHT ML ALGORITHM")
print("=" * 70)

# ════════════════════════════════════════════════════════════════
# STEP 1: IDENTIFY YOUR PROBLEM TYPE
# ════════════════════════════════════════════════════════════════

print("""
╔══════════════════════════════════════════════════════════════════════╗
║  STEP 1: WHAT ARE YOU TRYING TO PREDICT?                            ║
╠══════════════════════════════════════════════════════════════════════╣
║                                                                      ║
║  Ask yourself: "What is my OUTPUT (y)?"                             ║
║                                                                      ║
║  ┌─────────────────────────────────────────────────────────────┐    ║
║  │                                                             │    ║
║  │  Is your output a NUMBER?          Is your output a LABEL?  │    ║
║  │  (price, salary, temperature)      (yes/no, cat/dog, spam)  │    ║
║  │           ↓                                 ↓               │    ║
║  │      REGRESSION                      CLASSIFICATION         │    ║
║  │                                                             │    ║
║  └─────────────────────────────────────────────────────────────┘    ║
║                                                                      ║
║  Don't have labels at all? Want to find groups?                     ║
║           ↓                                                          ║
║      CLUSTERING (Unsupervised)                                       ║
║                                                                      ║
╚══════════════════════════════════════════════════════════════════════╝
""")

# ════════════════════════════════════════════════════════════════
# DECISION FLOWCHART
# ════════════════════════════════════════════════════════════════

print("""
╔══════════════════════════════════════════════════════════════════════╗
║  STEP 2: ALGORITHM DECISION FLOWCHART                               ║
╠══════════════════════════════════════════════════════════════════════╣
║                                                                      ║
║                        START HERE                                    ║
║                            │                                         ║
║                            ▼                                         ║
║              ┌─────────────────────────┐                            ║
║              │ Do you have LABELED     │                            ║
║              │ data? (known answers)   │                            ║
║              └───────────┬─────────────┘                            ║
║                    │           │                                     ║
║                   YES          NO                                    ║
║                    │           │                                     ║
║                    ▼           ▼                                     ║
║         ┌──────────────┐  ┌──────────────┐                          ║
║         │  SUPERVISED  │  │ UNSUPERVISED │                          ║
║         └──────┬───────┘  └──────┬───────┘                          ║
║                │                 │                                   ║
║                ▼                 ▼                                   ║
║    ┌───────────────────┐    K-MEANS                                 ║
║    │ Output = NUMBER?  │    CLUSTERING                              ║
║    └─────────┬─────────┘                                            ║
║         │         │                                                  ║
║        YES        NO                                                 ║
║         │         │                                                  ║
║         ▼         ▼                                                  ║
║    REGRESSION  CLASSIFICATION                                        ║
║                                                                      ║
╚══════════════════════════════════════════════════════════════════════╝
""")

# ════════════════════════════════════════════════════════════════
# ALGORITHM CHEAT SHEET
# ════════════════════════════════════════════════════════════════

print("""
╔══════════════════════════════════════════════════════════════════════╗
║  🎯 ALGORITHM CHEAT SHEET                                           ║
╠══════════════════════════════════════════════════════════════════════╣
║                                                                      ║
║  ══════════════════ REGRESSION (Predict Numbers) ═════════════════  ║
║                                                                      ║
║  ┌────────────────────┬──────────────────────────────────────────┐  ║
║  │ ALGORITHM          │ WHEN TO USE                              │  ║
║  ├────────────────────┼──────────────────────────────────────────┤  ║
║  │ Linear Regression  │ • Simple, linear relationship            │  ║
║  │                    │ • Fast, interpretable                    │  ║
║  │                    │ • Example: Salary vs Experience          │  ║
║  ├────────────────────┼──────────────────────────────────────────┤  ║
║  │ Decision Tree      │ • Non-linear relationships               │  ║
║  │ Regressor          │ • Need to explain decisions              │  ║
║  │                    │ • Example: House prices                  │  ║
║  ├────────────────────┼──────────────────────────────────────────┤  ║
║  │ Random Forest      │ • Complex patterns                       │  ║
║  │ Regressor          │ • Need high accuracy                     │  ║
║  │                    │ • Example: Stock prices                  │  ║
║  └────────────────────┴──────────────────────────────────────────┘  ║
║                                                                      ║
║  ════════════════ CLASSIFICATION (Predict Labels) ════════════════  ║
║                                                                      ║
║  ┌────────────────────┬──────────────────────────────────────────┐  ║
║  │ ALGORITHM          │ WHEN TO USE                              │  ║
║  ├────────────────────┼──────────────────────────────────────────┤  ║
║  │ Logistic           │ • Binary (Yes/No) problems               │  ║
║  │ Regression         │ • Simple, fast                           │  ║
║  │                    │ • Example: Spam detection                │  ║
║  ├────────────────────┼──────────────────────────────────────────┤  ║
║  │ Decision Tree      │ • Need explainable rules                 │  ║
║  │                    │ • Multiple categories                    │  ║
║  │                    │ • Example: Loan approval                 │  ║
║  ├────────────────────┼──────────────────────────────────────────┤  ║
║  │ Random Forest      │ • Need high accuracy                     │  ║
║  │                    │ • Complex patterns                       │  ║
║  │                    │ • Example: Disease diagnosis             │  ║
║  ├────────────────────┼──────────────────────────────────────────┤  ║
║  │ SVM                │ • Clear margin between classes           │  ║
║  │                    │ • Works well with many features          │  ║
║  │                    │ • Example: Face recognition              │  ║
║  ├────────────────────┼──────────────────────────────────────────┤  ║
║  │ KNN                │ • Simple, no training needed             │  ║
║  │                    │ • Similar items should be close          │  ║
║  │                    │ • Example: Recommendation                │  ║
║  └────────────────────┴──────────────────────────────────────────┘  ║
║                                                                      ║
║  ═══════════════ CLUSTERING (Find Groups) ════════════════════════  ║
║                                                                      ║
║  ┌────────────────────┬──────────────────────────────────────────┐  ║
║  │ ALGORITHM          │ WHEN TO USE                              │  ║
║  ├────────────────────┼──────────────────────────────────────────┤  ║
║  │ K-Means            │ • Group similar items                    │  ║
║  │                    │ • Know approximate number of groups      │  ║
║  │                    │ • Example: Customer segments             │  ║
║  └────────────────────┴──────────────────────────────────────────┘  ║
║                                                                      ║
╚══════════════════════════════════════════════════════════════════════╝
""")

# ════════════════════════════════════════════════════════════════
# REAL EXAMPLES
# ════════════════════════════════════════════════════════════════

print("""
╔══════════════════════════════════════════════════════════════════════╗
║  📋 REAL-WORLD EXAMPLES                                             ║
╠══════════════════════════════════════════════════════════════════════╣
║                                                                      ║
║  PROBLEM                          → ALGORITHM                        ║
║  ─────────────────────────────────────────────────────────────────   ║
║                                                                      ║
║  Predict house price ($250,000)   → Linear/Random Forest Regression  ║
║  Predict if email is spam         → Logistic Regression              ║
║  Predict tomorrow's temperature   → Linear Regression                ║
║  Classify flower species          → Decision Tree / KNN / SVM        ║
║  Detect fraudulent transaction    → Random Forest                    ║
║  Group customers by behavior      → K-Means Clustering               ║
║  Predict if patient has disease   → Logistic Regression / SVM        ║
║  Recommend similar products       → KNN                              ║
║  Predict stock price              → Random Forest Regressor          ║
║  Classify images (cat/dog)        → SVM / Deep Learning              ║
║                                                                      ║
╚══════════════════════════════════════════════════════════════════════╝
""")

# ════════════════════════════════════════════════════════════════
# QUICK DECISION GUIDE
# ════════════════════════════════════════════════════════════════

print("""
╔══════════════════════════════════════════════════════════════════════╗
║  ⚡ QUICK DECISION GUIDE                                            ║
╠══════════════════════════════════════════════════════════════════════╣
║                                                                      ║
║  1. "I want to predict a NUMBER"                                     ║
║      → Start with: Linear Regression                                 ║
║      → If not good: Try Random Forest Regressor                      ║
║                                                                      ║
║  2. "I want to predict YES or NO"                                    ║
║      → Start with: Logistic Regression                               ║
║      → If not good: Try Random Forest / SVM                          ║
║                                                                      ║
║  3. "I want to predict one of MULTIPLE categories"                   ║
║      → Start with: Decision Tree                                     ║
║      → If not good: Try Random Forest / SVM / KNN                    ║
║                                                                      ║
║  4. "I want to FIND GROUPS in my data"                               ║
║      → Use: K-Means Clustering                                       ║
║                                                                      ║
║  5. "I need the BEST accuracy"                                       ║
║      → Use: Random Forest or Ensemble methods                        ║
║                                                                      ║
║  6. "I need to EXPLAIN my model"                                     ║
║      → Use: Decision Tree or Linear/Logistic Regression              ║
║                                                                      ║
╚══════════════════════════════════════════════════════════════════════╝
""")

print("\n🎉 Now let's see each algorithm in action!")

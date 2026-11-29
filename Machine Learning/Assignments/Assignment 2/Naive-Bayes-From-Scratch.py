import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================
# TASK 1: Data Preprocessing & 80/20 Split
# ==========================================
train_df = pd.read_csv('train_data_2.csv')
test_df = pd.read_csv('test_data_2.csv')

print("Labeled Dataset Shape:", train_df.shape)
print("Unlabeled Submission Dataset Shape:", test_df.shape)
print("Missing Values:\n", train_df.isnull().sum())

# Drop 'date' (non-predictive identifier) and separate Features (X) and Label (y)
features = ['positive_score', 'negative_score', 'neutral_score', 'overall_sentiment_score', 'company']
target = 'close_label_day_5'

X = train_df[features].values
y = train_df[target].values

# Manual 80% Train / 20% Test Split (Reproducible with seed 42)
np.random.seed(42)
shuffled_indices = np.random.permutation(len(X))
split_point = int(0.8 * len(X))

train_idx, test_idx = shuffled_indices[:split_point], shuffled_indices[split_point:]
X_train, y_train = X[train_idx], y[train_idx]
X_test, y_test = X[test_idx], y[test_idx]

print(f"\nTraining Samples (80%): {len(X_train)}")
print(f"Testing Samples (20%):  {len(X_test)}")


# =========================================================
# TASK 2 & BONUS: Naive Bayes From Scratch + Laplace Smoothing
# =========================================================
class NaiveBayesFromScratch:
    def __init__(self, laplace_alpha=0.0):
        """
        laplace_alpha = 0.0 -> Standard Naive Bayes (No Smoothing)
        laplace_alpha = 1.0 -> Add-1 Laplace Smoothing
        """
        self.alpha = laplace_alpha
        self.classes = None
        self.priors = {}
        self.means = {}
        self.variances = {}
        self.cat_likelihoods = {}
        self.cont_cols = [0, 1, 2, 3]  # Continuous sentiment scores
        self.cat_col = 4               # Discrete feature: company (1 or 2)

    def fit(self, X, y):
        self.classes = np.unique(y)
        n_total = len(y)
        unique_companies = np.unique(X[:, self.cat_col])
        k_categories = len(unique_companies)

        for c in self.classes:
            X_c = X[y == c]

            # Step 1: Prior Probability P(C) = Count(C) / Total Samples
            self.priors[c] = len(X_c) / n_total

            # Step 2a: Continuous Feature Parameters (Mean & Variance for Gaussian PDF)
            self.means[c] = np.mean(X_c[:, self.cont_cols], axis=0)
            # Variance smoothing prevents division by zero
            var_smooth = 1e-6 * self.alpha if self.alpha > 0 else 1e-9
            self.variances[c] = np.var(X_c[:, self.cont_cols], axis=0) + var_smooth

            # Step 2b: Discrete Feature Likelihoods with Optional Laplace Smoothing
            # P(x_j | C) = (Count(x_j, C) + alpha) / (Count(C) + alpha * k)
            self.cat_likelihoods[c] = {}
            for val in unique_companies:
                count_val = np.sum(X_c[:, self.cat_col] == val)
                self.cat_likelihoods[c][val] = (count_val + self.alpha) / (len(X_c) + self.alpha * k_categories)

    def _gaussian_pdf(self, x, mean, var):
        exponent = np.exp(-((x - mean) ** 2) / (2 * var))
        return (1.0 / np.sqrt(2 * np.pi * var)) * exponent

    def predict(self, X):
        predictions = []
        for sample in X:
            posterior_scores = {}
            for c in self.classes:
                # Step 3: Apply Naive Bayes Formula: P(C) * Product(P(x_i | C))
                prior = self.priors[c]
                cont_likelihood = np.prod(self._gaussian_pdf(sample[self.cont_cols], self.means[c], self.variances[c]))
                cat_likelihood = self.cat_likelihoods[c].get(sample[self.cat_col], 1e-9)

                posterior_scores[c] = prior * cont_likelihood * cat_likelihood

            # Step 4: Prediction Rule -> Choose class with maximum posterior score
            best_class = max(posterior_scores, key=posterior_scores.get)
            predictions.append(best_class)
        return np.array(predictions)


# ==========================================
# TASK 3: Model Testing & Comparison
# ==========================================
# Model 1: Standard Naive Bayes (Without Smoothing)
nb_standard = NaiveBayesFromScratch(laplace_alpha=0.0)
nb_standard.fit(X_train, y_train)
y_pred_standard = nb_standard.predict(X_test)

# Model 2: Naive Bayes with Laplace Smoothing (Bonus Task)
nb_laplace = NaiveBayesFromScratch(laplace_alpha=1.0)
nb_laplace.fit(X_train, y_train)
y_pred_laplace = nb_laplace.predict(X_test)

comparison_df = pd.DataFrame({
    'Actual Label': y_test[:10],
    'Predicted (No Smoothing)': y_pred_standard[:10],
    'Predicted (Laplace Smoothing)': y_pred_laplace[:10]
})
print("\nFirst 10 Test Predictions vs Actual:")
print(comparison_df.to_string(index=False))


# ==========================================
# TASK 4: Confusion Matrix & Accuracy
# ==========================================
def compute_metrics(y_true, y_pred):
    TP = int(np.sum((y_true == 1) & (y_pred == 1)))
    TN = int(np.sum((y_true == 0) & (y_pred == 0)))
    FP = int(np.sum((y_true == 0) & (y_pred == 1)))
    FN = int(np.sum((y_true == 1) & (y_pred == 0)))
    accuracy = (TP + TN) / len(y_true)
    return TP, TN, FP, FN, accuracy

tp1, tn1, fp1, fn1, acc1 = compute_metrics(y_test, y_pred_standard)
tp2, tn2, fp2, fn2, acc2 = compute_metrics(y_test, y_pred_laplace)

print("\n--- Evaluation Metrics (Without Smoothing) ---")
print(f"TP: {tp1} | TN: {tn1} | FP: {fp1} | FN: {fn1}")
print(f"Accuracy: {acc1 * 100:.2f}%")

print("\n--- Evaluation Metrics (With Laplace Smoothing - Bonus) ---")
print(f"TP: {tp2} | TN: {tn2} | FP: {fp2} | FN: {fn2}")
print(f"Accuracy: {acc2 * 100:.2f}%")

# Predict on the unlabeled test_data_2.csv file
test_df['predicted_close_label_day_5'] = nb_laplace.predict(test_df[features].values)
print("\nPredictions generated for unlabeled test_data_2.csv:")
print(test_df[['date', 'company', 'overall_sentiment_score', 'predicted_close_label_day_5']].head())


# ==========================================
# TASK 5: Visualization (Heatmap + Bar Chart)
# ==========================================
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# 1. Confusion Matrix Heatmap
cm = np.array([[tn1, fp1],
               [fn1, tp1]])
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False, ax=axes[0],
            xticklabels=['Predicted 0 (Down)', 'Predicted 1 (Up)'],
            yticklabels=['Actual 0 (Down)', 'Actual 1 (Up)'],
            annot_kws={"size": 14, "weight": "bold"})
axes[0].set_title('Confusion Matrix Heatmap (Test Split)', fontsize=13, fontweight='bold')
axes[0].set_xlabel('Predicted Label', fontsize=11)
axes[0].set_ylabel('Actual Label', fontsize=11)

# 2. Accuracy Comparison Bar Chart (Bonus Comparison)
labels = ['Without Smoothing', 'With Laplace Smoothing']
scores = [acc1 * 100, acc2 * 100]
bars = axes[1].bar(labels, scores, color=['#3b82f6', '#10b981'], width=0.45)
axes[1].set_ylim(0, 100)
axes[1].set_ylabel('Accuracy (%)', fontsize=11)
axes[1].set_title('Accuracy: Standard vs. Laplace Smoothing', fontsize=13, fontweight='bold')

for bar, score in zip(bars, scores):
    axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2,
                 f'{score:.2f}%', ha='center', fontsize=12, fontweight='bold')

plt.tight_layout()
plt.show()
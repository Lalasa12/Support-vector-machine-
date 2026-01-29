

Support Vector Machine (SVM) is a supervised machine learning algorithm used for classification and regression.
This repository contains:

📘 Complete SVM Theory (easy language)

📊 Mini Project to visualize hyperplane, margins & support vectors

🎯 Interview-ready explanations



---

📘 THEORY: SUPPORT VECTOR MACHINE (SVM)

🔹 What is SVM?

SVM is a machine learning algorithm that finds the best decision boundary (hyperplane) that separates different classes by maximizing the margin between them.

It is mainly used for:

Spam vs Not Spam

Cancer detection (Benign / Malignant)

Image classification

Text classification



---

🔹 Hyperplane

A hyperplane is a line (in 2D) or a plane (in higher dimensions) that separates classes.

For a linear SVM, the equation is:

wᵀx + b = 0

Where:

w → weight vector (controls direction)

b → bias (controls position)



---

🔹 Margin

The margin is the distance between:

Hyperplane

Closest data points from each class


👉 SVM always tries to maximize this margin.


---

🔹 Support Vectors

Support vectors are:

The closest data points to the hyperplane

They define the margin

Removing them changes the hyperplane


📌 Only support vectors matter in SVM — not all data points.


---

🔹 Hard Margin vs Soft Margin

Type	Description

Hard Margin	No misclassification allowed
Soft Margin	Allows some errors (real-world data)


Soft margin is controlled using C parameter.


---

🔹 C Parameter (Regularization)

Large C → strict model, fewer errors

Small C → flexible model, better generalization



---

🔹 Kernel Trick

If data is not linearly separable, SVM uses kernels to map data into higher dimensions.

Common kernels:

Linear

Polynomial

RBF (Gaussian)



---

🧪 MINI PROJECT: VISUALIZING SVM HYPERPLANE

🎯 Project Objective

To visually understand:

Hyperplane

Margins

Support vectors

How SVM makes decisions



---

📊 Dataset Used

A simple 2D dataset with two classes:

Class 0 → Blue points

Class 1 → Red points


Each point has two features:

[Feature 1, Feature 2]


---

💻 IMPLEMENTATION

1️⃣ Import Libraries

import numpy as np
import matplotlib.pyplot as plt
from sklearn.svm import SVC


---

2️⃣ Create Dataset

X = np.array([
    [1, 2], [2, 3], [2, 1],     # Class 0
    [6, 5], [7, 8], [8, 6]      # Class 1
])

y = np.array([0, 0, 0, 1, 1, 1])


---

3️⃣ Train Linear SVM

svm = SVC(kernel="linear", C=1)
svm.fit(X, y)


---

4️⃣ Extract Weights and Bias

w = svm.coef_[0]        # weight vector
b = svm.intercept_[0]  # bias

📌 [0] is used because coef_ and intercept_ are stored as arrays
(even when only one hyperplane exists).


---

5️⃣ Create X-Axis Range

x_vals = np.linspace(0, 9, 100)

This creates smooth x-values for drawing straight lines.


---

6️⃣ Compute Hyperplane

From:

w1*x + w2*y + b = 0

Solve for y:

y_vals = -(w[0] * x_vals + b) / w[1]


---

7️⃣ Compute Margins

margin = 1 / np.linalg.norm(w)
y_margin_up = y_vals + margin
y_margin_down = y_vals - margin

Margins show maximum separation achieved by SVM.


---

8️⃣ Plot Hyperplane, Margins & Support Vectors

plt.scatter(X[:, 0], X[:, 1], c=y, s=100, cmap="bwr")

plt.plot(x_vals, y_vals, 'k-', label="Hyperplane")
plt.plot(x_vals, y_margin_up, 'k--', label="Margin")
plt.plot(x_vals, y_margin_down, 'k--')

plt.scatter(
    svm.support_vectors_[:, 0],
    svm.support_vectors_[:, 1],
    s=200,
    facecolors="none",
    edgecolors="k",
    label="Support Vectors"
)

plt.legend()
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.title("SVM Hyperplane with Data Points")
plt.show()


---

🖼️ OUTPUT EXPLANATION

image_group{"query":["svm hyperplane margins support vectors labeled","svm decision boundary explanation diagram"]}

🔴 / 🔵 Points → Data points

⚫ Solid line → Hyperplane

⚫ Dashed lines → Margins

⭕ Hollow circles → Support vectors



---

🧠 HOW SVM CLASSIFIES A POINT

For a new point x:

decision = wᵀx + b

If result ≥ 0 → Class 1

Else → Class 0



---

🎤 INTERVIEW-READY EXPLANATION

> “SVM finds an optimal hyperplane that maximizes the margin between classes.
Support vectors are the closest data points that define this margin.
In my project, I extracted the learned weights and bias from a linear SVM and visualized the hyperplane, margins, and support vectors using a 2D dataset.”




---

✅ KEY TAKEAWAYS

SVM focuses only on support vectors

Margin maximization improves generalization

coef_ and intercept_ store hyperplane parameters

Visualization helps understand SVM deeply



DBN-MNIST-Digit-Recognition
Handwritten Digit Recognition using Deep Belief Network (DBN)

Repository Description:
Handwritten digit recognition using a Deep Belief Network (DBN) built with Bernoulli Restricted Boltzmann Machines (RBM) and Logistic Regression in Python.

This project demonstrates how deep learning techniques can be used to recognize handwritten digits from the MNIST dataset. The implementation is done in Google Colab using Python, where the model learns patterns from images and predicts the corresponding digit.

📌 Project Description

This project demonstrates the implementation of handwritten digit recognition using a Deep Belief Network (DBN).

The MNIST dataset is used for training and testing the model. Each image in the dataset is a 28×28 grayscale image representing digits from 0–9.

The model consists of:

Two Restricted Boltzmann Machine (RBM) layers for feature extraction

A Logistic Regression classifier for final digit prediction

The system learns the patterns of handwritten digits and predicts the correct digit with high accuracy.

✨ Features

Uses MNIST handwritten digit dataset

Implements a Deep Belief Network architecture

Uses two RBM layers for feature learning

Uses Logistic Regression for classification

Displays sample handwritten digit images

Predicts digits from test data

Calculates and displays model accuracy

🛠️ Technologies Used

Python

NumPy

Matplotlib

Scikit-learn

TensorFlow / Keras (MNIST Dataset)

Google Colab

📂 Project Structure
├── DBN.ipynb
└── README.md
⚙️ Installation

Install the required libraries in Google Colab:

!pip install scikit-learn
!pip install tensorflow
▶️ How to Run the Project
1️⃣ Open the notebook in Google Colab

Upload or open the notebook file in Google Colab.

2️⃣ Import required libraries
import numpy as np
import matplotlib.pyplot as plt
from sklearn.neural_network import BernoulliRBM
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score
from tensorflow.keras.datasets import mnist
3️⃣ Load the MNIST dataset
(X_train, y_train), (X_test, y_test) = mnist.load_data()

The dataset contains:

60,000 training images

10,000 testing images

Each image size is 28 × 28 pixels.

4️⃣ Preprocess the dataset

Flatten images:

X_train = X_train.reshape(len(X_train), 784)
X_test = X_test.reshape(len(X_test), 784)

Normalize pixel values:

X_train = X_train / 255.0
X_test = X_test / 255.0
5️⃣ Display sample images
plt.figure(figsize=(5,5))
for i in range(9):
    plt.subplot(3,3,i+1)
    plt.imshow(X_train[i].reshape(28,28), cmap='gray')
    plt.axis('off')
plt.show()
6️⃣ Create RBM layers
rbm1 = BernoulliRBM(
    n_components=256,
    learning_rate=0.01,
    n_iter=10,
    random_state=42
)

rbm2 = BernoulliRBM(
    n_components=128,
    learning_rate=0.01,
    n_iter=10,
    random_state=42
)
7️⃣ Create Logistic Regression classifier
classifier = LogisticRegression(max_iter=1000)
8️⃣ Build the DBN model pipeline
dbn = Pipeline(steps=[
    ('rbm1', rbm1),
    ('rbm2', rbm2),
    ('classifier', classifier)
])
9️⃣ Train the model
print("Training the DBN model...")
dbn.fit(X_train, y_train)
🔟 Predict test data
y_pred = dbn.predict(X_test)
1️⃣1️⃣ Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)
print("Test Accuracy:", accuracy)
1️⃣2️⃣ Test digit prediction
index = np.where(y_test == 7)[0][0]
sample = X_test[index].reshape(1, -1)
prediction = dbn.predict(sample)

print("Predicted Digit:", prediction[0])
1️⃣3️⃣ Display predicted digit
plt.imshow(X_test[index].reshape(28,28), cmap='gray')
plt.title(f"Predicted Digit: {prediction[0]}")
plt.axis('off')
plt.show()
📊 Output

The program produces:

Sample handwritten digits

A grid of 9 images from the MNIST dataset

Model accuracy

Example output:

Training the DBN model...
Test Accuracy: 0.92
Digit prediction

Example:

Predicted Digit: 7

The predicted digit is displayed along with the handwritten image.

🎯 Applications

Handwritten digit recognition

Optical Character Recognition (OCR)

Computer vision research

Deep learning academic projects

Pattern recognition systems

🚀 Future Enhancements

Train the model with more RBM layers

Improve accuracy using Convolutional Neural Networks (CNN)

Build a web interface for digit prediction

Allow users to draw digits for real-time prediction

Deploy the model as a web application

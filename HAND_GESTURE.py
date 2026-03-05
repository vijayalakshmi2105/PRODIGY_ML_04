import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
# Dataset path
dataset_path = "leapGestRecog"
IMG_SIZE = 64
data = []
labels = []
# Gesture categories
categories = [
    "01_palm", "02_l", "03_fist", "04_fist_moved",
    "05_thumb", "06_index", "07_ok",
    "08_palm_moved", "09_c", "10_down"
]
# Load images
for subject in os.listdir(dataset_path):
    subject_path = os.path.join(dataset_path, subject)
    for category in categories:
        path = os.path.join(subject_path, category)
        label = categories.index(category)
        for img in os.listdir(path):
            img_path = os.path.join(path, img)
            image = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            image = cv2.resize(image, (IMG_SIZE, IMG_SIZE))
            data.append(image)
            labels.append(label)
# Convert to numpy
data = np.array(data)
labels = np.array(labels)
# Normalize
data = data / 255.0
# Reshape for CNN
data = data.reshape(-1, IMG_SIZE, IMG_SIZE, 1)
# One-hot encode labels
labels = to_categorical(labels, 10)
# Train test split
X_train, X_test, y_train, y_test = train_test_split(
    data, labels, test_size=0.2, random_state=42
)
# CNN Model
model = Sequential()
model.add(Conv2D(32, (3, 3), activation='relu',
          input_shape=(IMG_SIZE, IMG_SIZE, 1)))
model.add(MaxPooling2D(2, 2))
model.add(Conv2D(64, (3, 3), activation='relu'))
model.add(MaxPooling2D(2, 2))
model.add(Conv2D(128, (3, 3), activation='relu'))
model.add(MaxPooling2D(2, 2))
model.add(Flatten())
model.add(Dense(128, activation='relu'))
model.add(Dropout(0.5))
model.add(Dense(10, activation='softmax'))
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)
# Train
history = model.fit(
    X_train, y_train,
    epochs=5,
    validation_data=(X_test, y_test),
    batch_size=32
)
# Accuracy Graph
plt.plot(history.history['accuracy'])
plt.plot(history.history['val_accuracy'])
plt.show()

# Loss Graph
plt.plot(history.history['loss'])
plt.plot(history.history['val_loss'])
plt.show()
# Evaluate model
loss, acc = model.evaluate(X_test, y_test)
print("Test Accuracy:", acc)
# Evaluate
loss, acc = model.evaluate(X_test, y_test)

print("Test Accuracy:", acc)

# Save model
model.save("gesture_model.h5")

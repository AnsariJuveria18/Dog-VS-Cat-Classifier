import os
import random
import shutil
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing import image
from tensorflow.keras.callbacks import EarlyStopping
import matplotlib.pyplot as plt

# Step 1: Define paths
original_dataset_dir = 'dataset/train'  # Contains images: cat.x.jpg, dog.x.jpg
base_dir = 'cats_and_dogs_filtered'

# Step 2: Create directory structure
def make_dirs():
    for folder in ['train/cats', 'train/dogs']:
        os.makedirs(os.path.join(base_dir, folder), exist_ok=True)

# Step 3: Split dataset into train only (validation will use subset)
def split_dataset():
    filenames = os.listdir(original_dataset_dir)
    cats = [f for f in filenames if f.startswith('cat')]
    dogs = [f for f in filenames if f.startswith('dog')]

    random.shuffle(cats)
    random.shuffle(dogs)

    for i in range(10000):
        shutil.copy(os.path.join(original_dataset_dir, cats[i]), os.path.join(base_dir, 'train/cats'))
        shutil.copy(os.path.join(original_dataset_dir, dogs[i]), os.path.join(base_dir, 'train/dogs'))

# Step 4: Build Improved CNN Model with BatchNorm
def build_model():
    model = models.Sequential([
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=(150, 150, 3)),
        layers.BatchNormalization(),
        layers.MaxPooling2D(2, 2),

        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D(2, 2),

        layers.Conv2D(128, (3, 3), activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D(2, 2),

        layers.Conv2D(128, (3, 3), activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D(2, 2),

        layers.Flatten(),
        layers.Dropout(0.5),
        layers.Dense(512, activation='relu'),
        layers.Dense(1, activation='sigmoid')
    ])
    model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])
    return model

# Step 5: Train the model with EarlyStopping
def train_model(model):
    train_datagen = ImageDataGenerator(
        rescale=1.0/255,
        rotation_range=40,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode='nearest',
        validation_split=0.2
    )

    train_generator = train_datagen.flow_from_directory(
        os.path.join(base_dir, 'train'),
        target_size=(150, 150),
        batch_size=32,
        class_mode='binary',
        subset='training'
    )

    validation_generator = train_datagen.flow_from_directory(
        os.path.join(base_dir, 'train'),
        target_size=(150, 150),
        batch_size=32,
        class_mode='binary',
        subset='validation'
    )

    early_stop = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)

    history = model.fit(
        train_generator,
        epochs=10 ,
        validation_data=validation_generator,
        callbacks=[early_stop]
    )

    model.save("dog_vs_cat_classifier.h5")
    return model, history

# Step 6: Predict a sample image
def predict_image(model_path, image_path):
    model = tf.keras.models.load_model(model_path)
    img = image.load_img(image_path, target_size=(150, 150))
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)
    if prediction[0][0] > 0.5:
        print(f"{image_path} => Predicted: Dog")
    else:
        print(f"{image_path} => Predicted: Cat")

# Step 7: Plot accuracy and loss
def plot_history(history):
    acc = history.history['accuracy']
    val_acc = history.history['val_accuracy']
    loss = history.history['loss']
    val_loss = history.history['val_loss']

    plt.figure(figsize=(8, 6))
    plt.plot(acc, label='Train Accuracy')
    plt.plot(val_acc, label='Validation Accuracy')
    plt.legend()
    plt.title('Accuracy')

    plt.figure(figsize=(8, 6))
    plt.plot(loss, label='Train Loss')
    plt.plot(val_loss, label='Validation Loss')
    plt.legend()
    plt.title('Loss')
    plt.show()

# Main Execution
if __name__ == "__main__":
    print("📁 Creating directories...")
    make_dirs()

    print("📦 Splitting dataset...")
    split_dataset()

    print("🧠 Building model...")
    model = build_model()

    print("🏃‍♂ Training model...")
    model, history = train_model(model)

    print("📊 Plotting training results...")
    plot_history(history)

    print("🔍 Making prediction on sample image...")
    # Provide your test image path
    predict_image("dog_vs_cat_classifier.h5", "dataset/test/1.jpg")

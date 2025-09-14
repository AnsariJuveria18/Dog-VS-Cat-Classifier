Dog vs Cat Classifier 🐶🐱

This project is a deep learning-based image classifier that predicts whether an input image contains a dog or a cat.  
It uses a Convolutional Neural Network (CNN) with Batch Normalization, Data Augmentation, and Early Stopping for robust performance.

---

Features
• Image preprocessing with real-time data augmentation  
• CNN with Batch Normalization and Dropout layers  
• Training and validation split using ImageDataGenerator
• Early stopping to prevent overfitting  
• Accuracy and loss visualization  
• Single image prediction support  

---

Dataset

The project uses the Dogs vs Cats dataset from Kaggle.  

• Source: [Kaggle Dogs vs Cats Dataset](https://www.kaggle.com/c/dogs-vs-cats/data)  
• Training Images: 25,000 (12,500 dogs + 12,500 cats)  
• Testing Images: 12,500 (unlabeled)

Usage
1. Download the dataset from Kaggle.  
2. Extract it and arrange it in the following structure:  


dataset/
├── train/
│   ├── cat.0.jpg
│   ├── cat.1.jpg
│   ├── dog.0.jpg
│   ├── dog.1.jpg
│   └── ...
└── test/
├── 1.jpg
├── 2.jpg
└── ...

3. Run the script to train the model.  

---

Model Workflow

1. Create train/validation directories and split dataset  
2. Apply data augmentation  
3. Train CNN model with early stopping  
4. Save trained model as `dog_vs_cat_classifier.h5`  
5. Test model on unseen images  

---

Results
• Training and validation accuracy plotted  
• Loss curves plotted  
• Model predicts cats and dogs with good accuracy on unseen data  

---

Example Prediction
python classify.py --image dataset/test/1.jpg

Output:
dataset/test/1.jpg => Predicted: Dog



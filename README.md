# Neural Network Training and Fine-Tuning

This repository contains a project demonstrating the fundamental concepts of training and fine-tuning a neural network for a binary classification task. The entire process, from data handling to model evaluation, is implemented from scratch using TensorFlow's low-level APIs.

The project is presented in a single Jupyter Notebook that covers:
- Data loading and preprocessing.
- Implementation of core neural network components (activation functions, forward pass).
- Definition of the binary cross-entropy loss function.
- A custom training loop using `tf.GradientTape` for automatic differentiation.
- Comparison between full-batch and mini-batch gradient descent.
- Model evaluation using a confusion matrix and classification report.
- Implementation of early stopping as a regularization technique.

## Project Structure

- `Neural-Network-Training-and-Fine-Tuning-Project.ipynb`: The main Jupyter Notebook containing all the code, analysis, and visualizations.
- `climate.csv`: A dataset with climate-related features. Note that the notebook is configured to use a different dataset (`classification_dataset.csv`) which the user uploads during the session.

## Getting Started

### Prerequisites
Ensure you have the following Python libraries installed:
- `tensorflow`
- `pandas`
- `numpy`
- `matplotlib`
- `scikit-learn`
- `google.colab` (if running in Google Colab)

### Running the Notebook
1.  Clone the repository to your local machine.
2.  Open the `Neural-Network-Training-and-Fine-Tuning-Project.ipynb` notebook in an environment like Jupyter Lab, VS Code, or Google Colab.
3.  The notebook is designed to run in Google Colab and uses `files.upload()` to load the dataset. When you run the first code cell, you will be prompted to upload the `classification_dataset.csv` file. The notebook expects this dataset to have 1000 samples, 5 numerical features, and a 'label' column.
4.  Execute the cells in the notebook sequentially to see the process of data preparation, model training, and evaluation.

## Implementation Details

### Model Architecture
The network is a simple two-layer model implemented from scratch:
- **Hidden Layer**: Uses the ReLU activation function.
- **Output Layer**: Uses the Sigmoid activation function for binary classification.

### Training
The notebook demonstrates two training approaches:
1.  **Full-Batch Gradient Descent**: The model is trained using the entire dataset in each epoch.
2.  **Mini-Batch Gradient Descent**: The training data is shuffled and split into smaller batches (size 32) to update the model aweights more frequently within each epoch.

### Data Processing
- **Splitting**: The dataset is split into training (70%), validation (10%), and testing (20%) sets.
- **Normalization**: The features are standardized using `StandardScaler` from scikit-learn to ensure all features have a mean of 0 and a standard deviation of 1.

### Regularization
An optional section implements **Early Stopping**. The training process is monitored, and if the validation loss does not improve for a specified number of epochs (patience=5), the training is halted to prevent overfitting.

## Evaluation
The model's performance on the unseen test set is evaluated using:
- **Confusion Matrix**: To visualize the counts of true positive, false positive, true negative, and false negative predictions.
- **Classification Report**: To review key metrics like precision, recall, and F1-score for each class.

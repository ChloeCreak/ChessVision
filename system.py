"""

COM2004/3004 Assignment 2023: Classification System

This solution uses K-Nearest Neighbors (K-NN) 
and Principal Component Analysis (PCA) for feature selection.


"""

from typing import List, Tuple
import numpy as np

N_DIMENSIONS = 10
K = 5 # edit K here






""" -------------------------------------------------------------------------------------------------------------
    THE CLASSIFIER: Uses K-NN
    Classify a set of feature vectors using a training set
    
    Args:
        train (np.ndarray): 2-D array storing the training feature vectors
        train_labels (np.ndarray): 1-D array storing the training labels
        test (np.ndarray): 2-D array storing the test feature vectors

    Returns:
        list[str]: A list of one-character strings representing the labels for each square
    
    -------------------------------------------------------------------------------------------------------------  """
def classify(train: np.ndarray, train_labels: np.ndarray, test: np.ndarray) -> List[str]:
    predicted_labels = []  # store the predicted labels for the test samples

    for t in test: # iterate over each test sample to classify
        distance = calculateDistance(train, t)  # distance function
        indices = np.argsort(distance)[:K] # keep track of the K closest points

        dict = {} # dictionary to store counts of labels corresponding to the k smallest distances

        for i in indices: # fill dict
            label = train_labels[i]
            dict[label] = dict.get(label, 0) + 1

        # sort labels by count in descending order
        dict = sorted(dict.items(), key = lambda pair: pair[1], reverse=True)

        # assign a class to the test point based on the majority of classes present in the chosen points
        label = dict[0][0]
        predicted_labels.append(label)

    return predicted_labels

# -----------------------------------------------------------------------
# calculate the euclidean distance
def calculateDistance(train: np.ndarray, x: np.ndarray) -> np.ndarray:
    distances = np.linalg.norm(train - x, axis = 1)
    
    return distances






""" -------------------------------------------------------------------------------------------------------------
    DIMENSIONALITY REDUCTION: Uses PCA
    Reduce the dimensionality of a set of feature vectors down to N_DIMENSIONS
    The feature vectors are stored in the rows of 2-D array data
    
    Args:
        data (np.ndarray): The feature vectors to reduce
        model (dict): A dictionary storing the model data that may be needed

    Returns:
        np.ndarray: The reduced feature vectors
    
    -------------------------------------------------------------------------------------------------------------  """
def reduce_dimensions(data: np.ndarray, model: dict) -> np.ndarray:
    normalised_data = data / 255 # scale it to the range [0, 1]

    mean_values = np.mean(normalised_data, axis = 0) # calculate the mean for each feature
    mean_removed_data = normalised_data - mean_values # center the data
    covariance_matrix = np.cov(mean_removed_data, rowvar = 0)

    if "meanValues" not in model:
        eigenvalues, eigenvectors = calculateEigen(covariance_matrix)

        # sort eigenvectors based on eigenvalues in descending order
        sorted_indices = np.argsort(eigenvalues)[::-1][:N_DIMENSIONS]
        reduced_eigenvectors = eigenvectors[:, sorted_indices]

        # store calculated mean values and eigenvectors in the model
        model["meanValues"] = mean_values.tolist()
        model["reducedEigenvectors"] = reduced_eigenvectors.tolist()
    
    else:
        reduced_eigenvectors = np.array(model["reducedEigenvectors"]) # Use precalculated values

    low_dimensional_data = np.dot(mean_removed_data, reduced_eigenvectors)

    return low_dimensional_data


# -----------------------------------------------------------------------
# calculate the eigenvalues and eigenvectors
def calculateEigen(matrix: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    eigenvalues, eigenvectors = np.linalg.eig(matrix) # NumPy's linear algebra module
    
    return eigenvalues, eigenvectors







# This function remains unchanged from the provided system.py
""" -------------------------------------------------------------------------------------------------------------
    PROCESS TRAINING DATA: Creating the Dictionary
    Process the labeled training data and return model parameters stored in a dictionary
    Store the dimensionally-reduced training data and labels
    
    This function was already written with a nearest neighbour classifier in mind,
    so I found I didn't need to make any changes
    
    Args:
        fvectors_train (np.ndarray): training data feature vectors stored as rows
        labels_train (np.ndarray): the labels corresponding to the feature vectors

    Returns:
        dict: a dictionary storing the model data
    
    -------------------------------------------------------------------------------------------------------------  """
def process_training_data(fvectors_train: np.ndarray, labels_train: np.ndarray) -> dict:

    model = {} # the dictionary
    
    model["labels_train"] = labels_train.tolist() # convert to list
    fvectors_train_reduced = reduce_dimensions(fvectors_train, model) # use reduce_dimensions()
    model["fvectors_train"] = fvectors_train_reduced.tolist() # convert to list
    
    return model





# This function remains unchanged from the provided system.py
""" -------------------------------------------------------------------------------------------------------------
    FEATURE SELECTION: Uses PCA
    Takes a list of images (of squares) and returns a 2-D feature vector array
    In the feature vector array, each row corresponds to an image in the input list
    
    Args:
        images (list[np.ndarray]): A list of input images to convert to feature vectors

    Returns:
        np.ndarray: An 2-D array in which the rows represent feature vectors
    
    -------------------------------------------------------------------------------------------------------------  """
def images_to_feature_vectors(images: List[np.ndarray]) -> np.ndarray:

    h, w = images[0].shape # first image
    n_features = h * w # total number of features
    fvectors = np.empty((len(images), n_features)) # store the feature vectors
    
    # loop through each image and reshape into a 1D array
    for i, image in enumerate(images):
        fvectors[i, :] = image.reshape(1, n_features)

    return fvectors





# This function remains unchanged from the provided system.py
""" -------------------------------------------------------------------------------------------------------------
    SQUARE MODE
    Run classifier on a array of image feature vectors presented in an arbitrary order
    
    Args:
        fvectors_test (np.ndarray): An array in which feature vectors are stored as rows
        model (dict): A dictionary storing the model data

    Returns:
        list[str]: A list of one-character strings representing the labels for each square
    
    -------------------------------------------------------------------------------------------------------------  """
def classify_squares(fvectors_test: np.ndarray, model: dict) -> List[str]:
    # Get some data out of the model
    fvectors_train = np.array(model["fvectors_train"])
    labels_train = np.array(model["labels_train"])

    # Call the classify function
    labels = classify(fvectors_train, labels_train, fvectors_test)

    return labels




# This function remains unchanged from the provided system.py
""" -------------------------------------------------------------------------------------------------------------
    BOARD MODE
    Run classifier on a array of image feature vectors presented in 'board order'
    
    Args:
        fvectors_test (np.ndarray): An array in which feature vectors are stored as rows
        model (dict): A dictionary storing the model data

    Returns:
        list[str]: A list of one-character strings representing the labels for each square
    
    -------------------------------------------------------------------------------------------------------------  """
def classify_boards(fvectors_test: np.ndarray, model: dict) -> List[str]:
    return classify_squares(fvectors_test, model)
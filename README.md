import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import math
from sklearn.preprocessing import LabelEncoder, OneHotEncoder

# Load the dataset
df = pd.read_csv("student_performance_updated_1000.csv")

import os
for f in os.walk("/kaggle/input"):
    print(f)

from google.colab import files
uploaded = files.upload()

# Data overview
print("Dataset dimensions:\n", df.shape) # Display dataset dimensions
print("Dataset column names:\n", df.columns) # Display column names
print("Dataset additional info:\n",df.info()) # Display dataset info
print("Dataset column descriptions:\n",df.describe()) # Call describe function

# Check for null values for data cleaning
print("Check null values:\n",df.isnull().sum())

# View unique values
print(df.nunique())

# Remove data with null values (no null values exist in this dataset)
df.dropna(inplace=True)

# Classify each column
core_attribute = ['AttendanceRate', 'StudyHoursPerWeek', 'ExtracurricularActivities', 'ParentalSupport']
other_attribute = ['Gender']
predict_output = ['FinalGrade']
unnecessary_attribute = ['StudentID', 'Name']

# Columns to be encoded
categorical_cols = ["Gender", "ExtracurricularActivities", "ParentalSupport"]

# Define FinalGrade grade levels
bins = [0, 50, 60, 70, 80, 100]
bin_labels = ['F', 'D', 'C', 'B', 'A']
df['Grade_Level'] = pd.cut(df['FinalGrade'], bins=bins, labels=bin_labels)

print(df.columns.tolist())

print("Dataset column names:\n", df.columns) # Display column names

import copy

# Using label encoding to view the distribution of each field
label_df = copy.deepcopy(df)

encoder_cols = []

for col in categorical_cols:
    le = LabelEncoder()
    label_df[col] = le.fit_transform(label_df[col])
    encoder_cols.append(le)

# Check the decoding dictionary of each encoder
for i in range(len(categorical_cols)):
    print(categorical_cols[i],':',encoder_cols[i].classes_ )

# Select student-controllable parameters, macro parameters related to academic performance, and academic level to plot the correlation heatmap
plt.figure(figsize=(10, 6))
sns.heatmap(label_df[core_attribute + other_attribute + predict_output].corr(), annot=False, cmap="coolwarm")
plt.title("Feature Correlation Heatmap")
plt.show()

# Display the value distribution of each field
label_df.hist(figsize=(30, 18))
plt.suptitle("Feature Distributions of every Column")
plt.show()

def kdePic(df, col):
    # Plot KDE curve
    plt.figure(figsize=(10, 6))
    sns.kdeplot(df[col], fill= True)
    plt.title(f'KDE of {col}')
    plt.xlabel(f'{col} number')
    plt.ylabel('Density')
    plt.show()

for col in predict_output:
    kdePic(df, col)

def barplot_percentages(feature, orgin_df, orient='v', hue='GPA_grade'):
    if orient == 'v':
        ax = sns.countplot(x= feature, hue= hue, data=orgin_df, palette="pastel", orient=orient)
        ax.set_yticklabels(['{:,.0}'.format(y) for y in ax.get_yticks()])
        plt.rcParams.update({'font.size': 13})
    else:
        ax = sns.countplot(y= feature, hue= hue, data=orgin_df, palette="pastel", orient=orient)
        ax.set_xticklabels(['{:,.0%}'.format(x) for x in ax.get_xticks()])
        plt.legend(fontsize=10)
    plt.title('GPA Ratio as {0}'.format(feature))
    plt.show()

# Select discrete types for these parameters
discrete_col = ["Gender", "ExtracurricularActivities", "ParentalSupport"]

for col in discrete_col:
    barplot_percentages(col, label_df) # Using label encoding here

# Kernel density estimation for continuous attributes
def kde(data, feature, target):
    plt.figure(figsize=(12, 5))
    plt.title(f"KDE for {feature}")
    value_count = data[target].value_counts()
    labels = sorted(value_count.index)  # Category labels
    for i in range(len(labels)):
        sns.kdeplot(data[data[target] == labels[i]][feature].dropna(), label= f'{target}: {labels[i]}', fill= True)
    plt.xlabel(feature)
    # Set font size
    plt.rcParams.update({'font.size': 20})
    plt.legend(fontsize=10)

continuous_col = ['AttendanceRate', 'StudyHoursPerWeek', 'PreviousGrade']
for col in continuous_col:
    kde(df, col, 'Grade_Level')

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Set target column
target_cols = ["Grade_Level"]

# Select parameter columns
core_attribute = ['AttendanceRate', 'StudyHoursPerWeek', 'ExtracurricularActivities', 'ParentalSupport']
other_attribute = ['Gender']
attr = core_attribute + other_attribute
print(attr)

# Set random state
random_state = 42

# Use one-hot encoding to expand the corresponding columns
attr_new = attr[:]
categorical_cols = ["Gender", "ExtracurricularActivities", "ParentalSupport"]
for col in categorical_cols:
    if col not in attr_new:
        continue
    attr_new.remove(col)
    one_hot1 = pd.get_dummies(df[col], prefix=col)
    attr_new.extend(one_hot1.columns.tolist())
    df = pd.concat([df, one_hot1], axis=1)

print(df.columns.tolist())
print(attr_new)

# Split single dataset into train and test
train_X, test_X, train_y, test_y = train_test_split(
    df[attr_new], df[target_cols], test_size=0.2, random_state=random_state
)

from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import AdaBoostClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV


# Define classifiers in order: Decision Tree, Random Forest, Ensemble Classifier
classifiers= [
    DecisionTreeClassifier(),
    RandomForestClassifier(criterion = 'gini'),
    AdaBoostClassifier()
]

# Classifier names
classifier_names= [
            'decisiontreeclassifier',
            'randomforestclassifier',
            'adaboostclassifier',
]

# Classifier parameter grid
# Note: classifier parameters format is {key:value}, GridSearchCV parameter format is "classifier_name"+"__"+"param_name"
classifier_param_grid= [
            {'decisiontreeclassifier__max_depth': [8,12,16]},
            {'randomforestclassifier__n_estimators': range(2,5)} ,
            {'adaboostclassifier__n_estimators': [70,80,90]}
]


# Perform GridSearchCV parameter tuning for each classifier
def GridSearchCV_work(pipeline, train_X, train_y, test_X, test_y, param_grid, score= 'accuracy'):
    response = {}
    gridsearch = GridSearchCV(estimator= pipeline, param_grid= param_grid, cv= 3, scoring= score)
    # Find the optimal parameters and the best accuracy score
    search = gridsearch.fit(train_X, train_y)
    print("GridSearch best parameters:", search.best_params_)
    print("GridSearch best score: %0.4lf" %search.best_score_)
    # Use predict function (with test dataset features) to predict labels, using the optimal parameters obtained in the previous step
    predict_y = gridsearch.predict(test_X)
    print(" Accuracy %0.4lf" %accuracy_score(test_y, predict_y))
    response['predict_y'] = predict_y
    response['accuracy_score'] = accuracy_score(test_y,predict_y)
    return response

cover = 0.1

for model, model_name, model_param_grid in zip(classifiers, classifier_names, classifier_param_grid):
    pipeline = Pipeline([
            #('scaler', StandardScaler()),
            #('pca',PCA),
            (model_name, model)
    ])
    result = GridSearchCV_work(pipeline, train_X[:int(len(train_X)*cover)], train_y[:int(len(train_y)*cover)], test_X[:int(len(test_X)*cover)], test_y[:int(len(test_y)*cover)], model_param_grid)

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Set target column
target_cols = ['FinalGrade']

# Set random state
random_state = 42

print(df.columns.tolist())
print(attr_new)

# Split single dataset into train and test
train_X, test_X, train_y, test_y = train_test_split(
    df[attr_new], df[target_cols], test_size=0.2, random_state=random_state
)

class Averager():

    def __init__(self):
        self.n = 0
        self.v = 0

    def add(self, x, weight):
        self.v = (self.v * self.n + x * weight) / (self.n + weight)
        self.n += weight

    def item(self):
        return self.v

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader, TensorDataset
from sklearn.utils import shuffle
import tqdm


class NetWork(nn.Module):

    def __init__(self, in_class, out_class):
        super(NetWork, self).__init__()
        self.fc1 = nn.Linear(in_class, 64)
        self.fc2 = nn.Linear(64, 32)
        self.fc3 = nn.Linear(32, 16)
        self.fc4 = nn.Linear(16, out_class)

        self.dropout = nn.Dropout(0.2)
        self.bn1 = nn.BatchNorm1d(64)
        self.bn2 = nn.BatchNorm1d(32)
        self.bn3 = nn.BatchNorm1d(16)

    def forward(self, x):
        x = torch.relu(self.bn1(self.fc1(x)))
        x = self.dropout(x)
        x = torch.relu(self.bn2(self.fc2(x)))
        x = self.dropout(x)
        x = torch.relu(self.bn3(self.fc3(x)))
        x = self.fc4(x)
        return x

train_x = train_X
train_x = torch.from_numpy(np.array(train_x.astype(float))).type(torch.FloatTensor)
train_y = torch.from_numpy(np.array(train_y)).type(torch.FloatTensor)

print(train_x[0])
print(train_y[0])

test_x = test_X
test_x = torch.from_numpy(np.array(test_x.astype(float))).type(torch.FloatTensor)
test_y = torch.from_numpy(np.array(test_y)).type(torch.FloatTensor)

train_dataset = TensorDataset(train_x, train_y)
test_dataset = TensorDataset(test_x, test_y)
train_loader = DataLoader(train_dataset, batch_size=128, pin_memory=True, shuffle=False, num_workers= 8)  # Training set loader
test_loader = DataLoader(test_dataset, batch_size=128, pin_memory=True, shuffle=False, num_workers= 8)  # Test set loader

# Instantiate the network
net = NetWork(in_class= int(train_x.shape[1]), out_class= len(target_cols))
loss_fn = nn.MSELoss()
optimizer = torch.optim.SGD(net.parameters(), lr=0.01)
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
net.to(device)

print(device)
print("train start")

loss_arr = []


epoch_num = 10
for epoch in range(epoch_num):
    tqdm_gen = tqdm.tqdm(train_loader)
    loss_avg = Averager()
    for i,batch in enumerate(tqdm_gen,1):
        x, y = batch
        if device != "cpu": # Data is saved on CPU; if the model is not on CPU, data needs to be migrated
            x, y = x.to(device), y.to(device)
        prediction = net(x)
        loss = loss_fn(prediction, y)
        loss_avg.add(loss, len(y))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    loss_arr.append(loss_avg.item())
    print("epoch:{}, loss:{}".format(epoch, loss.item()))
print("train end")

# Save the model
PATH = "model.pth"
torch.save(net.state_dict(), PATH)

plt.plot([loss.cpu().detach().numpy() for loss in loss_arr], color='blue', label='train_loss')
plt.legend()
plt.ylabel('Loss')
plt.show()

from sklearn.metrics import accuracy_score, classification_report

net.eval()
all_preds = []
all_labels = []

with torch.no_grad():
    for batch_X, batch_y in test_loader:
        batch_X, batch_y = batch_X.to(device), batch_y.to(device)
        batch_predictions = net(batch_X)
        all_preds.extend(batch_predictions.cpu().numpy())
        all_labels.extend(batch_y.cpu().numpy())

# Convert to numpy arrays
all_preds = np.array(all_preds)
all_labels = np.array(all_labels)

# MSE and RMSE
mse = np.mean((all_preds - all_labels) ** 2)
rmse = np.sqrt(mse)

# R² score (how well model explains variance)
from sklearn.metrics import r2_score
r2 = r2_score(all_labels, all_preds)

print(f"MSE:  {mse:.4f}")
print(f"RMSE: {rmse:.4f}")
print(f"R² Score: {r2:.4f}  (1.0 is perfect, 0 is bad)")

batch_y[0]

# -*- coding: utf-8 -*-
"""Project.ipynb


### Load in Data
"""


import pandas as pd

cc_data = pd.read_csv("customer_churn_dataset-training-master.csv")
hp_data = pd.read_csv("housing_price_dataset.csv")

"""# Regression Models

## Exploratory Data Analysis
"""

hp_data.head()

hp_data.shape

hp_data.isnull().any()

hp_data_encoded = pd.get_dummies(hp_data, columns = ["Neighborhood"], drop_first = True, dtype = int)
hp_data_encoded.head()

import seaborn as sns
import matplotlib.pyplot as plt

# create correlation matrix
numeric_hp_data_encoded = hp_data_encoded.select_dtypes(include = ["number"])
correlation_matrix = numeric_hp_data_encoded.corr()

plt.figure(figsize = (10, 8))
sns.heatmap(correlation_matrix, annot = True, cmap = "coolwarm", fmt = ".2f")
plt.title("Correlation Heatmap")
plt.show()

import matplotlib.pyplot as plt
import seaborn as sns

# predictors
all_features_except_price = ["SquareFeet", "Bedrooms", "Bathrooms", "YearBuilt", "Neighborhood_Suburb", "Neighborhood_Urban"]

# plot all predictors vs price
plt.figure(figsize = (8, 10))
for i, col in enumerate(all_features_except_price):
    plt.subplot(3, 2, i + 1)
    sns.scatterplot(data = hp_data_encoded, x = col, y = "Price")
    plt.title(f"{col} vs Price")
plt.tight_layout()
plt.show()

hp_data_encoded = hp_data_encoded[hp_data_encoded['Price'] >= 0]
hp_data_encoded.shape

from sklearn.model_selection import train_test_split

hp_x = hp_data_encoded.drop("Price", axis = 1)
hp_y = hp_data_encoded["Price"]

# 80-20 train-test split
hp_x_train, hp_x_test, hp_y_train, hp_y_test = train_test_split(hp_x, hp_y, test_size = 0.2, random_state = 372)

hp_x_train.shape, hp_x_test.shape, hp_y_train.shape, hp_y_test.shape

"""## Linear Reression"""

from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.metrics import mean_absolute_error

# fit linear regression model
model = LinearRegression()
model.fit(hp_x_train, hp_y_train)

# predict values
hp_y_pred = model.predict(hp_x_test)

#calculate r2
r2 = r2_score(hp_y_test, hp_y_pred)
print("R-squared:", r2)

# calculate adjusted r2
n = hp_x_train.shape[0]
p = hp_x_train.shape[1]

adjusted_r2 = 1 - (1 - r2) * (n - 1) / (n - p - 1)
print("Adjusted R-squared:", adjusted_r2)

#calculate MAE
mae = mean_absolute_error(hp_y_test, hp_y_pred)
print("Mean Absolute Error", mae)

"""### Feature Engineering"""

#create new features
hp_data_encoded["Age"] = 2026 - hp_data_encoded["YearBuilt"]
hp_data_encoded["PricePerSqFt"] = hp_data_encoded["Price"] / hp_data_encoded["SquareFeet"]
hp_data_encoded["BedroomsPerBathroom"] = hp_data_encoded["Bedrooms"] / hp_data_encoded["Bathrooms"]
hp_data_encoded["SquareFeetPerBedroom"] = hp_data_encoded["SquareFeet"] / hp_data_encoded["Bedrooms"]
hp_data_encoded["SquareFeetPerBathroom"] = hp_data_encoded["SquareFeet"] / hp_data_encoded["Bathrooms"]
hp_data_encoded["SquareFeetPerAge"] = hp_data_encoded["SquareFeet"] / hp_data_encoded["Age"]
hp_data_encoded["BedroomsPerAge"] = hp_data_encoded["Bedrooms"] / hp_data_encoded["Age"]
hp_data_encoded["BathroomsPerAge"] = hp_data_encoded["Bathrooms"] / hp_data_encoded["Age"]
hp_data_encoded["BedrromsBathroooms"] = hp_data_encoded["Bedrooms"] + hp_data_encoded["Bathrooms"]

# create new correlation matrix with new features
numeric_hp_data_encoded = hp_data_encoded.select_dtypes(include = ["number"])
correlation_matrix = numeric_hp_data_encoded.corr()

plt.figure(figsize = (10, 8))
sns.heatmap(correlation_matrix, annot = True, cmap = "coolwarm", fmt = ".2f")
plt.title("Correlation Heatmap")
plt.show()

x = hp_data_encoded.drop(columns = ["Price"])
y = hp_data_encoded["Price"]

# 80-20 train test split
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size = 0.2, random_state = 372
)

from sklearn.linear_model import Lasso

# fit lasso regressio model
lasso = Lasso(alpha = 0.1)
lasso.fit(x_train, y_train)

# calculate r2
y_pred = lasso.predict(x_test)
print("R²:", r2_score(y_test, y_pred))

# calculate adjusted r2
n = x_train.shape[0]
p = x_train.shape[1]

adjusted_r2 = 1 - (1 - r2) * (n - 1) / (n - p - 1)
print("Adjusted R-squared:", adjusted_r2)

# calculate MAE
mae = mean_absolute_error(y_test, y_pred)
print("Mean Absolute Error", mae)

"""## Artificial Neural Network"""

#recreate new features
hp_data["Age"] = 2026 - hp_data["YearBuilt"]
hp_data["PricePerSqFt"] = hp_data["Price"] / hp_data["SquareFeet"]
hp_data["BedroomsPerBathroom"] = hp_data["Bedrooms"] / hp_data["Bathrooms"]
hp_data["SquareFeetPerBedroom"] = hp_data["SquareFeet"] / hp_data["Bedrooms"]
hp_data["SquareFeetPerBathroom"] = hp_data["SquareFeet"] / hp_data["Bathrooms"]
hp_data["SquareFeetPerAge"] = hp_data["SquareFeet"] / hp_data["Age"]
hp_data["BedroomsPerAge"] = hp_data["Bedrooms"] / hp_data["Age"]
hp_data["BathroomsPerAge"] = hp_data["Bathrooms"] / hp_data["Age"]
hp_data["BedrromsBathroooms"] = hp_data["Bedrooms"] + hp_data["Bathrooms"]

import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

X = hp_data.drop(columns = ["Price"])
y = hp_data["Price"]

X = pd.get_dummies(X, columns = ["Neighborhood"])

# 80-20 train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size = 0.2, random_state = 372
)

# scale data
x_scaler = StandardScaler()
X_train = x_scaler.fit_transform(X_train)
X_test  = x_scaler.transform(X_test)

y_scaler = StandardScaler()
y_train = y_scaler.fit_transform(y_train.values.reshape(-1, 1))
y_test  = y_scaler.transform(y_test.values.reshape(-1, 1))

x_train = torch.tensor(X_train, dtype = torch.float32)
x_test  = torch.tensor(X_test, dtype = torch.float32)

y_train = torch.tensor(y_train, dtype = torch.float32)
y_test  = torch.tensor(y_test, dtype = torch.float32)

import torch.nn as nn

# define neural network model
class NeuralNetwork(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        return self.model(x
        )

model = NeuralNetwork(x_train.shape[1])

# define criterion and optimizer
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr = 0.01)

# calculate loss over time
epochs = 50
for epoch in range(epochs):
    optimizer.zero_grad()
    outputs = model(x_train)
    loss = criterion(outputs, y_train)
    loss.backward()
    optimizer.step()
    if (epoch + 1) % 10 == 0 or epoch == 0:
      print("Epoch", epoch + 1, "- Loss:", loss.item())

model.eval()
with torch.no_grad():
    y_pred_scaled = model(x_test).detach().numpy()

# rescale data back
y_pred = y_scaler.inverse_transform(y_pred_scaled)
y_true = y_scaler.inverse_transform(y_test.detach().numpy())

from sklearn.metrics import r2_score

# calculate r2
r2 = r2_score(y_true, y_pred)
print("R²:", r2)

# calculate adjusted r2
n = x_train.shape[0]
p = x_train.shape[1]

adjusted_r2 = 1 - (1 - r2) * (n - 1) / (n - p - 1)
print("Adjusted R-squared:", adjusted_r2)

# calculate MAE
mae = mean_absolute_error(y_test, y_pred)
print("Mean Absolute Error", mae)

"""# Classification Models

## Exploratory Data Analysis
"""

cc_data.head()

cc_data.shape

cc_data.isnull().any()

cc_data.dropna(inplace = True)
cc_data.isnull().any()

cc_data.shape

cc_data_encoded = pd.get_dummies(cc_data, drop_first = True, dtype = int)
cc_data_encoded.head()

cc_data_encoded.shape

import seaborn as sns
import matplotlib.pyplot as plt

# create correlatrion matrix
numeric_cc_data_encoded = cc_data_encoded.select_dtypes(include = ["number"])
correlation_matrix = numeric_cc_data_encoded.corr()

plt.figure(figsize = (10, 8))
sns.heatmap(correlation_matrix, annot = True, cmap = "coolwarm", fmt = ".2f")
plt.title("Correlation Heatmap")
plt.show()

from sklearn.model_selection import train_test_split

cc_x = cc_data_encoded.drop('Churn', axis = 1)
cc_y = cc_data_encoded['Churn']

# 80-20 train-test split
cc_x_train, cc_x_test, cc_y_train, cc_y_test = train_test_split(cc_x, cc_y, test_size = 0.2, random_state = 372)

cc_x_train.shape, cc_x_test.shape, cc_y_train.shape, cc_y_test.shape

"""## Logistic Regression"""

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# fit logistic regression model
lr = LogisticRegression(max_iter = 1000)
lr.fit(cc_x_train, cc_y_train)

# predict values
y_pred = lr.predict(cc_x_test)

# calculate accuracy
accuracy = accuracy_score(cc_y_test, y_pred)
print("Accuracy:", accuracy)
print(classification_report(cc_y_test, y_pred))

"""## Artificial Neural Network"""

import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report

# scale data
scaler = StandardScaler()
cc_x_train_scaled = scaler.fit_transform(cc_x_train)
cc_x_test_scaled = scaler.fit_transform(cc_x_test)

x_train = torch.tensor(cc_x_train_scaled, dtype = torch.float32)
x_test = torch.tensor(cc_x_test_scaled, dtype = torch.float32)

y_train = torch.tensor(cc_y_train.values, dtype = torch.float32).reshape(-1, 1)
y_test = torch.tensor(cc_y_test.values, dtype = torch.float32).reshape(-1, 1)

# define neural network model
class ClassificationNeuralNetwork(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        return self.model(x)

model_clf = ClassificationNeuralNetwork(x_train.shape[1])

# define criterion and optimizer
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model_clf.parameters(), lr = 0.01)

# calculate loss over time
epochs = 50
for epoch in range(epochs):
    optimizer.zero_grad()
    outputs = model_clf(x_train)
    loss = criterion(outputs, y_train)
    loss.backward()
    optimizer.step()
    if (epoch + 1) % 10 == 0 or epoch == 0:
        print("Epoch", epoch + 1, "- Loss:", loss.item())

model_clf.eval()
with torch.no_grad():
    y_logits = model_clf(x_test)
    y_pred_proba = torch.sigmoid(y_logits)
    y_pred_class = (y_pred_proba > 0.5).float()

# calculate accuracy
accuracy = accuracy_score(y_test.numpy(), y_pred_class.numpy())
print("Accuracy:", accuracy)
print(classification_report(y_test.numpy(), y_pred_class.numpy()))

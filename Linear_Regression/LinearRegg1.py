#Supervise Learning  - (i) Linear Regression for Regression 

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# Simple dataset
X = np.array([1, 2, 3, 4, 5]).reshape(-1, 1)
y = np.array([50, 55, 65, 70, 75])

# Train Linear Regression Model
model = LinearRegression()
model.fit(X, y)

# Predictions
#y_pred = model.predict(X)
# df1= pd.DataFrame({'Actual' : y_test, 'Predicted': y_pred})
# print(df1)
#print("Prediction",y_pred)
# Plot
# plt.scatter(X, y, color='blue', label='Actual Data')
# plt.plot(X, y_pred, color='red', label='Regression Line')
# plt.xlabel('Study Hours')
# plt.ylabel('Test Score (%)')
# plt.title('Simple Linear Regression Example')
# plt.legend()
# plt.grid(True)
# plt.show()

# Print coefficients
print(f"Slope (w): {model.coef_[0]:.2f}")
print(f"Intercept (b): {model.intercept_:.2f}")



# train test split
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.33, random_state=10)
X_train, X_test, y_train, y_test

print(X_train.shape)
y_train.shape
X_test.shape
y_test.shape

# Model Trainning

from sklearn.linear_model import LinearRegression
regression=LinearRegression()
regression.fit(X_train,y_train)
## PRediction for the test data
reg_pred=regression.predict(X_test)

reg_pred
df1= pd.DataFrame({'Actual' : y_test, 'Predicted': reg_pred})
print(df1)


## print the coefficients and the intercept
print(regression.coef_)
print(regression.intercept_)




## Performance Metrics
from sklearn.metrics import mean_squared_error
from sklearn.metrics import mean_absolute_error
print("Mean Squared Error",mean_squared_error(y_test,reg_pred))
print("Mean Absolute Error",mean_absolute_error(y_test,reg_pred))


#new prediction 
print("Data of X_test",X_test)
reg_pred=regression.predict(X_test[1].reshape(-1,1))
                            #.reshape(1, -1))
print(X_test[1].reshape(-1,1)," hr study then he got marks predicted is",reg_pred)
reg_pred=regression.predict(X_test)
plt.scatter(X, y, color='blue', label='Actual Data')
plt.plot(X_test, reg_pred, color='red', label='Regression Line')
plt.xlabel('Study Hours')
plt.ylabel('Test Score (%)')
plt.title('Simple Linear Regression Example')
plt.legend()
plt.grid(True)
plt.show()
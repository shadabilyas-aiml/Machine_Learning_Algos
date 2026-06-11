
#Supervise Learning  - (i)Single Linear Regression for Regression 
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

df = pd.read_csv('placement.csv')
print(df.head())
X = df.iloc[ : ,0:1]
y = df.iloc[ : , -1]

print(X)
print(y)

# train test and split using sklearn.model.selection

from sklearn.model_selection import train_test_split
X_train,X_test,y_train,y_test = train_test_split(X,y,test_size = 0.2, random_state=10)

# call the model 
from sklearn.linear_model import LinearRegression
lr = LinearRegression()

lr.fit(X_train, y_train)
print("X_test data are:",X_test)
print("y_test data are:",y_test)

pred = lr.predict(X_test)
# pred = lr.predict(X_test.iloc[1].values.reshape(-1,1))
# print("when CGPA is 8.5the Placement of pkg predicted  is  =",pred)

# now plot the graph after prediction

# plt.scatter(df['cgpa'],df['package'])
# plt.plot(X_test,lr.predict(X_test),color='red')
# plt.xlabel('CGPA')
# plt.ylabel('Placement')
# plt.title("CGPA-PLACEMENT_STUDENT _DETAILS")
# plt.show()
df1= pd.DataFrame({'Actual' : y_test, 'Predicted': pred})
print(df1)

# now calculate y = th0 + th1*x1
# here th0 is intercept
# and th1 is slope
# and x1 is CGPA
th0 = lr.intercept_
th1 = lr.coef_

print ("Slope is Th1 : ",lr.coef_)
print("Intercept is Th0 : ",lr.intercept_)
y = th0 + th1* X_test.iloc[0].values.reshape(-1,1)
print("Predicted Result of Index 0 is ",y)

# Now calculate Error using MSE

from sklearn.metrics import mean_squared_error
from sklearn.metrics import mean_absolute_error
print ("Mean Squared Error",mean_squared_error(y_test, pred))
print("Mean Absolute Error ",mean_absolute_error(y_test,pred))
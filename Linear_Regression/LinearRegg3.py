
#Supervise Learning  - (i) Single Linear Regression for Regression 
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

df= pd.read_csv('student_exam_scores.csv')
print(df.head())
X = df.iloc[ :,1:2]
y = df.iloc[ :,-1]
print("X-column Data are:",X)
print("y-column Data are:",y)

# now split train_test

X_train,X_test,y_train,y_test =train_test_split(X,y,test_size=0.2, random_state=2)

# now call LiearRegression model

lr = LinearRegression()
lr.fit(X_train,y_train)

y_pred = lr.predict(X_test)

df1= pd.DataFrame({'Actual' : y_test, 'Predicted': y_pred})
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
print ("Mean Squared Error",mean_squared_error(y_test, y_pred))
print("Mean Absolute Error ",mean_absolute_error(y_test,y_pred))

# now plot the graph after prediction
import matplotlib.pyplot as plt
plt.scatter(df['hours_studied'],df['exam_score'])
plt.plot(X_test,lr.predict(X_test),color='red')
plt.xlabel('hours_studied')
plt.ylabel('exam_score')
plt.title("hours_studied-exam_score_STUDENT _DETAILS")
plt.show()
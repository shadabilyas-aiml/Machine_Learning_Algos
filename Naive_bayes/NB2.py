import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.naive_bayes import CategoricalNB
from sklearn.model_selection import train_test_split

# Load dataset
data = pd.read_csv('playTennis.csv')
print(data.head())
print(data)

### using one hot encoding...
# 5️⃣ Convert Categorical to Numeric  Using One Hot Encoding Method --> use get_dummies()
#data = pd.get_dummies(data, columns=['Sex', 'Embarked'], drop_first=True)

###

# Encode categorical variables
le = LabelEncoder()
for col in data.columns:
    data[col] = le.fit_transform(data[col])

# Split features and target
X = data.drop('play', axis=1)
y = data['play']

# Train model
model = CategoricalNB()
model.fit(X, y)

# Predict for a new sample (Sunny, Cool, High, Strong)
sample = pd.DataFrame([[2, 1, 0, 1]], columns=X.columns)
print("Sample",sample)
pred = model.predict(sample)

print("Prediction:", "Play" if pred[0] == 1 else "Don't Play")


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=123)

nb = CategoricalNB()
nb.fit(X_train, y_train)
predictions = nb.predict(X_test)
df1= pd.DataFrame({'Actual' : y_test, 'Predicted': predictions})
print(df1)

# Confusion Matrix
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import  confusion_matrix
cm = confusion_matrix(y_test, predictions)
plt.figure(figsize=(4,4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title("Confusion Matrix - Play tennis ")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

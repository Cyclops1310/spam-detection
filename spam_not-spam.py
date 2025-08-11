# Import pandas for dataframes
import pandas as pd 

# Scikit learn for spliting data into training and testing set
from sklearn.model_selection import train_test_split

# ML models like linear/logistic regression linear is used for comparison
from sklearn.linear_model import LinearRegression, LogisticRegression

# To calculate accuracy 100%(if 1)
from sklearn.metrics import accuracy_score 

# Importing data from csv file and converting them in dataframe called data
data = pd.read_csv("spam_data.csv")

# This is for classifying input like e-mail length and exclamation
x = data.drop("is_spam",axis=1)

# This is for label/target
y = data["is_spam"]
# Spliting data for train-test(25% for testing rest for trainnig randomly)

x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.25,random_state=42)
# Calling linear regression
linear_model = LinearRegression()

# # Train the Linear Regression model on training data
linear_model.fit(x_train,y_train)

# Convert our test data into list in vector form
linear_preds = linear_model.predict(x_test)

# Taking round off using threshhold of 0.5
linear_binary = [1 if val>=0.5 else 0 for val in linear_preds]

print("\n linear Regression Result ")
print("Prediction(Row):",linear_preds)
print("Prediction(Binary): ",linear_binary)
print("Accuracy: ",accuracy_score(y_test,linear_binary))

# Calling logistic regression
log_model = LogisticRegression()

# Train the Logistic Regression model
log_model.fit(x_train,y_train)

# Predict labels (0 or 1) using logistic regression on the test set
log_preds = log_model.predict(x_test)

print("\n Logistic Regression Results:")
print("Prediction: ",log_preds)
print("Accuracy: ",accuracy_score(y_test,log_preds))

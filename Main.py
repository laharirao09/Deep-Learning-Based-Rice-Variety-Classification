from tkinter import messagebox
from tkinter import *
from tkinter import simpledialog
import tkinter
from tkinter import filedialog
from tkinter.filedialog import askopenfilename
import numpy as np 
import pandas as pd 
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix
import seaborn as sns
from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
import joblib
import os
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score

labels = ['Cammeo', 'Osmancik']


 
#fucntion to upload dataset
def uploadDataset():
    global filename, dataset
    text.delete('1.0', END)
    filename = filedialog.askopenfilename(initialdir="Dataset") #upload dataset file
    text.insert(END,filename+" loaded\n\n")
    dataset = pd.read_csv(filename) #read dataset from uploaded file
    text.insert(END,"Dataset Values\n\n")
    text.insert(END,str(dataset.head()))
    
def preprocessing():
    text.delete('1.0', END)
    global dataset, scaler
    global X_train, X_test, y_train, y_test, X, Y,sc
    #replace missing values with 0
    dataset.fillna(0, inplace = True)

    le=LabelEncoder()
    dataset['Class']=le.fit_transform(dataset['Class'])
    X= dataset.iloc[:,0:7]

    Y = dataset.iloc[:, -1]
   
    text.insert(END,"Dataset after features normalization\n\n")
    text.insert(END,str(X)+"\n\n")
    text.insert(END,"Total records found in dataset : "+str(X.shape[0])+"\n")
    text.insert(END,"Total features found in dataset: "+str(X.shape[1])+"\n\n")
    X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.3)
    text.insert(END,"Dataset Train and Test Split\n\n")
    text.insert(END,"80% dataset records : "+str(X_train.shape[0])+"\n")
    text.insert(END,"20% dataset records : "+str(X_test.shape[0])+"\n")
    sc = StandardScaler()
    X_train = sc.fit_transform(X_train)
    X_test  = sc.fit_transform(X_test)

def calculateMetrics(algorithm, testY, predict):
    global labels
    p = precision_score(testY, predict,average='macro') * 100
    r = recall_score(testY, predict,average='macro') * 100
    f = f1_score(testY, predict,average='macro') * 100
    a = accuracy_score(testY,predict)*100
    accuracy.append(a)
    precision.append(p)
    recall.append(r)
    fscore.append(f)
    text.insert(END,algorithm+" Accuracy  : "+str(a)+"\n")
    text.insert(END,algorithm+" Precision : "+str(p)+"\n")
    text.insert(END,algorithm+" Recall    : "+str(r)+"\n")
    text.insert(END,algorithm+" FSCORE    : "+str(f)+"\n\n")
    conf_matrix = confusion_matrix(testY, predict)
    ax = sns.heatmap(conf_matrix, xticklabels = labels, yticklabels = labels, annot = True, cmap="viridis" ,fmt ="g");
    ax.set_ylim([0,len(labels)])
    plt.title(algorithm+" Confusion matrix") 
    plt.ylabel('True class') 
    plt.xlabel('Predicted class') 
    plt.show() 

def run_LRC():
    text.delete('1.0', END)
    global X_train, X_test, y_train, y_test, X, Y
    global accuracy, precision, recall, fscore
    accuracy = []
    precision = []
    recall = []
    fscore = []
    
    # Check if the pkl file exists
    if os.path.exists('model/LogisticRegression_weights.pkl'):
        # Load the model from the pkl file
        rf_classifier= joblib.load('model/LogisticRegression_weights.pkl')
        predict = rf_classifier.predict(X_test)
        calculateMetrics("Logistic Regression Classifier", predict, y_test)
    else:
        clf = LogisticRegression(solver="saga",C=100,max_iter=5,class_weight="balanced")
        # Train the classifier on the training data
        clf.fit(X_train, y_train)
        # Make predictions on the test data
        predict=clf.predict(X_test)
        joblib.dump(clf, 'model/LogisticRegression_weights.pkl')
        print("LogisticRegression model trained and model weights saved.")
        calculateMsticetrics("Logistic Regression Classifier", predict, y_test)
    
def runDecisionTree():
    global classifier
    global X_train, X_test, y_train, y_test, X, Y, pca

    # Check if the pkl file exists
    if os.path.exists('model/ada_weights.pkl'):
        # Load the model from the pkl file
        classifier= joblib.load('model/ada_weights.pkl')
        predict = classifier.predict(X_test)
        calculateMetrics("Proposed DTC with AdaBoost Classifier", predict, y_test)
    else:
        # Initialize a DecisionTreeClassifier as the base estimator for AdaBoost
        base_estimator = DecisionTreeClassifier(max_depth=10)

        # Initialize the AdaBoost model with chosen parameters
        classifier= AdaBoostClassifier(base_estimator=base_estimator)
        
        # Train the classifier on the training data
        classifier.fit(X_train, y_train)
        # Make predictions on the test data
        predict=classifier.predict(X_test)
        # Save the model weights to a pkl file
        joblib.dump(classifier, 'model/ada_weights.pkl')
        print("DT with Adaboost classifier_model trained and model weights saved.")
        calculateMetrics("Proposed DTC with AdaBoost Classifier", predict, y_test)

def Detection():
    text.delete('1.0', END)
    global sc,classifier
    filename = filedialog.askopenfilename(initialdir="Dataset")
    dataset = pd.read_csv(filename)
    dataset.fillna(0, inplace = True)
    scaled_test=sc.fit_transform(dataset)
    predict = classifier.predict(scaled_test)
    test_temp = pd.read_csv(filename)#read data from uploaded file
    for index, row in test_temp.iterrows():
        # Get the prediction for the current row
        prediction = predict[index]    
        predicted_outcome = labels[prediction]
        # Print the current row of the dataset followed by its predicted outcome
        text.insert(END, f'Row {index + 1}: {row.to_dict()} - Predicted Outcome: {predicted_outcome}\n\n\n\n\n')
                     

import tkinter as tk

def show_admin_buttons():
    # Clear ADMIN-related buttons
    clear_buttons()
    # Add ADMIN-specific buttons
    tk.Button(main, text="Upload Rice Variety Dataset", command=uploadDataset, font=font1).place(x=330, y=550)
    tk.Button(main, text="Data Preprocessing", command=preprocessing, font=font1).place(x=620, y=550)
    tk.Button(main, text="Logistic Regression Classifier", command=run_LRC, font=font1).place(x=800, y=550)
    tk.Button(main, text="Proposed DTC with AdaBoost Classifier", command=runDecisionTree, font=font1).place(x=1050, y=550)

def show_user_buttons():
    # Clear USER-related buttons
    clear_buttons()
    # Add USER-specific buttons
    tk.Button(main, text="Prediction From Test Data", command=Detection, font=font1).place(x=650, y=650)

def clear_buttons():
    # Remove all buttons except ADMIN and USER
    for widget in main.winfo_children():
        if isinstance(widget, tk.Button) and widget not in [admin_button, user_button]:
            widget.destroy()

# Initialize the main tkinter window
main = tk.Tk()
screen_width = main.winfo_screenwidth()
screen_height = main.winfo_screenheight()
main.geometry(f"{screen_width}x{screen_height}")

# Configure title
font = ('times', 18, 'bold')
title = Label(main, text='Deep Learning based Rice Variety Classification for Supply Chain Integrity ')
title.config(bg='powder blue', fg='black')  
title.config(font=font)           
title.config(height=3, width=120)       
title.place(x=0,y=5)

# ADMIN and USER Buttons (Always visible)
font1 = ('times', 12, 'bold')
admin_button = tk.Button(main, text="ADMIN", command=show_admin_buttons, font=font1, width=20, height=2, bg='LightBlue')
admin_button.place(x=50, y=550)

user_button = tk.Button(main, text="USER", command=show_user_buttons, font=font1, width=20, height=2, bg='LightGreen')
user_button.place(x=50, y=650)


font1 = ('times', 12, 'bold')
text=Text(main,height=20,width=180)
scroll=Scrollbar(text)
text.configure(yscrollcommand=scroll.set)
text.place(x=50,y=120)
text.config(font=font1)
main.config(bg='misty rose')
main.mainloop()
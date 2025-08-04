import pandas as pd
import os
import numpy as np
from math import sqrt
import warnings

warnings.filterwarnings("ignore")

#Importing dataset
df= pd.read_csv("total_data.csv")
df=df[['PM.Attention.IsActive', 'PM.Attention.Scaled', 'PM.Attention.Raw', 'PM.Attention.Min', 'PM.Attention.Max', 'PM.Engagement.IsActive', 'PM.Engagement.Scaled', 'PM.Engagement.Raw', 'PM.Engagement.Min', 'PM.Engagement.Max', 'PM.Excitement.IsActive', 'PM.Excitement.Scaled', 'PM.Excitement.Raw', 'PM.Excitement.Min', 'PM.Excitement.Max', 'PM.LongTermExcitement', 'PM.Stress.IsActive', 'PM.Stress.Scaled', 'PM.Stress.Raw', 'PM.Stress.Min', 'PM.Stress.Max', 'PM.Relaxation.IsActive', 'PM.Relaxation.Scaled', 'PM.Relaxation.Raw', 'PM.Relaxation.Min', 'PM.Relaxation.Max', 'PM.Interest.IsActive', 'PM.Interest.Scaled', 'PM.Interest.Raw', 'PM.Interest.Min', 'PM.Interest.Max']]
df=df.dropna()

#creating emotion data field
df["Emotion"]=np.nan

print(df.info())

#calculating threshold for emotion prediction
sum_attention=0
sum_engagement=0
sum_excitement=0
sum_stress=0
sum_relax=0
sum_interest=0

for j in range(718):
    sum_attention+=(df.loc[j,:]['PM.Attention.Raw'])
    sum_engagement+=(df.loc[j,:]['PM.Engagement.Raw'])
    sum_excitement+=(df.loc[j,:]['PM.Excitement.Raw'])
    sum_stress+=(df.loc[j,:]['PM.Stress.Raw'])
    sum_relax+=(df.loc[j,:]['PM.Relaxation.Raw'])
    sum_interest+=(df.loc[j,:]['PM.Interest.Raw'])

engagement=sum_engagement/720
attention=sum_attention/720
excitement=sum_excitement/720
stress=sum_stress/720
relax=sum_relax/720
interest=sum_interest/720

#entering all the values into the dataframe based on the threshold
for i in range(720):
    if(i>-1):
        if ((df.loc[i,:]['PM.Interest.Raw'])>interest and (df.loc[i,:]['PM.Engagement.Raw'])>engagement and (df.loc[i,:]['PM.Attention.Raw'])>attention):
            df.loc[i,'Emotion']=0 #focused 
            i+=1
        
        elif ((df.loc[i,:]['PM.Interest.Raw'])>interest and (df.loc[i,:]['PM.Engagement.Raw'])>engagement and (df.loc[i,:]['PM.Excitement.Raw'])>excitement):
            df.loc[i,'Emotion']=1 #happy
            i+=1
        
        elif ((df.loc[i,:]['PM.Interest.Raw'])<interest and (df.loc[i,:]['PM.Engagement.Raw'])<engagement and (df.loc[i,:]['PM.Excitement.Raw'])<excitement and (df.loc[i,:]['PM.Relaxation.Raw'])<relax ):
            df.loc[i,'Emotion']=2 #sad
            i+=1
        
        elif ((df.loc[i,:]['PM.Interest.Raw'])<interest and (df.loc[i,:]['PM.Engagement.Raw'])<engagement and (df.loc[i,:]['PM.Excitement.Raw'])<excitement and (df.loc[i,:]['PM.Relaxation.Raw'])>(relax+(relax*0.5)) and (df.loc[i,:]['PM.Attention.Raw'])<attention and (df.loc[i,:]['PM.Stress.Raw'])<stress):
            df.loc[i,'Emotion']=3 #sleep
            i+=1
            
        elif ((df.loc[i,:]['PM.Excitement.Raw'])>excitement and (df.loc[i,:]['PM.Relaxation.Raw'])<relax and (df.loc[i,:]['PM.Stress.Raw'])>stress):
            df.loc[i,'Emotion']=4 #anxious
            i+=1
        

    else:
        pass
df=df.dropna()
print(df.info())


print("STARTING WITH MODEL")

#dividing all the fields into features(X) and output value(y) 
X=df[['PM.Attention.Scaled', 'PM.Attention.Raw', 'PM.Attention.Min', 'PM.Attention.Max', 'PM.Engagement.Scaled', 'PM.Engagement.Raw', 'PM.Engagement.Min', 'PM.Engagement.Max', 'PM.Excitement.Scaled', 'PM.Excitement.Raw', 'PM.Excitement.Min', 'PM.Excitement.Max', 'PM.LongTermExcitement', 'PM.Stress.Scaled', 'PM.Stress.Raw', 'PM.Stress.Min', 'PM.Stress.Max', 'PM.Relaxation.Scaled', 'PM.Relaxation.Raw', 'PM.Relaxation.Min', 'PM.Relaxation.Max', 'PM.Interest.Scaled', 'PM.Interest.Raw', 'PM.Interest.Min', 'PM.Interest.Max']]
y= df[['Emotion']]

print(X.info())
print(y.info())

#splitting data into train and test sets
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, random_state=42)


#using support vector classifier model
from sklearn.svm import SVC
svc=SVC(kernel = 'linear', C = 1)
svm_model_linear = svc.fit(X_train, y_train) 
svm_predictions = svm_model_linear.predict(X_test)   
accuracy1 = svm_model_linear.score(X_test, y_test)

#using K-Nearest neighbor classifier model 
from sklearn.neighbors import KNeighborsClassifier 
knn = KNeighborsClassifier(n_neighbors = 7).fit(X_train, y_train) 
accuracy2 = knn.score(X_test, y_test)   
knn_predictions = knn.predict(X_test)  

#using naive bayes classifier model
from sklearn.naive_bayes import GaussianNB 
gnb = GaussianNB().fit(X_train, y_train) 
gnb_predictions = gnb.predict(X_test) 
accuracy3 = gnb.score(X_test, y_test)  


#using hyperparameter tuning to find the best parameters and try to get a better accuracy rate
from sklearn.model_selection import GridSearchCV 
   
param_grid = {'C': [0.1, 1, 10, 100, 1000],  
              'gamma': [1, 0.1, 0.01, 0.001, 0.0001], 
              'kernel': ['rbf'],
              'max_iter' : [5,10,20,30]}  


grid = GridSearchCV(SVC(), param_grid, refit = True, verbose = 3) 
grid.fit(X_train, y_train)

print(grid.best_params_)   
print(grid.best_estimator_)

grid_predictions = grid.predict(X_test)
accuracy2 = grid.score(X_test, y_test)


'''PM_Attention_Scaled = float(input("Enter PM.Attention.Scaled: "))
PM_Attention_Raw = float(input("Enter PM.Attention.Raw: "))
PM_Attention_Min = float(input("Enter PM.Attention.Min: "))
PM_Attention_Max = float(input("Enter PM.Attention.Max: "))

PM_Engagement_Scaled = float(input("Enter PM.Engagement.Scaled: "))
PM_Engagement_Raw = float(input("Enter PM.Engagement.Raw: "))
PM_Engagement_Min = float(input("Enter PM.Engagement.Min: "))
PM_Engagement_Max = float(input("Enter PM.Engagement.Max: "))

PM_Excitement_Scaled = float(input("Enter PM.Excitement.Scaled: "))
PM_Excitement_Raw = float(input("Enter PM.Excitement.Raw: "))
PM_Excitement_Min = float(input("Enter PM.Excitement.Min: "))
PM_Excitement_Max = float(input("Enter PM.Excitement.Max: "))

PM_LongTermExcitement = float(input("Enter PM.LongTermExcitement: "))
PM_Stress_Scaled = float(input("Enter PM.Stress.Scaled: "))
PM_Stress_Raw = float(input("Enter PM.Stress.Raw: "))
PM_Stress_Min = float(input("Enter PM.Stress.Min: "))
PM_Stress_Max = float(input("Enter PM.Stress.Max: "))

PM_Relaxation_Scaled = float(input("Enter PM.Relaxation.Scaled: "))
PM_Relaxation_Raw = float(input("Enter PM.Relaxation.Raw: "))
PM_Relaxation_Min = float(input("Enter PM.Relaxation.Min: "))
PM_Relaxation_Max = float(input("Enter PM.Relaxation.Max: "))

PM_Interest_Scaled = float(input("Enter PM.Interest.Scaled: "))
PM_Interest_Raw = float(input("Enter PM.Interest.Raw: "))
PM_Interest_Min = float(input("Enter PM.Interest.Min: "))
PM_Interest_Max = float(input("Enter PM.Interest.Max: "))

input1 = [PM_Attention_Scaled, PM_Attention_Raw, PM_Attention_Min, PM_Attention_Max,
     PM_Engagement_Scaled, PM_Engagement_Raw, PM_Engagement_Min, PM_Engagement_Max,
     PM_Excitement_Scaled, PM_Excitement_Raw, PM_Excitement_Min, PM_Excitement_Max,
     PM_LongTermExcitement, PM_Stress_Scaled, PM_Stress_Raw, PM_Stress_Min, PM_Stress_Max,
     PM_Relaxation_Scaled, PM_Relaxation_Raw, PM_Relaxation_Min, PM_Relaxation_Max,
     PM_Interest_Scaled, PM_Interest_Raw, PM_Interest_Min, PM_Interest_Max]
'''

#user made input to test the model
input1=[0.533909, -9.452941, -15.592322, -2.570365, 0.675207, 2.958717, -1.346449, 9.078277, 0.150152, 2.958717, 1.877507, 9.078277, 0.150214, 0.403418, 47.73925, -376.611197, 629.697971, 0.19262, 0.114299, 0.067169, 0.272295, 0.465007, 3.77984, -24.467801, 34.970069]
X.loc[len(X)-1,:]=input1
output1=grid.predict(X.loc[338,:].to_numpy().reshape(1,-1))

#displaying the emotion and playing the mood specific song
def func(val):
    return {
        0: 'Focused',
        1: 'Happy',
        2: 'Sad',
        3: 'Sleep',
        4: 'Anxious',
    }.get(val, 'Invalid Value')

pred_emotion=func(int(output1[0]))
print("The current emotion is:",pred_emotion)
print("Playing a song to cater the current mood")
output1[0]=4
if (output1[0]==0):
    file="focused.mp3"
    os.system("mpg123 " + file)
elif (output1[0]==1):
    file="happy.mp3"
    os.system("mpg123 " + file)
elif (output1[0]==2):
    file="sad.mp3"
    os.system("mpg123 " + file)
    print("playing sound")
elif (output1[0]==3):
    file="sleep.mp3"
    os.system("mpg123 " + file)
elif (output1[0]==4):
    file="anxious.mp3"
    os.system("mpg123 " + file)
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

#%% import libraries and read csv
import pandas as pd
import numpy as np
from matplotlib import pyplot as plt
from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve, accuracy_score, confusion_matrix, classification_report, RocCurveDisplay
import statsmodels.api as sm
import seaborn as sns

dfQual = pd.read_csv("rmpCapstoneQual.csv", header=None)
dfNum = pd.read_csv("rmpCapstoneNum.csv")
dfNum.columns = ["Average_Rating","Difficulty","Number_of_Ratings","Pepper","Take_Again","Number_Online","Male","Female"]

#%% Preprocessing

meanNumRbefore = np.nanmean(dfNum.Number_of_Ratings)
modeNum = stats.mode(dfNum.Number_of_Ratings, nan_policy="omit")
meanRatingBefore = np.nanmean( dfNum.Average_Rating)

dfNum = dfNum[dfNum.Number_of_Ratings >= 10]
#Chose to include professors with 10+ ratings. shrinking intial dataframe from 89893 to 9841
#Significantly reduces available data, but reduces SEM

meanNumR = np.nanmean(dfNum.Number_of_Ratings)
meanRatingAfter = np.nanmean( dfNum.Average_Rating)


#%% Question 1: Gender Discrimination


#Remove cases where professor is marked as both genders or neither    
dfGenFiltered = dfNum[(dfNum['Male'] != dfNum['Female'])] #remove cases of both male and female or neither.

dfMale = dfGenFiltered[(dfGenFiltered['Male'] == 1)]
dfFemale = dfGenFiltered[(dfGenFiltered['Female'] == 1)]

maleRatingStd = dfMale["Average_Rating"].std()
femaleRatingStd = dfFemale["Average_Rating"].std() #compare variances 

stats.probplot(dfMale.Average_Rating, dist="norm", plot=plt)
plt.title("QQ Plot for Male Average Ratings")
plt.show()

stats.probplot(dfFemale.Average_Rating, dist="norm", plot=plt)
plt.title("QQ Plot for Female Average Ratings")
plt.show()

u_stat_discrim, p_value_discrim = stats.mannwhitneyu(dfFemale.Average_Rating, dfMale.Average_Rating, alternative="less")
#alpha is .005, p-value is lower.
#Therefore: evidence of bias.

sns.kdeplot(dfMale.Average_Rating, label='Male Average Ratings', fill=True) #plot data
sns.kdeplot(dfFemale.Average_Rating, label='Female Average Rating', fill=True)

plt.title("Distribution of Average Ratings") #plot distribution
plt.xlabel("Average Rating")
plt.ylabel("Density")
plt.legend()
plt.show()


#%% Question 2: Experience and Quality

df2cleaned = dfNum[['Average_Rating', 'Number_of_Ratings']].dropna() 
#remove nans between average rating and number of rating

plt.scatter(df2cleaned['Number_of_Ratings'], df2cleaned['Average_Rating'])
plt.xlabel("Number of Ratings (Experience)")
plt.ylabel("Average Rating (Quality)")
plt.title("Experience vs Teaching Quality")
plt.show()

corr_expVSqual, p_value_expVSqual = stats.spearmanr(df2cleaned['Average_Rating'], df2cleaned['Number_of_Ratings'])
# use pearson test, found stats sig so there is a relationship

#%% Question 3: Relationship of rating and difficulty

df3cleaned = dfNum[['Average_Rating', 'Difficulty']].dropna() #drop nan

ratingCol3 = df3cleaned[['Average_Rating']]
diffCol = df3cleaned[['Difficulty']]

corr3, p3 = stats.spearmanr(ratingCol3, diffCol)    

plt.scatter(df3cleaned['Difficulty'], df3cleaned['Average_Rating'])
plt.xlabel("Difficulty")
plt.ylabel("Average Rating")
plt.title("Difficuilty vs Average Rating")
plt.legend()
plt.show()


#%% Question 4: Online and Ratings

plt.hist(dfNum.Number_Online, bins=20)
plt.xticks([0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19])
plt.xlabel("Number of Online Classes")
plt.ylabel("Number of Professors")
plt.title("Number of Online Classes Taught")
plt.show()

onlineMedian = np.nanmedian(dfNum[(dfNum['Number_Online'] > 0)])

#given that most professors don't teach online classes, and a few do. I am classifying any professor with more than 1 class as teach alot
dfMoreOnline = dfNum[(dfNum['Number_Online'] > 1)]
dfLessOnline = dfNum[(dfNum['Number_Online'] <= 1)]


sns.kdeplot(dfMoreOnline['Average_Rating'], label='Many Online Classes', fill=True) #plot data
sns.kdeplot(dfLessOnline['Average_Rating'], label='Few/No Online Classes', fill=True)

plt.title("Distribution of Average Ratings")
plt.xlabel("Average Rating")
plt.ylabel("Density")
plt.legend()
plt.show()


u_online, p_value_online = stats.mannwhitneyu(dfMoreOnline.Average_Rating, dfLessOnline.Average_Rating, alternative='two-sided')
#perform mannwhitney test, p-val > alpha fail  reject null hypothesis.


#%% Question 5: Relationship of Rating and Taking again

df5cleaned = dfNum[['Average_Rating', 'Take_Again']].dropna()

ratingCol5 = df5cleaned[['Average_Rating']]
againCol = df5cleaned[['Take_Again']]

#ratingCol5 = sm.add_constant(ratingCol5)

lrRatingTakeAgain = sm.OLS(againCol, ratingCol5).fit() #pred proportion of students take again from avg_rating

print(lrRatingTakeAgain.summary()) 


plt.scatter(ratingCol5, againCol)
plt.plot(ratingCol5, lrRatingTakeAgain.fittedvalues, color = "red", label='Regression Line')
plt.xlabel("Average_Rating")
plt.ylabel("Proportion of Students That Would Take Again")
plt.title("Average Rating vs Proportion of Students That Would Take Again")
plt.legend()
plt.show()

#%% Question 6: Hot and Ratings

dfPepper = dfNum[(dfNum['Pepper'] == True)]
dfNoPep = dfNum[(dfNum['Pepper'] == False)]

pepperRatingCol = dfPepper['Average_Rating'].dropna()
noPepRatingCol = dfNoPep['Average_Rating'].dropna()

sns.kdeplot(pepperRatingCol, label='Hot Professors', fill=True) #plot data
sns.kdeplot(noPepRatingCol, label='Not Hot Professors', fill=True)

plt.title("Distribution of Average Ratings") #plot distribution
plt.xlabel("Average Rating")
plt.ylabel("Density")
plt.legend()
plt.show()

u_stat_pepper, p_value_pepper = stats.mannwhitneyu(pepperRatingCol, noPepRatingCol, alternative='greater')
# U test 

#%% Question 7: Predict average rating from difficulty

df7cleaned = dfNum[['Average_Rating', 'Difficulty']].dropna()

ratingCol7 = df7cleaned[["Average_Rating"]]
diffCol7 = df7cleaned[["Difficulty"]]


X_train7, X_test7, y_train7, y_test7 = train_test_split(diffCol7, ratingCol7, test_size=0.2, random_state=17480544)

lrRatingDiff = LinearRegression().fit( X_train7, y_train7 )

y_pred7 = lrRatingDiff.predict(X_test7)
residuals7 = y_test7.values.flatten() - y_pred7.flatten()

r2 = r2_score(y_test7, y_pred7)

rmse7 = np.sqrt(mean_squared_error(y_test7, y_pred7))

slope = lrRatingDiff.coef_[0]
intercept = lrRatingDiff.intercept_

sm.qqplot(residuals7, line='45') #Check normality of residuals
plt.title("Q-Q Plot of Residuals")
plt.show()

plt.scatter(df7cleaned['Difficulty'], df7cleaned['Average_Rating'])
plt.plot(diffCol7, lrRatingDiff.predict(diffCol7), color = "red", label='Regression Line')
plt.xlabel("Difficulty")
plt.ylabel("Average Rating")
plt.title("Difficuilty vs Average Rating")
plt.legend()
plt.show()

#%% Question 8: Predict Average Rating with all variables

dfclean8 = dfNum.dropna()

X8 = dfclean8[["Difficulty", "Number_of_Ratings", "Pepper", "Take_Again", "Number_Online", "Male","Female"]]

y8 = dfclean8[["Average_Rating"]]

#split data and build model
X_train8, X_test8, y_train8, y_test8 = train_test_split(X8, y8, test_size=0.2, random_state=17480544)

lrMulti = LinearRegression().fit( X_train8, y_train8 )

#calc r2 and rmse
y_pred8 = lrMulti.predict(X_test8)
residuals8 = y_test8.values.flatten() - y_pred8.flatten()

r2 = r2_score(y_test8, y_pred8)

rmse8 = np.sqrt(mean_squared_error(y_test8, y_pred8))

betas = lrMulti.coef_[0]
diffSlope = betas[0]
numSlope = betas[1]
pepperSlope = betas[2]
againSlope = betas[3]
onlineSlope = betas[4]
maleSlope = betas[5]
femaleSlope = betas[6]

##Evaluate Model
corrTable = X8.corr()
sns.heatmap(corrTable, cmap='coolwarm', fmt='.2f', square=True, annot=True)

plt.title("Correlation Matrix")
plt.show()

sm.qqplot(residuals8, line='45') #Check normality of residuals
plt.title("Q-Q Plot of Residuals")
plt.show()

#Drop female catergory bc corr with male
#Drop take again



#%% Question 9: Classify Pepper from Average Rating

df_cleaned9 = dfNum[['Average_Rating', 'Pepper']].dropna()

df_cleaned9.Pepper.value_counts()

X9 = df_cleaned9[["Average_Rating"]]
y9 = df_cleaned9["Pepper"]

X_train9, X_test9, y_train9, y_test9 = train_test_split(X9, y9, test_size=0.2, random_state=17480544)

logR = LogisticRegression().fit( X_train9, y_train9 )

y_pred9 = logR.predict(X_test9)
y_prob9 = logR.predict_proba(X_test9)[:, 1]

print(classification_report(y_test9, y_pred9))
print(confusion_matrix(y_test9, y_pred9))
auc_score = roc_auc_score(y_test9, y_prob9)

fpr, tpr, thresholds = roc_curve(y_test9, y_prob9)
RocCurveDisplay(fpr=fpr, tpr=tpr).plot()
plt.title("ROC Curve")
plt.show()

#%% Question 10: Classification of Pepper with all variables
df_clean10 = dfNum.dropna()

df_clean10.Pepper.value_counts()

X_col10 = df_clean10[["Average_Rating","Difficulty","Number_of_Ratings","Take_Again","Number_Online","Male","Female"]]
y10 = df_clean10["Pepper"]

X_train10, X_test10, y_train10, y_test10 = train_test_split(X_col10, y10, test_size=0.2, random_state=17480544)

logR10 = LogisticRegression().fit( X_train10, y_train10)

y_pred10 = logR10.predict(X_test10)
y_prob10 = logR10.predict_proba(X_test10)[:, 1]

print(classification_report(y_test10, y_pred10))
print(confusion_matrix(y_test10, y_pred10))
auc_score = roc_auc_score(y_test10, y_prob10)

fpr, tpr, thresholds = roc_curve(y_test10, y_prob10)
RocCurveDisplay(fpr=fpr, tpr=tpr).plot()
plt.title("ROC Curve")
plt.show()

#%% Extra Credit

dfExtra = pd.concat([dfNum, dfQual], axis=1)
dfExtra.columns = ["Average_Rating","Difficulty","Number_of_Ratings","Pepper","Take_Again","Number_Online","Male","Female", "Major", "School", "State"]

dfExtra = dfExtra[dfExtra.Number_of_Ratings >= 10]

'''
dfNum['Average_Rating'] = dfNum['Average_Rating'].astype(float)
dfNum['Difficulty'] = dfNum['Difficulty'].astype(float)
dfNum['Number_of_Ratings'] = dfNum['Number_of_Ratings'].astype(int)
dfNum['Pepper'] = dfNum['Pepper'].astype(int)
dfNum['Take_Again'] = dfNum['Take_Again'].astype(int)
dfNum['Number_Online'] = dfNum['Number_Online'].astype(int)
dfNum['Male'] = dfNum['Male'].astype(int)
dfNum['Female'] = dfNum['Female'].astype(int)
'''

dfNY = dfExtra[(dfExtra['State'] == "NY" )]
dfStates = dfExtra[(dfExtra['State'] != "NY" )]

dfStates.dropna(subset=["State"])

ratingNY = dfNY.Average_Rating.dropna()
ratingState = dfStates.Average_Rating.dropna()

sns.kdeplot(ratingNY, label='NY Average Ratings', fill=True) #plot data
sns.kdeplot(ratingState, label='Other States'' Average Rating', fill=True)

plt.title("Distribution of Average Ratings") #plot distribution
plt.xlabel("Average Rating")
plt.ylabel("Density")
plt.legend()
plt.show()

u_ny, p_ny = stats.mannwhitneyu(ratingNY, ratingState, alternative='two-sided')




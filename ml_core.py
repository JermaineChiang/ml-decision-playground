"""Live model fitting on built-in datasets, with leakage-safe pipelines."""
import numpy as np
from sklearn.datasets import load_iris,load_wine,load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier,GradientBoostingClassifier
from sklearn.metrics import accuracy_score,precision_recall_fscore_support,confusion_matrix

DATASETS={'iris':load_iris,'wine':load_wine,'breast_cancer':load_breast_cancer}
MODEL_NAMES={'logistic':'Logistic Regression','knn':'K-Nearest Neighbors','svm':'Support Vector Machine','tree':'Decision Tree','forest':'Random Forest','boosting':'Gradient Boosting'}
def estimator(name):
    return {
        'logistic':LogisticRegression(max_iter=1800,random_state=42),
        'knn':KNeighborsClassifier(n_neighbors=5),
        'svm':SVC(C=1.0,gamma='scale',random_state=42),
        'tree':DecisionTreeClassifier(max_depth=5,random_state=42),
        'forest':RandomForestClassifier(n_estimators=90,max_depth=8,random_state=42),
        'boosting':GradientBoostingClassifier(n_estimators=80,random_state=42),
    }[name]
def evaluate(dataset='iris',model_name='knn',test_size=.25):
    if dataset not in DATASETS or model_name not in MODEL_NAMES:raise ValueError('Invalid selection')
    if test_size not in (.2,.25,.3):raise ValueError('Invalid test size')
    d=DATASETS[dataset]();X=np.asarray(d.data);y=np.asarray(d.target)
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=test_size,random_state=42,stratify=y)
    pipe=Pipeline([('scaler',StandardScaler()),('clf',estimator(model_name))]);pipe.fit(Xtr,ytr)
    pred=pipe.predict(Xte)
    precision,recall,f1,_=precision_recall_fscore_support(yte,pred,average='macro',zero_division=0)
    report={'accuracy':round(float(accuracy_score(yte,pred)),4),'precision':round(float(precision),4),'recall':round(float(recall),4),'f1':round(float(f1),4),'matrix':confusion_matrix(yte,pred).tolist(), 'test_count':int(len(yte)),'train_count':int(len(ytr)),'feature_count':int(X.shape[1]),'class_names':list(map(str,d.target_names))}
    # PCA projection for EXPLORATORY visualization only, fitted on training features.
    # It is not used as model input and cannot explain each original model decision boundary.
    viz=Pipeline([('scaler',StandardScaler()),('pca',PCA(n_components=2,random_state=42))])
    viz.fit(Xtr)
    xy=viz.transform(Xte)
    report['plot_points']=[{'x':round(float(x),3),'y':round(float(z),3),'truth':int(t),'pred':int(p)} for (x,z),t,p in zip(xy,yte,pred)]
    report['pca_explained']=round(float(sum(viz.named_steps['pca'].explained_variance_ratio_)),4)
    return report

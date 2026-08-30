import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import root_mean_squared_error
from training.train_utils import DATA_FILE_PATH, MODEL_DIR, MODLE_PATH



df=(
    pd
    .read_csv(DATA_FILE_PATH)
    .drop_duplicates()
    .drop(columns=['name','model','edition'])
)

X=df.drop(columns='selling_price')
y=df.selling_price.copy()
# print(X.shape, y.shape)

X_train, X_test, y_train, y_test=train_test_split(X,y,test_size=0.2,random_state=42)
# print(X_train.shape, y_train.shape)
# print(X_test.shape, y_test.shape)

num_cols=X_train.select_dtypes(include='number').columns.tolist() #this will give all of the numerical columns
cat_cols=[col for col in X_train.columns if col not in num_cols]

# Imputation = Filling missing data with varios strategis for numeric and categorical data
num_pipe=Pipeline(steps=[
    ('imputer',SimpleImputer(strategy='median')),
    ('scalar',StandardScaler())
])
cat_pipe=Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),#it will the missing value with missing
    ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))#if any unknow category comes then that will be replaced with 'ignore'
])
preprocessor=ColumnTransformer(transformers=[
    ('num', num_pipe, num_cols),
    ('cat', cat_pipe, cat_cols)
])
# (custom_names, operation, columns to transform)
# preprocessor.fit_transform(X_train)

regressor=RandomForestRegressor(
    n_estimators=10, max_depth=5, random_state=42
)

# the data type of rf_model will be equivalent to the last step that will execute in pipeline
# in this case the data type of rf_model will be equivalen to regressor
rf_model=Pipeline(steps=[
    ('pre', preprocessor),
    ('reg',regressor)
])
rf_model.fit(X_train,y_train)

os.makedirs(MODEL_DIR,exist_ok=True)

joblib.dump(rf_model, MODLE_PATH)


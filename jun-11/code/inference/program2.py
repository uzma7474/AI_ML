# import required packages
import numpy as np
from flask import Flask, render_template, request
import pickle

# load the model
with open('./model.pkl', 'rb') as file:
    model = pickle.load(file)

# create the flask app
app = Flask(__name__)

# add the welcome route
@app.route('/', methods=['GET'])
def root():
    return render_template('index.html')

# add the predict route
@app.route('/predict', methods=['POST'])
def predict():
    # read the data sent by the user
    sat_score = float(request.form.get('sat_score'))
    
    # inference the model to predict the GPA 
    gpa = model.predict([[sat_score]])
    print(f"gpa = {gpa[0]}")

    # while rendering the html, send the result
    return render_template("result.html", gpa=gpa[0])
    

# run the app
app.run(host="0.0.0.0", port=5500, debug=True)
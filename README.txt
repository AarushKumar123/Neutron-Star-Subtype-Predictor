Neutron Star Subtype Predictor
Senior Capstone Project - Aarush Kumar

A machine learning web app that predicts neutron star subtypes from mass and magnetic field data.
This is built for educational purposes only.


------What This App Does------

In this app,you basically enter a neutron star's mass and magnetic field strength and the app runs it
through a trained Random Forest model to predict its subtype. It shows you:

- The predicted subtype (Pulsar, Magnetar, or X-ray Binary)
- Typical dataset ranges for that subtype
- A scatter plot of the full dataset distribution
- A feature importance chart/bar chart showing which input matters more

------------------------------

------About the Model------

- Algorithm: Random Forest Classifier

- Dataset: Custom Neutron Star Predictions Dataset

- Features: Mass (M☉) and Magnetic Field Strength (G)

- Subtypes: Pulsar, Magnetar, X-ray Binary

------------------------------

______________How to Run It______________

Step 1 — Make sure Python is installed

Open a terminal and run:

    python3 --version

You should see something like "Python 3.11.0". If that's not there, download from here:
https://www.python.org/downloads/

------------------------------

Step 2 — Install Visual Studio Code

Download it from https://code.visualstudio.com/ and install it.

------------------------------

Step 3 — Open the folder in VS Code

- Open VS Code
- Click File, then Open Folder
- Select the Neutron Star Subtype Predictor folder

------------------------------

Step 4 — Open a terminal in VS Code

- Click Terminal at the top menu
- Click New Terminal

------------------------------

Step 5 — Install the packages

    pip install -r requirements.txt

This only needs to be done once. It might take a minute or two.

------------------------------

Step 6 — Start the app

    python3 -m streamlit run app.py

It should open in your browser automatically. If it doesn't, go to:
http://localhost:8501

------------------------------

Step 7 — Use it

1. Enter a mass value in solar masses (M☉)
2. Enter a magnetic field strength as an exponent or in Gauss
3. Click "Predict Subtype"
4. See your predicted subtype and where it falls in the dataset

------------------------------


The Project Structure

    Neutron Star Subtype Predictor/
    |
    |-- app.py                                      The main Streamlit app
    |-- requirements.txt                            Python packages needed to run it
    |-- README.txt                                  You're reading this
    |-- train_model.py                              Model training code
    |-- rf_neutron_star_model.joblib                The trained model
    |-- Dataset for Neutron Star Predictions.xlsx   Dataset used for training

------------------------------

Note

This is a school project built for educational purposes. The model was trained
on a custom dataset. Predictions are meant to show machine learning
concepts and should obviously not be used for actual astrophysical research. There
are real models for that on made by NASA and other companies.
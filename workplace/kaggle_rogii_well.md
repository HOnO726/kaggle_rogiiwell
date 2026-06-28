# ROGII - Wellbore Geology Prediction
## Overview
Drilling a horizontal well is like navigating underground without a map. The path forward runs through layers of rock you can’t see.

Build models to predict the geology along a horizontal wellbore. Your work will help automate and improve drilling operations in the oil and gas industry.

## Description
Roughly 10,000 horizontal wells are drilled worldwide every year, yet much of the drilling process still relies on manual interpretation by experts. These operations require immense technical precision, where even small deviations from the target zone can lead to significant resource waste. If the well drifts into less favorable geology, it results in inefficient energy recovery and may require additional corrective measures that increase the overall environmental footprint of the site.

Interpreting the subsurface is challenging because direct measurements are inherently limited. Data from wells, seismic surveys, and logging tools only show part of the picture. Rock layers start out stacked like a layer cake, but can bend or break along faults, making it hard to know exactly where the drill bit sits within the formation. Geologists and engineers analyze incoming data to steer the well, but current analytical tools often struggle to match the nuance of expert interpretation.

In this competition, you’ll develop machine learning models that predict the geology encountered along a horizontal wellbore. Your models should identify favorable layers from drilling data and help guide well placement more accurately during operations.

Your solution could help reduce resource waste by minimizing redundant drilling, improve operational safety by better predicting geological hazards, and move the industry toward automated systems that make faster, more consistent, and data-driven decisions.

A clearer map beneath the surface could make every meter count.

## Evaluation
Submissions are scored on the root mean squared error. RMSE is defined as:

where y_hat is the predicted value, y is the original value, and n is the number of rows in the test data.

### Submission File
For each row in the test set, you must predict the value of the target tvt as described on the data tab, each on a separate row in the submission file. The file should contain a header and have the following format:
id,tvt
000d7d20_1442,0.0
000d7d20_1443,0.0
000d7d20_1444,0.0
000d7d20_1445,0.0
...

### Working Note Award (optional)
Eligibility: teams must be in the Medal Zone in the public leaderboard to be eligible for a Working Note Award.

The Working Note will be evaluated using the following criteria:
1. Breadth and Depth of Exploration
2. Insights About the Data and Wells
3. Physical Meaningfulness of the Solution
4. Contribution of Individual Ideas
5. Uncertainty Estimation

###Code Requirements
Submissions to this competition must be made through Notebooks. In order for the "Submit" button to be active after a commit, the following conditions must be met:

CPU Notebook <= 9 hours run-time
GPU Notebook <= 9 hours run-time
Internet access disabled
Freely & publicly available external data is allowed, including pre-trained models
Submission file must be named submission.csv
Please see the Code Competition FAQ for more information on how to submit. And review the code debugging doc if you are encountering submission errors.
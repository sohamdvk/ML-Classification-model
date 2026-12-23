# University Admission Prediction — Logistic Regression from Scratch

A logistic regression model, written from scratch in Python with NumPy, that predicts a student's chance of university admission from their scores on two exams.

## The problem

Imagine you're the administrator of a university department and want to estimate each applicant's chance of admission. You have past applicants' scores on two exams, along with the final decision for each one. This model learns from that history, so it can estimate the chance for a new applicant from their two scores alone.

## The data

`Classification_model/Dataset.py` holds 200 past applicants as two NumPy arrays:

- `X_admissions`: scores on exam 1 and exam 2 (between 30 and 100)
- `y_admissions`: the decision (1 = admitted, 0 = not admitted)

The data is synthetic, with some randomness added on purpose, so no model can get every student right. It follows the same idea as the classic exercise from Andrew Ng's Machine Learning course.

The students are shuffled and split into 160 for training and 40 for testing.

![Training data before and after scaling](Classification_model/images/scatter_plot.png)

Admitted students sit mostly towards the top right, so a straight line can separate the two groups well. Scaling changes the numbers on the axes but keeps the pattern the same.

## How it works

The model takes a weighted sum of the two scores and passes it through the sigmoid function, which turns it into a probability between 0 and 1:

```
f(x) = sigmoid(w · x + b)
sigmoid(z) = 1 / (1 + e^(-z))
```

It's built from these functions, all written by hand:

1. **`sigmoid`**: turns any number into a probability
2. **`compute_cost`**: the log loss, `J(w, b) = (1 / m) * Σ [−yᵢ log(f(xᵢ)) − (1 − yᵢ) log(1 − f(xᵢ))]`
3. **`compute_gradient`**: the partial derivatives of the cost with respect to `w` and `b`
4. **`zscore_normalisation`**: scales each exam to mean 0 and standard deviation 1
5. **`gradient_descent`**: starts at `w = [0, 0], b = 0` and updates both parameters for 1000 iterations with a learning rate of `α = 0.1`
6. **`predict`**: returns 1 (admitted) if the probability is 0.5 or more, otherwise 0
7. **`admission_chance`**: scales a new student's scores and returns their chance of admission, using the trained `w` and `b`

## Results

| | Students | Accuracy |
|---|---|---|
| Training | 160 | 93% |
| Test (never seen in training) | 40 | 85% |

During training, the cost falls from 0.693 to about 0.186.

![Decision boundary](Classification_model/images/decision_boundary.png)

The blue line is the decision boundary, where the model gives exactly a 50% chance. Students above it are predicted as admitted, and students below it as not admitted. This plot shows the model fitted to all 200 students, before the train/test split.

## Usage

Requirements: Python 3, NumPy, Matplotlib

```
pip3 install numpy matplotlib
cd Classification_model
python3 main.py
```

Enter two exam scores when prompted, and the model prints the chance of admission:

```
ENTER YOUR EXAM 1 SCORE (0-100): 80
ENTER YOUR EXAM 2 SCORE (0-100): 70

YOUR CHANCE OF ADMISSION IS 92.2655125179515%
RESULT: ADMITTED
```

## Project structure

```
├── Classification_model/
│   ├── main.py        # model functions, training and prediction
│   ├── Dataset.py     # exam scores and decisions (200 students)
│   └── images/
│       ├── scatter_plot.png
│       └── decision_boundary.png
└── README.md
```

## What I learned

- How the sigmoid function turns a linear model into a probability
- Why classification uses log loss instead of squared error
- Why feature scaling matters: on the raw scores, gradient descent bounced around instead of converging
- Why new inputs must be scaled with the mean and standard deviation from training
- How a train/test split shows whether a model learned the pattern or just memorized the data

# Predicting the risk of running out of money before month-end

Can a student's answers about income, spending and money habits predict whether they run out of money before
the end of the month? This project tries six machine-learning models on a survey of Mae Fah Luang University
students.

![Six result plots: model accuracy, feature importance, the tuned SVM's confusion matrix, cross-validation scores, and the vulnerability score and savings rate by outcome](financial_shortage_improved_results.png)

## Data

An anonymous Google Forms survey with 278 responses and 28 questions: year of study, school, gender, housing,
part-time work, monthly income by source, savings, debts, spending by category, budgeting habits and
emergencies. The target is the answer to "Did you run out of money before the end of the month?":
139 yes and 139 no.

To protect the respondents' privacy, the responses themselves are not published here. The notebook keeps its
outputs, which show only totals, scores and plots.

## Method

1. Cleaning: blanks in categorical answers filled with the most common answer, and amounts such as `5,000 baht`
   or `4000-4500` parsed to numbers (a range becomes its average).
2. Encoding and scaling: yes/no and ordered answers mapped to numbers, the rest label-encoded, amounts scaled to
   0–1.
3. Engineered features: spend-to-income ratio, net cash flow, disposable income after rent, food and transport,
   savings rate, food-to-income ratio, and a vulnerability score that counts five risk flags. 28 features in
   all.
4. Models: logistic regression, random forest, gradient boosting, SVM, naive Bayes and k-nearest neighbours,
   compared with stratified 5-fold cross-validation. The three best were tuned with `GridSearchCV` and combined
   in a soft-voting ensemble.

## Results

From the saved outputs of the notebook:

| Model | 5-fold cross-validation accuracy |
|---|---|
| SVM, tuned (linear kernel, C = 5) | 64.4 % |
| Logistic regression, tuned (C = 0.1) | 64.0 % |
| Soft-voting ensemble (SVM + logistic regression + random forest) | 63.3 % ± 3.9 |
| Random forest, tuned (50 trees, depth 5) | 63.0 % |
| SVM, RBF kernel | 63.0 % ± 2.4 |
| Random forest | 62.6 % ± 3.0 |
| Logistic regression | 62.3 % ± 3.4 |
| Gradient boosting | 58.3 % ± 3.2 |
| k-nearest neighbours | 57.6 % ± 6.9 |
| Naive Bayes | 49.6 % ± 2.5 |

On a held-out 20 % split (56 students), the tuned SVM scored 53.6 % accuracy.

With balanced classes, guessing gives 50 %, so these answers carry only a weak signal about running short:
cross-validation puts the best models around 63–64 %, and the held-out split lower. More responses, or
questions about the timing of spending, would be the next step.

Limitations: the scaler was fitted on all rows before cross-validation, and the hyperparameters were tuned on
all rows before the held-out split, so both estimates are slightly optimistic. Some of the notebook's text
cells, such as "only 106 rows" and the summary table at the end, date from an earlier, smaller sample and do
not match the outputs above.

## Files

| File | Contents |
|---|---|
| `financial_shortage_improved (1).ipynb` | The full pipeline, with outputs |
| `financial_shortage_improved.pdf` | The notebook exported to PDF |
| `financial_shortage_improved_results.png` | The result plots |

## Run it

The notebook reads the survey export from its own folder, under the name
`Predicting Risk of Monthly Financial Shortage Among Mae Fah Luang University Students (Responses) - Form Responses 1 (1) (1).csv`.
With that file in place:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
jupyter notebook "financial_shortage_improved (1).ipynb"
```

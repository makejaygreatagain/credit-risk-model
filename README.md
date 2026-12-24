# Credit Default Risk Model

Application-time default risk on Home Credit data: feature selection, XGBoost, a WOE scorecard,
backtesting, IFRS 9 style ECL, cut-off economics, stress testing and a fairness audit.
A portfolio project, not a production or lending system.

## Results (random hold-out, 40,000 applicants)

| Model | AUC | Gini | KS | Brier |
|---|---|---|---|---|
| XGBoost (primary) | 0.773 | 0.546 | 0.414 | 0.0669 |
| LightGBM | 0.770 | 0.541 | 0.409 | 0.0671 |
| WOE scorecard | 0.749 | 0.498 | 0.370 | 0.0688 |

- 147 raw features reduced to 30. More features added almost no CV AUC (0.7769 at 30, 0.7775 at 40).
- Calibration: all five grades pass the binomial test; Hosmer-Lemeshow p = 0.15.
- Cut-off: the profit-maximising PD cut-off (0.132, chosen on the calibration set) approves 82.8%
  with a 4.9% bad rate, under an assumed margin and LGD.
- ECL: probability-weighted 3.21% of EAD (base 2.74%, downturn 4.77%, severe 7.18%).

![ROC](results/roc.png)
![Calibration](results/calibration.png)
![Feature count](results/feature_count.png)
![SHAP](results/shap_importance.png)

## Fairness findings
- Gender is excluded from the model, but the inputs still predict it with AUC 0.877
  (occupation, car age, an external score, family status, ID document age). Excluding the
  column does not remove the information.
- Applicants aged 30 or under have an adverse impact ratio of 0.74 against the 60+ group,
  below the 0.80 screening level. Their observed default rate is also higher (11.2% vs 4.8%).
  This needs review before any real use.

## Limitations
- No out-of-time or vintage validation: the data has no application date.
- No reject inference: rejected applicants have no observed outcomes.
- LGD, CCF, interest rate, margin and stress shocks are assumptions.
- IFRS 9 staging is a proxy based on past delinquency and relative PD.
- Feature ranking uses the whole training set, so selection CV AUC is slightly optimistic.

## Run
1. Download the Home Credit Default Risk data from Kaggle (not included).
2. Put these in `data/`: `HC_application_train.csv`, `HC_bureau.csv`, `HC_bureau_balance.csv`,
   `HC_previous_application.csv`, `HC_installments_payments.csv`,
   `HC_credit_card_balance.csv`, `HC_POS_CASH_balance.csv`.
3. `pip install -r requirements.txt`
4. `python credit_risk.py`

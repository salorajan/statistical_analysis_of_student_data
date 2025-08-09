import pandas as pd
from scipy import stats
import statsmodels.api as sm
from statsmodels.formula.api import ols, glm

# Load data
df = pd.read_csv('student_data.csv')
#print(df.shape,df.columns)

# Step 1: ANOVA for GPA by SES
model = ols('GPA ~ C(SES)', data=df).fit()
anova_table = sm.stats.anova_lm(model, typ=2)

print("ANOVA Results for GPA by SES")
print(anova_table)

# Step 2: Chi-squared test for SES and Next Step
contingency = pd.crosstab(df['SES'], df['Next_Step'])
chi2, p, dof, expected = stats.chi2_contingency(contingency)
print(f"\nChi-squared Test for SES and Next Step")
print(f"Chi2 Statistic: {chi2:.4f}")
print(f"P-value: {p:.4f}")
print(f"Degrees of Freedom: {dof}")
print(f"Expected Frequencies: \n{expected}")

# Step 3: Logistic regression for college choice
df['Next_Step_Code'] = df['Next_Step'].map({'college': 1, 'job': 0})

#print(df.shape,df.columns)
logit_model = glm('Next_Step_Code ~ C(SES) + GPA', data=df, family=sm.families.Binomial())
result = logit_model.fit()
print(f"\nLogistic Regression Results for College Choice")
print(result.summary())


# Step 4: Multinomial logistic regression for major and industry selection
major_df = df[df['Next_Step'] == 'college'].copy()
major_df['Major_Code'] = pd.Categorical(major_df['College_Major']).codes
quality_mapping = {'low': 0,'medium': 1, 'high':2}
major_df['ses_num'] = major_df['SES'].map(quality_mapping)

model_mnlogit = sm.MNLogit(major_df['Major_Code'], sm.add_constant(major_df[['ses_num','GPA']]))
result_mnlogit = model_mnlogit.fit()
print(f"\nMultinomial Logistic Regression Results for Major Selection")
print(result_mnlogit.summary())


industry_df = df[df['Next_Step'] == 'job'].copy()
industry_df['Industry_Code'] = pd.Categorical(industry_df['Job_Industry']).codes

industry_df['ses_num'] = industry_df['SES'].map(quality_mapping)

model_mnlogit_industry = sm.MNLogit(industry_df['Industry_Code'], sm.add_constant(industry_df[['ses_num', 'GPA']]))
result_mnlogit_industry = model_mnlogit_industry.fit()
print(f"\nMultinomial Logistic Regression Results for Industry Selection")
print(result_mnlogit_industry.summary())


"""Milestone 2: Google Play Store EDA and feature engineering."""
from pathlib import Path
from urllib.request import urlretrieve
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

SOURCE = 'https://raw.githubusercontent.com/krishnaik06/playstore-Dataset/main/googleplaystore.csv'
ROOT = Path.cwd()
RAW = ROOT / 'googleplaystore.csv'
OUT = ROOT / 'outputs'
OUT.mkdir(exist_ok=True)

# Task 1: load and inspect
if not RAW.exists():
    urlretrieve(SOURCE, RAW)
raw = pd.read_csv(RAW)
print('Original shape:', raw.shape, 'Memory (bytes):', raw.memory_usage(deep=True).sum())
print(raw.head().to_string()); print(raw.dtypes)
print('Missing:', raw.isna().sum()); print('Exact duplicates:', raw.duplicated().sum())
raw.isna().sum().to_csv(OUT/'missing_before.csv')

# Task 2: clean, preserving genuine extremes and unknown ratings
sns.set_theme(style='whitegrid')
df = raw.drop_duplicates().copy()
for c in df.select_dtypes(include='object'):
    df[c] = df[c].str.strip().replace('', np.nan)
df['Rating'] = pd.to_numeric(df['Rating'], errors='coerce')
invalid = df['Rating'].notna() & ~df['Rating'].between(1,5)
print('Invalid rating rows:', int(invalid.sum()))
df = df.loc[~invalid].copy()
df['Reviews'] = pd.to_numeric(df['Reviews'], errors='coerce')
df['Installs'] = pd.to_numeric(df['Installs'].str.replace(r'[, +]', '', regex=True), errors='coerce')
df['Price'] = pd.to_numeric(df['Price'].str.replace('$','',regex=False), errors='coerce')
df['Last Updated'] = pd.to_datetime(df['Last Updated'], format='%B %d, %Y', errors='coerce')
size = df['Size'].str.extract(r'^([\d.]+)\s*([Mk])$')
df['Size'] = pd.to_numeric(size[0],errors='coerce') * size[1].map({'M':1,'k':1/1024})
valid = df[['Reviews','Installs','Price']].notna().all(axis=1) & df[['Reviews','Installs','Price']].ge(0).all(axis=1) & df['Type'].isin(['Free','Paid']) & df['App'].notna() & df['Category'].notna()
valid &= ((df['Type']=='Free') & df['Price'].eq(0)) | ((df['Type']=='Paid') & df['Price'].gt(0))
print('Invalid essential rows:', int((~valid).sum()))
df = df.loc[valid].copy()
# App name alone is not a unique ID; retain distinct records, flag repeated names.
for c in ['Content Rating','Genres','Current Ver','Android Ver']:
    df[c] = df[c].fillna('Unknown')
print('Clean shape:', df.shape, 'Repeated app names:', df['App'].duplicated().sum())
print('Remaining nulls:', df.isna().sum())
df.isna().sum().to_csv(OUT/'missing_after.csv')

# Task 3: EDA
num = ['Rating','Reviews','Installs','Price','Size']
df[num].describe().to_csv(OUT/'numeric_summary.csv')
df.select_dtypes(include='object').describe().to_csv(OUT/'categorical_summary.csv')
q1,q3 = df[num].quantile(.25),df[num].quantile(.75)
iqr = q3-q1
outliers = ((df[num] < q1-1.5*iqr)|(df[num]>q3+1.5*iqr)).sum()
print('IQR flags (retained):',outliers); outliers.to_csv(OUT/'outlier_counts.csv')

def plot(name, draw):
    fig, ax = plt.subplots(figsize=(9,5)); draw(ax); fig.tight_layout(); fig.savefig(OUT/f'{name}.png',dpi=140); plt.show(); plt.close(fig)
plot('01_missing', lambda ax: raw.isna().sum().sort_values().plot.barh(ax=ax,title='Missing values before cleaning'))
plot('02_ratings', lambda ax: df['Rating'].dropna().plot.hist(bins=20,ax=ax).set(title='Distribution of observed ratings'))
plot('03_categories', lambda ax: df.Category.value_counts().head(10).sort_values().plot.barh(ax=ax,title='Top categories by record count'))
plot('04_type', lambda ax: df.Type.value_counts().plot.bar(ax=ax,title='Free versus paid records'))
plot('05_price', lambda ax: sns.boxplot(data=df[df.Price>0],x='Price',ax=ax).set(title='Paid app price outliers (USD)'))
plot('06_rating_type', lambda ax: sns.boxplot(data=df,x='Type',y='Rating',ax=ax).set(title='Rating by pricing type'))
plot('07_reviews_installs', lambda ax: sns.scatterplot(x=np.log1p(df.Installs),y=np.log1p(df.Reviews),hue=df.Type,alpha=.35,ax=ax).set(title='Reviews and install thresholds by type',xlabel='log(1 + installs)',ylabel='log(1 + reviews)'))
plot('08_correlation', lambda ax: sns.heatmap(df[num].corr(method='spearman'),annot=True,fmt='.2f',vmin=-1,vmax=1,cmap='coolwarm',ax=ax).set(title='Spearman rank correlations'))
plot('09_category_type_rating', lambda ax: sns.barplot(data=df[df.Category.isin(df.Category.value_counts().head(6).index)],y='Category',x='Rating',hue='Type',errorbar=None,ax=ax).set(title='Mean rating by category and type'))
plot('10_update_year', lambda ax: df['Last Updated'].dt.year.value_counts().sort_index().plot.bar(ax=ax,title='Last update year (not release year)'))

# Task 4: engineered features (descriptive, not prediction-ready)
ref = df['Last Updated'].max()
df['Update_Year'] = df['Last Updated'].dt.year.astype('Int64')
df['Update_Month'] = df['Last Updated'].dt.month.astype('Int64')
df['Update_Weekday'] = df['Last Updated'].dt.day_name()
df['Days_Since_Update'] = (ref-df['Last Updated']).dt.days.astype('Int64')
df['Log_Installs'] = np.log1p(df.Installs)
df['Log_Reviews'] = np.log1p(df.Reviews)
df['Reviews_Per_1000_Install_Threshold'] = 1000*df.Reviews/df.Installs.replace(0,np.nan)
df['Install_Band'] = pd.cut(df.Installs,[-1,999,99999,999999,9999999,np.inf],labels=['Under 1K','1K–99K','100K–999K','1M–9M','10M+'])
df['Rating_Band'] = pd.cut(df.Rating,[0,3,4,4.5,5],labels=['Low','Fair','Good','Excellent'])
df['Size_Band'] = pd.cut(df.Size,[0,10,50,np.inf],labels=['Small','Medium','Large'],include_lowest=True)
df['Category_Record_Count'] = df.groupby('Category')['App'].transform('size')
df['Category_Mean_Rating'] = df.groupby('Category')['Rating'].transform('mean')
df['Rating_vs_Category'] = df.Rating-df.Category_Mean_Rating
df['Genre_Count'] = df.Genres.where(df.Genres.ne('Unknown')).str.split(';').str.len().astype('Int64')
features = list(df.columns[len(raw.columns):])
assert len(features)>=10
assert df.Rating.dropna().between(1,5).all()
assert df.Days_Since_Update.dropna().ge(0).all()
assert df[['Reviews','Installs','Price']].ge(0).all().all()
assert not np.isinf(df.select_dtypes(include='number').to_numpy(dtype=float,na_value=np.nan)).any()
validation=pd.DataFrame({'dtype':df[features].dtypes.astype(str),'missing':df[features].isna().sum(),'unique':df[features].nunique()})
print(validation); validation.to_csv(OUT/'feature_validation.csv')

# Task 5: data-supported observations, generated on every run
corr=df[['Reviews','Installs']].corr(method='spearman').iloc[0,1]
counts=df.Category.value_counts(); types=df.Type.value_counts(); rated=df.Rating.dropna(); paid=df.loc[df.Price>0,'Price']; group=df.groupby('Type').Rating.mean()
insights=[f'Largest category by records: {counts.index[0]} ({counts.iloc[0]:,}).',f'Free records: {types.get("Free",0):,} ({100*types.get("Free",0)/len(df):.1f}%).',f'Observed rating median: {rated.median():.2f} of 5.',f'Observed ratings at least 4: {100*rated.ge(4).mean():.1f}%.',f'Missing ratings retained: {df.Rating.isna().sum():,}.',f'Paid app median price: ${paid.median():.2f}; maximum ${paid.max():.2f}.',f'Reviews versus install thresholds Spearman correlation: {corr:.3f}; association is not causation.',f'Mean rating by type: {group.round(3).to_dict()}.',f'Highest reported install threshold: {df.Installs.max():,.0f}.',f'Most frequent last-update year: {df["Update_Year"].mode().iloc[0]}.',f'Unknown/device-dependent size records: {df.Size.isna().sum():,}.',f'Price IQR outlier flags: {outliers["Price"]:,}; retained as potentially genuine prices.']
summary=f'Original dimensions: {raw.shape}; final dimensions: {df.shape}; engineered features: {len(features)}.\n\n'+'\n'.join(f'{i+1}. {s}' for i,s in enumerate(insights))
print(summary); (OUT/'insights.md').write_text(summary,encoding='utf-8')
df.to_csv(ROOT/'googleplaystore_processed.csv',index=False)
readme = ROOT/'README.md'
if readme.exists():
    text = readme.read_text(encoding='utf-8')
    start = text.index('## Findings and dimensions')
    end = text.index('## Limitations and conclusion', start)
    readme.write_text(text[:start]+'## Findings and dimensions\n\n'+summary+'\n\n'+text[end:], encoding='utf-8')
print('Saved processed dataset and charts.')

# Machine Learning Project

Course project where we worked on three different problems with classic ML (no deep learning): predicting used car prices, classifying flower photos, and classifying text in Arabic and English. There is also a small GUI with a tab for each part, so you can try a prediction yourself.

## The three parts

### A. Used car prices (regression)

Dataset: [CarDekho Car details v3](https://www.kaggle.com/datasets/nehalbirla/vehicle-dataset-from-cardekho) from Kaggle. It has 8,128 listings, and 1,202 of them were exact duplicates, so we worked with 6,926 rows. The target is `selling_price`.

What we did:
- Pulled the numbers out of text columns (engine CC, max power, mileage, torque) and converted torque from kgm to Nm where needed
- Made `car_age` and `brand` from the existing columns
- Split 70/15/15, stratified on price bins. All the preprocessing is fitted on the train set only
- Price is very right-skewed, so the linear model is trained on `log1p(price)`

Models: Ridge Regression (alpha = 10), KNN from scikit-learn, and a KNN we wrote ourselves in NumPy.

| Model | MAE | RMSE | R² |
| --- | --- | --- | --- |
| Ridge | 89,768 | 161,367 | 0.8839 |
| KNN (sklearn, k=3) | 87,244 | 160,128 | 0.8857 |
| KNN (from scratch) | 87,225 | 160,152 | 0.8857 |

KNN is a tiny bit better, but the gap is under 1%, so honestly they are about the same. Our own KNN matches sklearn. The big errors are on expensive cars (over 1M), since there are very few of them.

### B. Flower images (classification)

Dataset: [Flowers Recognition](https://www.kaggle.com/datasets/alxmamaev/flowers-recognition) from Kaggle. We only used 3 of the 5 classes (daisy, rose, tulip), picked by checking which ones were furthest apart in feature space. That left 2,511 images after removing duplicates.

Images are center-cropped and resized to 128x128. Features are HOG plus a spatial HSV color histogram (2,276 dimensions), then scaled and reduced with PCA.

| Model | Test accuracy | Macro-F1 |
| --- | --- | --- |
| Logistic Regression | 72.68% | 0.7271 |
| KNN (k=11, cosine) | 73.74% | 0.7341 |
| K-Means (unsupervised) | 55.17% | 0.5407 |
| Soft voting ensemble (bonus) | 73.74% | 0.7345 |

Daisy is the easiest class. Rose and tulip get mixed up a lot, probably because of the similar colors and garden backgrounds. K-Means groups by color and brightness instead of shape, so it does much worse.

### C. Text classification

Both datasets use TF-IDF with Logistic Regression and Linear SVM.

**Arabic news (SANAD, 7 classes)**: 45,478 articles after removing duplicates. We cleaned the text (removed diacritics, tatweel, URLs, invisible characters, and normalized the letter forms), then used word 1-2 grams.

**English SMS spam (UCI)**: 5,168 messages after removing duplicates. We lemmatized with POS tags and removed stop words but kept "not", "no" and "nor". The tuning was done with GridSearchCV on the spam F1, because the data is imbalanced.

| Dataset | Logistic Regression | Linear SVM |
| --- | --- | --- |
| Arabic (7 classes) | 98.23% | 98.45% |
| SMS spam (2 classes) | 98.32% | 98.32% |

On the Arabic data the SVM is slightly better and trains about 3x faster. Culture and Religion are the most confused pair. Note that a few test articles are very similar to training ones (cosine similarity of 0.90 or more), so the Arabic accuracy might be a little optimistic.

## A few things we paid attention to

- Duplicates were removed before splitting in every part, so the same sample can't end up in both train and test
- Scalers, PCA and TF-IDF are always fitted on the training data only
- The test set was used once, at the very end
- Hyperparameters were chosen on the validation set (or CV on train for the SMS part)

## Team

| Name | Work |
| --- | --- |
| Badr Ragab | English text |
| Khoulod Emad | Arabic text |
| Mariam Mohamed Kamal | Images + GUI |
| Mariam Mohamed Abdelmonem | Images + report |
| Amr Ayman | Regression |
| Abdelrhman Mohamed | Regression |

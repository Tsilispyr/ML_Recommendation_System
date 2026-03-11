# Netflix Recommendation System (Προτεινόμενο Σύστημα Netflix)

## Περιγραφή
Αυτό το project είναι μια πλήρης παρουσίαση ενός συστήματος προτάσεων (recommendation system) βασισμένο στα δεδομένα του Netflix. Το notebook αναλύει το dataset του Kaggle (`Netflix Movies and TV Shows`), κατασκευάζει classification pipeline για ηλικιακή κατάλληλοτητα (rating prediction), και υλοποιεί content-based recommendation engine με cosine similarity και TF-IDF.

---

## Dataset
- Πηγή: https://www.kaggle.com/datasets/shivamb/netflix-shows
- Χρήση: `title`, `description`, `listed_in`, `director`, `cast`, `rating`, `country`
- Σύνδεσμος CSV: `https://docs.google.com/spreadsheets/d/<file_id>/export?format=csv` (όπως χρησιμοποιείται στο notebook)

---

## Στόχοι του Project
1. Προκαταρκτική επεξεργασία και καθαρισμός δεδομένων (missing values, μετασχηματισμός text).
2. Text classification (Logistic Regression) για προβλεψη ηλικιακής κατάταξης (`target_rating`).
3. Αξιολόγηση μοντέλου: accuracy, confusion matrix, learning curves, classification report.
4. Content-Based Filtering Recommendation:
   - TF-IDF vectorization με συνδυασμό `description`, `listed_in`, `director`, `cast`.
   - Cosine similarity για εξαγωγή top-10 παρόμοιων ταινιών.
5. Βελτιστοποιήσεις:
   - N-gram+GridSearch για καλύτερο classification.
   - Weighted soup (3x βαρύτητα στο `listed_in`).
   - Data sanitization (π.χ. `Dennis Quaid` → `dennisquaid`).
   - Hybrid scoring με συνδυασμό περιεχομένου + τίτλου.
6. Οπτικοποιήσεις με matplotlib / seaborn.

---

## Απαιτήσεις
- Python 3.8+ (συνιστάται 3.10+)
- Πακέτα:
  - pandas
  - numpy
  - scikit-learn
  - matplotlib
  - seaborn
  - adjustText
  - yellowbrick

### Εγκατάσταση
```bash
pip install pandas numpy scikit-learn matplotlib seaborn adjustText yellowbrick
```

---

## Εκτέλεση
1. Άνοιξε το αρχείο `Machine_Learning_Project_Netflix_Recommendation_System_.ipynb` στο Jupyter/VS Code/Colab.
2. Εκτέλεσε διαδοχικά τα cells από πάνω προς τα κάτω.
3. Για classification pipeline: ακολούθησε τα blocks που υπολογίζουν TF-IDF, split train/test, `LogisticRegression`, `learning_curve`, `classification_report`.
4. Για recommendation engine: ακολούθησε τα blocks με `soup`, `cosine_sim`, `get_recommendations`.

---

## Κύρια Σημεία & Συμπεράσματα
- Ορισμός στοχου classification ηλικιακής, αλλά με περιορισμένο σημερινό accuracy (~0.6 λόγω ελλιπούς πληροφορίας).
- Overfitting σε logistic model: μεγαλή διαφορά train/test δείχνει ανάγκη αλλαγής features/αλγορίθμου ή περισσότερων δεδομένων.
- Το content-based recommender δείχνει λογική λειτουργία, αλλά εξαρτάται από ποιότητα metadata.
- False-negative scenarios: π.χ. σίκουελ είναι στο ίδιο franchise αλλά διαφορετικό `listed_in` και ο αλγόριθμος μπορεί να το χάσει.

---

## Δοκιμές (Examples)
```python
# Παράδειγμα προτάσεων:
target_movie = 'Jaws: The Revenge'
recs, scores = get_recommendations(target_movie)
print(recs)

# Hybrid:
recs_hybrid, scores_hybrid = get_recommendations_hybrid(target_movie)
print(recs_hybrid)
```

---

## Μελλοντικές βελτιώσεις
- Προσθήκη collaborative filtering (user-item matrix) και hybrid συστήματος.
- Εκτενέστερη αξιολόγηση με metrics (
  - precision@k, recall@k,
  - MAP, NDCG).
- Προσθήκη NLP feature extraction: named entity recognition, sentiment, keywords.
- Παράλληλος υπολογισμός similarity με sparse KNN (Annoy, Faiss) για μεγάλες συλλογές.
- Χρήση deep learning (BERT embeddings) για semantic similarity.

---

## Δομή του Projects
- `Machine_Learning_Project_Netflix_Recommendation_System_.ipynb`: πλήρης pipeline και σχολιασμός.
- `README.md`: οδηγίες, περιγραφή.

---

## Άδεια
Αυτό το repository μπορεί να χρησιμοποιηθεί ελεύθερα για εκπαιδευτικούς σκοπούς. Μετατρέψτε / επεκτείνετε το στην έρευνά σας.

---

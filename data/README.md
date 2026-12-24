# Data

| Dataset | File | Source |
|---|---|---|
| Zoo | `zoo.arff` | UCI Machine Learning Repository, Weka ARFF copy |
| Lymphography | `lymphography_authors.csv` | UCI Machine Learning Repository, the copy in the DataSet folder of the GBRS (granular-ball rough set) code of Xia et al. (label in column 0) |
| Primary tumor | `g_renatopp_arff-datasets_master_classification_primary.tumor.arff` | UCI Machine Learning Repository, ARFF copy from github.com/renatopp/arff-datasets |
| Balance scale | `g_renatopp_arff-datasets_master_classification_balance.scale.arff` | UCI Machine Learning Repository, ARFF copy from github.com/renatopp/arff-datasets |
| Ionosphere | `ionosphere.arff` | UCI Machine Learning Repository, Weka ARFF copy |
| Pima Indians diabetes | `diabetes.arff` | National Institute of Diabetes and Digestive and Kidney Diseases, Weka ARFF copy |
| Breast cancer Wisconsin (diagnostic) | none | UCI Machine Learning Repository, loaded with `sklearn.datasets.load_breast_cancer` |
| Audit risk | `g_ParthRaj22_Fraudulent-Firm-Classification_master_audit_risk.csv` | UCI Machine Learning Repository (Audit Data), copy from github.com/ParthRaj22/Fraudulent-Firm-Classification |
| Wine | `wine.arff` | UCI Machine Learning Repository, Weka ARFF copy |
| Sonar | `uci_extra/sonar.csv` | UCI Machine Learning Repository, dataset 151 |
| Libras movement | `uci_extra/libras.csv` | UCI Machine Learning Repository, dataset 181 |
| Musk (version 1) | `uci_extra/musk1.csv` | UCI Machine Learning Repository, dataset 74 |
| Arrhythmia | `uci_extra/arrhythmia.csv` | UCI Machine Learning Repository, dataset 5 |
| Hill-Valley | `uci_extra/hillvalley606.csv` | UCI Machine Learning Repository, dataset 166, training file of the version with noise |

The files in `uci_extra/` hold the features followed by an integer class label, without a header row. `code/prepare_uci_extra.py` rebuilds them from the original UCI zip files and lists every cleaning step.

`gbfrs_published_table2.csv` holds the accuracies printed in Table II of the GBFRS paper (arXiv:2501.18413), used only for the comparison with published results.

Each dataset keeps the licence and citation request of its original source; the header of each ARFF file gives the original donors and references. `gbfrs_lib.load_dataset()` describes how each file is encoded (nominal attributes as category codes, missing values filled with the column mode, duplicate rows removed). For audit risk, LOCATION_ID and Audit_Risk (the score that defines the class) are removed, leaving 24 attributes.

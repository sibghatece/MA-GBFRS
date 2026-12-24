"""
prepare_uci_extra.py  -  clean the five additional UCI tables into data/uci_extra/<name>.csv

The cleaned tables are already in data/uci_extra, so this script is only needed to rebuild them.
Input: the original UCI zip files in data/uci_raw/ (download from archive.ics.uci.edu):
  sonar.zip (dataset 151), libras.zip (181), musk1.zip (74), arrhythmia.zip (5), hillvalley.zip (166)
Output: one CSV per dataset, features then an integer label (0..k-1), no header, duplicate rows removed.
  Arrhythmia:  the attribute with more than 5 % missing values (column 13, 376 of 452 missing) is dropped,
               then the rows with any remaining missing value.
  Musk1:       the molecule and conformation names (first two columns) are dropped.
  Hill-Valley: the training file of the "with noise" version (606 records).

Usage:  python prepare_uci_extra.py
"""
import io
import os
import subprocess
import tempfile
import zipfile
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RAW = os.environ.get("UCI_RAW", os.path.join(ROOT, "data", "uci_raw"))
OUT = os.environ.get("UCI_OUT", os.path.join(ROOT, "data", "uci_extra"))


def main():
    os.makedirs(OUT, exist_ok=True)
    tmp = tempfile.mkdtemp()
    for k in ["sonar", "libras", "musk1", "arrhythmia", "hillvalley"]:
        zipfile.ZipFile(os.path.join(RAW, f"{k}.zip")).extractall(os.path.join(tmp, k))
    rd = lambda p, **kw: pd.read_csv(os.path.join(tmp, p), header=None, **kw)
    D = {}
    t = rd("sonar/sonar.all-data"); D["sonar"] = (t.iloc[:, :60].values, t.iloc[:, 60].values)
    t = rd("libras/movement_libras.data"); D["libras"] = (t.iloc[:, :90].values, t.iloc[:, 90].values)
    raw = subprocess.run(["gzip", "-dc", os.path.join(tmp, "musk1", "clean1.data.Z")],
                         capture_output=True, check=True).stdout
    t = pd.read_csv(io.BytesIO(raw), header=None); D["musk1"] = (t.iloc[:, 2:168].values, t.iloc[:, 168].values)
    t = rd("arrhythmia/arrhythmia.data", na_values="?")
    miss = t.iloc[:, :279].isna().sum()
    keep = [c for c in range(279) if miss[c] <= 0.05 * len(t)]
    t = t[keep + [279]].dropna(); D["arrhythmia"] = (t.iloc[:, :-1].values, t.iloc[:, -1].values)
    t = pd.read_csv(os.path.join(tmp, "hillvalley", "Hill_Valley_with_noise_Training.data"))
    D["hillvalley606"] = (t.iloc[:, :100].values, t.iloc[:, 100].values)
    for k, (X, y) in D.items():
        df = pd.DataFrame(X.astype(float)); df["y"] = pd.factorize(y, sort=True)[0]
        df = df.drop_duplicates().reset_index(drop=True)
        df.to_csv(os.path.join(OUT, f"{k}.csv"), index=False, header=False)
        print(f"{k}: {len(df)} samples, {df.shape[1] - 1} features, {df['y'].nunique()} classes")


if __name__ == "__main__":
    main()

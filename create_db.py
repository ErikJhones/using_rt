"""Converte o CSV de transacoes de cartao (IBM) em parquets + manifests para o RT.

Uso:    python create_db.py transactions.csv colecao/transactions
Requer: pip install pandas pyarrow pyyaml
"""
import sys
from pathlib import Path

import pandas as pd
import yaml

src, out = Path(sys.argv[1]), Path(sys.argv[2])
db_dir = out / "db"
task_dir = out / "tasks" / "transaction-fraud"
db_dir.mkdir(parents=True, exist_ok=True)
task_dir.mkdir(parents=True, exist_ok=True)

# tudo como texto: evita que uma coluna vazia ou um ID vire float
df = pd.read_csv(src, dtype=str)

# ---------- limpeza ----------
df["timestamp"] = pd.to_datetime(
    df["Year"] + "-" + df["Month"] + "-" + df["Day"] + " " + df["Time"],
    format="%Y-%m-%d %H:%M",
)
df["amount"] = df["Amount"].str.replace(r"[$,]", "", regex=True).astype(float)
df["use_chip"] = df["Use Chip"]
df["errors"] = df["Errors?"].str.strip(", ")
df["is_fraud"] = df["Is Fraud?"].str.strip().str.lower().map({"yes": 1, "no": 0})
assert df["is_fraud"].notna().all(), "valor inesperado em 'Is Fraud?'"
df["is_fraud"] = df["is_fraud"].astype("int8")
df["merchant_city"] = df["Merchant City"].str.strip()
df["merchant_state"] = df["Merchant State"]
df["zip"] = df["Zip"].str.replace(r"\.0$", "", regex=True)
df["mcc"] = df["MCC"]  # codigo de categoria, nao e quantidade
df = df.sort_values("timestamp", kind="stable", ignore_index=True)

# ---------- chaves 0..n-1 ----------
df["user_id"] = df.groupby("User", sort=False).ngroup()
df["card_id"] = df.groupby(["User", "Card"], sort=False).ngroup()
# um "merchant" = nome + local + MCC (o mesmo nome pode aparecer em varios locais)
merchant_cols = ["mcc", "merchant_city", "merchant_state", "zip"]
df["merchant_id"] = df.groupby(["Merchant Name", *merchant_cols], sort=False, dropna=False).ngroup()

def dimension(key, cols):
    return df.drop_duplicates(key).sort_values(key)[[key, *cols]].reset_index(drop=True)

users = dimension("user_id", [])
cards = dimension("card_id", ["user_id"])
merchants = dimension("merchant_id", merchant_cols)
df["transaction_id"] = range(len(df))
transactions = df[["transaction_id", "card_id", "merchant_id", "timestamp",
                   "amount", "use_chip", "errors", "is_fraud"]]

tables = dict(users=users, cards=cards, merchants=merchants, transactions=transactions)
for name, table in tables.items():
    table.to_parquet(db_dir / f"{name}.parquet", index=False)

# ---------- manifest do dataset ----------
val_ts, test_ts = df["timestamp"].quantile([0.7, 0.85]).dt.floor("D")  # o RT exige AAAA-MM-DD
def save_yaml(data, path):
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")

def table_spec(pkey, time_col=None, fkeys=None):
    return {"pkey": pkey, "time_col": time_col, "fkeys": fkeys or {}}

save_yaml({
    "name": out.name,
    "manifest_version": 1,
    "val_timestamp": val_ts.strftime("%Y-%m-%d"),
    "test_timestamp": test_ts.strftime("%Y-%m-%d"),
    "tables": {
        "users": table_spec("user_id"),
        "cards": table_spec("card_id", fkeys={"user_id": "users"}),
        "merchants": table_spec("merchant_id"),
        "transactions": table_spec(
            "transaction_id", "timestamp",
            {"card_id": "cards", "merchant_id": "merchants"},
        ),
    },
}, out / "manifest.yaml")

# ---------- tarefa: a transacao e fraude? ----------
save_yaml({
    "name": "transaction-fraud",
    # "external": rotulos prontos com splits. Com "autocomplete", o RT nao avalia o split de teste
    "kind": "external",
    "task_type": "binary_classification",
    "entity_table": "transactions",
    "entity_col": "transaction_id",
    "time_col": "timestamp",
    "target_col": "is_fraud",
    # esconde a resposta que esta na tabela do banco
    "remove_columns": [["transactions", "is_fraud"]],
    "manifest_version": 1,
}, task_dir / "manifest.yaml")

labels = transactions[["transaction_id", "timestamp", "is_fraud"]]
# Split estratificado aleatorio 70/15/15: cada classe e dividida na mesma proporcao.
# NAO e temporal: neste CSV todas as linhas "No" sao de abr-jul/2007, entao um corte
# por data deixa val/test so com fraude. val_timestamp/test_timestamp do manifest
# continuam no arquivo, mas nao definem mais os splits.
part_name = pd.Series("train", index=labels.index)
for _, group in labels.groupby("is_fraud"):
    idx = group.sample(frac=1, random_state=42).index
    n_val = n_test = round(len(idx) * 0.15)
    part_name[idx[:n_val]] = "val"
    part_name[idx[n_val:n_val + n_test]] = "test"
splits = {name: labels[part_name == name] for name in ("train", "val", "test")}
for split, part in splits.items():
    part.to_parquet(task_dir / f"{split}.parquet", index=False)
    frauds = int(part["is_fraud"].sum())
    print(f"{split}: {len(part)} linhas, {frauds} fraudes")
    if frauds == 0 or frauds == len(part):
        print(f"  AVISO: {split} tem uma classe so; a AUROC nao pode ser calculada")
print({name: len(table) for name, table in tables.items()})
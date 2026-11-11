#!/usr/bin/env python
"""
chembl_fetch.py — ดึงและคัดกรองข้อมูล IC50 จาก ChEMBL สำหรับ C-RAF / VEGFR2 / B-RAF

ทำสองอย่างพร้อมกัน:
  1. ตอบคำถาม gate: มีสารกี่ตัวที่มี IC50 "ทั้ง" RAF1 และ KDR -> สมมติฐาน 3.1 ทำได้ไหม
  2. สร้างชุดข้อมูลจริงที่ใช้ต่อได้เลย (calibration set + ชุดตรวจ RSPI vs IC50)

เกณฑ์คัดเลือกตามเมธอด 6.2 ข้อ 1:
  human, single protein, biochemical assay (assay_type = B), มีค่า IC50, relation '='
  จัดการสารซ้ำด้วย canonical SMILES + InChIKey
  ค่าซ้ำภายใน assay เดียวกัน -> median | ต่าง assay -> เก็บแยกแล้วรายงานการกระจาย

ใช้:
    python chembl_fetch.py --outdir data/chembl

ครั้งแรกใช้เวลาราว 10-25 นาที (KDR มีข้อมูลเยอะ) ครั้งต่อไปอ่านจาก cache ทันที
"""

import argparse
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from chembl_webresource_client.new_client import new_client
except ImportError:
    sys.exit("ติดตั้งก่อน:  pip install chembl-webresource-client")

from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

# UniProt accession — เสถียรกว่าการ hardcode target_chembl_id
TARGETS = {
    "RAF1":  {"accession": "P04049", "label": "C-RAF"},
    "KDR":   {"accession": "P35968", "label": "VEGFR2"},
    "BRAF":  {"accession": "P15056", "label": "B-RAF"},
}

# คำที่บ่งชี้ว่า assay ไม่ใช่ wild-type — ใช้ "ติดธง" ไม่ใช่ตัดทิ้งเงียบ ๆ
MUTANT_HINTS = ["v600", "mutant", "mutation", "d594", "g469", "k601",
                "y340", "y341", "gatekeeper", "t529", "resistant"]

ACT_FIELDS = [
    "molecule_chembl_id", "canonical_smiles", "standard_type", "standard_relation",
    "standard_value", "standard_units", "pchembl_value", "assay_chembl_id",
    "assay_type", "assay_description", "target_chembl_id", "document_chembl_id",
    "data_validity_comment", "potential_duplicate",
]


def chembl_version():
    try:
        st = new_client.status.get()
        return st.get("chembl_db_version", "unknown")
    except Exception:
        return "unknown"


def resolve_targets(accession):
    """UniProt accession -> target_chembl_id (เฉพาะ SINGLE PROTEIN, human)"""
    hits = new_client.target.filter(
        target_components__accession=accession
    ).only(["target_chembl_id", "pref_name", "target_type", "organism"])
    out = [h for h in hits
           if h.get("target_type") == "SINGLE PROTEIN"
           and h.get("organism") == "Homo sapiens"]
    return out


def fetch_activities(target_ids, std_types, cache_path):
    if cache_path.exists():
        print(f"    ใช้ cache: {cache_path.name}")
        return pd.read_csv(cache_path)

    acts = new_client.activity.filter(
        target_chembl_id__in=target_ids,
        standard_type__in=std_types,
        assay_type="B",
    ).only(ACT_FIELDS)

    rows, n = [], 0
    for a in acts:
        rows.append(a)
        n += 1
        if n % 2000 == 0:
            print(f"    ดึงมาแล้ว {n} รายการ...")
    df = pd.DataFrame(rows)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache_path, index=False)
    print(f"    ได้ {len(df)} รายการ -> cache ไว้แล้ว")
    return df


def clean(df, std_type):
    """คัดกรองตามเกณฑ์ในเมธอด แล้วคืน (df สะอาด, ตารางนับที่ตกไปแต่ละขั้น)"""
    steps = [("ดึงมาทั้งหมด", len(df))]
    if df.empty:
        return df, steps

    df = df[df["standard_type"] == std_type]
    steps.append((f"standard_type = {std_type}", len(df)))

    df = df[df["standard_relation"] == "="]
    steps.append(("relation '=' (ตัด >, <)", len(df)))

    df = df[df["standard_units"] == "nM"]
    steps.append(("หน่วย nM", len(df)))

    df = df[df["standard_value"].notna()]
    df["standard_value"] = pd.to_numeric(df["standard_value"], errors="coerce")
    df = df[df["standard_value"] > 0]
    steps.append(("ค่าเป็นตัวเลขบวก", len(df)))

    df = df[df["data_validity_comment"].isna()]
    steps.append(("ไม่มี data_validity_comment", len(df)))

    df = df[df["canonical_smiles"].notna()]
    steps.append(("มี SMILES", len(df)))

    desc = df["assay_description"].fillna("").str.lower()
    df = df.assign(mutant_flag=desc.apply(
        lambda d: any(h in d for h in MUTANT_HINTS)))
    steps.append((f"ติดธง mutant {int(df['mutant_flag'].sum())} รายการ (ยังไม่ตัด)", len(df)))

    df = df.copy()
    df["pActivity"] = -np.log10(df["standard_value"] * 1e-9)
    return df, steps


def add_structure_keys(df):
    """InChIKey + Bemis-Murcko scaffold จาก SMILES"""
    keys, scaffs = [], []
    for smi in df["canonical_smiles"]:
        m = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
        if m is None:
            keys.append(None)
            scaffs.append(None)
            continue
        keys.append(Chem.MolToInchiKey(m))
        try:
            scaffs.append(MurckoScaffold.MurckoScaffoldSmiles(mol=m))
        except Exception:
            scaffs.append(None)
    return df.assign(inchikey=keys, murcko_scaffold=scaffs)


def collapse(df):
    """median ภายใน assay เดียวกัน -> แล้ว median ข้าม assay พร้อมรายงานการกระจาย

    ค่า spread กว้างแปลว่าข้อมูลจาก assay ต่างกันขัดกันเอง (ดู Landrum & Riniker 2024)
    """
    per_assay = (df.groupby(["inchikey", "assay_chembl_id"], as_index=False)
                   .agg(pAct=("pActivity", "median"),
                        n_records=("pActivity", "size"),
                        smiles=("canonical_smiles", "first"),
                        scaffold=("murcko_scaffold", "first"),
                        mol_id=("molecule_chembl_id", "first"),
                        mutant_flag=("mutant_flag", "max")))

    mol = (per_assay.groupby("inchikey", as_index=False)
                    .agg(pAct=("pAct", "median"),
                         pAct_min=("pAct", "min"),
                         pAct_max=("pAct", "max"),
                         n_assays=("assay_chembl_id", "nunique"),
                         smiles=("smiles", "first"),
                         scaffold=("scaffold", "first"),
                         mol_id=("mol_id", "first"),
                         mutant_flag=("mutant_flag", "max")))
    mol["pAct_spread"] = mol["pAct_max"] - mol["pAct_min"]
    return mol


def verdict(n, name):
    if n >= 30:
        return f"✅ {name}: n = {n} — เพียงพอ เดินหน้าตามแผนเดิมได้"
    if n >= 20:
        return (f"⚠️  {name}: n = {n} — ก้ำกึ่ง ตรวจได้เฉพาะความสัมพันธ์ที่แรงมาก\n"
                f"    ควรเสริมด้วย Ki/Kd แล้วรายงาน n กับข้อจำกัดให้ชัดในรายงาน")
    return (f"❌ {name}: n = {n} — น้อยเกินไป สมมติฐาน 3.1 ในรูปแบบปัจจุบันทดสอบไม่ได้\n"
            f"    ต้องเปลี่ยนแผน: รวม Ki/Kd, ผ่อนเกณฑ์ assay_type, หรือปรับสมมติฐาน\n"
            f"    ** คุยกับผู้เชี่ยวชาญเรื่องนี้เป็นข้อแรก **")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="data/chembl")
    ap.add_argument("--include-ki", action="store_true",
                    help="ดึง Ki/Kd มาด้วย เพื่อดูขนาดชุดสำรองถ้า IC50 ไม่พอ")
    ap.add_argument("--drop-mutant", action="store_true",
                    help="ตัด assay ที่ติดธง mutant ออก (ค่าตั้งต้นคือเก็บไว้แล้วติดธง)")
    args = ap.parse_args()

    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)

    version = chembl_version()
    accessed = date.today().isoformat()
    print(f"ChEMBL version {version} | เข้าถึงข้อมูลวันที่ {accessed}\n")

    std_types = ["IC50"] + (["Ki", "Kd"] if args.include_ki else [])
    provenance = {"chembl_version": version, "accessed": accessed,
                  "standard_types": std_types, "assay_type": "B",
                  "drop_mutant": args.drop_mutant, "targets": {}}

    tables = {}
    for gene, meta in TARGETS.items():
        print(f"[{gene} / {meta['label']}] accession {meta['accession']}")
        tgts = resolve_targets(meta["accession"])
        if not tgts:
            print(f"    ⚠ หา target ไม่เจอ — ข้าม\n")
            continue
        tids = [t["target_chembl_id"] for t in tgts]
        print(f"    target_chembl_id: {', '.join(tids)}")

        raw = fetch_activities(tids, std_types, out / f"_raw_{gene}.csv")
        df, steps = clean(raw, "IC50")
        for label, n in steps:
            print(f"      {label:<42} {n:>7}")
        if df.empty:
            continue

        df = add_structure_keys(df)
        df = df[df["inchikey"].notna()]
        if args.drop_mutant:
            df = df[~df["mutant_flag"]]

        mol = collapse(df)
        mol.to_csv(out / f"{gene}_ic50.csv", index=False)
        tables[gene] = mol
        provenance["targets"][gene] = {
            "accession": meta["accession"], "target_chembl_ids": tids,
            "n_unique_compounds": int(len(mol)),
            "n_scaffolds": int(mol["scaffold"].nunique()),
        }
        print(f"    => สารไม่ซ้ำ {len(mol)} ตัว | scaffold {mol['scaffold'].nunique()} แบบ\n")

    # ---------- คำถาม gate ----------
    print("=" * 62)
    print("ผลตรวจ gate")
    print("=" * 62)

    if "RAF1" in tables and "KDR" in tables:
        a = tables["RAF1"].set_index("inchikey")
        b = tables["KDR"].set_index("inchikey")
        shared = sorted(set(a.index) & set(b.index))

        ov = pd.DataFrame({
            "inchikey": shared,
            "mol_id": a.loc[shared, "mol_id"].values,
            "smiles": a.loc[shared, "smiles"].values,
            "scaffold": a.loc[shared, "scaffold"].values,
            "pIC50_CRAF": a.loc[shared, "pAct"].values,
            "pIC50_VEGFR2": b.loc[shared, "pAct"].values,
            "spread_CRAF": a.loc[shared, "pAct_spread"].values,
            "spread_VEGFR2": b.loc[shared, "pAct_spread"].values,
            "mutant_flag": (a.loc[shared, "mutant_flag"].values
                            | b.loc[shared, "mutant_flag"].values),
        })
        # ตัวแปรที่ RSPI ต้องสัมพันธ์ด้วย ตามสมมติฐาน 3.1
        ov["delta_pIC50"] = ov["pIC50_CRAF"] - ov["pIC50_VEGFR2"]
        ov = ov.sort_values("delta_pIC50", ascending=False)
        ov.to_csv(out / "overlap_craf_vegfr2.csv", index=False)

        clean_ov = ov[(~ov["mutant_flag"])
                      & (ov["spread_CRAF"] < 1.0)
                      & (ov["spread_VEGFR2"] < 1.0)]
        clean_ov.to_csv(out / "overlap_craf_vegfr2_strict.csv", index=False)

        print(f"\nสารที่มี IC50 ทั้ง C-RAF และ VEGFR2 : {len(ov)}")
        print(f"  หลังกรองเข้ม (wild-type, spread < 1 log) : {len(clean_ov)}")
        print(f"  scaffold ไม่ซ้ำในชุดเข้ม                 : {clean_ov['scaffold'].nunique()}")
        if len(ov):
            print(f"  ช่วง delta pIC50                        : "
                  f"{ov['delta_pIC50'].min():.2f} ถึง {ov['delta_pIC50'].max():.2f}")
            print(f"  SD ของ delta pIC50                      : {ov['delta_pIC50'].std():.2f}")
        print()
        print(verdict(len(clean_ov), "ชุดตรวจ RSPI vs IC50"))
        print("\nหมายเหตุ: ถ้า delta pIC50 แทบไม่กระจาย (SD เล็กมาก) แปลว่าสารเหล่านี้")
        print("ไม่ต่างกันเรื่องความเลือกจำเพาะ -> Spearman จะไม่มีอะไรให้จับ")
        print("ต้องดูทั้ง n และการกระจาย ไม่ใช่ดู n อย่างเดียว")

        provenance["overlap"] = {
            "n_total": int(len(ov)), "n_strict": int(len(clean_ov)),
            "n_scaffolds_strict": int(clean_ov["scaffold"].nunique()),
        }

    (out / "provenance.json").write_text(
        json.dumps(provenance, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nไฟล์ทั้งหมดอยู่ใน {out}/  (provenance.json เก็บเวอร์ชัน+วันที่ไว้สำหรับรายงาน)")

    if not args.include_ki:
        print("\nถ้า n น้อยเกินไป ลองรันซ้ำด้วย --include-ki เพื่อดูขนาดชุดสำรอง")


if __name__ == "__main__":
    main()

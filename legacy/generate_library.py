#!/usr/bin/env python
"""
generate_library.py — ตอนที่ 1: สร้างไลบรารีอนุพันธ์ซอราเฟนิบจากโครงสร้างแกน

ทำตามเมธอดข้อ 6.1:
  1. กำหนดแกน diaryl urea ที่ต้องคงไว้ในทุกโมเลกุล
  2. สร้างอนุพันธ์ด้วย CReM (radius=3, max_inc=2, 1 รอบ, ไม่เกิน 5,000 โมเลกุล)
  3. ปรับมาตรฐานโครงสร้าง (tautomer, charge, valence)
  4. ตรวจว่าแกนยังอยู่ครบทุกโมเลกุล  <- ขั้นตรวจสอบคุณภาพ
  5. คัดกรอง Lipinski / PAINS / Brenk ด้วย RDKit

ใช้:
    # ดูว่าแกนครอบคลุมอะตอมไหนบ้างก่อน (ไม่สร้างจริง)
    python generate_library.py --dry-run

    # สร้างจริง
    python generate_library.py --n 5000

ผลลัพธ์:
    ligands/library_raw.csv        ทุกโมเลกุลที่ CReM สร้าง
    ligands/library_filtered.csv   ที่ผ่านตัวกรองทั้งหมด -> ใช้ dock ต่อ
    ligands/attrition.csv          ตารางแสดงว่าแต่ละขั้นตัดออกไปเท่าไร
    ligands/generation_log.json    พารามิเตอร์ทั้งหมดสำหรับทำซ้ำ
"""

import argparse
import json
import sys
import time
from datetime import date
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, Crippen, Lipinski
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.FilterCatalog import FilterCatalog, FilterCatalogParams
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

SORAFENIB = "CNC(=O)c1cc(Oc2ccc(NC(=O)Nc3ccc(Cl)c(C(F)(F)F)c3)cc2)ccn1"

# แกน diaryl urea: วงอะโรมาติก - NH - C(=O) - NH - วงอะโรมาติก
# นี่คือส่วนที่ทำให้ซอราเฟนิบจับแบบ type II ได้ ห้ามให้ CReM แตะ
DIARYL_UREA = "c1ccccc1[NX3][CX3](=[OX1])[NX3]c1ccccc1"


def build_catalogs():
    cats = {}
    for name, entry in [("PAINS", FilterCatalogParams.FilterCatalogs.PAINS),
                        ("Brenk", FilterCatalogParams.FilterCatalogs.BRENK)]:
        p = FilterCatalogParams()
        p.AddCatalog(entry)
        cats[name] = FilterCatalog(p)
    return cats


def find_scaffold(mol, smarts=DIARYL_UREA):
    patt = Chem.MolFromSmarts(smarts)
    if patt is None:
        sys.exit("SMARTS ของแกนไม่ถูกต้อง")
    matches = mol.GetSubstructMatches(patt)
    if not matches:
        return None, patt
    return set(matches[0]), patt


def standardize(mol):
    """ปรับมาตรฐาน: ล้างโครงสร้าง เอาเกลือออก ปรับประจุ แล้วเลือก tautomer มาตรฐาน"""
    try:
        mol = rdMolStandardize.Cleanup(mol)
        mol = rdMolStandardize.FragmentParent(mol)   # เอาส่วนที่ไม่ใช่โมเลกุลหลักออก
        mol = rdMolStandardize.Uncharger().uncharge(mol)
        mol = rdMolStandardize.TautomerEnumerator().Canonicalize(mol)
        Chem.SanitizeMol(mol)
        return mol
    except Exception:
        return None


def lipinski_violations(mol):
    mw = Descriptors.MolWt(mol)
    logp = Crippen.MolLogP(mol)
    hbd = Lipinski.NumHDonors(mol)
    hba = Lipinski.NumHAcceptors(mol)
    v = sum([mw > 500, logp > 5, hbd > 5, hba > 10])
    return v, dict(MW=round(mw, 2), cLogP=round(logp, 2), HBD=hbd, HBA=hba,
                   TPSA=round(rdMolDescriptors.CalcTPSA(mol), 2),
                   RotB=rdMolDescriptors.CalcNumRotatableBonds(mol))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=r"crem_db\chembl33_sa2_f5.db")
    ap.add_argument("--n", type=int, default=5000, help="จำนวนโมเลกุลสูงสุดที่ CReM สร้าง")
    ap.add_argument("--radius", type=int, default=3)
    ap.add_argument("--max-inc", type=int, default=2)
    ap.add_argument("--min-inc", type=int, default=-2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ncores", type=int, default=4)
    ap.add_argument("--outdir", default="ligands")
    ap.add_argument("--dry-run", action="store_true", help="ดูแกนอย่างเดียว ไม่สร้างจริง")
    ap.add_argument("--max-violations", type=int, default=1,
                    help="จำนวนข้อที่ยอมให้ผิดกฎ Lipinski (มาตรฐานคือไม่เกิน 1)")
    args = ap.parse_args()

    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)

    # ---------- 1. กำหนดแกน ----------
    parent = Chem.MolFromSmiles(SORAFENIB)
    scaffold_ids, patt = find_scaffold(parent)
    if scaffold_ids is None:
        sys.exit("หาแกน diaryl urea ในซอราเฟนิบไม่เจอ — ตรวจ SMARTS")

    all_ids = set(range(parent.GetNumAtoms()))
    replace_ids = sorted(all_ids - scaffold_ids)

    print("=" * 62)
    print("ตอนที่ 1 — สร้างไลบรารีอนุพันธ์จากโครงสร้างแกน")
    print("=" * 62)
    print(f"โมเลกุลตั้งต้น : ซอราเฟนิบ ({parent.GetNumAtoms()} อะตอมหนัก)")
    print(f"แกนที่คงไว้    : diaryl urea — {len(scaffold_ids)} อะตอม")
    print(f"               SMARTS: {DIARYL_UREA}")
    print(f"ดัดแปลงได้     : {len(replace_ids)} อะตอม")

    sym = [f"{parent.GetAtomWithIdx(i).GetSymbol()}{i}" for i in replace_ids]
    print(f"               {', '.join(sym)}")
    print()
    print("ส่วนที่ดัดแปลงได้ครอบคลุม: หมู่แทนที่บนวงอะโรมาติก (Cl, CF3),")
    print("พันธะอีเทอร์, วงไพริดีน และหมู่ N-methylcarboxamide")
    print("ซึ่งเป็นบริเวณที่งาน SAR ของซอราเฟนิบดัดแปลงกันจริง")

    if args.dry_run:
        print("\n(โหมด dry-run — ยังไม่สร้างโมเลกุล)")
        return

    db = Path(args.db)
    if not db.exists():
        sys.exit(f"\nไม่พบฐานข้อมูล CReM: {db}")

    # ---------- 2. สร้างด้วย CReM ----------
    from crem.crem import mutate_mol

    print(f"\nกำลังสร้างโมเลกุล (สูงสุด {args.n}) ...")
    t0 = time.time()
    kw = dict(db_name=str(db), radius=args.radius,
              min_inc=args.min_inc, max_inc=args.max_inc,
              replace_ids=replace_ids,
              max_replacements=args.n, ncores=args.ncores)
    try:
        smis = list(mutate_mol(parent, seed=args.seed, **kw))
    except TypeError:
        # CReM บางรุ่นไม่มีพารามิเตอร์ seed
        print("  (รุ่นนี้ไม่รองรับ seed — ผลอาจต่างกันเล็กน้อยในแต่ละครั้ง)")
        smis = list(mutate_mol(parent, **kw))
    print(f"CReM สร้างได้ {len(smis)} โมเลกุล ใน {time.time() - t0:.0f} วินาที")

    (out / "library_raw.csv").write_text(
        "smiles\n" + "\n".join(smis), encoding="utf-8")

    # ---------- 3-5. ปรับมาตรฐาน ตรวจแกน คัดกรอง ----------
    cats = build_catalogs()
    steps = [("CReM สร้างได้", len(smis))]

    rows, seen = [], set()
    n_badparse = n_badstd = n_noscaffold = n_dup = 0

    for smi in smis:
        m = Chem.MolFromSmiles(smi)
        if m is None:
            n_badparse += 1
            continue
        m = standardize(m)
        if m is None:
            n_badstd += 1
            continue
        # ** ขั้นตรวจสอบคุณภาพ: แกนต้องยังอยู่หลังปรับมาตรฐาน **
        if not m.HasSubstructMatch(patt):
            n_noscaffold += 1
            continue
        key = Chem.MolToInchiKey(m)
        if key in seen:
            n_dup += 1
            continue
        seen.add(key)

        v, props = lipinski_violations(m)
        pains = cats["PAINS"].HasMatch(m)
        brenk = cats["Brenk"].HasMatch(m)
        rows.append({
            "ligand_id": "", "smiles": Chem.MolToSmiles(m), "inchikey": key,
            **props, "lipinski_violations": v,
            "PAINS": pains, "Brenk": brenk,
            "scaffold": MurckoScaffold.MurckoScaffoldSmiles(mol=m),
        })

    steps += [("อ่าน SMILES ได้", len(smis) - n_badparse),
              ("ปรับมาตรฐานผ่าน", len(smis) - n_badparse - n_badstd),
              ("แกน diaryl urea ยังอยู่", len(smis) - n_badparse - n_badstd - n_noscaffold),
              ("ไม่ซ้ำ (InChIKey)", len(rows))]

    df = pd.DataFrame(rows)
    if df.empty:
        sys.exit("ไม่เหลือโมเลกุลเลย — ตรวจพารามิเตอร์อีกครั้ง")

    keep = df[df["lipinski_violations"] <= args.max_violations]
    steps.append((f"Lipinski (ผิดไม่เกิน {args.max_violations} ข้อ)", len(keep)))
    keep = keep[~keep["PAINS"]]
    steps.append(("ไม่ติด PAINS", len(keep)))
    keep = keep[~keep["Brenk"]]
    steps.append(("ไม่ติด Brenk", len(keep)))

    keep = keep.reset_index(drop=True)
    keep["ligand_id"] = [f"SOR{i+1:05d}" for i in range(len(keep))]

    keep.to_csv(out / "library_filtered.csv", index=False)
    df.to_csv(out / "library_all_annotated.csv", index=False)
    pd.DataFrame(steps, columns=["ขั้นตอน", "จำนวนที่เหลือ"]).to_csv(
        out / "attrition.csv", index=False)

    # ---------- รายงาน ----------
    print("\nตารางการคัดกรอง (ใส่ในรายงานได้เลย)")
    print("-" * 62)
    for label, n in steps:
        print(f"  {label:<40} {n:>7}")

    print("\nคุณสมบัติของชุดที่ผ่าน")
    print("-" * 62)
    for c in ["MW", "cLogP", "HBD", "HBA", "TPSA", "RotB"]:
        print(f"  {c:<8} มัธยฐาน {keep[c].median():>8.2f}   "
              f"ช่วง {keep[c].min():.2f} – {keep[c].max():.2f}")
    print(f"  scaffold (Bemis-Murcko) ไม่ซ้ำ : {keep['scaffold'].nunique()}")

    sv, sprops = lipinski_violations(Chem.MolFromSmiles(SORAFENIB))
    print(f"\n  เทียบกับซอราเฟนิบ: {sprops}")

    log = {
        "date": date.today().isoformat(),
        "parent_smiles": SORAFENIB,
        "scaffold_smarts": DIARYL_UREA,
        "scaffold_atom_ids": sorted(scaffold_ids),
        "replace_ids": replace_ids,
        "crem_db": str(db),
        "radius": args.radius, "min_inc": args.min_inc, "max_inc": args.max_inc,
        "n_iterations": 1, "max_replacements": args.n, "seed": args.seed,
        "max_lipinski_violations": args.max_violations,
        "attrition": [{"step": s, "n": n} for s, n in steps],
        "n_final": int(len(keep)),
    }
    (out / "generation_log.json").write_text(
        json.dumps(log, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n✅ ได้ไลบรารี {len(keep)} โมเลกุล -> {out}/library_filtered.csv")
    print(f"   บันทึกพารามิเตอร์ไว้ที่ {out}/generation_log.json")
    print("\nขั้นต่อไป: กำหนด protonation state ที่ pH 7.4 ด้วย Dimorphite-DL")
    print("แล้วแปลงเป็น PDBQT ด้วย prepare_ligands.py")


if __name__ == "__main__":
    main()

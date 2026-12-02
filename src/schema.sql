-- ===========================================================================
--  schema.sql — โครงสร้างฐานข้อมูลของ pipeline
--
--  หลักการออกแบบ 3 ข้อ
--  1) ทุกผลลัพธ์ต้องย้อนกลับไปหา run_id ที่ผลิตมันได้  (provenance)
--  2) คีย์ที่ merge ข้ามเครื่องแล้วต้องไม่ชนกัน        (inchikey / cache_key UNIQUE)
--  3) ข้อจำกัดที่ "ห้ามผิด" ต้องบังคับที่ระดับ schema ไม่ใช่แค่ในโค้ด
--     เช่น wall_seconds/cpu_seconds เป็น NOT NULL -> ลืมบันทึกเวลาไม่ได้เลย
--     และ scores.job_id เป็น UNIQUE -> เขียนคะแนนซ้ำซ้อนเป็นไปไม่ได้
-- ===========================================================================

-- ---------------------------------------------------------------------------
-- runs : ทุกครั้งที่สั่งรันอะไรก็ตาม จะเกิด 1 แถวที่นี่
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS runs (
    id                    INTEGER PRIMARY KEY,
    run_uuid              TEXT    NOT NULL UNIQUE,
    worker_id             TEXT    NOT NULL,
    command               TEXT,
    started_at            REAL    NOT NULL,
    finished_at           REAL,
    git_commit            TEXT,                 -- NULL ได้ ถ้ายังไม่ได้ init git
    package_versions_json TEXT    NOT NULL,
    config_hash           TEXT    NOT NULL,
    config_json           TEXT    NOT NULL,     -- เก็บ config ทั้งก้อน ย้อนดูได้แม้ไฟล์ถูกแก้
    notes                 TEXT
);

-- ---------------------------------------------------------------------------
-- molecules : โมเลกุล 1 แถวต่อ 1 สารประกอบ (ก่อนแตก protonation state)
--   inchikey UNIQUE คือกลไกกันข้อมูลซ้ำตอน merge สองเครื่อง
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS molecules (
    id                INTEGER PRIMARY KEY,
    worker_id         TEXT    NOT NULL,   -- เครื่องที่สร้างแถวนี้ (ใช้ตอน merge)
    smiles            TEXT    NOT NULL,   -- canonical SMILES จาก RDKit
    inchikey          TEXT    NOT NULL UNIQUE,
    parent_smiles     TEXT,               -- โมเลกุลตั้งต้นที่ CReM ดัดแปลงมา
    generation_params TEXT,               -- JSON: radius, max_inc, seed, ฯลฯ
    source            TEXT,               -- 'crem' | 'chembl' | 'reference'
    run_id            INTEGER REFERENCES runs(id),
    created_at        REAL    NOT NULL
);

-- ---------------------------------------------------------------------------
-- structures : protonation state ของโมเลกุล (Dimorphite-DL ที่ pH 7.4)
--   1 โมเลกุลอาจมีหลาย state -> dock ทุก state แล้วค่อยเอาคะแนนต่ำสุดเป็นตัวแทน
--   นี่คือเหตุผลที่จำนวน job > จำนวนโมเลกุล
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS structures (
    id                INTEGER PRIMARY KEY,
    worker_id         TEXT    NOT NULL,
    molecule_id       INTEGER NOT NULL REFERENCES molecules(id) ON DELETE CASCADE,
    protonation_state TEXT    NOT NULL,   -- ป้ายกำกับ เช่น 'pH7.4_s0'
    smiles            TEXT    NOT NULL,
    inchikey          TEXT    NOT NULL,
    net_charge        INTEGER,
    pdbqt_path        TEXT,
    created_at        REAL    NOT NULL,
    UNIQUE (molecule_id, protonation_state)
);

-- ---------------------------------------------------------------------------
-- receptors : โปรตีนเป้าหมาย + docking box
--   structure_set = 1 คือชุดหลักที่ใช้คัดเลือก
--   structure_set = 2 คือชุดที่สองสำหรับทดสอบความสม่ำเสมอ (9O0V / 3WZD)
--   file_hash คือ sha256 ของไฟล์ pdbqt -> ถ้าเตรียม receptor ใหม่ cache จะ miss เอง
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS receptors (
    id             INTEGER PRIMARY KEY,
    name           TEXT    NOT NULL UNIQUE,  -- 'vegfr2_4asd', 'craf_model', ...
    target         TEXT    NOT NULL,         -- 'CRAF' | 'VEGFR2' | 'BRAF'
    structure_set  INTEGER NOT NULL DEFAULT 1,
    pdb_id         TEXT,
    chain          TEXT,
    file_path      TEXT,
    file_hash      TEXT    NOT NULL,
    box_center_x   REAL    NOT NULL,
    box_center_y   REAL    NOT NULL,
    box_center_z   REAL    NOT NULL,
    box_size_x     REAL    NOT NULL,
    box_size_y     REAL    NOT NULL,
    box_size_z     REAL    NOT NULL,
    conformational_state TEXT,               -- 'DFG-out' | 'DFG-in'
    notes          TEXT,
    created_at     REAL    NOT NULL,
    CHECK (target IN ('CRAF','VEGFR2','BRAF')),
    CHECK (structure_set IN (1,2))
);

-- ---------------------------------------------------------------------------
-- jobs : คิวงาน docking 1 แถว = 1 ครั้งที่ต้องเรียก vina
--
--   worker_id  = เครื่องที่ "สร้าง" แถวนี้   (ใช้ตอน merge)
--   claimed_by = เครื่องที่ "กำลังทำ" แถวนี้ (ใช้ตอน requeue งานที่ค้าง)
--   สองค่านี้คนละความหมาย อย่าสับสน
--
--   cache_key UNIQUE คือหัวใจของ content-addressed cache:
--   งานที่มีเงื่อนไขเหมือนกันเป๊ะจะได้คีย์เดียวกัน -> enqueue ซ้ำไม่เกิดแถวใหม่
--   และเป็น global identifier โดยธรรมชาติ -> merge สองเครื่องจึง dedupe อัตโนมัติ
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS jobs (
    id             INTEGER PRIMARY KEY,
    worker_id      TEXT    NOT NULL,
    structure_id   INTEGER NOT NULL REFERENCES structures(id) ON DELETE CASCADE,
    receptor_id    INTEGER NOT NULL REFERENCES receptors(id) ON DELETE CASCADE,
    exhaustiveness INTEGER NOT NULL,
    seed           INTEGER NOT NULL,
    cache_key      TEXT    NOT NULL UNIQUE,
    status         TEXT    NOT NULL DEFAULT 'pending',
    claimed_by     TEXT,
    claimed_at     REAL,
    heartbeat      REAL,
    attempts       INTEGER NOT NULL DEFAULT 0,

    -- สองคอลัมน์นี้มีไว้เพื่อ active learning โดยเฉพาะ
    -- al_round   : รอบของ active learning (0 = seed set จาก MaxMinPicker)
    -- selected_by: เหตุผลที่โมเลกุลนี้ถูกเลือกมา dock
    -- => ตอบคำถาม "ทำไมถึง dock ตัวนี้ ในรอบไหน เพราะโมเดลตัวไหน" ได้จาก DB ตรง ๆ
    -- => และสร้างกราฟ budget-vs-recall ได้โดยไม่ต้องเก็บ log แยก
    -- (ตั้งชื่อ al_round ไม่ใช่ round เพราะ round() เป็นฟังก์ชันของ SQL อ่านสับสน)
    al_round       INTEGER NOT NULL DEFAULT 0,
    selected_by    TEXT    NOT NULL DEFAULT 'seed',

    last_error     TEXT,
    created_at     REAL    NOT NULL,
    CHECK (status IN ('pending','claimed','done','failed'))
);

-- ---------------------------------------------------------------------------
-- scores : ผลการ dock
--   job_id UNIQUE -> 1 job มีได้ไม่เกิน 1 คะแนน (กันงานซ้ำที่ระดับ schema)
--   wall_seconds / cpu_seconds NOT NULL -> ลืมบันทึกเวลาไม่ได้
--   ตัวเลขสองตัวนี้คือหลักฐานเชิงตัวเลขของการวัดประสิทธิภาพในรายงาน
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS scores (
    id             INTEGER PRIMARY KEY,
    job_id         INTEGER NOT NULL UNIQUE REFERENCES jobs(id) ON DELETE CASCADE,
    run_id         INTEGER NOT NULL REFERENCES runs(id),
    affinity       REAL    NOT NULL,   -- kcal/mol ของ mode ที่ดีที่สุด
    all_modes_json TEXT,               -- ทุก REMARK VINA RESULT เผื่อวิเคราะห์ย้อนหลัง
    wall_seconds   REAL    NOT NULL,
    cpu_seconds    REAL    NOT NULL,
    vina_version   TEXT    NOT NULL,
    out_pdbqt_path TEXT,
    created_at     REAL    NOT NULL
);

-- ---------------------------------------------------------------------------
-- models : โมเดล surrogate แต่ละตัวที่เทรน (1 ตัวต่อ 1 เป้าหมาย ต่อ 1 รอบ AL)
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS models (
    id                INTEGER PRIMARY KEY,
    worker_id         TEXT    NOT NULL,
    run_id            INTEGER NOT NULL REFERENCES runs(id),
    receptor_id       INTEGER NOT NULL REFERENCES receptors(id),
    al_round          INTEGER NOT NULL DEFAULT 0,
    algo              TEXT    NOT NULL,   -- 'RandomForestRegressor'
    hyperparams_json  TEXT    NOT NULL,
    feature_spec_hash TEXT    NOT NULL,   -- fingerprint radius/bits + descriptor set
    n_train           INTEGER NOT NULL,
    cv_spearman       REAL,
    cv_rmse           REAL,
    cv_r2             REAL,
    -- delta จาก split-conformal: ควอนไทล์ 95 ด้านเดียวของ residual บน hold-out
    -- ใช้เป็นระยะปลอดภัยก่อนตัดโมเลกุลทิ้งในชั้น cascade
    delta_calibration REAL,
    trained_at        REAL    NOT NULL
);

-- ---------------------------------------------------------------------------
-- predictions : ค่าที่โมเดลทำนาย + ความไม่แน่นอน
--   uncertainty = "โมเดลมั่นใจกับโมเลกุลตัวนี้แค่ไหน" สูง = มั่นใจน้อย
--     RandomForestRegressor  ส่วนเบี่ยงเบนมาตรฐานของค่าทำนายข้าม estimators_
--     XGBRegressor           ครึ่งหนึ่งของความกว้างช่วง q10 ถึง q90
--   วิธีคำนวณขึ้นกับ models.algo ของแถวนั้น ดูคลาส Surrogate ใน src/surrogate.py
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS predictions (
    id                 INTEGER PRIMARY KEY,
    model_id           INTEGER NOT NULL REFERENCES models(id) ON DELETE CASCADE,
    structure_id       INTEGER NOT NULL REFERENCES structures(id) ON DELETE CASCADE,
    predicted_affinity REAL    NOT NULL,
    uncertainty        REAL    NOT NULL,
    created_at         REAL    NOT NULL,
    UNIQUE (model_id, structure_id)
);

-- ---------------------------------------------------------------------------
-- counters : ตัวนับต่อ run เช่น cache_hit / cache_miss / vina_calls
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS counters (
    run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    name   TEXT    NOT NULL,
    value  INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (run_id, name)
);

-- ---------------------------------------------------------------------------
-- ดัชนี : เร่ง query ที่ใช้บ่อยที่สุด
-- ---------------------------------------------------------------------------
CREATE INDEX IF NOT EXISTS idx_jobs_status      ON jobs(status);
CREATE INDEX IF NOT EXISTS idx_jobs_claim       ON jobs(status, id);
CREATE INDEX IF NOT EXISTS idx_jobs_heartbeat   ON jobs(status, heartbeat);
CREATE INDEX IF NOT EXISTS idx_jobs_round       ON jobs(al_round, selected_by);
CREATE INDEX IF NOT EXISTS idx_jobs_structure   ON jobs(structure_id);
CREATE INDEX IF NOT EXISTS idx_jobs_receptor    ON jobs(receptor_id);
CREATE INDEX IF NOT EXISTS idx_scores_run       ON scores(run_id);
CREATE INDEX IF NOT EXISTS idx_structures_mol   ON structures(molecule_id);
CREATE INDEX IF NOT EXISTS idx_predictions_str  ON predictions(structure_id);
CREATE INDEX IF NOT EXISTS idx_predictions_mod  ON predictions(model_id);

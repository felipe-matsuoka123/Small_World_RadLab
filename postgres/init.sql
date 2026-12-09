-- Separate databases for Orthanc PACS index, Airflow metadata, and RIS/Shadow AI validation logs
CREATE DATABASE orthanc;
CREATE DATABASE airflow;
CREATE DATABASE openrad_audit;

\connect openrad_audit;

CREATE TABLE IF NOT EXISTS ai_audit_log (
    id SERIAL PRIMARY KEY,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    orthanc_study_id TEXT NOT NULL,
    study_instance_uid TEXT NOT NULL,
    accession_number TEXT,
    study_date TEXT,
    patient_id TEXT,
    patient_name TEXT,
    patient_sex TEXT,
    patient_age TEXT,
    study_description TEXT,
    indication TEXT,
    views_analyzed JSONB,
    source_instance_id TEXT,
    overlay_instance_id TEXT,
    model_version TEXT NOT NULL,
    triage_level TEXT DEFAULT 'SHADOW',
    critical_flags JSONB DEFAULT '[]'::jsonb,
    detections JSONB DEFAULT '[]'::jsonb,
    findings TEXT,
    impression TEXT,
    prior_accession TEXT,
    prior_study_date TEXT,
    prior_findings TEXT,
    prior_impression TEXT,
    report_status TEXT NOT NULL DEFAULT 'AWAITING_RADIOLOGIST',
    final_findings TEXT,
    final_impression TEXT,
    signed_by TEXT,
    signed_at TIMESTAMPTZ,
    ai_edit_ratio DOUBLE PRECISION,
    radpeer_score INTEGER,
    radpeer_label TEXT,
    radpeer_agreements JSONB,
    radpeer_missed JSONB,
    radpeer_overcalled JSONB,
    radpeer_rationale TEXT,
    radpeer_grader TEXT,
    inference_ms INTEGER,
    turnaround_sec DOUBLE PRECISION,
    status TEXT NOT NULL DEFAULT 'COMPLETED'
);

CREATE INDEX IF NOT EXISTS idx_ai_audit_accession ON ai_audit_log (accession_number);
CREATE INDEX IF NOT EXISTS idx_ai_audit_patient ON ai_audit_log (patient_id);
CREATE INDEX IF NOT EXISTS idx_ai_audit_report_status ON ai_audit_log (report_status);
CREATE INDEX IF NOT EXISTS idx_ai_audit_radpeer ON ai_audit_log (radpeer_score);

CREATE TABLE IF NOT EXISTS pipeline_events (
    id SERIAL PRIMARY KEY,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    study_key TEXT NOT NULL,
    accession_number TEXT,
    patient_name TEXT,
    source_aet TEXT,
    stage TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'ok',
    detail JSONB
);

CREATE INDEX IF NOT EXISTS idx_pipeline_events_created ON pipeline_events (created_at DESC);
CREATE INDEX IF NOT EXISTS idx_pipeline_events_study ON pipeline_events (study_key);

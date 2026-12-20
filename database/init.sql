CREATE TABLE IF NOT EXISTS documents (
    document_id        UUID PRIMARY KEY,
    original_filename  TEXT         NOT NULL,
    title              TEXT         NOT NULL,
    category           VARCHAR(20)  NOT NULL
                       CHECK (category IN ('HR', 'IT', 'Finance', 'Projects', 'General')),
    subcategory        TEXT,
    department         TEXT         NOT NULL,
    document_type      TEXT         NOT NULL,
    version            VARCHAR(20)  NOT NULL DEFAULT '1.0',
    document_date      DATE,                                   -- date trouvée dans le document
    file_type          VARCHAR(10)  NOT NULL,                  -- PDF, DOCX, TXT, XLSX, CSV
    file_size          BIGINT       NOT NULL,                  -- octets
    file_hash          CHAR(64)     NOT NULL UNIQUE,           -- SHA-256 : évite les doublons
    storage_path       TEXT         NOT NULL,                  -- relatif à storage/documents/
    category_source    VARCHAR(20)  NOT NULL
                       CHECK (category_source IN ('filename_prefix', 'content', 'default', 'manual')),
    status             VARCHAR(20)  NOT NULL DEFAULT 'stored'
                       CHECK (status IN ('stored', 'processing', 'indexed', 'failed')),
    uploaded_at        TIMESTAMPTZ  NOT NULL DEFAULT now(),
    updated_at         TIMESTAMPTZ  NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_documents_category ON documents (category);
CREATE INDEX IF NOT EXISTS idx_documents_status   ON documents (status);

-- Phase 3 / étape 7 : suivi de l'indexation (ALTER idempotent : fonctionne aussi sur une base déjà créée)
ALTER TABLE documents ADD COLUMN IF NOT EXISTS chunk_count INTEGER;   -- nombre de segments dans l'index
ALTER TABLE documents ADD COLUMN IF NOT EXISTS index_error TEXT;      -- raison si status = failed

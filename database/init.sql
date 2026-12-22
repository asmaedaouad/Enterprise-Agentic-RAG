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

-- Phase 5A : utilisateurs et clés API (aucune clé en clair, seul le haché est stocké)
CREATE TABLE IF NOT EXISTS api_users (
    username           TEXT         PRIMARY KEY,
    role               VARCHAR(20)  NOT NULL
                       CHECK (role IN ('admin', 'hr', 'finance', 'it', 'employee')),
    allowed_categories TEXT[]       NOT NULL,
    key_prefix         VARCHAR(16)  NOT NULL,                 -- préfixe public, pour retrouver la ligne
    key_hash           TEXT         NOT NULL,                 -- PBKDF2-HMAC-SHA256 salé
    active             BOOLEAN      NOT NULL DEFAULT TRUE,
    created_at         TIMESTAMPTZ  NOT NULL DEFAULT now(),
    updated_at         TIMESTAMPTZ  NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_api_users_key_prefix ON api_users (key_prefix) WHERE active;

-- Frontend : conversations et messages, stockés séparément des documents indexés.
-- Chaque conversation appartient à un utilisateur. Les réponses de l'assistant ne sont
-- jamais utilisées comme preuve vérifiée : elles servent uniquement au contexte de suivi.
CREATE TABLE IF NOT EXISTS conversations (
    conversation_id UUID PRIMARY KEY,
    username        TEXT         NOT NULL REFERENCES api_users(username) ON DELETE CASCADE,
    title           TEXT         NOT NULL,
    created_at      TIMESTAMPTZ  NOT NULL DEFAULT now(),
    updated_at      TIMESTAMPTZ  NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_conversations_username ON conversations (username, updated_at DESC);

CREATE TABLE IF NOT EXISTS messages (
    message_id      UUID PRIMARY KEY,
    conversation_id UUID         NOT NULL REFERENCES conversations(conversation_id) ON DELETE CASCADE,
    role            VARCHAR(12)  NOT NULL CHECK (role IN ('user', 'assistant')),
    content         TEXT         NOT NULL,
    request_id      TEXT,
    sources         JSONB        NOT NULL DEFAULT '[]'::jsonb,
    warnings        JSONB        NOT NULL DEFAULT '[]'::jsonb,
    refused         BOOLEAN      NOT NULL DEFAULT FALSE,
    model           TEXT,
    seconds         DOUBLE PRECISION,
    created_at      TIMESTAMPTZ  NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_messages_conversation ON messages (conversation_id, created_at);

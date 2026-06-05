-- ============================================================
-- docker/postgres/init.sql
-- Seed data for local development and testing.
-- Creates a realistic e-commerce schema with 100k+ rows
-- and deliberately unoptimized queries to demonstrate
-- the DB Optimizer Agent in action.
-- ============================================================

-- Enable pg_stat_statements (requires shared_preload_libraries in docker-compose.yml)
CREATE EXTENSION IF NOT EXISTS pg_stat_statements;

-- ── Schema ────────────────────────────────────────────────────────────────

CREATE TABLE users (
    id          BIGSERIAL PRIMARY KEY,
    email       TEXT        NOT NULL UNIQUE,
    name        TEXT        NOT NULL,
    country     CHAR(2)     NOT NULL DEFAULT 'US',
    created_at  TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    is_active   BOOLEAN     NOT NULL DEFAULT TRUE
);

CREATE TABLE products (
    id          BIGSERIAL PRIMARY KEY,
    name        TEXT        NOT NULL,
    category    TEXT        NOT NULL,
    price       NUMERIC(10, 2) NOT NULL,
    stock       INTEGER     NOT NULL DEFAULT 0,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE orders (
    id          BIGSERIAL PRIMARY KEY,
    user_id     BIGINT      NOT NULL REFERENCES users(id),
    product_id  BIGINT      NOT NULL REFERENCES products(id),
    status      TEXT        NOT NULL DEFAULT 'pending',
    quantity    INTEGER     NOT NULL DEFAULT 1,
    total_amount NUMERIC(10, 2) NOT NULL,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at  TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE events (
    id          BIGSERIAL PRIMARY KEY,
    user_id     BIGINT      NOT NULL REFERENCES users(id),
    event_type  TEXT        NOT NULL,
    payload     JSONB,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- ── Seed Data ─────────────────────────────────────────────────────────────

-- Generate 10,000 users
INSERT INTO users (email, name, country, created_at, is_active)
SELECT
    'user_' || i || '@example.com',
    'User Number ' || i,
    CASE (i % 5)
        WHEN 0 THEN 'US'
        WHEN 1 THEN 'GB'
        WHEN 2 THEN 'DE'
        WHEN 3 THEN 'FR'
        ELSE 'CA'
    END,
    NOW() - (random() * INTERVAL '365 days'),
    (i % 10) != 0   -- 10% inactive users
FROM generate_series(1, 10000) AS g(i);

-- Generate 500 products
INSERT INTO products (name, category, price, stock, created_at)
SELECT
    'Product ' || i,
    CASE (i % 8)
        WHEN 0 THEN 'electronics'
        WHEN 1 THEN 'clothing'
        WHEN 2 THEN 'books'
        WHEN 3 THEN 'home'
        WHEN 4 THEN 'sports'
        WHEN 5 THEN 'beauty'
        WHEN 6 THEN 'food'
        ELSE 'automotive'
    END,
    (random() * 1000 + 1)::NUMERIC(10, 2),
    (random() * 500)::INTEGER,
    NOW() - (random() * INTERVAL '365 days')
FROM generate_series(1, 500) AS g(i);

-- Generate 200,000 orders (deliberately unindexed for demonstration)
INSERT INTO orders (user_id, product_id, status, quantity, total_amount, created_at, updated_at)
SELECT
    (random() * 9999 + 1)::BIGINT,
    (random() * 499 + 1)::BIGINT,
    CASE (floor(random() * 4))::INT
        WHEN 0 THEN 'pending'
        WHEN 1 THEN 'processing'
        WHEN 2 THEN 'shipped'
        ELSE 'completed'
    END,
    (random() * 10 + 1)::INTEGER,
    (random() * 5000 + 10)::NUMERIC(10, 2),
    NOW() - (random() * INTERVAL '365 days'),
    NOW() - (random() * INTERVAL '30 days')
FROM generate_series(1, 200000) AS g(i);

-- Generate 500,000 events
INSERT INTO events (user_id, event_type, payload, created_at)
SELECT
    (random() * 9999 + 1)::BIGINT,
    CASE (floor(random() * 5))::INT
        WHEN 0 THEN 'page_view'
        WHEN 1 THEN 'add_to_cart'
        WHEN 2 THEN 'purchase'
        WHEN 3 THEN 'search'
        ELSE 'logout'
    END,
    ('{"session_id": "' || gen_random_uuid() || '"}')::JSONB,
    NOW() - (random() * INTERVAL '365 days')
FROM generate_series(1, 500000) AS g(i);

-- ── Update Statistics ──────────────────────────────────────────────────────
ANALYZE users;
ANALYZE products;
ANALYZE orders;
ANALYZE events;

-- ── Sample Slow Queries (run these to populate pg_stat_statements) ─────────
-- Uncomment and run after seeding to simulate slow query traffic:
--
-- SELECT o.*, u.email, p.name
-- FROM orders o
-- JOIN users u ON o.user_id = u.id
-- JOIN products p ON o.product_id = p.id
-- WHERE o.status = 'pending'
-- ORDER BY o.created_at DESC
-- LIMIT 100;
--
-- SELECT COUNT(*), SUM(total_amount)
-- FROM orders
-- WHERE user_id = 1234
-- AND created_at > NOW() - INTERVAL '30 days';

-- Local development schema for witus-triage-agent-py.
--
-- The tables the agent core reads, copied from the TypeScript agent's Drizzle
-- migrations (witus-triage-agent/db/migrations/0000 and 0002). The
-- TypeScript repo owns this schema; if the two ever differ, that repo wins.
-- The auth and waitlist tables from those migrations belong to the Next.js
-- app and are left out on purpose.
--
-- Use it ONLY on a local, throwaway database:
--   createdb triage_py
--   psql -d triage_py -f sql/local-schema.sql
--
-- It is safe to run twice (IF NOT EXISTS everywhere). The LangGraph
-- checkpoint tables are NOT here: PostgresSaver.setup() creates those.

DO $$ BEGIN
  CREATE TYPE "public"."received_via" AS ENUM('webhook', 'email', 'manual');
EXCEPTION WHEN duplicate_object THEN NULL; END $$;

DO $$ BEGIN
  CREATE TYPE "public"."submission_priority" AS ENUM('normal', 'high');
EXCEPTION WHEN duplicate_object THEN NULL; END $$;

DO $$ BEGIN
  CREATE TYPE "public"."submission_status" AS ENUM('new', 'in_progress', 'replied', 'waiting', 'closed');
EXCEPTION WHEN duplicate_object THEN NULL; END $$;

DO $$ BEGIN
  CREATE TYPE "public"."triage_run_status" AS ENUM('running', 'pending_approval', 'approved', 'rejected', 'executed', 'failed');
EXCEPTION WHEN duplicate_object THEN NULL; END $$;

CREATE TABLE IF NOT EXISTS "submission" (
  "id" uuid PRIMARY KEY DEFAULT gen_random_uuid() NOT NULL,
  "source" text NOT NULL,
  "form_type" text NOT NULL,
  "submitter_email" text,
  "submitter_name" text,
  "payload" jsonb NOT NULL,
  "status" "submission_status" DEFAULT 'new' NOT NULL,
  "priority" "submission_priority" DEFAULT 'normal' NOT NULL,
  "received_via" "received_via" DEFAULT 'webhook' NOT NULL,
  "received_at" timestamp with time zone DEFAULT now() NOT NULL,
  "thread_id" text
);

CREATE TABLE IF NOT EXISTS "triage_runs" (
  "id" uuid PRIMARY KEY DEFAULT gen_random_uuid() NOT NULL,
  "submission_id" uuid NOT NULL REFERENCES "public"."submission"("id") ON DELETE cascade,
  "status" "triage_run_status" DEFAULT 'running' NOT NULL,
  "classification" jsonb,
  "enrichment" jsonb,
  "proposed_action" jsonb,
  "approval" jsonb,
  "execution" jsonb,
  "langsmith_run_id" text,
  "created_at" timestamp with time zone DEFAULT now() NOT NULL,
  "updated_at" timestamp with time zone DEFAULT now() NOT NULL
);

CREATE TABLE IF NOT EXISTS "triage_audit_log" (
  "id" uuid PRIMARY KEY DEFAULT gen_random_uuid() NOT NULL,
  "run_id" uuid NOT NULL REFERENCES "public"."triage_runs"("id") ON DELETE cascade,
  "event" text NOT NULL,
  "payload" jsonb,
  "created_at" timestamp with time zone DEFAULT now() NOT NULL
);

CREATE TABLE IF NOT EXISTS "app_settings" (
  "id" text PRIMARY KEY DEFAULT 'singleton' NOT NULL,
  "provider" text DEFAULT 'anthropic' NOT NULL,
  "models" jsonb DEFAULT '{}'::jsonb NOT NULL,
  "temperature" real DEFAULT 0 NOT NULL,
  "max_tokens" integer DEFAULT 1024 NOT NULL,
  "tracing_enabled" boolean DEFAULT true NOT NULL,
  "updated_at" timestamp with time zone DEFAULT now() NOT NULL
);

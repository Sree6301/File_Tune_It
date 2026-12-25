-- Kaveri AI: everything the server needs in a Supabase project.
-- Open Supabase > SQL Editor > New query, paste this whole file and press Run.
-- Running it again is safe: it adds what is missing and deletes nothing.

-- ---------------------------------------------------------------- accounts
create table if not exists public.profiles (
  id uuid primary key references auth.users(id) on delete cascade,
  email text,
  full_name text,
  avatar_url text,
  provider text,
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);
alter table public.profiles add column if not exists email text;
alter table public.profiles add column if not exists full_name text;
alter table public.profiles add column if not exists avatar_url text;
alter table public.profiles add column if not exists provider text;
alter table public.profiles add column if not exists onboarding_done boolean not null default false;
alter table public.profiles add column if not exists created_at timestamptz not null default now();
alter table public.profiles add column if not exists updated_at timestamptz not null default now();
alter table public.profiles enable row level security;
drop policy if exists profiles_select_own on public.profiles;
create policy profiles_select_own on public.profiles for select to authenticated using (id = (select auth.uid()));
drop policy if exists profiles_update_own on public.profiles;
create policy profiles_update_own on public.profiles for update to authenticated
  using (id = (select auth.uid())) with check (id = (select auth.uid()));
revoke all on table public.profiles from anon;
grant select, update on table public.profiles to authenticated;
grant all on table public.profiles to service_role;

create or replace function public.handle_new_user() returns trigger
language plpgsql security definer set search_path = '' as $$
begin
  insert into public.profiles (id, email, full_name, avatar_url, provider)
  values (new.id, new.email, new.raw_user_meta_data->>'full_name', new.raw_user_meta_data->>'avatar_url', coalesce(new.raw_app_meta_data->>'provider', 'email'))
  on conflict (id) do nothing;
  return new;
end $$;
revoke execute on function public.handle_new_user() from public, anon, authenticated;
drop trigger if exists on_auth_user_created on auth.users;
create trigger on_auth_user_created after insert on auth.users for each row execute function public.handle_new_user();

-- ---------------------------------------------------------------- files: a private folder for each user
insert into storage.buckets (id, name, public) values ('datasets', 'datasets', false) on conflict (id) do nothing;
drop policy if exists "datasets_own_rw" on storage.objects;
create policy "datasets_own_rw" on storage.objects for all to authenticated
  using (bucket_id = 'datasets' and (storage.foldername(name))[1] = (select auth.uid())::text)
  with check (bucket_id = 'datasets' and (storage.foldername(name))[1] = (select auth.uid())::text);

-- ---------------------------------------------------------------- published assistants

create table if not exists public.public_deployments (
  id text primary key,
  owner_id uuid not null references auth.users(id) on delete cascade,
  owner_email text not null,
  assistant_id text not null,
  api_key_sha256 text not null unique,
  status text not null default 'live' check (status in ('live', 'paused', 'deleted')),
  runtime_bundle jsonb not null default '{}'::jsonb,
  calls bigint not null default 0,
  last_error text not null default '',
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);

create index if not exists idx_public_deployments_owner_id
  on public.public_deployments (owner_id);

create index if not exists idx_public_deployments_status
  on public.public_deployments (status);

alter table public.public_deployments enable row level security;

drop policy if exists public_deployments_select_own on public.public_deployments;
create policy public_deployments_select_own
  on public.public_deployments
  for select
  to authenticated
  using ((select auth.uid()) = owner_id);

drop policy if exists public_deployments_insert_own on public.public_deployments;
create policy public_deployments_insert_own
  on public.public_deployments
  for insert
  to authenticated
  -- The server treats owner_email as the customer, so nobody may write another person's address.
  with check ((select auth.uid()) = owner_id and owner_email = lower((select auth.jwt()) ->> 'email'));

drop policy if exists public_deployments_update_own on public.public_deployments;
create policy public_deployments_update_own
  on public.public_deployments
  for update
  to authenticated
  using ((select auth.uid()) = owner_id)
  with check ((select auth.uid()) = owner_id and owner_email = lower((select auth.jwt()) ->> 'email'));

drop policy if exists public_deployments_delete_own on public.public_deployments;
create policy public_deployments_delete_own
  on public.public_deployments
  for delete
  to authenticated
  using ((select auth.uid()) = owner_id);

revoke all on table public.public_deployments from anon;
grant select, insert, update, delete on table public.public_deployments to authenticated;

create or replace function public.resolve_public_deployment_by_key(p_api_key text)
returns table (
  id text,
  owner_email text,
  assistant_id text,
  status text,
  runtime_bundle jsonb,
  calls bigint
)
language sql
security definer
set search_path = public, pg_temp
as $$
  select
    d.id,
    d.owner_email,
    d.assistant_id,
    d.status,
    d.runtime_bundle,
    d.calls
  from public.public_deployments d
  where d.api_key_sha256 = encode(pg_catalog.sha256(convert_to(coalesce(p_api_key, ''), 'UTF8')), 'hex')
    and d.status = 'live'
  limit 1;
$$;

create or replace function public.resolve_public_deployment_by_id(p_app_id text)
returns table (
  id text,
  owner_email text,
  assistant_id text,
  status text,
  runtime_bundle jsonb,
  calls bigint
)
language sql
security definer
set search_path = public, pg_temp
as $$
  select
    d.id,
    d.owner_email,
    d.assistant_id,
    d.status,
    d.runtime_bundle,
    d.calls
  from public.public_deployments d
  where d.id = p_app_id
    and d.status = 'live'
  limit 1;
$$;

create or replace function public.record_public_deployment_call(p_app_id text, p_last_error text default '')
returns void
language sql
security definer
set search_path = public, pg_temp
as $$
  update public.public_deployments
     set calls = calls + 1,
         last_error = left(coalesce(p_last_error, ''), 300),
         updated_at = now()
   where id = p_app_id
     and status = 'live';
$$;

grant all on table public.public_deployments to service_role;
revoke execute on function public.resolve_public_deployment_by_key(text) from public, anon, authenticated;
revoke execute on function public.resolve_public_deployment_by_id(text) from public, anon, authenticated;
revoke execute on function public.record_public_deployment_call(text, text) from public, anon, authenticated;
grant execute on function public.resolve_public_deployment_by_key(text) to service_role;
grant execute on function public.resolve_public_deployment_by_id(text) to service_role;
grant execute on function public.record_public_deployment_call(text, text) to service_role;

create table if not exists public.workspace_usage (
  owner_sha256 text not null,
  ym text not null,
  queries bigint not null default 0,
  primary key (owner_sha256, ym)
);
alter table public.workspace_usage enable row level security;
revoke all on table public.workspace_usage from public, anon, authenticated;

-- Adds one query unless the cap is reached. One statement, so parallel servers cannot overshoot.
create or replace function public.consume_workspace_query(p_owner_sha256 text, p_ym text, p_cap bigint)
returns table (allowed boolean, used bigint)
language plpgsql
security definer
set search_path = public, pg_temp
as $$
declare
  n bigint;
begin
  insert into public.workspace_usage as u (owner_sha256, ym, queries)
  select p_owner_sha256, p_ym, 1 where p_cap > 0
  on conflict (owner_sha256, ym) do update set queries = u.queries + 1 where u.queries < p_cap
  returning u.queries into n;
  if n is null then
    return query select false, coalesce(
      (select w.queries from public.workspace_usage w where w.owner_sha256 = p_owner_sha256 and w.ym = p_ym), 0::bigint);
  else
    return query select true, n;
  end if;
end;
$$;

create or replace function public.read_workspace_usage(p_owner_sha256 text, p_ym text)
returns bigint
language sql
security definer
set search_path = public, pg_temp
as $$
  select coalesce((select queries from public.workspace_usage
                    where owner_sha256 = p_owner_sha256 and ym = p_ym), 0::bigint);
$$;

revoke execute on function public.consume_workspace_query(text, text, bigint) from public, anon, authenticated;
revoke execute on function public.read_workspace_usage(text, text) from public, anon, authenticated;
grant execute on function public.consume_workspace_query(text, text, bigint) to service_role;
grant execute on function public.read_workspace_usage(text, text) to service_role;

-- ---------------------------------------------------------------- questions from visitors
create table if not exists public.workspace_questions (
  id text primary key,
  owner_sha256 text not null,
  deploy_id text not null,
  question text not null default '',
  answer text not null default '',
  ms integer not null default 0,
  ok smallint not null default 1,
  created_at timestamptz not null default now()
);
create index if not exists workspace_questions_owner_time on public.workspace_questions (owner_sha256, created_at desc);
alter table public.workspace_questions enable row level security;
revoke all on table public.workspace_questions from public, anon, authenticated;
grant select, insert, delete on table public.workspace_questions to service_role;

-- ---------------------------------------------------------------- server records
-- Connected keys (encrypted by the server before they get here) and used training tickets.
create table if not exists public.server_state (
  kind text not null,
  id text not null,
  owner_sha256 text not null,
  body jsonb not null default '{}'::jsonb,
  updated_at timestamptz not null default now(),
  primary key (kind, id)
);
create index if not exists server_state_owner on public.server_state (owner_sha256, kind);

-- ---------------------------------------------------------------- plans and payments
create table if not exists public.billing_orders (
  order_id text primary key,
  owner_sha256 text not null,
  plan text not null check (plan in ('plus', 'pro')),
  amount integer not null check (amount > 0),
  created_at timestamptz not null default now()
);
create table if not exists public.billing_payments (
  payment_id text primary key,
  order_id text not null unique references public.billing_orders (order_id),
  owner_sha256 text not null,
  plan text not null,
  amount integer not null,
  status text not null default 'paid' check (status in ('paid', 'refunded')),
  created_at timestamptz not null default now()
);
create index if not exists billing_payments_owner on public.billing_payments (owner_sha256, created_at desc);
create table if not exists public.billing_plans (
  owner_sha256 text primary key,
  plan text not null check (plan in ('plus', 'pro')),
  until timestamptz not null
);
create table if not exists public.billing_trainings (
  owner_sha256 text not null,
  month text not null,
  count integer not null default 0,
  primary key (owner_sha256, month)
);

-- Starts or extends a plan. The same payment can do this only once.
create or replace function public.billing_apply(p_payment text, p_order text, p_days integer, p_credit double precision) returns void
language plpgsql security definer set search_path = '' as $$
declare
  o public.billing_orders;
  old public.billing_plans;
  unused interval := interval '0';
begin
  select * into o from public.billing_orders where order_id = p_order for update;
  if not found then raise exception 'unknown order'; end if;
  perform pg_advisory_xact_lock(hashtextextended(o.owner_sha256, 0));
  insert into public.billing_payments (payment_id, order_id, owner_sha256, plan, amount)
  values (p_payment, o.order_id, o.owner_sha256, o.plan, o.amount) on conflict do nothing;
  if not found then return; end if;
  select * into old from public.billing_plans where owner_sha256 = o.owner_sha256;
  if found and old.until > now() then
    unused := case when old.plan = o.plan then old.until - now() else (old.until - now()) * p_credit end;
  end if;
  insert into public.billing_plans (owner_sha256, plan, until) values (o.owner_sha256, o.plan, now() + make_interval(days => p_days) + unused)
  on conflict (owner_sha256) do update set plan = excluded.plan, until = excluded.until;
end $$;

-- Takes back the days of a payment that was returned in full.
create or replace function public.billing_refund(p_payment text, p_days integer) returns void
language plpgsql security definer set search_path = '' as $$
declare p public.billing_payments;
begin
  update public.billing_payments set status = 'refunded' where payment_id = p_payment and status = 'paid' returning * into p;
  if found then
    update public.billing_plans set until = until - make_interval(days => p_days) where owner_sha256 = p.owner_sha256 and plan = p.plan;
  end if;
end $$;

create or replace function public.billing_add_training(p_owner text, p_month text) returns void
language sql security definer set search_path = '' as $$
  insert into public.billing_trainings as t (owner_sha256, month, count) values (p_owner, p_month, 1)
  on conflict (owner_sha256, month) do update set count = t.count + 1;
$$;

-- Only the server, with its secret key, may use any of these.
do $$
declare t text;
begin
  foreach t in array array['server_state', 'billing_orders', 'billing_payments', 'billing_plans', 'billing_trainings'] loop
    execute format('alter table public.%I enable row level security', t);
    execute format('revoke all on table public.%I from public, anon, authenticated', t);
    execute format('grant select, insert, update, delete on table public.%I to service_role', t);
  end loop;
end $$;
revoke execute on function public.billing_apply(text, text, integer, double precision), public.billing_refund(text, integer), public.billing_add_training(text, text) from public, anon, authenticated;
grant execute on function public.billing_apply(text, text, integer, double precision), public.billing_refund(text, integer), public.billing_add_training(text, text) to service_role;

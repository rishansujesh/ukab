DO
$$
BEGIN
  IF NOT EXISTS (SELECT FROM pg_catalog.pg_roles WHERE rolname = 'ukab') THEN
    CREATE ROLE ukab WITH LOGIN PASSWORD 'ukab_password' SUPERUSER;
  END IF;
END
$$;

DO
$$
BEGIN
  IF NOT EXISTS (SELECT FROM pg_database WHERE datname = 'ukab') THEN
    CREATE DATABASE ukab OWNER ukab;
  END IF;
END
$$;

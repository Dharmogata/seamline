-- One clean row per pitch, from the raw monthly files.
-- The raw files hold a few duplicate pitches and some non-pitch rows, so rows are
-- checked here, once, and every later step can trust this table.
CREATE OR REPLACE TABLE pitches AS
WITH raw AS (
    SELECT *, year(CAST(game_date AS DATE)) AS season
    FROM read_parquet('{source}/data/raw/*/monthly/*.parquet', union_by_name = true)
    WHERE CAST(game_date AS DATE) <= CASE year(CAST(game_date AS DATE))
        WHEN 2023 THEN DATE '2023-10-01' WHEN 2024 THEN DATE '2024-09-30'
        WHEN 2025 THEN DATE '2025-09-28' WHEN 2026 THEN DATE '2026-09-27' END
),
one_each AS (
    SELECT * FROM raw
    QUALIFY row_number() OVER (
        PARTITION BY game_pk, at_bat_number, pitch_number ORDER BY game_date) = 1
),
marked AS (
    SELECT *, pitch_number = max(pitch_number) OVER (
        PARTITION BY game_pk, at_bat_number) AS ends_pa
    FROM one_each
)
SELECT
    season, CAST(game_date AS DATE) AS game_date, game_pk, at_bat_number, pitch_number, ends_pa,
    CAST(pitcher_id AS INTEGER) AS pitcher_id, pitcher_name, pitcher_hand,
    CAST(batter_id AS INTEGER) AS batter_id, batter_name, stand,
    balls, strikes, pitch_type, start_speed, plate_x, plate_z, sz_top, sz_bottom,
    release_x AS x50, release_z AS z50, extension, pfx_x, pfx_z,
    vx0, vy0, vz0, ax, ay, az, spin_rate, spin_direction,
    call_code, call_description, is_in_play,
    CASE WHEN ends_pa THEN events END AS event,
    launch_speed, launch_angle, hit_x, hit_y
FROM marked
WHERE balls BETWEEN 0 AND 3 AND strikes BETWEEN 0 AND 2
  AND start_speed BETWEEN 60 AND 107
  AND extension BETWEEN 4 AND 9
  AND vy0 < -80 AND ay IS NOT NULL AND az IS NOT NULL AND pfx_z IS NOT NULL AND pfx_x IS NOT NULL
  AND pitch_type NOT IN ('EP','FA','PO','UN','IN','') AND pitch_type IS NOT NULL

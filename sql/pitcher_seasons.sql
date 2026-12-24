-- One row per pitcher season, from the scored pitches. Runs are per 100 pitches and
-- from the pitcher's side here: higher is better for the pitcher.
SELECT pitcher_id, season, arg_max(CAST(pitcher_name AS VARCHAR), game_pk) AS name,
       any_value(CAST(pitcher_hand AS VARCHAR)) AS hand,
       count(*) AS pitches, count(DISTINCT game_pk) AS games,
       -100 * avg(run_value) AS results, -100 * avg(target) AS expected, -100 * avg(stuff_rv) AS stuff_runs,
       sum(whiff::INT) / nullif(sum(swing::INT), 0) AS whiff_rate,
       avg(CASE WHEN ends_pa THEN (event LIKE 'strikeout%')::INT END) AS k_rate,
       avg(CASE WHEN ends_pa THEN (event = 'walk')::INT END) AS bb_rate,
       avg(CASE WHEN is_fastball = 1 THEN velo END) AS fastball_velo
FROM read_parquet('{scored}')
WHERE run_value IS NOT NULL
GROUP BY pitcher_id, season

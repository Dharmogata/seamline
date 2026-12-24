-- One row per hitter season. Runs are per 100 plate appearances; higher is better.
-- "expected" swaps the result of each batted ball for what that contact is usually worth.
SELECT batter_id, season, arg_max(CAST(batter_name AS VARCHAR), game_pk) AS name,
       count(*) AS pa,
       100 * avg(pa_runs) AS results, 100 * avg(coalesce(x_runs, pa_runs)) AS expected,
       avg((event LIKE 'strikeout%')::INT) AS k_rate, avg((event = 'walk')::INT) AS bb_rate,
       avg(CASE WHEN x_runs IS NOT NULL THEN launch_speed END) AS exit_velo,
       avg(CASE WHEN x_runs IS NOT NULL THEN (launch_speed >= 95)::INT END) AS hard_hit,
       quantile_cont(CASE WHEN x_runs IS NOT NULL THEN launch_speed END, 0.9) AS ev90
FROM read_parquet('{scored}')
WHERE ends_pa AND pa_runs IS NOT NULL
GROUP BY batter_id, season
